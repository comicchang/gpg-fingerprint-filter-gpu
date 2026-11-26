#include "sha1_precomp.hpp"
#include "error_check.hpp"

#include <cstring>

namespace {

static constexpr uint32_t K0 = 0x5A827999u;
static constexpr uint32_t K1 = 0x6ED9EBA1u;
static constexpr uint32_t K2 = 0x8F1BBCDCu;
static constexpr uint32_t K3 = 0xCA62C1D6u;

static constexpr uint32_t IV0 = 0x67452301u;
static constexpr uint32_t IV1 = 0xEFCDAB89u;
static constexpr uint32_t IV2 = 0x98BADCFEu;
static constexpr uint32_t IV3 = 0x10325476u;
static constexpr uint32_t IV4 = 0xC3D2E1F0u;

static inline uint32_t rotl32(uint32_t x, unsigned int n) {
    return (x << n) | (x >> (32u - n));
}

static inline uint32_t sha1_k(int i) {
    if (i < 20) return K0;
    if (i < 40) return K1;
    if (i < 60) return K2;
    return K3;
}

} // namespace

uint32_t sha1_padded_chunk_count(size_t byte_len) {
    // Explicit unsigned modulo avoids any signed-negative-remainder UB for lengths % 64 in [56..63]
    // (critical for cv25519 whose fingerprint packet is 59 bytes).
    size_t pad_zero = (56u - ((byte_len + 1u) & 63u)) & 63u;
    size_t total = byte_len + 1u + pad_zero + 8u;
    return static_cast<uint32_t>(total / 64u);
}

Sha1KeyPrecomp build_sha1_precomp(const std::vector<uint8_t> &fpr_hash_packet) {
    const size_t orig_len = fpr_hash_packet.size();
    const size_t pad_zero = (56u - ((orig_len + 1u) & 63u)) & 63u;
    const size_t padded_len = orig_len + 1u + pad_zero + 8u;
    const uint32_t n_chunk = static_cast<uint32_t>(padded_len / 64u);
    DIE_ON_ERR(n_chunk >= 1 && n_chunk <= MAX_SHA1_CHUNKS);

    std::vector<uint8_t> buf(padded_len, 0);
    std::memcpy(buf.data(), fpr_hash_packet.data(), orig_len);
    buf[orig_len] = 0x80;

    uint64_t bit_len = static_cast<uint64_t>(orig_len) * 8ULL;
    for (int i = 0; i < 8; i++)
        buf[padded_len - 1 - i] = static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFFu);

    auto load_be32 = [&](size_t byte_off) -> uint32_t {
        return (static_cast<uint32_t>(buf[byte_off + 0]) << 24) |
               (static_cast<uint32_t>(buf[byte_off + 1]) << 16) |
               (static_cast<uint32_t>(buf[byte_off + 2]) << 8) |
               (static_cast<uint32_t>(buf[byte_off + 3]));
    };

    Sha1KeyPrecomp out{};
    out.n_chunk = n_chunk;

    // --- Chunk 0: compute Wbase[0..40] with W[1] = 0 ---
    uint32_t w0[41];
    for (int i = 0; i < 16; i++)
        w0[i] = load_be32(static_cast<size_t>(i) * 4u);
    w0[1] = 0u; // W[1] is replaced by timestamp t on GPU

    for (int i = 16; i <= 40; i++)
        w0[i] = rotl32(w0[i - 3] ^ w0[i - 8] ^ w0[i - 14] ^ w0[i - 16], 1);

    // Precompute Round 0 (depends only on W[0], which is constant across all timestamps)
    uint32_t f0 = IV3 ^ (IV1 & (IV2 ^ IV3));
    uint32_t temp0 = rotl32(IV0, 5) + f0 + IV4 + K0 + w0[0];
    out.c0.a1 = temp0;
    out.c0.b1 = IV0;
    out.c0.c1 = rotl32(IV1, 30);
    out.c0.d1 = IV2;
    out.c0.e1 = IV3;

    // Pre-add K0 to W[2..15]
    for (int i = 2; i <= 15; i++)
        out.c0.wk_2_15[i - 2] = w0[i] + K0;

    // Store Wbase[16..40]; for constant rounds 16,18,19,21,22,24 pre-add K[i] as well
    for (int i = 16; i <= 40; i++) {
        bool preadd_k = (i == 16 || i == 18 || i == 19 || i == 21 || i == 22 || i == 24);
        out.c0.wbase_16_40[i - 16] = preadd_k ? (w0[i] + sha1_k(i)) : w0[i];
    }

    // --- Extra Chunks 1..n_chunk-1: completely independent of timestamp! ---
    // Precompute all 80 WK[i] = W[i] + K[i] once on CPU.
    for (uint32_t c = 1; c < n_chunk; c++) {
        uint32_t w[80];
        for (int i = 0; i < 16; i++)
            w[i] = load_be32((static_cast<size_t>(c) * 16u + static_cast<size_t>(i)) * 4u);
        for (int i = 16; i < 80; i++)
            w[i] = rotl32(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
        for (int i = 0; i < 80; i++)
            out.extra[c - 1].wk[i] = w[i] + sha1_k(i);
    }

    return out;
}

std::array<uint32_t, 5> sha1_eval_precomp_cpu(const Sha1KeyPrecomp &p, uint32_t t) {
    auto step_f0 = [](uint32_t b, uint32_t c, uint32_t d) { return d ^ (b & (c ^ d)); };
    auto step_f1 = [](uint32_t b, uint32_t c, uint32_t d) { return b ^ c ^ d; };
    auto step_f2 = [](uint32_t b, uint32_t c, uint32_t d) { return (b & c) | (b & d) | (c & d); };

    uint32_t a = p.c0.a1, b = p.c0.b1, c = p.c0.c1, d = p.c0.d1, e = p.c0.e1;

    auto rnd0 = [&](uint32_t wk) {
        uint32_t tmp = rotl32(a, 5) + step_f0(b, c, d) + e + wk;
        e = d; d = c; c = rotl32(b, 30); b = a; a = tmp;
    };
    auto rnd1 = [&](uint32_t wk) {
        uint32_t tmp = rotl32(a, 5) + step_f1(b, c, d) + e + wk;
        e = d; d = c; c = rotl32(b, 30); b = a; a = tmp;
    };
    auto rnd2 = [&](uint32_t wk) {
        uint32_t tmp = rotl32(a, 5) + step_f2(b, c, d) + e + wk;
        e = d; d = c; c = rotl32(b, 30); b = a; a = tmp;
    };

    const uint32_t r1 = rotl32(t, 1);
    const uint32_t r2 = rotl32(t, 2);
    const uint32_t r3 = rotl32(t, 3);
    const uint32_t r4 = rotl32(t, 4);
    const uint32_t r5 = rotl32(t, 5);
    const uint32_t r6 = rotl32(t, 6);
    const uint32_t r7 = rotl32(t, 7);
    const uint32_t r8 = rotl32(t, 8);

    // Round 1
    rnd0(t + K0);
    // Rounds 2..15 (pre-added K0)
    for (int i = 2; i <= 15; i++)
        rnd0(p.c0.wk_2_15[i - 2]);

    const uint32_t *wb = p.c0.wbase_16_40;
    // Rounds 16..19
    rnd0(wb[0]);
    rnd0((wb[1] ^ r1) + K0);
    rnd0(wb[2]);
    rnd0(wb[3]);
    // Rounds 20..24
    rnd1((wb[4] ^ r2) + K1);
    rnd1(wb[5]);
    rnd1(wb[6]);
    rnd1((wb[7] ^ r3) + K1);
    rnd1(wb[8]);

    // Rounds 25..40: populate rolling window w[0..15] while executing GF(2) direct rounds
    uint32_t w[16];
    w[9]  = wb[9]  ^ r2;           rnd1(w[9]  + K1);
    w[10] = wb[10] ^ r4;           rnd1(w[10] + K1);
    w[11] = wb[11];                rnd1(w[11] + K1);
    w[12] = wb[12];                rnd1(w[12] + K1);
    w[13] = wb[13] ^ r5;           rnd1(w[13] + K1);
    w[14] = wb[14];                rnd1(w[14] + K1);
    w[15] = wb[15] ^ r2 ^ r4;      rnd1(w[15] + K1);
    w[0]  = wb[16] ^ r6;           rnd1(w[0]  + K1);
    w[1]  = wb[17] ^ r2 ^ r3;      rnd1(w[1]  + K1);
    w[2]  = wb[18];                rnd1(w[2]  + K1);
    w[3]  = wb[19] ^ r7;           rnd1(w[3]  + K1);
    w[4]  = wb[20] ^ r4;           rnd1(w[4]  + K1);
    w[5]  = wb[21] ^ r4 ^ r6;      rnd1(w[5]  + K1);
    w[6]  = wb[22] ^ r8;           rnd1(w[6]  + K1);
    w[7]  = wb[23] ^ r4;           rnd1(w[7]  + K1);
    w[8]  = wb[24];                rnd2(w[8]  + K2);

    // Rounds 41..79: standard rolling window
    for (int i = 41; i < 60; i++) {
        uint32_t wi = rotl32(w[(i - 3) & 15] ^ w[(i - 8) & 15] ^ w[(i - 14) & 15] ^ w[i & 15], 1);
        w[i & 15] = wi;
        rnd2(wi + K2);
    }
    for (int i = 60; i < 80; i++) {
        uint32_t wi = rotl32(w[(i - 3) & 15] ^ w[(i - 8) & 15] ^ w[(i - 14) & 15] ^ w[i & 15], 1);
        w[i & 15] = wi;
        rnd1(wi + K3);
    }

    uint32_t h0 = a + IV0;
    uint32_t h1 = b + IV1;
    uint32_t h2 = c + IV2;
    uint32_t h3 = d + IV3;
    uint32_t h4 = e + IV4;

    // Extra chunks 1..n_chunk-1: zero message schedule ops!
    for (uint32_t ch = 1; ch < p.n_chunk; ch++) {
        a = h0; b = h1; c = h2; d = h3; e = h4;
        const uint32_t *wk = p.extra[ch - 1].wk;
        for (int i = 0; i < 20; i++) rnd0(wk[i]);
        for (int i = 20; i < 40; i++) rnd1(wk[i]);
        for (int i = 40; i < 60; i++) rnd2(wk[i]);
        for (int i = 60; i < 80; i++) rnd1(wk[i]);
        h0 += a; h1 += b; h2 += c; h3 += d; h4 += e;
    }

    return {h0, h1, h2, h3, h4};
}
