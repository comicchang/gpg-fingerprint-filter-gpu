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

    // --- Chunk 0: compute Wbase[0..79] with W[1] = 0 ---
    uint32_t w0[80];
    for (int i = 0; i < 16; i++)
        w0[i] = load_be32(static_cast<size_t>(i) * 4u);
    w0[1] = 0u; // W[1] is replaced by timestamp t on GPU

    for (int i = 16; i < 80; i++)
        w0[i] = rotl32(w0[i - 3] ^ w0[i - 8] ^ w0[i - 14] ^ w0[i - 16], 1);

    // Precompute Rounds 0..5 constant parts (W[0], W[2..5] are constant across all timestamps)
    auto step_f0 = [](uint32_t b, uint32_t c, uint32_t d) { return d ^ (b & (c ^ d)); };
    const uint32_t a1 = rotl32(IV0, 5) + step_f0(IV1, IV2, IV3) + IV4 + K0 + w0[0];
    const uint32_t b1 = IV0;
    const uint32_t c1 = rotl32(IV1, 30);
    const uint32_t d1 = IV2;
    const uint32_t e1 = IV3;

    out.c0.r1_base = rotl32(a1, 5) + step_f0(b1, c1, d1) + e1 + K0;
    const uint32_t b2 = a1;
    const uint32_t c2 = rotl32(b1, 30);
    const uint32_t d2 = c1;
    const uint32_t e2 = d1;

    out.c0.r2_base = step_f0(b2, c2, d2) + e2 + K0 + w0[2];
    const uint32_t c3 = rotl32(b2, 30);
    const uint32_t d3 = c2;
    const uint32_t e3 = d2;

    out.c0.c3 = c3;
    out.c0.d3 = d3;
    out.c0.r3_ek = e3 + K0 + w0[3];
    out.c0.r4_ek = d3 + K0 + w0[4];
    out.c0.r5_ek = c3 + K0 + w0[5];

    // Pre-add K0 to W[6..15]
    for (int i = 6; i <= 15; i++)
        out.c0.wk_6_15[i - 6] = w0[i] + K0;

    // Store Wbase[16..79]; for rounds with zero GF(2) delta on W[1], pre-add K[i] as well
    for (int i = 16; i < 80; i++) {
        bool zero_delta = (i == 16 || i == 18 || i == 19 || i == 21 || i == 22 || i == 24 ||
                           i == 27 || i == 28 || i == 30 || i == 34 || i == 40 || i == 42 ||
                           i == 46 || i == 54 || i == 66 || i == 70 || i == 78);
        out.c0.wbase_16_79[i - 16] = zero_delta ? (w0[i] + sha1_k(i)) : w0[i];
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

    // Rounds 1..5 (constant-folded)
    const uint32_t a2 = p.c0.r1_base + t;
    const uint32_t a3 = rotl32(a2, 5) + p.c0.r2_base;
    const uint32_t a4 = rotl32(a3, 5) + step_f0(a2, p.c0.c3, p.c0.d3) + p.c0.r3_ek;
    const uint32_t c4 = rotl32(a2, 30);
    const uint32_t a5 = rotl32(a4, 5) + step_f0(a3, c4, p.c0.c3) + p.c0.r4_ek;
    const uint32_t c5 = rotl32(a3, 30);
    const uint32_t a6 = rotl32(a5, 5) + step_f0(a4, c5, c4) + p.c0.r5_ek;
    const uint32_t c6 = rotl32(a4, 30);
    uint32_t a = a6, b = a5, c = c6, d = c5, e = c4;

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

    // Rounds 6..15 (pre-added K0)
    for (int i = 0; i < 10; i++)
        rnd0(p.c0.wk_6_15[i]);

    const uint32_t *wb = p.c0.wbase_16_79;
    // Rounds 16..79: full GF(2) linear schedule (zero rolling-window state)
    rnd0(wb[0]);
    rnd0((wb[1] ^ rotl32(t, 1)) + K0);
    rnd0(wb[2]);
    rnd0(wb[3]);
    const uint32_t r2 = rotl32(t, 2);
    rnd1((wb[4] ^ r2) + K1);
    rnd1(wb[5]);
    rnd1(wb[6]);
    const uint32_t r3 = rotl32(t, 3);
    rnd1((wb[7] ^ r3) + K1);
    rnd1(wb[8]);
    rnd1((wb[9] ^ r2) + K1);
    const uint32_t r4 = rotl32(t, 4);
    rnd1((wb[10] ^ r4) + K1);
    rnd1(wb[11]);
    rnd1(wb[12]);
    rnd1((wb[13] ^ rotl32(t, 5)) + K1);
    rnd1(wb[14]);
    rnd1((wb[15] ^ r2 ^ r4) + K1);
    const uint32_t r6 = rotl32(t, 6);
    rnd1((wb[16] ^ r6) + K1);
    rnd1((wb[17] ^ r2 ^ r3) + K1);
    rnd1(wb[18]);
    const uint32_t r7 = rotl32(t, 7);
    rnd1((wb[19] ^ r7) + K1);
    rnd1((wb[20] ^ r4) + K1);
    const uint32_t p4_6 = r4 ^ r6;
    rnd1((wb[21] ^ p4_6) + K1);
    const uint32_t r8 = rotl32(t, 8);
    rnd1((wb[22] ^ r8) + K1);
    rnd1((wb[23] ^ r4) + K1);
    rnd2(wb[24]);
    rnd2((wb[25] ^ r4 ^ rotl32(t, 9)) + K2);
    rnd2(wb[26]);
    rnd2((wb[27] ^ r6 ^ r8) + K2);
    const uint32_t r10 = rotl32(t, 10);
    rnd2((wb[28] ^ r10) + K2);
    rnd2((wb[29] ^ r3 ^ r6 ^ r7) + K2);
    rnd2(wb[30]);
    const uint32_t r11 = rotl32(t, 11);
    rnd2((wb[31] ^ r4 ^ r11) + K2);
    const uint32_t p4_8 = r4 ^ r8;
    rnd2((wb[32] ^ p4_8) + K2);
    rnd2((wb[33] ^ p4_8 ^ r3 ^ rotl32(t, 5) ^ r10) + K2);
    const uint32_t r12 = rotl32(t, 12);
    rnd2((wb[34] ^ r12) + K2);
    rnd2((wb[35] ^ r8) + K2);
    rnd2((wb[36] ^ p4_6) + K2);
    rnd2((wb[37] ^ p4_8 ^ rotl32(t, 13)) + K2);
    rnd2(wb[38]);
    rnd2((wb[39] ^ r7 ^ r10 ^ r12) + K2);
    const uint32_t r14 = rotl32(t, 14);
    rnd2((wb[40] ^ r14) + K2);
    rnd2((wb[41] ^ p4_6 ^ r7 ^ r10 ^ r11) + K2);
    rnd2((wb[42] ^ r8) + K2);
    rnd2((wb[43] ^ p4_8 ^ rotl32(t, 15)) + K2);
    const uint32_t p8_12 = r8 ^ r12;
    rnd1((wb[44] ^ p8_12) + K3);
    rnd1((wb[45] ^ p8_12 ^ r4 ^ r7 ^ r14) + K3);
    const uint32_t r16 = rotl32(t, 16);
    rnd1((wb[46] ^ r16) + K3);
    const uint32_t p46812 = p4_6 ^ p8_12;
    rnd1((wb[47] ^ p46812) + K3);
    rnd1((wb[48] ^ r8) + K3);
    rnd1((wb[49] ^ p46812 ^ r7 ^ rotl32(t, 17)) + K3);
    rnd1(wb[50]);
    rnd1((wb[51] ^ r14 ^ r16) + K3);
    const uint32_t r18 = rotl32(t, 18);
    rnd1((wb[52] ^ r8 ^ r18) + K3);
    rnd1((wb[53] ^ r11 ^ r14 ^ rotl32(t, 15)) + K3);
    rnd1(wb[54]);
    rnd1((wb[55] ^ r12 ^ rotl32(t, 19)) + K3);
    const uint32_t p12_16 = r12 ^ r16;
    rnd1((wb[56] ^ p12_16) + K3);
    rnd1((wb[57] ^ p12_16 ^ r18 ^ rotl32(t, 5) ^ r11 ^ rotl32(t, 13)) + K3);
    const uint32_t r20 = rotl32(t, 20);
    rnd1((wb[58] ^ r20) + K3);
    rnd1((wb[59] ^ r8 ^ r16) + K3);
    rnd1((wb[60] ^ r6 ^ r12 ^ r14) + K3);
    rnd1((wb[61] ^ p8_12 ^ r16 ^ r7 ^ rotl32(t, 21)) + K3);
    rnd1(wb[62]);
    rnd1((wb[63] ^ r7 ^ r8 ^ rotl32(t, 15) ^ r18 ^ r20) + K3);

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
