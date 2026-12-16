#include "ssh_vanity.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <gcrypt.h>

#if defined(__ARM_FEATURE_SHA2) && !defined(GPG_CPU_SCALAR_SHA256)
#include <arm_neon.h>
#define GPG_SSH_USE_ARM_SHA2 1
#else
#define GPG_SSH_USE_ARM_SHA2 0
#endif

#include "error_check.hpp"
#include "fast_25519.hpp"
#include "gpg_helper.hpp"
#include "gpu_runner.hpp"
#include "platform_compat.hpp"

namespace fs = std::filesystem;

namespace ssh_vanity {

namespace {

using sexp_ptr = std::unique_ptr<gcry_sexp, decltype(&gcry_sexp_release)>;
using mpi_ptr = std::unique_ptr<gcry_mpi, decltype(&gcry_mpi_release)>;

constexpr char kB64Alphabet[65] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

int b64_char_to_idx(char c) {
    if (c >= 'A' && c <= 'Z')
        return c - 'A';
    if (c >= 'a' && c <= 'z')
        return 26 + (c - 'a');
    if (c >= '0' && c <= '9')
        return 52 + (c - '0');
    if (c == '+')
        return 62;
    if (c == '/')
        return 63;
    return -1;
}

void init_gcrypt_once() {
    static bool initialized = []() {
        if (!gcry_control(GCRYCTL_INITIALIZATION_FINISHED_P)) {
            NULLABLE_CALL(gcry_check_version, GCRYPT_VERSION);
            GCRY_CALL(gcry_control, GCRYCTL_DISABLE_SECMEM, 0);
            GCRY_CALL(gcry_control, GCRYCTL_INITIALIZATION_FINISHED, 0);
        }
        return true;
    }();
    (void)initialized;
}

void append_be32(std::vector<uint8_t> &out, uint32_t v) {
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
}

void append_be64(std::vector<uint8_t> &out, uint64_t v) {
    for (int i = 7; i >= 0; --i)
        out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}

uint32_t read_be32(const uint8_t *p) {
    return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
}

void write_be32(uint8_t *p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v >> 24);
    p[1] = static_cast<uint8_t>(v >> 16);
    p[2] = static_cast<uint8_t>(v >> 8);
    p[3] = static_cast<uint8_t>(v);
}

void write_be64(uint8_t *p, uint64_t v) {
    for (int i = 7; i >= 0; --i)
        p[7 - i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
}

void append_ssh_string(std::vector<uint8_t> &out, const void *data, size_t len) {
    append_be32(out, static_cast<uint32_t>(len));
    const auto *p = static_cast<const uint8_t *>(data);
    out.insert(out.end(), p, p + len);
}

void append_ssh_str(std::vector<uint8_t> &out, const std::string &s) {
    append_ssh_string(out, s.data(), s.size());
}

// RFC 4251 §5 canonical mpint encoding (two's complement big-endian with minimal bytes).
void append_ssh_mpint(std::vector<uint8_t> &out, const uint8_t *be, size_t len) {
    size_t off = 0;
    while (off < len && be[off] == 0)
        off++;
    if (off == len) {
        append_be32(out, 0);
        return;
    }
    const bool need_sign_pad = (be[off] & 0x80u) != 0;
    const size_t body_len = (len - off) + (need_sign_pad ? 1u : 0u);
    append_be32(out, static_cast<uint32_t>(body_len));
    if (need_sign_pad)
        out.push_back(0x00);
    out.insert(out.end(), be + off, be + len);
}

std::string base64_encode(const uint8_t *data, size_t len, bool with_padding) {
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    size_t i = 0;
    for (; i + 3 <= len; i += 3) {
        uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
                     (static_cast<uint32_t>(data[i + 1]) << 8) |
                     static_cast<uint32_t>(data[i + 2]);
        out.push_back(kB64Alphabet[(v >> 18) & 0x3Fu]);
        out.push_back(kB64Alphabet[(v >> 12) & 0x3Fu]);
        out.push_back(kB64Alphabet[(v >> 6) & 0x3Fu]);
        out.push_back(kB64Alphabet[v & 0x3Fu]);
    }
    const size_t rem = len - i;
    if (rem == 1) {
        uint32_t v = static_cast<uint32_t>(data[i]) << 16;
        out.push_back(kB64Alphabet[(v >> 18) & 0x3Fu]);
        out.push_back(kB64Alphabet[(v >> 12) & 0x3Fu]);
        if (with_padding) {
            out.push_back('=');
            out.push_back('=');
        }
    } else if (rem == 2) {
        uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
                     (static_cast<uint32_t>(data[i + 1]) << 8);
        out.push_back(kB64Alphabet[(v >> 18) & 0x3Fu]);
        out.push_back(kB64Alphabet[(v >> 12) & 0x3Fu]);
        out.push_back(kB64Alphabet[(v >> 6) & 0x3Fu]);
        if (with_padding)
            out.push_back('=');
    }
    return out;
}

std::vector<uint8_t> base64_decode(const std::string &in) {
    std::vector<uint8_t> out;
    out.reserve((in.size() * 3) / 4);
    uint32_t acc = 0;
    int bits = 0;
    for (char c : in) {
        if (std::isspace(static_cast<unsigned char>(c)))
            continue;
        if (c == '=')
            break;
        int idx = b64_char_to_idx(c);
        if (idx < 0)
            throw std::runtime_error(std::string("invalid Base64 character: '") + c + "'");
        acc = (acc << 6) | static_cast<uint32_t>(idx);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
        }
    }
    return out;
}

std::string wrap_openssh_private_pem(const std::vector<uint8_t> &pub_blob,
                                     std::vector<uint8_t> &priv_section) {
    uint8_t pad_val = 1;
    while ((priv_section.size() % 8u) != 0u)
        priv_section.push_back(pad_val++);

    std::vector<uint8_t> key_blob;
    const char kMagic[] = "openssh-key-v1";
    key_blob.insert(key_blob.end(), kMagic, kMagic + sizeof(kMagic));
    append_ssh_str(key_blob, "none");
    append_ssh_str(key_blob, "none");
    append_ssh_str(key_blob, "");
    append_be32(key_blob, 1u);
    append_ssh_string(key_blob, pub_blob.data(), pub_blob.size());
    append_ssh_string(key_blob, priv_section.data(), priv_section.size());

    std::string b64 = base64_encode(key_blob.data(), key_blob.size(), true);
    secure_zero(key_blob.data(), key_blob.size());

    std::string pem = "-----BEGIN OPENSSH PRIVATE KEY-----\n";
    for (size_t off = 0; off < b64.size(); off += 70) {
        pem.append(b64, off, std::min<size_t>(70, b64.size() - off));
        pem.push_back('\n');
    }
    pem += "-----END OPENSSH PRIVATE KEY-----\n";
    secure_zero(b64.data(), b64.size());
    return pem;
}

// ---- Portable SHA-256 primitives for host precomputation & search ----------------------------

constexpr uint32_t kSha256IV[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
};

alignas(16) constexpr uint32_t kSha256K[64] = {
    0x428A2F98u, 0x71374491u, 0xB5C0FBCFu, 0xE9B5DBA5u, 0x3956C25Bu, 0x59F111F1u, 0x923F82A4u,
    0xAB1C5ED5u, 0xD807AA98u, 0x12835B01u, 0x243185BEu, 0x550C7DC3u, 0x72BE5D74u, 0x80DEB1FEu,
    0x9BDC06A7u, 0xC19BF174u, 0xE49B69C1u, 0xEFBE4786u, 0x0FC19DC6u, 0x240CA1CCu, 0x2DE92C6Fu,
    0x4A7484AAu, 0x5CB0A9DCu, 0x76F988DAu, 0x983E5152u, 0xA831C66Du, 0xB00327C8u, 0xBF597FC7u,
    0xC6E00BF3u, 0xD5A79147u, 0x06CA6351u, 0x14292967u, 0x27B70A85u, 0x2E1B2138u, 0x4D2C6DFCu,
    0x53380D13u, 0x650A7354u, 0x766A0ABBu, 0x81C2C92Eu, 0x92722C85u, 0xA2BFE8A1u, 0xA81A664Bu,
    0xC24B8B70u, 0xC76C51A3u, 0xD192E819u, 0xD6990624u, 0xF40E3585u, 0x106AA070u, 0x19A4C116u,
    0x1E376C08u, 0x2748774Cu, 0x34B0BCB5u, 0x391C0CB3u, 0x4ED8AA4Au, 0x5B9CCA4Fu, 0x682E6FF3u,
    0x748F82EEu, 0x78A5636Fu, 0x84C87814u, 0x8CC70208u, 0x90BEFFFAu, 0xA4506CEBu, 0xBEF9A3F7u,
    0xC67178F2u,
};

#if !GPG_SSH_USE_ARM_SHA2
inline uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }
inline uint32_t sha_ch(uint32_t x, uint32_t y, uint32_t z) { return z ^ (x & (y ^ z)); }
inline uint32_t sha_maj(uint32_t x, uint32_t y, uint32_t z) { return (x & y) | (z & (x | y)); }
inline uint32_t big_s0(uint32_t x) { return rotr32(x, 2) ^ rotr32(x, 13) ^ rotr32(x, 22); }
inline uint32_t big_s1(uint32_t x) { return rotr32(x, 6) ^ rotr32(x, 11) ^ rotr32(x, 25); }
inline uint32_t small_s0(uint32_t x) { return rotr32(x, 7) ^ rotr32(x, 18) ^ (x >> 3); }
inline uint32_t small_s1(uint32_t x) { return rotr32(x, 17) ^ rotr32(x, 19) ^ (x >> 10); }

inline void sha256_step(uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d,
                        uint32_t &e, uint32_t &f, uint32_t &g, uint32_t &h, uint32_t wk) {
    const uint32_t t1 = h + big_s1(e) + sha_ch(e, f, g) + wk;
    const uint32_t t2 = big_s0(a) + sha_maj(a, b, c);
    h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
}
#endif

void sha256_compress_block(uint32_t st[8], const uint8_t blk[64]) {
#if GPG_SSH_USE_ARM_SHA2
    uint32_t w_be[16];
    for (int i = 0; i < 16; ++i)
        w_be[i] = read_be32(blk + i * 4);
    uint32x4_t w0 = vld1q_u32(&w_be[0]);
    uint32x4_t w1 = vld1q_u32(&w_be[4]);
    uint32x4_t w2 = vld1q_u32(&w_be[8]);
    uint32x4_t w3 = vld1q_u32(&w_be[12]);
    uint32x4_t abcd = vld1q_u32(&st[0]);
    uint32x4_t efgh = vld1q_u32(&st[4]);
    const uint32x4_t st0 = abcd, st1 = efgh;

    auto quad = [&](uint32x4_t wk) {
        uint32x4_t tmp = abcd;
        abcd = vsha256hq_u32(abcd, efgh, wk);
        efgh = vsha256h2q_u32(efgh, tmp, wk);
    };
    quad(vaddq_u32(w0, vld1q_u32(&kSha256K[0])));
    quad(vaddq_u32(w1, vld1q_u32(&kSha256K[4])));
    quad(vaddq_u32(w2, vld1q_u32(&kSha256K[8])));
    quad(vaddq_u32(w3, vld1q_u32(&kSha256K[12])));
    for (int i = 16; i < 64; i += 16) {
        w0 = vsha256su1q_u32(vsha256su0q_u32(w0, w1), w2, w3);
        quad(vaddq_u32(w0, vld1q_u32(&kSha256K[i + 0])));
        w1 = vsha256su1q_u32(vsha256su0q_u32(w1, w2), w3, w0);
        quad(vaddq_u32(w1, vld1q_u32(&kSha256K[i + 4])));
        w2 = vsha256su1q_u32(vsha256su0q_u32(w2, w3), w0, w1);
        quad(vaddq_u32(w2, vld1q_u32(&kSha256K[i + 8])));
        w3 = vsha256su1q_u32(vsha256su0q_u32(w3, w0), w1, w2);
        quad(vaddq_u32(w3, vld1q_u32(&kSha256K[i + 12])));
    }
    vst1q_u32(&st[0], vaddq_u32(abcd, st0));
    vst1q_u32(&st[4], vaddq_u32(efgh, st1));
#else
    uint32_t w[16];
    for (int i = 0; i < 16; ++i)
        w[i] = read_be32(blk + i * 4);
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3];
    uint32_t e = st[4], f = st[5], g = st[6], h = st[7];
    for (int i = 0; i < 16; ++i)
        sha256_step(a, b, c, d, e, f, g, h, kSha256K[i] + w[i]);
    for (int i = 16; i < 64; ++i) {
        const uint32_t wi =
            w[i & 15] + small_s1(w[(i - 2) & 15]) + w[(i - 7) & 15] + small_s0(w[(i - 15) & 15]);
        w[i & 15] = wi;
        sha256_step(a, b, c, d, e, f, g, h, kSha256K[i] + wi);
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
#endif
}

void sha256_finalize_from_midstate(const uint32_t midstate[8], const uint8_t *tail,
                                   size_t tail_len, size_t total_bytes, uint32_t out_words[8]) {
    uint32_t st[8];
    std::memcpy(st, midstate, sizeof(st));
    size_t off = 0;
    while (off + 64 <= tail_len) {
        sha256_compress_block(st, tail + off);
        off += 64;
    }
    const size_t rem = tail_len - off;
    uint8_t pad[128] = {};
    if (rem > 0)
        std::memcpy(pad, tail + off, rem);
    pad[rem] = 0x80u;
    const size_t pad_blocks = (rem + 9 <= 64) ? 1u : 2u;
    write_be64(pad + pad_blocks * 64 - 8, static_cast<uint64_t>(total_bytes) * 8ULL);
    sha256_compress_block(st, pad);
    if (pad_blocks == 2u)
        sha256_compress_block(st, pad + 64);
    std::memcpy(out_words, st, sizeof(st));
}

// ---- Generic N-limb Montgomery Prime Field Arithmetic (P-256 N=4, P-384 N=6, P-521 N=9) ----

std::vector<uint8_t> mpi_to_fixed_be(gcry_mpi_t m, size_t width) {
    size_t nbytes = (gcry_mpi_get_nbits(m) + 7u) / 8u;
    if (nbytes > width)
        throw std::runtime_error("MPI exceeds expected byte width");
    std::vector<uint8_t> out(width, 0);
    if (nbytes > 0) {
        size_t written = 0;
        GCRY_CALL(gcry_mpi_print, GCRYMPI_FMT_USG, out.data() + (width - nbytes), nbytes,
                  &written, m);
    }
    return out;
}

std::vector<uint8_t> mpi_to_trimmed_be(gcry_mpi_t m) {
    size_t nbytes = (gcry_mpi_get_nbits(m) + 7u) / 8u;
    if (nbytes == 0)
        return {};
    std::vector<uint8_t> out(nbytes, 0);
    size_t written = 0;
    GCRY_CALL(gcry_mpi_print, GCRYMPI_FMT_USG, out.data(), nbytes, &written, m);
    out.resize(written);
    return out;
}

template <size_t N>
struct Limbs {
    uint64_t v[N]{};
};

template <size_t N>
Limbs<N> limbs_from_be(const uint8_t *be, size_t len) {
    Limbs<N> r{};
    for (size_t i = 0; i < len; ++i) {
        const size_t rev = len - 1 - i;
        const size_t limb = rev / 8;
        const size_t shift = (rev % 8) * 8;
        if (limb < N)
            r.v[limb] |= static_cast<uint64_t>(be[i]) << shift;
    }
    return r;
}

template <size_t N>
void limbs_to_be(const Limbs<N> &a, uint8_t *be, size_t len) {
    std::memset(be, 0, len);
    for (size_t i = 0; i < len; ++i) {
        const size_t rev = len - 1 - i;
        const size_t limb = rev / 8;
        const size_t shift = (rev % 8) * 8;
        if (limb < N)
            be[i] = static_cast<uint8_t>((a.v[limb] >> shift) & 0xFFu);
    }
}

template <size_t N>
bool limbs_gte(const Limbs<N> &a, const Limbs<N> &b) {
    for (size_t i = N; i-- > 0;) {
        if (a.v[i] != b.v[i])
            return a.v[i] > b.v[i];
    }
    return true;
}

template <size_t N>
bool limbs_is_zero(const Limbs<N> &a) {
    uint64_t acc = 0;
    for (size_t i = 0; i < N; ++i)
        acc |= a.v[i];
    return acc == 0;
}

template <size_t N>
Limbs<N> limbs_sub_raw(const Limbs<N> &a, const Limbs<N> &b) {
    Limbs<N> r{};
    uint64_t borrow = 0;
    for (size_t i = 0; i < N; ++i) {
        const uint64_t bi = b.v[i] + borrow;
        uint64_t next_borrow = (bi < borrow) ? 1ULL : 0ULL;
        if (a.v[i] < bi)
            next_borrow = 1ULL;
        r.v[i] = a.v[i] - bi;
        borrow = next_borrow;
    }
    return r;
}

template <size_t N>
struct MontField {
    Limbs<N> mod{};
    Limbs<N> mont_one{};
    Limbs<N> r2{};
    Limbs<N> p_minus_2{};
    uint64_t n0_inv = 0;

    static MontField<N> from_modulus_be(const uint8_t *mod_be, size_t mod_len) {
        init_gcrypt_once();
        MontField<N> f;
        f.mod = limbs_from_be<N>(mod_be, mod_len);

        uint64_t inv = 1;
        const uint64_t m0 = f.mod.v[0];
        for (int i = 0; i < 6; ++i)
            inv *= (2ULL - m0 * inv);
        f.n0_inv = 0ULL - inv;

        gcry_mpi_t raw_m = nullptr;
        GCRY_CALL(gcry_mpi_scan, &raw_m, GCRYMPI_FMT_USG, mod_be, mod_len, nullptr);
        mpi_ptr mpi_m(raw_m, gcry_mpi_release);

        mpi_ptr r1(gcry_mpi_new(static_cast<unsigned int>(N * 64 + 1)), gcry_mpi_release);
        gcry_mpi_set_ui(r1.get(), 1);
        gcry_mpi_mul_2exp(r1.get(), r1.get(), static_cast<unsigned int>(N * 64));
        gcry_mpi_mod(r1.get(), r1.get(), mpi_m.get());

        mpi_ptr r2_mpi(gcry_mpi_new(static_cast<unsigned int>(N * 64)), gcry_mpi_release);
        gcry_mpi_mulm(r2_mpi.get(), r1.get(), r1.get(), mpi_m.get());

        mpi_ptr pm2(gcry_mpi_copy(mpi_m.get()), gcry_mpi_release);
        gcry_mpi_sub_ui(pm2.get(), pm2.get(), 2);

        const size_t width = N * 8;
        auto one_be = mpi_to_fixed_be(r1.get(), width);
        auto r2_be = mpi_to_fixed_be(r2_mpi.get(), width);
        auto pm2_be = mpi_to_fixed_be(pm2.get(), width);
        f.mont_one = limbs_from_be<N>(one_be.data(), one_be.size());
        f.r2 = limbs_from_be<N>(r2_be.data(), r2_be.size());
        f.p_minus_2 = limbs_from_be<N>(pm2_be.data(), pm2_be.size());
        return f;
    }

    Limbs<N> reduce_once(const Limbs<N> &a) const {
        return limbs_gte(a, mod) ? limbs_sub_raw(a, mod) : a;
    }

    Limbs<N> add(const Limbs<N> &a, const Limbs<N> &b) const {
        Limbs<N> r{};
        uint64_t carry = 0;
        for (size_t i = 0; i < N; ++i) {
            const uint64_t s1 = a.v[i] + b.v[i];
            const uint64_t c1 = (s1 < a.v[i]) ? 1ULL : 0ULL;
            const uint64_t s2 = s1 + carry;
            const uint64_t c2 = (s2 < s1) ? 1ULL : 0ULL;
            r.v[i] = s2;
            carry = c1 + c2;
        }
        if (carry || limbs_gte(r, mod))
            r = limbs_sub_raw(r, mod);
        return r;
    }

    Limbs<N> sub(const Limbs<N> &a, const Limbs<N> &b) const {
        if (limbs_gte(a, b))
            return limbs_sub_raw(a, b);
        return limbs_sub_raw(mod, limbs_sub_raw(b, a));
    }

    Limbs<N> mont_mul(const Limbs<N> &a, const Limbs<N> &b) const {
#if defined(__SIZEOF_INT128__)
        uint64_t t[N + 2]{};
        for (size_t i = 0; i < N; ++i) {
            unsigned __int128 carry = 0;
            for (size_t j = 0; j < N; ++j) {
                const unsigned __int128 cur =
                    static_cast<unsigned __int128>(a.v[j]) * b.v[i] + t[j] + carry;
                t[j] = static_cast<uint64_t>(cur);
                carry = cur >> 64;
            }
            const unsigned __int128 sumN = static_cast<unsigned __int128>(t[N]) + carry;
            t[N] = static_cast<uint64_t>(sumN);
            t[N + 1] = static_cast<uint64_t>(sumN >> 64);

            const uint64_t m = t[0] * n0_inv;
            carry = (static_cast<unsigned __int128>(m) * mod.v[0] + t[0]) >> 64;
            for (size_t j = 1; j < N; ++j) {
                const unsigned __int128 cur =
                    static_cast<unsigned __int128>(m) * mod.v[j] + t[j] + carry;
                t[j - 1] = static_cast<uint64_t>(cur);
                carry = cur >> 64;
            }
            const unsigned __int128 tail = static_cast<unsigned __int128>(t[N]) + carry;
            t[N - 1] = static_cast<uint64_t>(tail);
            t[N] = t[N + 1] + static_cast<uint64_t>(tail >> 64);
            t[N + 1] = 0;
        }
        Limbs<N> r{};
        for (size_t i = 0; i < N; ++i)
            r.v[i] = t[i];
        if (t[N] || limbs_gte(r, mod))
            r = limbs_sub_raw(r, mod);
        return r;
#else
        uint8_t a_be[N * 8], b_be[N * 8], m_be[N * 8];
        limbs_to_be(a, a_be, N * 8);
        limbs_to_be(b, b_be, N * 8);
        limbs_to_be(mod, m_be, N * 8);
        gcry_mpi_t ma = nullptr, mb = nullptr, mm = nullptr;
        GCRY_CALL(gcry_mpi_scan, &ma, GCRYMPI_FMT_USG, a_be, N * 8, nullptr);
        GCRY_CALL(gcry_mpi_scan, &mb, GCRYMPI_FMT_USG, b_be, N * 8, nullptr);
        GCRY_CALL(gcry_mpi_scan, &mm, GCRYMPI_FMT_USG, m_be, N * 8, nullptr);
        mpi_ptr pa(ma, gcry_mpi_release), pb(mb, gcry_mpi_release), pm(mm, gcry_mpi_release);
        mpi_ptr pr(gcry_mpi_new(static_cast<unsigned int>(N * 64)), gcry_mpi_release);
        mpi_ptr rinv(gcry_mpi_new(static_cast<unsigned int>(N * 64 + 1)), gcry_mpi_release);
        gcry_mpi_set_ui(rinv.get(), 1);
        gcry_mpi_mul_2exp(rinv.get(), rinv.get(), static_cast<unsigned int>(N * 64));
        gcry_mpi_invm(rinv.get(), rinv.get(), pm.get());
        gcry_mpi_mulm(pr.get(), pa.get(), pb.get(), pm.get());
        gcry_mpi_mulm(pr.get(), pr.get(), rinv.get(), pm.get());
        auto out_be = mpi_to_fixed_be(pr.get(), N * 8);
        return limbs_from_be<N>(out_be.data(), out_be.size());
#endif
    }

    Limbs<N> to_mont(const Limbs<N> &a) const { return mont_mul(a, r2); }

    Limbs<N> from_mont(const Limbs<N> &a) const {
        Limbs<N> one{};
        one.v[0] = 1;
        return mont_mul(a, one);
    }

    // Computes a^{-1} in Montgomery domain via Fermat's Little Theorem (a^{p-2} mod p).
    Limbs<N> mont_inv(const Limbs<N> &a) const {
        Limbs<N> res = mont_one;
        Limbs<N> base = a;
        for (size_t limb = 0; limb < N; ++limb) {
            uint64_t w = p_minus_2.v[limb];
            for (int bit = 0; bit < 64; ++bit) {
                if (w & 1ULL)
                    res = mont_mul(res, base);
                base = mont_mul(base, base);
                w >>= 1;
            }
        }
        return res;
    }
};

// NIST P-256 order n for fast ECDSA signature search
const MontField<4> &p256_order_field() {
    static const MontField<4> f = []() {
        static const uint8_t kN[32] = {
            0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00,
            0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
            0xBC, 0xE6, 0xFA, 0xAD, 0xA7, 0x17, 0x9E, 0x84,
            0xF3, 0xB9, 0xCA, 0xC2, 0xFC, 0x63, 0x25, 0x51,
        };
        return MontField<4>::from_modulus_be(kN, 32);
    }();
    return f;
}

void write_exclusive_file(const std::string &path, const void *data, size_t len, bool mode_0600) {
    if (mode_0600) {
        bool exists = false;
        int fd = platform_compat::try_create_exclusive_0600(path, exists);
        if (fd < 0) {
            throw std::runtime_error(exists ? ("refusing to overwrite existing file: " + path)
                                            : ("failed to create file (0600): " + path));
        }
        try {
            platform_compat::write_fd(fd, static_cast<const uint8_t *>(data), len);
            platform_compat::sync_fd(fd);
            platform_compat::close_fd(fd);
        } catch (...) {
            platform_compat::close_fd(fd);
            platform_compat::unlink_file(path);
            throw;
        }
    } else {
        if (fs::exists(path))
            throw std::runtime_error("refusing to overwrite existing file: " + path);
        std::ofstream out(path, std::ios::binary);
        if (!out)
            throw std::runtime_error("failed to create public file: " + path);
        out.write(static_cast<const char *>(data), static_cast<std::streamsize>(len));
        if (!out)
            throw std::runtime_error("failed writing public file: " + path);
    }
}

} // namespace

// ---- Public helpers & pattern wrapper --------------------------------------------------------

CompiledPattern compile_ssh_pattern_spec(const std::string &input,
                                         bool ignore_case,
                                         bool early_exit_r60) {
    PatternCompileOptions opts;
    opts.sha256 = true;
    opts.base64 = true;
    opts.ignore_case = ignore_case;
    opts.early_exit_r75 = early_exit_r60;
    return compile_pattern_spec(input, opts);
}

std::vector<uint8_t> build_ssh_rsa_pub_blob(uint32_t e, const std::vector<uint8_t> &n_be) {
    if (e < 0x01000001u || e > 0x7FFFFFFFu || (e & 1u) == 0u)
        throw std::runtime_error("ssh-rsa vanity exponent e must be an odd 31-bit integer in [0x01000001, 0x7FFFFFFF]");
    std::vector<uint8_t> blob;
    blob.reserve(24 + n_be.size());
    append_ssh_str(blob, "ssh-rsa");
    uint8_t e_bytes[4];
    write_be32(e_bytes, e);
    append_ssh_mpint(blob, e_bytes, 4);
    append_ssh_mpint(blob, n_be.data(), n_be.size());
    return blob;
}

std::string sha256_base64_unpadded(const uint8_t *data, size_t len) {
    init_gcrypt_once();
    uint8_t digest[32];
    gcry_md_hash_buffer(GCRY_MD_SHA256, digest, data, len);
    return base64_encode(digest, 32, false);
}

std::string format_ssh_fingerprint(const uint8_t *data, size_t len) {
    return "SHA256:" + sha256_base64_unpadded(data, len);
}

// ---- Algorithm catalog helpers ---------------------------------------------------------------

static std::string clean_algo_token(const std::string &s) {
    std::string out;
    for (char c : s) {
        if (c != '-' && c != '_')
            out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return out;
}

std::string normalize_ssh_algorithm(const std::string &algorithm) {
    const std::string a = clean_algo_token(algorithm);
    if (a == "sshed25519")
        return "ssh-ed25519";
    if (a == "sshnistp256" || a == "ecdsasha2nistp256" || a == "nistp256ssh")
        return "ssh-nistp256";
    if (a == "sshnistp384" || a == "ecdsasha2nistp384" || a == "nistp384ssh")
        return "ssh-nistp384";
    if (a == "sshnistp521" || a == "ecdsasha2nistp521" || a == "nistp521ssh")
        return "ssh-nistp521";
    if (a == "sshrsa" || a == "sshrsa2048" || a == "rsasha2256" || a == "rsasha2512")
        return "ssh-rsa2048";
    if (a == "sshrsa3072")
        return "ssh-rsa3072";
    if (a == "sshrsa4096")
        return "ssh-rsa4096";
    if (a == "sshcert" || a == "sshed25519cert" || a == "opensshcert")
        return "ssh-cert";
    if (a == "sshrsacert" || a == "sshrsa2048cert")
        return "ssh-rsa-cert";
    if (a == "sshnistp256cert" || a == "ecdsasha2nistp256cert")
        return "ssh-nistp256-cert";
    if (a == "sshnistp384cert" || a == "ecdsasha2nistp384cert")
        return "ssh-nistp384-cert";
    if (a == "sshnistp521cert" || a == "ecdsasha2nistp521cert")
        return "ssh-nistp521-cert";
    return {};
}

bool is_ssh_algorithm(const std::string &algorithm) {
    return !normalize_ssh_algorithm(algorithm).empty();
}

// ---- 1. `ssh-ed25519` Seed-Based Vanity Keypair Search ---------------------------------------

GeneratedSshMaterial search_ssh_ed25519_vanity(const CompiledPattern &pattern,
                                               size_t n_threads,
                                               const std::string &comment,
                                               volatile int *stop_signal) {
    init_gcrypt_once();
    const size_t workers =
        n_threads > 0 ? n_threads : std::max<size_t>(1, std::thread::hardware_concurrency());

    std::atomic<bool> found{false};
    std::atomic<uint64_t> total_attempts{0};
    std::mutex win_mtx;
    std::array<uint8_t, 32> win_seed{};
    std::array<uint8_t, 32> win_pub{};

    auto worker_fn = [&]() {
        alignas(16) uint8_t blk[64] = {};
        write_be32(blk + 0, 11u);
        std::memcpy(blk + 4, "ssh-ed25519", 11);
        write_be32(blk + 15, 32u);
        blk[51] = 0x80u;
        write_be64(blk + 56, 51ULL * 8ULL);

        uint8_t seed[32];
        uint8_t pub[32];
        uint64_t local_cnt = 0;

        while (!found.load(std::memory_order_relaxed)) {
            if (stop_signal && *stop_signal)
                break;
            fast25519::generate_ed25519_keypair(seed, pub);
            std::memcpy(blk + 19, pub, 32);

            uint32_t st[8] = {kSha256IV[0], kSha256IV[1], kSha256IV[2], kSha256IV[3],
                              kSha256IV[4], kSha256IV[5], kSha256IV[6], kSha256IV[7]};
            sha256_compress_block(st, blk);

            local_cnt++;
            if ((local_cnt & 0xFFFu) == 0u) {
                total_attempts.fetch_add(4096ULL, std::memory_order_relaxed);
                if (stop_signal && *stop_signal)
                    break;
            }

            if (pattern.can_early_exit_r60 && !pattern.matches_last_word_cpu(st[7]))
                continue;
            if (pattern.matches_cpu(st)) {
                bool expected = false;
                if (found.compare_exchange_strong(expected, true)) {
                    std::lock_guard<std::mutex> lk(win_mtx);
                    std::memcpy(win_seed.data(), seed, 32);
                    std::memcpy(win_pub.data(), pub, 32);
                }
                break;
            }
        }
        total_attempts.fetch_add(local_cnt & 0xFFFu, std::memory_order_relaxed);
        secure_zero(seed, sizeof(seed));
    };

    std::vector<std::thread> pool;
    pool.reserve(workers);
    for (size_t i = 0; i < workers; ++i)
        pool.emplace_back(worker_fn);
    for (auto &t : pool)
        t.join();

    GeneratedSshMaterial out;
    out.attempts = total_attempts.load();
    if (!found.load()) {
        secure_zero(win_seed.data(), win_seed.size());
        return out;
    }

    std::vector<uint8_t> pub_blob;
    append_ssh_str(pub_blob, "ssh-ed25519");
    append_ssh_string(pub_blob, win_pub.data(), 32);

    uint32_t checkint = 0;
    fast25519::fill_random_bytes(reinterpret_cast<uint8_t *>(&checkint), sizeof(checkint));
    std::vector<uint8_t> priv_sec;
    append_be32(priv_sec, checkint);
    append_be32(priv_sec, checkint);
    append_ssh_str(priv_sec, "ssh-ed25519");
    append_ssh_string(priv_sec, win_pub.data(), 32);
    uint8_t priv64[64];
    std::memcpy(priv64, win_seed.data(), 32);
    std::memcpy(priv64 + 32, win_pub.data(), 32);
    append_ssh_string(priv_sec, priv64, 64);
    append_ssh_str(priv_sec, comment);

    out.fingerprint = format_ssh_fingerprint(pub_blob.data(), pub_blob.size());
    out.private_key_pem = wrap_openssh_private_pem(pub_blob, priv_sec);
    out.public_key_line = "ssh-ed25519 " + base64_encode(pub_blob.data(), pub_blob.size(), true) +
                          (comment.empty() ? "" : (" " + comment)) + "\n";

    secure_zero(priv64, sizeof(priv64));
    secure_zero(priv_sec.data(), priv_sec.size());
    secure_zero(win_seed.data(), win_seed.size());
    return out;
}

// ---- 2. `ssh-nistp256 / 384 / 521` Affine Q + G Stepping + Montgomery Batch Inversion --------

namespace {

template <size_t N>
struct AffinePoint {
    Limbs<N> x{};
    Limbs<N> y{};
};

template <size_t N>
struct NistCurveSpec {
    const char *gcry_curve;
    const char *ssh_type;
    const char *ssh_curve;
    size_t coord_bytes;
    MontField<N> fp;
    std::vector<uint8_t> order_be;
    std::array<AffinePoint<N>, 128> g_table; // g_table[i] = (i+1)*G in Montgomery domain
};

template <size_t N>
NistCurveSpec<N> make_nist_curve_spec(const char *gcry_curve, const char *ssh_type,
                                      const char *ssh_curve, size_t coord_bytes,
                                      const uint8_t *p_be, const uint8_t *n_be,
                                      const uint8_t *gx_be, const uint8_t *gy_be) {
    init_gcrypt_once();
    NistCurveSpec<N> spec;
    spec.gcry_curve = gcry_curve;
    spec.ssh_type = ssh_type;
    spec.ssh_curve = ssh_curve;
    spec.coord_bytes = coord_bytes;
    spec.fp = MontField<N>::from_modulus_be(p_be, coord_bytes);
    spec.order_be.assign(n_be, n_be + coord_bytes);

    // Precompute g_table[i] = (i + 1) * G in Montgomery coordinates using libgcrypt once.
    gcry_ctx_t ctx = nullptr;
    GCRY_CALL(gcry_mpi_ec_new, &ctx, nullptr, gcry_curve);
    struct CtxGuard {
        gcry_ctx_t c;
        ~CtxGuard() noexcept { gcry_ctx_release(c); }
    } cg{ctx};

    gcry_mpi_t raw_gx = nullptr, raw_gy = nullptr;
    GCRY_CALL(gcry_mpi_scan, &raw_gx, GCRYMPI_FMT_USG, gx_be, coord_bytes, nullptr);
    GCRY_CALL(gcry_mpi_scan, &raw_gy, GCRYMPI_FMT_USG, gy_be, coord_bytes, nullptr);
    mpi_ptr mx(raw_gx, gcry_mpi_release), my(raw_gy, gcry_mpi_release);
    mpi_ptr mz(gcry_mpi_set_ui(nullptr, 1), gcry_mpi_release);

    gcry_mpi_point_t pt_g = gcry_mpi_point_new(0);
    gcry_mpi_point_t pt_acc = gcry_mpi_point_new(0);
    struct PtGuard {
        gcry_mpi_point_t a, b;
        ~PtGuard() noexcept {
            gcry_mpi_point_release(a);
            gcry_mpi_point_release(b);
        }
    } pg{pt_g, pt_acc};

    gcry_mpi_point_set(pt_g, mx.get(), my.get(), mz.get());
    mpi_ptr k(gcry_mpi_new(0), gcry_mpi_release);
    mpi_ptr ax(gcry_mpi_new(0), gcry_mpi_release);
    mpi_ptr ay(gcry_mpi_new(0), gcry_mpi_release);

    for (size_t i = 0; i < spec.g_table.size(); ++i) {
        gcry_mpi_set_ui(k.get(), static_cast<unsigned long>(i + 1));
        gcry_mpi_ec_mul(pt_acc, k.get(), pt_g, ctx);
        if (gcry_mpi_ec_get_affine(ax.get(), ay.get(), pt_acc, ctx) != 0)
            throw std::runtime_error("failed converting NIST base multiple to affine");
        auto xbe = mpi_to_fixed_be(ax.get(), coord_bytes);
        auto ybe = mpi_to_fixed_be(ay.get(), coord_bytes);
        spec.g_table[i].x = spec.fp.to_mont(limbs_from_be<N>(xbe.data(), coord_bytes));
        spec.g_table[i].y = spec.fp.to_mont(limbs_from_be<N>(ybe.data(), coord_bytes));
    }
    return spec;
}

const NistCurveSpec<4> &nist_p256_spec() {
    static const uint8_t kP[32] = {
        0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
    static const uint8_t kN[32] = {
        0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
        0xBC, 0xE6, 0xFA, 0xAD, 0xA7, 0x17, 0x9E, 0x84, 0xF3, 0xB9, 0xCA, 0xC2, 0xFC, 0x63, 0x25, 0x51};
    static const uint8_t kGx[32] = {
        0x6B, 0x17, 0xD1, 0xF2, 0xE1, 0x2C, 0x42, 0x47, 0xF8, 0xBC, 0xE6, 0xE5, 0x63, 0xA4, 0x40, 0xF2,
        0x77, 0x03, 0x7D, 0x81, 0x2D, 0xEB, 0x33, 0xA0, 0xF4, 0xA1, 0x39, 0x45, 0xD8, 0x98, 0xC2, 0x96};
    static const uint8_t kGy[32] = {
        0x4F, 0xE3, 0x42, 0xE2, 0xFE, 0x1A, 0x7F, 0x9B, 0x8E, 0xE7, 0xEB, 0x4A, 0x7C, 0x0F, 0x9E, 0x16,
        0x2B, 0xCE, 0x33, 0x57, 0x6B, 0x31, 0x5E, 0xCE, 0xCB, 0xB6, 0x40, 0x68, 0x37, 0xBF, 0x51, 0xF5};
    static const NistCurveSpec<4> spec = make_nist_curve_spec<4>(
        "nistp256", "ecdsa-sha2-nistp256", "nistp256", 32, kP, kN, kGx, kGy);
    return spec;
}

const NistCurveSpec<6> &nist_p384_spec() {
    static const uint8_t kP[48] = {
        0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
        0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFE,
        0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF};
    static const uint8_t kN[48] = {
        0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
        0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xC7, 0x63, 0x4D, 0x81, 0xF4, 0x37, 0x2D, 0xDF,
        0x58, 0x1A, 0x0D, 0xB2, 0x48, 0xB0, 0xA7, 0x7A, 0xEC, 0xEC, 0x19, 0x6A, 0xCC, 0xC5, 0x29, 0x73};
    static const uint8_t kGx[48] = {
        0xAA, 0x87, 0xCA, 0x22, 0xBE, 0x8B, 0x05, 0x37, 0x8E, 0xB1, 0xC7, 0x1E, 0xF3, 0x20, 0xAD, 0x74,
        0x6E, 0x1D, 0x3B, 0x62, 0x8B, 0xA7, 0x9B, 0x98, 0x59, 0xF7, 0x41, 0xE0, 0x82, 0x54, 0x2A, 0x38,
        0x55, 0x02, 0xF2, 0x5D, 0xBF, 0x55, 0x29, 0x6C, 0x3A, 0x54, 0x5E, 0x38, 0x72, 0x76, 0x0A, 0xB7};
    static const uint8_t kGy[48] = {
        0x36, 0x17, 0xDE, 0x4A, 0x96, 0x26, 0x2C, 0x6F, 0x5D, 0x9E, 0x98, 0xBF, 0x92, 0x92, 0xDC, 0x29,
        0xF8, 0xF4, 0x1D, 0xBD, 0x28, 0x9A, 0x14, 0x7C, 0xE9, 0xDA, 0x31, 0x13, 0xB5, 0xF0, 0xB8, 0xC0,
        0x0A, 0x60, 0xB1, 0xCE, 0x1D, 0x7E, 0x81, 0x9D, 0x7A, 0x43, 0x1D, 0x7C, 0x90, 0xEA, 0x0E, 0x5F};
    static const NistCurveSpec<6> spec = make_nist_curve_spec<6>(
        "nistp384", "ecdsa-sha2-nistp384", "nistp384", 48, kP, kN, kGx, kGy);
    return spec;
}

const NistCurveSpec<9> &nist_p521_spec() {
    static const uint8_t kP[66] = {
        0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
        0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
        0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
        0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
        0xFF, 0xFF};
    static const uint8_t kN[66] = {
        0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
        0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
        0xFA, 0x51, 0x86, 0x87, 0x83, 0xBF, 0x2F, 0x96, 0x6B, 0x7F, 0xCC, 0x01, 0x48, 0xF7, 0x09, 0xA5,
        0xD0, 0x3B, 0xB5, 0xC9, 0xB8, 0x89, 0x9C, 0x47, 0xAE, 0xBB, 0x6F, 0xB7, 0x1E, 0x91, 0x38, 0x64,
        0x09};
    static const uint8_t kGx[66] = {
        0x00, 0xC6, 0x85, 0x8E, 0x06, 0xB7, 0x04, 0x04, 0xE9, 0xCD, 0x9E, 0x3E, 0xCB, 0x66, 0x23, 0x95,
        0xB4, 0x42, 0x9C, 0x64, 0x81, 0x39, 0x05, 0x3F, 0xB5, 0x21, 0xF8, 0x28, 0xAF, 0x60, 0x6B, 0x4D,
        0x3D, 0xBA, 0xA1, 0x4B, 0x5E, 0x77, 0xEF, 0xE7, 0x59, 0x28, 0xFE, 0x1D, 0xC1, 0x27, 0xA2, 0xFF,
        0xA8, 0xDE, 0x33, 0x48, 0xB3, 0xC1, 0x85, 0x6A, 0x42, 0x9B, 0xF9, 0x7E, 0x7E, 0x31, 0xC2, 0xE5,
        0xBD, 0x66};
    static const uint8_t kGy[66] = {
        0x01, 0x18, 0x39, 0x29, 0x6A, 0x78, 0x9A, 0x3B, 0xC0, 0x04, 0x5C, 0x8A, 0x5F, 0xB4, 0x2C, 0x7D,
        0x1B, 0xD9, 0x98, 0xF5, 0x44, 0x49, 0x57, 0x9B, 0x44, 0x68, 0x17, 0xAF, 0xBD, 0x17, 0x27, 0x3E,
        0x66, 0x2C, 0x97, 0xEE, 0x72, 0x99, 0x5E, 0xF4, 0x26, 0x40, 0xC5, 0x50, 0xB9, 0x01, 0x3F, 0xAD,
        0x07, 0x61, 0x35, 0x3C, 0x70, 0x86, 0xA2, 0x72, 0xC2, 0x40, 0x88, 0xBE, 0x94, 0x76, 0x9F, 0xD1,
        0x66, 0x50};
    static const NistCurveSpec<9> spec = make_nist_curve_spec<9>(
        "nistp521", "ecdsa-sha2-nistp521", "nistp521", 66, kP, kN, kGx, kGy);
    return spec;
}

template <size_t N>
GeneratedSshMaterial search_ssh_ecdsa_impl(const NistCurveSpec<N> &spec,
                                           const CompiledPattern &pattern,
                                           size_t n_threads,
                                           const std::string &comment,
                                           volatile int *stop_signal) {
    init_gcrypt_once();
    const size_t workers =
        n_threads > 0 ? n_threads : std::max<size_t>(1, std::thread::hardware_concurrency());
    constexpr size_t kBatch = 128;

    // Constant wire blob prefix (`string ssh_type || string ssh_curve || uint32(1 + 2*coord) || 0x04`)
    std::vector<uint8_t> base_blob;
    append_ssh_str(base_blob, spec.ssh_type);
    append_ssh_str(base_blob, spec.ssh_curve);
    append_be32(base_blob, static_cast<uint32_t>(1 + 2 * spec.coord_bytes));
    base_blob.push_back(0x04u);
    const size_t x_off = base_blob.size();
    const size_t y_off = x_off + spec.coord_bytes;
    const size_t total_len = y_off + spec.coord_bytes;
    const size_t n_blocks = (total_len + 9 + 63) / 64;

    std::atomic<bool> found{false};
    std::atomic<uint64_t> total_attempts{0};
    std::mutex win_mtx;
    std::vector<uint8_t> win_d_be;
    std::vector<uint8_t> win_q_uncomp;

    auto worker_fn = [&]() {
        std::vector<uint8_t> padded(n_blocks * 64, 0);
        std::copy(base_blob.begin(), base_blob.end(), padded.begin());
        padded[total_len] = 0x80u;
        write_be64(padded.data() + n_blocks * 64 - 8, static_cast<uint64_t>(total_len) * 8ULL);

        // Generate one random starting ECDSA keypair per worker via libgcrypt.
        std::string gexpr = std::string("(genkey(ecc(curve ") + spec.gcry_curve + ")(flags nocomp)))";
        gcry_sexp_t raw_p = nullptr, raw_kp = nullptr;
        GCRY_CALL(gcry_sexp_build, &raw_p, nullptr, gexpr.c_str());
        sexp_ptr gp(raw_p, gcry_sexp_release);
        GCRY_CALL(gcry_pk_genkey, &raw_kp, gp.get());
        sexp_ptr kp(raw_kp, gcry_sexp_release);

        sexp_ptr qt(gcry_sexp_find_token(kp.get(), "q", 0), gcry_sexp_release);
        sexp_ptr dt(gcry_sexp_find_token(kp.get(), "d", 0), gcry_sexp_release);
        size_t ql = 0, dl = 0;
        const auto *qp = reinterpret_cast<const uint8_t *>(gcry_sexp_nth_data(qt.get(), 1, &ql));
        const auto *dp = reinterpret_cast<const uint8_t *>(gcry_sexp_nth_data(dt.get(), 1, &dl));
        if (!qp || ql != 1 + 2 * spec.coord_bytes || qp[0] != 0x04 || !dp || dl == 0)
            throw std::runtime_error("unexpected libgcrypt ECC keypair layout");

        AffinePoint<N> q0;
        q0.x = spec.fp.to_mont(limbs_from_be<N>(qp + 1, spec.coord_bytes));
        q0.y = spec.fp.to_mont(limbs_from_be<N>(qp + 1 + spec.coord_bytes, spec.coord_bytes));

        gcry_mpi_t raw_d0 = nullptr, raw_n = nullptr;
        GCRY_CALL(gcry_mpi_scan, &raw_d0, GCRYMPI_FMT_USG, dp, dl, nullptr);
        GCRY_CALL(gcry_mpi_scan, &raw_n, GCRYMPI_FMT_USG, spec.order_be.data(),
                  spec.order_be.size(), nullptr);
        mpi_ptr d0_mpi(raw_d0, gcry_mpi_release), n_mpi(raw_n, gcry_mpi_release);
        uint64_t step_offset = 0;

        std::array<Limbs<N>, kBatch> dx{}, prefix{};
        std::array<bool, kBatch> skip{};
        uint64_t local_cnt = 0;

        while (!found.load(std::memory_order_relaxed)) {
            if (stop_signal && *stop_signal)
                break;

            for (size_t i = 0; i < kBatch; ++i) {
                Limbs<N> diff = spec.fp.sub(spec.g_table[i].x, q0.x);
                if (limbs_is_zero(diff)) {
                    skip[i] = true;
                    diff = spec.fp.mont_one;
                } else {
                    skip[i] = false;
                }
                dx[i] = diff;
                prefix[i] = (i == 0) ? diff : spec.fp.mont_mul(prefix[i - 1], diff);
            }

            Limbs<N> inv_all = spec.fp.mont_inv(prefix[kBatch - 1]);
            AffinePoint<N> next_q0 = q0;
            bool next_q0_set = false;

            for (size_t i = kBatch; i-- > 0;) {
                const Limbs<N> inv_dx =
                    (i == 0) ? inv_all : spec.fp.mont_mul(inv_all, prefix[i - 1]);
                inv_all = spec.fp.mont_mul(inv_all, dx[i]);
                if (skip[i])
                    continue;

                const Limbs<N> dy = spec.fp.sub(spec.g_table[i].y, q0.y);
                const Limbs<N> lam = spec.fp.mont_mul(dy, inv_dx);
                const Limbs<N> x_new =
                    spec.fp.sub(spec.fp.sub(spec.fp.mont_mul(lam, lam), q0.x), spec.g_table[i].x);
                const Limbs<N> y_new =
                    spec.fp.sub(spec.fp.mont_mul(lam, spec.fp.sub(q0.x, x_new)), q0.y);

                if (i == kBatch - 1) {
                    next_q0.x = x_new;
                    next_q0.y = y_new;
                    next_q0_set = true;
                }

                const Limbs<N> x_aff = spec.fp.from_mont(x_new);
                const Limbs<N> y_aff = spec.fp.from_mont(y_new);
                limbs_to_be(x_aff, padded.data() + x_off, spec.coord_bytes);
                limbs_to_be(y_aff, padded.data() + y_off, spec.coord_bytes);

                uint32_t st[8] = {kSha256IV[0], kSha256IV[1], kSha256IV[2], kSha256IV[3],
                                  kSha256IV[4], kSha256IV[5], kSha256IV[6], kSha256IV[7]};
                for (size_t blk = 0; blk < n_blocks; ++blk)
                    sha256_compress_block(st, padded.data() + blk * 64);

                local_cnt++;
                if (pattern.can_early_exit_r60 && !pattern.matches_last_word_cpu(st[7]))
                    continue;
                if (pattern.matches_cpu(st)) {
                    bool expected = false;
                    if (found.compare_exchange_strong(expected, true)) {
                        mpi_ptr d_win(gcry_mpi_new(0), gcry_mpi_release);
                        gcry_mpi_add_ui(d_win.get(), d0_mpi.get(),
                                        static_cast<unsigned long>(step_offset + i + 1));
                        gcry_mpi_mod(d_win.get(), d_win.get(), n_mpi.get());

                        std::lock_guard<std::mutex> lk(win_mtx);
                        win_d_be = mpi_to_fixed_be(d_win.get(), spec.coord_bytes);
                        win_q_uncomp.resize(1 + 2 * spec.coord_bytes);
                        win_q_uncomp[0] = 0x04u;
                        limbs_to_be(x_aff, win_q_uncomp.data() + 1, spec.coord_bytes);
                        limbs_to_be(y_aff, win_q_uncomp.data() + 1 + spec.coord_bytes,
                                    spec.coord_bytes);
                    }
                    break;
                }
            }

            if ((local_cnt & 0xFFFu) < kBatch) {
                total_attempts.fetch_add(kBatch, std::memory_order_relaxed);
                if (stop_signal && *stop_signal)
                    break;
            }

            if (!next_q0_set) {
                // Degenerate collision at i == kBatch - 1: re-seed a fresh random point.
                gcry_sexp_t rp = nullptr, rkp = nullptr;
                GCRY_CALL(gcry_sexp_build, &rp, nullptr, gexpr.c_str());
                sexp_ptr gp2(rp, gcry_sexp_release);
                GCRY_CALL(gcry_pk_genkey, &rkp, gp2.get());
                sexp_ptr kp2(rkp, gcry_sexp_release);
                sexp_ptr qt2(gcry_sexp_find_token(kp2.get(), "q", 0), gcry_sexp_release);
                sexp_ptr dt2(gcry_sexp_find_token(kp2.get(), "d", 0), gcry_sexp_release);
                size_t ql2 = 0, dl2 = 0;
                const auto *qp2 = reinterpret_cast<const uint8_t *>(
                    gcry_sexp_nth_data(qt2.get(), 1, &ql2));
                const auto *dp2 = reinterpret_cast<const uint8_t *>(
                    gcry_sexp_nth_data(dt2.get(), 1, &dl2));
                q0.x = spec.fp.to_mont(limbs_from_be<N>(qp2 + 1, spec.coord_bytes));
                q0.y = spec.fp.to_mont(limbs_from_be<N>(qp2 + 1 + spec.coord_bytes, spec.coord_bytes));
                gcry_mpi_t nd = nullptr;
                GCRY_CALL(gcry_mpi_scan, &nd, GCRYMPI_FMT_USG, dp2, dl2, nullptr);
                d0_mpi.reset(nd);
                step_offset = 0;
            } else {
                q0 = next_q0;
                step_offset += kBatch;
            }
        }
        total_attempts.fetch_add(local_cnt & (kBatch - 1), std::memory_order_relaxed);
    };

    std::vector<std::thread> pool;
    pool.reserve(workers);
    for (size_t i = 0; i < workers; ++i)
        pool.emplace_back(worker_fn);
    for (auto &t : pool)
        t.join();

    GeneratedSshMaterial out;
    out.attempts = total_attempts.load();
    if (!found.load() || win_d_be.empty())
        return out;

    // Self-verify `(d * G) == Q` via libgcrypt before emitting private key!
    {
        gcry_ctx_t ctx = nullptr;
        GCRY_CALL(gcry_mpi_ec_new, &ctx, nullptr, spec.gcry_curve);
        struct CtxGuard {
            gcry_ctx_t c;
            ~CtxGuard() noexcept { gcry_ctx_release(c); }
        } cg{ctx};
        gcry_sexp_t pub_s = nullptr, priv_s = nullptr, dat_s = nullptr, sig_s = nullptr;
        uint8_t test_hash[32] = {0x42, 0x13, 0x37};
        GCRY_CALL(gcry_sexp_build, &priv_s, nullptr,
                  "(private-key(ecc(curve %s)(d %b)))",
                  spec.gcry_curve, static_cast<int>(win_d_be.size()), win_d_be.data());
        GCRY_CALL(gcry_sexp_build, &pub_s, nullptr,
                  "(public-key(ecc(curve %s)(q %b)))",
                  spec.gcry_curve, static_cast<int>(win_q_uncomp.size()), win_q_uncomp.data());
        GCRY_CALL(gcry_sexp_build, &dat_s, nullptr, "(data(flags raw)(value %b))", 32, test_hash);
        sexp_ptr priv_sp(priv_s, gcry_sexp_release), pub_sp(pub_s, gcry_sexp_release),
            dat_sp(dat_s, gcry_sexp_release);
        GCRY_CALL(gcry_pk_sign, &sig_s, dat_sp.get(), priv_sp.get());
        sexp_ptr sig_sp(sig_s, gcry_sexp_release);
        if (gcry_pk_verify(sig_sp.get(), dat_sp.get(), pub_sp.get()) != 0)
            throw std::runtime_error("internal error: ECDSA vanity key self-verification failed");
    }

    std::vector<uint8_t> pub_blob = base_blob;
    pub_blob.insert(pub_blob.end(), win_q_uncomp.begin() + 1, win_q_uncomp.end());

    uint32_t checkint = 0;
    fast25519::fill_random_bytes(reinterpret_cast<uint8_t *>(&checkint), sizeof(checkint));
    std::vector<uint8_t> priv_sec;
    append_be32(priv_sec, checkint);
    append_be32(priv_sec, checkint);
    append_ssh_str(priv_sec, spec.ssh_type);
    append_ssh_str(priv_sec, spec.ssh_curve);
    append_ssh_string(priv_sec, win_q_uncomp.data(), win_q_uncomp.size());
    append_ssh_mpint(priv_sec, win_d_be.data(), win_d_be.size());
    append_ssh_str(priv_sec, comment);

    out.fingerprint = format_ssh_fingerprint(pub_blob.data(), pub_blob.size());
    out.private_key_pem = wrap_openssh_private_pem(pub_blob, priv_sec);
    out.public_key_line = std::string(spec.ssh_type) + " " +
                          base64_encode(pub_blob.data(), pub_blob.size(), true) +
                          (comment.empty() ? "" : (" " + comment)) + "\n";

    secure_zero(win_d_be.data(), win_d_be.size());
    secure_zero(priv_sec.data(), priv_sec.size());
    return out;
}

} // namespace

GeneratedSshMaterial search_ssh_ecdsa_vanity(const CompiledPattern &pattern,
                                             unsigned int curve_bits,
                                             size_t n_threads,
                                             const std::string &comment,
                                             volatile int *stop_signal) {
    if (curve_bits == 256)
        return search_ssh_ecdsa_impl(nist_p256_spec(), pattern, n_threads, comment, stop_signal);
    if (curve_bits == 384)
        return search_ssh_ecdsa_impl(nist_p384_spec(), pattern, n_threads, comment, stop_signal);
    if (curve_bits == 521)
        return search_ssh_ecdsa_impl(nist_p521_spec(), pattern, n_threads, comment, stop_signal);
    throw std::runtime_error("ssh-nistp vanity supports 256, 384, or 521 bits");
}

// ---- 3. `ssh-rsa` Multi-GPU / CPU Public-Exponent Stepping Search ---------------------------

static std::vector<int> parse_ssh_device_list(const std::string &spec, int num_devices) {
    if (num_devices <= 0)
        return {0};
    if (spec.empty() || spec == "all") {
        std::vector<int> out;
        for (int i = 0; i < num_devices; ++i)
            out.push_back(i);
        return out;
    }
    std::vector<int> out;
    std::set<int> seen;
    size_t start = 0;
    while (start <= spec.size()) {
        size_t comma = spec.find(',', start);
        std::string tok = (comma == std::string::npos) ? spec.substr(start)
                                                       : spec.substr(start, comma - start);
        int id = std::stoi(tok);
        if (id < 0 || id >= num_devices)
            throw std::runtime_error("device ordinal out of range: " + tok);
        if (seen.insert(id).second)
            out.push_back(id);
        if (comma == std::string::npos)
            break;
        start = comma + 1;
    }
    return out;
}

GeneratedSshMaterial search_ssh_rsa_vanity(const CompiledPattern &pattern,
                                           unsigned int rsa_bits,
                                           size_t n_threads,
                                           const std::string &comment,
                                           volatile int *stop_signal,
                                           const std::string &backend,
                                           const std::string &device_spec,
                                           uint32_t thread_per_block) {
    if (rsa_bits != 2048 && rsa_bits != 3072 && rsa_bits != 4096)
        throw std::runtime_error("ssh-rsa vanity supports 2048, 3072, or 4096 bits");
    init_gcrypt_once();

    CompiledPattern rsa_pat = pattern;
    rsa_pat.sha256 = true;
    rsa_pat.base64 = true;
    rsa_pat.ssh_rsa_mode = true;

    const std::string resolved_backend = resolve_gpu_backend(backend == "slang" ? "auto" : backend);
    const auto all_devs = list_gpu_devices(resolved_backend);
    const std::vector<int> dev_ids = parse_ssh_device_list(device_spec, static_cast<int>(all_devs.size()));

    const uint32_t e_base = 0x7FFFFFFFu;
    const uint32_t max_offsets = (e_base - 0x01000001u) / 2u; // ~1.065B odd exponents per modulus
    const uint32_t batch_window = (resolved_backend == "cpu") ? (1u << 22) : (1u << 23);
    const uint32_t eff_tpb = (resolved_backend == "cpu" && n_threads > 0)
                                 ? static_cast<uint32_t>(n_threads)
                                 : thread_per_block;

    const uint32_t n_blocks = (rsa_bits == 4096u) ? 9u : (rsa_bits == 3072u ? 7u : 5u);
    std::vector<std::unique_ptr<GpuDeviceRunner>> runners;
    runners.reserve(dev_ids.size());
    for (int id : dev_ids) {
        auto runner = create_gpu_runner(resolved_backend, id, batch_window, eff_tpb, rsa_pat);
        runner->ensure_kernel_compiled(n_blocks);
        runners.push_back(std::move(runner));
    }

    GeneratedSshMaterial out;
    while (!(stop_signal && *stop_signal)) {
        std::string sexp_str = "(genkey(rsa(nbits 4:" + std::to_string(rsa_bits) + ")))";
        gcry_sexp_t raw_params = nullptr, raw_kp = nullptr;
        GCRY_CALL(gcry_sexp_build, &raw_params, nullptr, sexp_str.c_str());
        sexp_ptr gen_params(raw_params, gcry_sexp_release);
        GCRY_CALL(gcry_pk_genkey, &raw_kp, gen_params.get());
        sexp_ptr kp(raw_kp, gcry_sexp_release);

        auto extract_mpi = [&](const char *tok) -> mpi_ptr {
            sexp_ptr sub(gcry_sexp_find_token(kp.get(), tok, 0), gcry_sexp_release);
            if (!sub)
                throw std::runtime_error(std::string("missing RSA parameter: ") + tok);
            gcry_mpi_t m = gcry_sexp_nth_mpi(sub.get(), 1, GCRYMPI_FMT_USG);
            if (!m)
                throw std::runtime_error(std::string("bad RSA MPI: ") + tok);
            return mpi_ptr(m, gcry_mpi_release);
        };

        mpi_ptr n_mpi = extract_mpi("n");
        mpi_ptr p_mpi = extract_mpi("p");
        mpi_ptr q_mpi = extract_mpi("q");
        if (gcry_mpi_cmp(p_mpi.get(), q_mpi.get()) < 0)
            std::swap(p_mpi, q_mpi);

        mpi_ptr p1(gcry_mpi_copy(p_mpi.get()), gcry_mpi_release);
        mpi_ptr q1(gcry_mpi_copy(q_mpi.get()), gcry_mpi_release);
        gcry_mpi_sub_ui(p1.get(), p1.get(), 1);
        gcry_mpi_sub_ui(q1.get(), q1.get(), 1);
        mpi_ptr phi(gcry_mpi_new(rsa_bits), gcry_mpi_release);
        gcry_mpi_mul(phi.get(), p1.get(), q1.get());

        const std::vector<uint8_t> n_be = mpi_to_fixed_be(n_mpi.get(), rsa_bits / 8u);
        const std::vector<uint8_t> base_blob = build_ssh_rsa_pub_blob(e_base, n_be);

        std::atomic<uint32_t> next_batch_start{0};
        std::atomic<bool> modulus_done{false};
        std::atomic<uint64_t> modulus_tested{0};
        std::mutex hit_mtx;
        std::vector<uint32_t> candidate_exps;

        auto runner_worker = [&](GpuDeviceRunner *runner) {
            constexpr int kSlots = GpuDeviceRunner::NUM_SLOTS;
            struct InFlight {
                bool active = false;
                uint32_t cur_e_base = 0;
            };
            std::array<InFlight, kSlots> inflight{};
            int inflight_count = 0;

            auto try_submit = [&](int slot) -> bool {
                if (modulus_done.load(std::memory_order_relaxed) ||
                    (stop_signal && *stop_signal))
                    return false;
                const uint32_t b_start =
                    next_batch_start.fetch_add(batch_window, std::memory_order_relaxed);
                if (b_start >= max_offsets)
                    return false;
                const uint32_t b_len = std::min(batch_window, max_offsets - b_start);
                const uint32_t cur_e_base = e_base - 2u * b_start;
                const PreparedSearchJob job =
                    prepare_raw_sha256_job(base_blob, rsa_pat, cur_e_base, b_len);
                runner->submit_async_job(slot, job);
                inflight[slot] = {true, cur_e_base};
                inflight_count++;
                return true;
            };

            for (int s = 0; s < kSlots; ++s) {
                if (!try_submit(s))
                    break;
            }

            int next_slot = 0;
            while (inflight_count > 0) {
                const int s = next_slot;
                next_slot = (next_slot + 1) % kSlots;
                if (!inflight[s].active)
                    continue;
                const uint32_t cur_e_base = inflight[s].cur_e_base;
                inflight[s].active = false;
                inflight_count--;

                auto batch = runner->collect_job_slot(s);
                if (batch.has_value()) {
                    modulus_tested.fetch_add(batch->tested_count, std::memory_order_relaxed);
                    if (!batch->matched_offsets.empty()) {
                        std::lock_guard<std::mutex> lk(hit_mtx);
                        for (uint32_t off : batch->matched_offsets)
                            candidate_exps.push_back(cur_e_base - 2u * off);
                        modulus_done.store(true, std::memory_order_relaxed);
                    }
                }
                if (!modulus_done.load(std::memory_order_relaxed) &&
                    !(stop_signal && *stop_signal)) {
                    try_submit(s);
                }
            }
        };

        std::vector<std::thread> dev_threads;
        dev_threads.reserve(runners.size());
        for (auto &r : runners)
            dev_threads.emplace_back(runner_worker, r.get());
        for (auto &t : dev_threads)
            t.join();

        out.attempts += modulus_tested.load();
        if (candidate_exps.empty())
            continue;

        std::sort(candidate_exps.rbegin(), candidate_exps.rend());
        for (uint32_t e_val : candidate_exps) {
            mpi_ptr e_mpi(gcry_mpi_set_ui(nullptr, e_val), gcry_mpi_release);
            mpi_ptr d_mpi(gcry_mpi_new(rsa_bits), gcry_mpi_release);
            if (!gcry_mpi_invm(d_mpi.get(), e_mpi.get(), phi.get()))
                continue;

            mpi_ptr iqmp_mpi(gcry_mpi_new(rsa_bits / 2), gcry_mpi_release);
            if (!gcry_mpi_invm(iqmp_mpi.get(), q_mpi.get(), p_mpi.get()))
                continue;

            std::vector<uint8_t> pub_blob = build_ssh_rsa_pub_blob(e_val, n_be);
            auto d_be = mpi_to_trimmed_be(d_mpi.get());
            auto iqmp_be = mpi_to_trimmed_be(iqmp_mpi.get());
            auto p_be = mpi_to_trimmed_be(p_mpi.get());
            auto q_be = mpi_to_trimmed_be(q_mpi.get());
            uint8_t e_be[4];
            write_be32(e_be, e_val);

            uint32_t checkint = 0;
            fast25519::fill_random_bytes(reinterpret_cast<uint8_t *>(&checkint),
                                         sizeof(checkint));
            std::vector<uint8_t> priv_sec;
            append_be32(priv_sec, checkint);
            append_be32(priv_sec, checkint);
            append_ssh_str(priv_sec, "ssh-rsa");
            append_ssh_mpint(priv_sec, n_be.data(), n_be.size());
            append_ssh_mpint(priv_sec, e_be, 4);
            append_ssh_mpint(priv_sec, d_be.data(), d_be.size());
            append_ssh_mpint(priv_sec, iqmp_be.data(), iqmp_be.size());
            append_ssh_mpint(priv_sec, p_be.data(), p_be.size());
            append_ssh_mpint(priv_sec, q_be.data(), q_be.size());
            append_ssh_str(priv_sec, comment);

            out.fingerprint = format_ssh_fingerprint(pub_blob.data(), pub_blob.size());
            out.private_key_pem = wrap_openssh_private_pem(pub_blob, priv_sec);
            out.public_key_line =
                "ssh-rsa " + base64_encode(pub_blob.data(), pub_blob.size(), true) +
                (comment.empty() ? "" : (" " + comment)) + "\n";

            secure_zero(d_be.data(), d_be.size());
            secure_zero(iqmp_be.data(), iqmp_be.size());
            secure_zero(p_be.data(), p_be.size());
            secure_zero(q_be.data(), q_be.size());
            secure_zero(priv_sec.data(), priv_sec.size());
            return out;
        }
    }
    return out;
}

// ---- 4. OpenSSH Certificate (`*-cert-v01@openssh.com`) Vanity Search -------------------------

namespace {

struct ParsedSshPubKey {
    std::string key_type;
    std::string cert_type;
    std::vector<uint8_t> full_blob;
    std::vector<uint8_t> key_fields_without_type;
    std::string comment;
};

ParsedSshPubKey parse_ssh_pub_line(const std::string &line) {
    std::istringstream iss(line);
    std::string type, b64;
    if (!(iss >> type >> b64))
        throw std::runtime_error("invalid OpenSSH .pub key line");
    std::string comment;
    std::getline(iss, comment);
    while (!comment.empty() && std::isspace(static_cast<unsigned char>(comment.front())))
        comment.erase(comment.begin());
    while (!comment.empty() && std::isspace(static_cast<unsigned char>(comment.back())))
        comment.pop_back();

    std::vector<uint8_t> blob = base64_decode(b64);
    if (blob.size() < 8)
        throw std::runtime_error("truncated OpenSSH public key blob");
    uint32_t tlen = read_be32(blob.data());
    if (4ULL + tlen > blob.size())
        throw std::runtime_error("corrupt key_type length in OpenSSH public key blob");
    std::string blob_type(reinterpret_cast<const char *>(blob.data() + 4), tlen);
    if (blob_type != type)
        throw std::runtime_error("OpenSSH public key header '" + type +
                                 "' disagrees with wire type '" + blob_type + "'");

    ParsedSshPubKey out;
    out.key_type = blob_type;
    if (blob_type == "ssh-ed25519")
        out.cert_type = "ssh-ed25519-cert-v01@openssh.com";
    else if (blob_type == "ssh-rsa")
        out.cert_type = "ssh-rsa-cert-v01@openssh.com";
    else if (blob_type == "ecdsa-sha2-nistp256")
        out.cert_type = "ecdsa-sha2-nistp256-cert-v01@openssh.com";
    else if (blob_type == "ecdsa-sha2-nistp384")
        out.cert_type = "ecdsa-sha2-nistp384-cert-v01@openssh.com";
    else if (blob_type == "ecdsa-sha2-nistp521")
        out.cert_type = "ecdsa-sha2-nistp521-cert-v01@openssh.com";
    else if (blob_type == "sk-ssh-ed25519@openssh.com")
        out.cert_type = "sk-ssh-ed25519-cert-v01@openssh.com";
    else if (blob_type == "sk-ecdsa-sha2-nistp256@openssh.com")
        out.cert_type = "sk-ecdsa-sha2-nistp256-cert-v01@openssh.com";
    else
        throw std::runtime_error("unsupported user public key type for certificate signing: " +
                                 blob_type);
    out.full_blob = blob;
    out.key_fields_without_type.assign(blob.begin() + 4 + tlen, blob.end());
    out.comment = comment;
    return out;
}

struct SshCaKey {
    enum class Kind { EcdsaP256, Ed25519 };
    Kind kind = Kind::EcdsaP256;
    std::array<uint8_t, 65> q_uncompressed{}; // ECDSA P-256: 0x04 || X[32] || Y[32]
    std::array<uint8_t, 32> d_be{};           // ECDSA P-256 scalar or Ed25519 seed
    std::array<uint8_t, 32> ed_pub{};         // Ed25519 public key
    std::vector<uint8_t> pub_blob;
    std::string private_pem;
    std::string public_line;
    ~SshCaKey() noexcept {
        secure_zero(d_be.data(), d_be.size());
        secure_zero(private_pem.data(), private_pem.size());
    }
};

SshCaKey generate_ecdsa_p256_ca(const std::string &comment) {
    init_gcrypt_once();
    gcry_sexp_t raw_p = nullptr, raw_kp = nullptr;
    GCRY_CALL(gcry_sexp_build, &raw_p, nullptr, "(genkey(ecc(curve nistp256)(flags nocomp)))");
    sexp_ptr gp(raw_p, gcry_sexp_release);
    GCRY_CALL(gcry_pk_genkey, &raw_kp, gp.get());
    sexp_ptr kp(raw_kp, gcry_sexp_release);

    sexp_ptr q_tok(gcry_sexp_find_token(kp.get(), "q", 0), gcry_sexp_release);
    sexp_ptr d_tok(gcry_sexp_find_token(kp.get(), "d", 0), gcry_sexp_release);
    size_t q_len = 0, d_len = 0;
    const auto *q_ptr = reinterpret_cast<const uint8_t *>(gcry_sexp_nth_data(q_tok.get(), 1, &q_len));
    const auto *d_ptr = reinterpret_cast<const uint8_t *>(gcry_sexp_nth_data(d_tok.get(), 1, &d_len));
    if (!q_ptr || q_len != 65 || q_ptr[0] != 0x04 || !d_ptr || d_len == 0 || d_len > 33)
        throw std::runtime_error("unexpected libgcrypt nistp256 key format");

    SshCaKey ca;
    ca.kind = SshCaKey::Kind::EcdsaP256;
    std::memcpy(ca.q_uncompressed.data(), q_ptr, 65);
    size_t d_off = (d_len == 33 && d_ptr[0] == 0) ? 1u : 0u;
    const size_t eff_d = d_len - d_off;
    if (eff_d > 32)
        throw std::runtime_error("oversized nistp256 private scalar");
    std::memcpy(ca.d_be.data() + (32 - eff_d), d_ptr + d_off, eff_d);

    append_ssh_str(ca.pub_blob, "ecdsa-sha2-nistp256");
    append_ssh_str(ca.pub_blob, "nistp256");
    append_ssh_string(ca.pub_blob, ca.q_uncompressed.data(), 65);

    uint32_t checkint = 0;
    fast25519::fill_random_bytes(reinterpret_cast<uint8_t *>(&checkint), sizeof(checkint));
    std::vector<uint8_t> priv_sec;
    append_be32(priv_sec, checkint);
    append_be32(priv_sec, checkint);
    append_ssh_str(priv_sec, "ecdsa-sha2-nistp256");
    append_ssh_str(priv_sec, "nistp256");
    append_ssh_string(priv_sec, ca.q_uncompressed.data(), 65);
    append_ssh_mpint(priv_sec, ca.d_be.data(), 32);
    append_ssh_str(priv_sec, comment);

    ca.private_pem = wrap_openssh_private_pem(ca.pub_blob, priv_sec);
    ca.public_line = "ecdsa-sha2-nistp256 " +
                     base64_encode(ca.pub_blob.data(), ca.pub_blob.size(), true) +
                     (comment.empty() ? "" : (" " + comment)) + "\n";
    secure_zero(priv_sec.data(), priv_sec.size());
    return ca;
}

SshCaKey parse_openssh_ca_private_pem(const std::string &pem) {
    const std::string kBegin = "-----BEGIN OPENSSH PRIVATE KEY-----";
    const std::string kEnd = "-----END OPENSSH PRIVATE KEY-----";
    size_t b = pem.find(kBegin);
    size_t e = pem.find(kEnd);
    if (b == std::string::npos || e == std::string::npos || e <= b)
        throw std::runtime_error("CA key is not an unencrypted OPENSSH PRIVATE KEY");
    std::string body = pem.substr(b + kBegin.size(), e - (b + kBegin.size()));
    std::vector<uint8_t> raw = base64_decode(body);
    struct RawScrub {
        std::vector<uint8_t> &v;
        ~RawScrub() noexcept { secure_zero(v.data(), v.size()); }
    } scrub{raw};

    const char kMagic[] = "openssh-key-v1";
    if (raw.size() < sizeof(kMagic) || std::memcmp(raw.data(), kMagic, sizeof(kMagic)) != 0)
        throw std::runtime_error("invalid openssh-key-v1 magic in CA key");
    size_t off = sizeof(kMagic);
    auto read_str = [&]() -> std::vector<uint8_t> {
        if (off + 4 > raw.size())
            throw std::runtime_error("truncated openssh-key-v1 CA key");
        uint32_t n = read_be32(raw.data() + off);
        off += 4;
        if (off + n > raw.size())
            throw std::runtime_error("truncated string in openssh-key-v1 CA key");
        std::vector<uint8_t> s(raw.begin() + off, raw.begin() + off + n);
        off += n;
        return s;
    };
    auto cipher = read_str();
    auto kdf = read_str();
    (void)read_str(); // kdfopts
    if (std::string(cipher.begin(), cipher.end()) != "none" ||
        std::string(kdf.begin(), kdf.end()) != "none")
        throw std::runtime_error("passphrase-protected CA keys are not supported; pass an unencrypted ECDSA P-256 or Ed25519 CA key");
    if (off + 4 > raw.size() || read_be32(raw.data() + off) != 1u)
        throw std::runtime_error("expected single key in CA key file");
    off += 4;
    auto pub_blob = read_str();
    auto priv_sec = read_str();
    struct PrivScrub {
        std::vector<uint8_t> &v;
        ~PrivScrub() noexcept { secure_zero(v.data(), v.size()); }
    } scrub2{priv_sec};

    if (priv_sec.size() < 12 || read_be32(priv_sec.data()) != read_be32(priv_sec.data() + 4))
        throw std::runtime_error("CA key checkint mismatch");
    size_t poff = 8;
    auto read_pstr = [&]() -> std::vector<uint8_t> {
        if (poff + 4 > priv_sec.size())
            throw std::runtime_error("truncated CA private section");
        uint32_t n = read_be32(priv_sec.data() + poff);
        poff += 4;
        if (poff + n > priv_sec.size())
            throw std::runtime_error("truncated field in CA private section");
        std::vector<uint8_t> s(priv_sec.begin() + poff, priv_sec.begin() + poff + n);
        poff += n;
        return s;
    };
    auto kt_vec = read_pstr();
    std::string kt(kt_vec.begin(), kt_vec.end());

    SshCaKey ca;
    ca.pub_blob = std::move(pub_blob);
    if (kt == "ecdsa-sha2-nistp256") {
        auto curve = read_pstr();
        auto q = read_pstr();
        auto d = read_pstr();
        if (std::string(curve.begin(), curve.end()) != "nistp256" || q.size() != 65)
            throw std::runtime_error("corrupt ECDSA P-256 CA key");
        ca.kind = SshCaKey::Kind::EcdsaP256;
        std::memcpy(ca.q_uncompressed.data(), q.data(), 65);
        size_t d_off = 0;
        while (d_off < d.size() && d[d_off] == 0)
            d_off++;
        const size_t eff = d.size() - d_off;
        if (eff == 0 || eff > 32)
            throw std::runtime_error("invalid ECDSA P-256 scalar in CA key");
        std::memcpy(ca.d_be.data() + (32 - eff), d.data() + d_off, eff);
        secure_zero(d.data(), d.size());
        ca.public_line = "ecdsa-sha2-nistp256 " +
                         base64_encode(ca.pub_blob.data(), ca.pub_blob.size(), true) + "\n";
        return ca;
    } else if (kt == "ssh-ed25519") {
        auto pub = read_pstr();
        auto priv64 = read_pstr();
        if (pub.size() != 32 || priv64.size() != 64)
            throw std::runtime_error("corrupt Ed25519 CA key");
        ca.kind = SshCaKey::Kind::Ed25519;
        std::memcpy(ca.ed_pub.data(), pub.data(), 32);
        std::memcpy(ca.d_be.data(), priv64.data(), 32);
        secure_zero(priv64.data(), priv64.size());
        ca.public_line = "ssh-ed25519 " +
                         base64_encode(ca.pub_blob.data(), ca.pub_blob.size(), true) + "\n";
        return ca;
    } else {
        throw std::runtime_error("--ssh-ca key must be ecdsa-sha2-nistp256 or ssh-ed25519 (got '" +
                                 kt + "')");
    }
}

void sign_ed25519_cert_blob(const SshCaKey &ca, const std::vector<uint8_t> &body,
                            std::vector<uint8_t> &out_cert) {
    gcry_sexp_t priv_s = nullptr, dat_s = nullptr, sig_s = nullptr;
    GCRY_CALL(gcry_sexp_build, &priv_s, nullptr,
              "(private-key(ecc(curve Ed25519)(flags eddsa)(q %b)(d %b)))",
              32, ca.ed_pub.data(), 32, ca.d_be.data());
    sexp_ptr priv_sp(priv_s, gcry_sexp_release);
    GCRY_CALL(gcry_sexp_build, &dat_s, nullptr,
              "(data(flags eddsa)(hash-algo sha512)(value %b))",
              static_cast<int>(body.size()), body.data());
    sexp_ptr dat_sp(dat_s, gcry_sexp_release);
    GCRY_CALL(gcry_pk_sign, &sig_s, dat_sp.get(), priv_sp.get());
    sexp_ptr sig_sp(sig_s, gcry_sexp_release);

    sexp_ptr r_tok(gcry_sexp_find_token(sig_sp.get(), "r", 0), gcry_sexp_release);
    sexp_ptr s_tok(gcry_sexp_find_token(sig_sp.get(), "s", 0), gcry_sexp_release);
    size_t rl = 0, sl = 0;
    const auto *rp = reinterpret_cast<const uint8_t *>(gcry_sexp_nth_data(r_tok.get(), 1, &rl));
    const auto *sp = reinterpret_cast<const uint8_t *>(gcry_sexp_nth_data(s_tok.get(), 1, &sl));
    if (!rp || rl != 32 || !sp || sl != 32)
        throw std::runtime_error("unexpected libgcrypt Ed25519 signature output");

    uint8_t sig64[64];
    std::memcpy(sig64, rp, 32);
    std::memcpy(sig64 + 32, sp, 32);

    out_cert = body;
    const uint32_t sig_len = 4u + 11u + 4u + 64u;
    append_be32(out_cert, sig_len);
    append_ssh_str(out_cert, "ssh-ed25519");
    append_ssh_string(out_cert, sig64, 64);
}

} // namespace

GeneratedSshMaterial search_ssh_cert_vanity(const CompiledPattern &pattern,
                                            size_t n_threads,
                                            const std::string &principals_csv,
                                            const std::string &key_id,
                                            bool host_cert,
                                            const std::string &existing_user_pub_line,
                                            const std::string &existing_ca_priv_pem,
                                            uint64_t valid_after,
                                            uint64_t valid_before,
                                            const std::string &key_algo,
                                            volatile int *stop_signal,
                                            const std::string &backend,
                                            const std::string &device_spec,
                                            uint32_t thread_per_block) {
    init_gcrypt_once();
    const bool match_cert_blob = !existing_user_pub_line.empty();
    const size_t workers = match_cert_blob
                               ? (n_threads > 0 ? n_threads
                                                : std::max<size_t>(1, std::thread::hardware_concurrency()))
                               : 1u;

    GeneratedSshMaterial out;

    ParsedSshPubKey user_pub;
    uint64_t key_search_attempts = 0;
    if (!match_cert_blob) {
        GeneratedSshMaterial kmat;
        if (key_algo == "ssh-rsa2048" || key_algo == "ssh-rsa-cert") {
            kmat = search_ssh_rsa_vanity(pattern, 2048u, n_threads, key_id, stop_signal,
                                         backend, device_spec, thread_per_block);
        } else if (key_algo == "ssh-rsa3072") {
            kmat = search_ssh_rsa_vanity(pattern, 3072u, n_threads, key_id, stop_signal,
                                         backend, device_spec, thread_per_block);
        } else if (key_algo == "ssh-rsa4096") {
            kmat = search_ssh_rsa_vanity(pattern, 4096u, n_threads, key_id, stop_signal,
                                         backend, device_spec, thread_per_block);
        } else if (key_algo == "ssh-nistp256" || key_algo == "ssh-nistp256-cert") {
            kmat = search_ssh_ecdsa_vanity(pattern, 256u, n_threads, key_id, stop_signal);
        } else if (key_algo == "ssh-nistp384" || key_algo == "ssh-nistp384-cert") {
            kmat = search_ssh_ecdsa_vanity(pattern, 384u, n_threads, key_id, stop_signal);
        } else if (key_algo == "ssh-nistp521" || key_algo == "ssh-nistp521-cert") {
            kmat = search_ssh_ecdsa_vanity(pattern, 521u, n_threads, key_id, stop_signal);
        } else {
            kmat = search_ssh_ed25519_vanity(pattern, n_threads, key_id, stop_signal);
        }
        key_search_attempts = kmat.attempts;
        if (kmat.fingerprint.empty()) {
            out.attempts = key_search_attempts;
            return out;
        }
        out.private_key_pem = std::move(kmat.private_key_pem);
        out.public_key_line = std::move(kmat.public_key_line);
        user_pub = parse_ssh_pub_line(out.public_key_line);
    } else {
        out.public_key_line = existing_user_pub_line;
        if (!out.public_key_line.empty() && out.public_key_line.back() != '\n')
            out.public_key_line.push_back('\n');
        user_pub = parse_ssh_pub_line(existing_user_pub_line);
    }
    out.openssh_key_fpr =
        format_ssh_fingerprint(user_pub.full_blob.data(), user_pub.full_blob.size());

    SshCaKey ca = existing_ca_priv_pem.empty()
                      ? generate_ecdsa_p256_ca(key_id + "-ca")
                      : parse_openssh_ca_private_pem(existing_ca_priv_pem);
    if (existing_ca_priv_pem.empty())
        out.ca_private_key_pem = ca.private_pem;
    out.ca_public_key_line = ca.public_line;

    std::vector<uint8_t> principals_blob;
    if (!principals_csv.empty()) {
        size_t s = 0;
        while (s <= principals_csv.size()) {
            size_t c = principals_csv.find(',', s);
            std::string p = (c == std::string::npos) ? principals_csv.substr(s)
                                                     : principals_csv.substr(s, c - s);
            if (!p.empty())
                append_ssh_str(principals_blob, p);
            if (c == std::string::npos)
                break;
            s = c + 1;
        }
    }

    std::vector<uint8_t> extensions_blob;
    if (!host_cert) {
        static const char *const kUserExts[] = {
            "permit-X11-forwarding",
            "permit-agent-forwarding",
            "permit-port-forwarding",
            "permit-pty",
            "permit-user-rc",
        };
        for (const char *ext : kUserExts) {
            append_ssh_str(extensions_blob, ext);
            append_ssh_str(extensions_blob, "");
        }
    }

    uint8_t nonce32[32];
    fast25519::fill_random_bytes(nonce32, sizeof(nonce32));
    uint64_t base_serial = 0;
    fast25519::fill_random_bytes(reinterpret_cast<uint8_t *>(&base_serial), sizeof(base_serial));
    base_serial &= 0x7FFFFFFF00000000ULL;
    if (base_serial == 0)
        base_serial = 0x0000000100000000ULL;

    const uint64_t eff_after =
        valid_after ? valid_after
                    : static_cast<uint64_t>(std::max<std::time_t>(60, std::time(nullptr)) - 60);

    std::vector<uint8_t> signed_body;
    append_ssh_str(signed_body, user_pub.cert_type);
    append_ssh_string(signed_body, nonce32, sizeof(nonce32));
    signed_body.insert(signed_body.end(), user_pub.key_fields_without_type.begin(),
                       user_pub.key_fields_without_type.end());
    const size_t serial_offset = signed_body.size();
    append_be64(signed_body, base_serial);
    append_be32(signed_body, host_cert ? 2u : 1u);
    append_ssh_str(signed_body, key_id);
    append_ssh_string(signed_body, principals_blob.data(), principals_blob.size());
    append_be64(signed_body, eff_after);
    append_be64(signed_body, valid_before);
    append_ssh_str(signed_body, ""); // critical_options
    append_ssh_string(signed_body, extensions_blob.data(), extensions_blob.size());
    append_ssh_str(signed_body, ""); // reserved
    append_ssh_string(signed_body, ca.pub_blob.data(), ca.pub_blob.size());

    std::atomic<bool> found{false};
    std::atomic<uint64_t> total_attempts{0};
    std::mutex win_mtx;
    std::vector<uint8_t> win_cert_blob;

    if (ca.kind == SshCaKey::Kind::Ed25519) {
        auto worker_ed = [&](size_t tid) {
            std::vector<uint8_t> body = signed_body;
            std::vector<uint8_t> cert_buf;
            uint64_t local_cnt = 0;
            for (uint64_t step = tid; !found.load(std::memory_order_relaxed); step += workers) {
                if (stop_signal && *stop_signal)
                    break;
                write_be64(body.data() + serial_offset, base_serial + step + 1ULL);
                sign_ed25519_cert_blob(ca, body, cert_buf);
                local_cnt++;
                if (!match_cert_blob) {
                    bool expected = false;
                    if (found.compare_exchange_strong(expected, true)) {
                        std::lock_guard<std::mutex> lk(win_mtx);
                        win_cert_blob = cert_buf;
                    }
                    break;
                }
                uint8_t dig[32];
                gcry_md_hash_buffer(GCRY_MD_SHA256, dig, cert_buf.data(), cert_buf.size());
                uint32_t fpr_words[8];
                for (int w = 0; w < 8; ++w)
                    fpr_words[w] = read_be32(dig + w * 4);
                if ((local_cnt & 0x3FFu) == 0u)
                    total_attempts.fetch_add(1024ULL, std::memory_order_relaxed);
                if (pattern.can_early_exit_r60 && !pattern.matches_last_word_cpu(fpr_words[7]))
                    continue;
                if (pattern.matches_cpu(fpr_words)) {
                    bool expected = false;
                    if (found.compare_exchange_strong(expected, true)) {
                        std::lock_guard<std::mutex> lk(win_mtx);
                        win_cert_blob = cert_buf;
                    }
                    break;
                }
            }
            total_attempts.fetch_add(local_cnt & 0x3FFu, std::memory_order_relaxed);
        };
        std::vector<std::thread> pool;
        pool.reserve(workers);
        for (size_t i = 0; i < workers; ++i)
            pool.emplace_back(worker_ed, i);
        for (auto &t : pool)
            t.join();
    } else {
        // ECDSA P-256 CA: precompute midstate + per-thread ephemeral nonce + Montgomery multiply!
        const size_t const_blocks = serial_offset / 64u;
        const size_t mid_byte_off = const_blocks * 64u;
        uint32_t prefix_midstate[8] = {
            kSha256IV[0], kSha256IV[1], kSha256IV[2], kSha256IV[3],
            kSha256IV[4], kSha256IV[5], kSha256IV[6], kSha256IV[7],
        };
        for (size_t b = 0; b < const_blocks; ++b)
            sha256_compress_block(prefix_midstate, signed_body.data() + b * 64u);

        const auto &ord = p256_order_field();
        uint8_t n_be[32];
        limbs_to_be(ord.mod, n_be, 32);
        gcry_mpi_t raw_n = nullptr, raw_d = nullptr;
        GCRY_CALL(gcry_mpi_scan, &raw_n, GCRYMPI_FMT_USG, n_be, 32, nullptr);
        GCRY_CALL(gcry_mpi_scan, &raw_d, GCRYMPI_FMT_USG, ca.d_be.data(), 32, nullptr);
        mpi_ptr mpi_n(raw_n, gcry_mpi_release), mpi_d(raw_d, gcry_mpi_release);

        struct ThreadEphemeral {
            Limbs<4> k_inv_mont{};
            Limbs<4> rd_mod_n{};
            std::vector<uint8_t> r_mpint;
            ~ThreadEphemeral() noexcept {
                secure_zero(&k_inv_mont, sizeof(k_inv_mont));
                secure_zero(&rd_mod_n, sizeof(rd_mod_n));
            }
        };

        std::vector<ThreadEphemeral> ephs(workers);
        for (size_t tid = 0; tid < workers; ++tid) {
            for (;;) {
                gcry_sexp_t rp = nullptr, rkp = nullptr;
                GCRY_CALL(gcry_sexp_build, &rp, nullptr, "(genkey(ecc(curve nistp256)(flags nocomp)))");
                sexp_ptr gp(rp, gcry_sexp_release);
                GCRY_CALL(gcry_pk_genkey, &rkp, gp.get());
                sexp_ptr ekp(rkp, gcry_sexp_release);

                sexp_ptr qt(gcry_sexp_find_token(ekp.get(), "q", 0), gcry_sexp_release);
                sexp_ptr dt(gcry_sexp_find_token(ekp.get(), "d", 0), gcry_sexp_release);
                size_t ql = 0, dl = 0;
                const auto *qp = reinterpret_cast<const uint8_t *>(gcry_sexp_nth_data(qt.get(), 1, &ql));
                const auto *dp = reinterpret_cast<const uint8_t *>(gcry_sexp_nth_data(dt.get(), 1, &dl));
                if (!qp || ql != 65 || qp[0] != 0x04 || !dp || dl == 0)
                    continue;

                gcry_mpi_t raw_rx = nullptr, raw_k = nullptr;
                GCRY_CALL(gcry_mpi_scan, &raw_rx, GCRYMPI_FMT_USG, qp + 1, 32, nullptr);
                GCRY_CALL(gcry_mpi_scan, &raw_k, GCRYMPI_FMT_USG, dp, dl, nullptr);
                mpi_ptr rx(raw_rx, gcry_mpi_release), k_mpi(raw_k, gcry_mpi_release);
                gcry_mpi_mod(rx.get(), rx.get(), mpi_n.get());
                if (gcry_mpi_cmp_ui(rx.get(), 0) == 0 || gcry_mpi_cmp_ui(k_mpi.get(), 0) == 0)
                    continue;

                mpi_ptr kinv(gcry_mpi_new(256), gcry_mpi_release);
                if (!gcry_mpi_invm(kinv.get(), k_mpi.get(), mpi_n.get()))
                    continue;

                mpi_ptr two256(gcry_mpi_new(257), gcry_mpi_release);
                gcry_mpi_set_ui(two256.get(), 1);
                gcry_mpi_mul_2exp(two256.get(), two256.get(), 256);
                gcry_mpi_mod(two256.get(), two256.get(), mpi_n.get());

                mpi_ptr kinv_m(gcry_mpi_new(256), gcry_mpi_release);
                gcry_mpi_mulm(kinv_m.get(), kinv.get(), two256.get(), mpi_n.get());

                mpi_ptr rd(gcry_mpi_new(256), gcry_mpi_release);
                gcry_mpi_mulm(rd.get(), rx.get(), mpi_d.get(), mpi_n.get());

                auto kinv_m_be = mpi_to_fixed_be(kinv_m.get(), 32);
                auto rd_be = mpi_to_fixed_be(rd.get(), 32);
                auto r_be = mpi_to_fixed_be(rx.get(), 32);

                ephs[tid].k_inv_mont = limbs_from_be<4>(kinv_m_be.data(), 32);
                ephs[tid].rd_mod_n = limbs_from_be<4>(rd_be.data(), 32);
                append_ssh_mpint(ephs[tid].r_mpint, r_be.data(), 32);

                secure_zero(kinv_m_be.data(), kinv_m_be.size());
                secure_zero(rd_be.data(), rd_be.size());
                break;
            }
        }

        auto worker_ecdsa = [&](size_t tid) {
            const ThreadEphemeral &eph = ephs[tid];
            std::vector<uint8_t> buf = signed_body;
            buf.reserve(signed_body.size() + 128);
            const size_t body_len = signed_body.size();

            uint64_t local_cnt = 0;
            for (uint64_t step = tid; !found.load(std::memory_order_relaxed); step += workers) {
                if (stop_signal && *stop_signal)
                    break;

                const uint64_t cur_serial = base_serial + step + 1ULL;
                buf.resize(body_len);
                write_be64(buf.data() + serial_offset, cur_serial);

                uint32_t body_mid[8];
                std::memcpy(body_mid, prefix_midstate, sizeof(body_mid));
                size_t full_off = mid_byte_off;
                while (full_off + 64u <= body_len) {
                    sha256_compress_block(body_mid, buf.data() + full_off);
                    full_off += 64u;
                }

                uint32_t z_words[8];
                sha256_finalize_from_midstate(body_mid, buf.data() + full_off, body_len - full_off,
                                              body_len, z_words);
                uint8_t z_be[32];
                for (int w = 0; w < 8; ++w)
                    write_be32(z_be + w * 4, z_words[w]);

                const Limbs<4> z_mod_n = ord.reduce_once(limbs_from_be<4>(z_be, 32));
                const Limbs<4> u = ord.add(z_mod_n, eph.rd_mod_n);
                const Limbs<4> s_u256 = ord.mont_mul(u, eph.k_inv_mont);
                if (limbs_is_zero(s_u256))
                    continue;
                uint8_t s_be[32];
                limbs_to_be(s_u256, s_be, 32);

                size_t s_trim = 0;
                while (s_trim < 32 && s_be[s_trim] == 0)
                    s_trim++;
                const bool s_pad = (s_be[s_trim] & 0x80u) != 0;
                const uint32_t s_mpint_body =
                    static_cast<uint32_t>((32 - s_trim) + (s_pad ? 1u : 0u));
                const uint32_t rs_len =
                    static_cast<uint32_t>(eph.r_mpint.size()) + 4u + s_mpint_body;
                const uint32_t sig_len = 4u + 19u + 4u + rs_len;

                static constexpr char kEcdsaSigType[] = "ecdsa-sha2-nistp256";
                append_be32(buf, sig_len);
                append_be32(buf, 19u);
                buf.insert(buf.end(), kEcdsaSigType, kEcdsaSigType + 19);
                append_be32(buf, rs_len);
                buf.insert(buf.end(), eph.r_mpint.begin(), eph.r_mpint.end());
                append_be32(buf, s_mpint_body);
                if (s_pad)
                    buf.push_back(0x00u);
                buf.insert(buf.end(), s_be + s_trim, s_be + 32);

                local_cnt++;
                if (!match_cert_blob) {
                    bool expected = false;
                    if (found.compare_exchange_strong(expected, true)) {
                        std::lock_guard<std::mutex> lk(win_mtx);
                        win_cert_blob = buf;
                    }
                    break;
                }

                uint32_t fpr_words[8];
                sha256_finalize_from_midstate(body_mid, buf.data() + full_off, buf.size() - full_off,
                                              buf.size(), fpr_words);

                if ((local_cnt & 0xFFFu) == 0u) {
                    total_attempts.fetch_add(4096ULL, std::memory_order_relaxed);
                    if (stop_signal && *stop_signal)
                        break;
                }

                if (pattern.can_early_exit_r60 && !pattern.matches_last_word_cpu(fpr_words[7]))
                    continue;
                if (pattern.matches_cpu(fpr_words)) {
                    bool expected = false;
                    if (found.compare_exchange_strong(expected, true)) {
                        std::lock_guard<std::mutex> lk(win_mtx);
                        win_cert_blob = buf;
                    }
                    break;
                }
            }
            total_attempts.fetch_add(local_cnt & 0xFFFu, std::memory_order_relaxed);
        };

        std::vector<std::thread> pool;
        pool.reserve(workers);
        for (size_t i = 0; i < workers; ++i)
            pool.emplace_back(worker_ecdsa, i);
        for (auto &t : pool)
            t.join();
    }

    out.attempts = key_search_attempts + (match_cert_blob ? total_attempts.load() : 0ULL);
    if (!found.load() || win_cert_blob.empty())
        return out;

    // Post-verify the winning CA signature via libgcrypt before emitting!
    {
        const size_t body_len = signed_body.size();
        size_t soff = body_len;
        uint32_t sig_len = read_be32(win_cert_blob.data() + soff);
        soff += 4;
        if (soff + sig_len != win_cert_blob.size())
            throw std::runtime_error("internal error: OpenSSH cert signature length mismatch");
        uint32_t stlen = read_be32(win_cert_blob.data() + soff);
        soff += 4 + stlen;

        if (ca.kind == SshCaKey::Kind::Ed25519) {
            uint32_t slen = read_be32(win_cert_blob.data() + soff);
            soff += 4;
            if (slen != 64 || soff + 64 != win_cert_blob.size())
                throw std::runtime_error("internal error: Ed25519 cert signature length mismatch");
            const uint8_t *sig64 = win_cert_blob.data() + soff;
            gcry_sexp_t pub_s = nullptr, sig_s = nullptr, dat_s = nullptr;
            GCRY_CALL(gcry_sexp_build, &pub_s, nullptr,
                      "(public-key(ecc(curve Ed25519)(flags eddsa)(q %b)))",
                      32, ca.ed_pub.data());
            GCRY_CALL(gcry_sexp_build, &sig_s, nullptr,
                      "(sig-val(eddsa(r %b)(s %b)))", 32, sig64, 32, sig64 + 32);
            GCRY_CALL(gcry_sexp_build, &dat_s, nullptr,
                      "(data(flags eddsa)(hash-algo sha512)(value %b))",
                      static_cast<int>(body_len), win_cert_blob.data());
            sexp_ptr pub_sp(pub_s, gcry_sexp_release), sig_sp(sig_s, gcry_sexp_release),
                dat_sp(dat_s, gcry_sexp_release);
            if (gcry_pk_verify(sig_sp.get(), dat_sp.get(), pub_sp.get()) != 0)
                throw std::runtime_error("internal error: Ed25519 certificate self-verification failed");
        } else {
            uint8_t z_digest[32];
            gcry_md_hash_buffer(GCRY_MD_SHA256, z_digest, win_cert_blob.data(), body_len);
            uint32_t rslen = read_be32(win_cert_blob.data() + soff);
            soff += 4;
            const size_t rs_end = soff + rslen;
            uint32_t rlen = read_be32(win_cert_blob.data() + soff);
            soff += 4;
            const uint8_t *r_ptr = win_cert_blob.data() + soff;
            soff += rlen;
            uint32_t slen = read_be32(win_cert_blob.data() + soff);
            soff += 4;
            const uint8_t *s_ptr = win_cert_blob.data() + soff;
            soff += slen;
            if (soff != rs_end)
                throw std::runtime_error("internal error: OpenSSH cert rs_blob boundary mismatch");

            gcry_sexp_t pub_s = nullptr, sig_s = nullptr, dat_s = nullptr;
            GCRY_CALL(gcry_sexp_build, &pub_s, nullptr,
                      "(public-key(ecc(curve nistp256)(q %b)))",
                      65, ca.q_uncompressed.data());
            sexp_ptr pub_sexp(pub_s, gcry_sexp_release);
            GCRY_CALL(gcry_sexp_build, &sig_s, nullptr,
                      "(sig-val(ecdsa(r %b)(s %b)))",
                      static_cast<int>(rlen), r_ptr, static_cast<int>(slen), s_ptr);
            sexp_ptr sig_sexp(sig_s, gcry_sexp_release);
            GCRY_CALL(gcry_sexp_build, &dat_s, nullptr, "(data(flags raw)(value %b))", 32, z_digest);
            sexp_ptr dat_sexp(dat_s, gcry_sexp_release);
            if (gcry_pk_verify(sig_sexp.get(), dat_sexp.get(), pub_sexp.get()) != 0)
                throw std::runtime_error("internal error: ECDSA P-256 certificate self-verification failed");
        }
    }

    out.cert_blob_fpr = format_ssh_fingerprint(win_cert_blob.data(), win_cert_blob.size());
    out.fingerprint = match_cert_blob ? out.cert_blob_fpr : out.openssh_key_fpr;
    out.cert_line = user_pub.cert_type + " " +
                    base64_encode(win_cert_blob.data(), win_cert_blob.size(), true) + " " +
                    key_id + "\n";
    return out;
}

// ---- CLI runner ------------------------------------------------------------------------------

static std::string read_text_file(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("failed to open file: " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

int run_ssh_vanity_cli(const SshCliConfig &conf, volatile int *stop_signal_ptr) {
    const std::string algo = normalize_ssh_algorithm(conf.algorithm);
    if (algo.empty())
        throw std::runtime_error("unsupported SSH algorithm: " + conf.algorithm);

    const bool is_rsa = (algo == "ssh-rsa2048" || algo == "ssh-rsa3072" ||
                         algo == "ssh-rsa4096" || algo == "ssh-rsa-cert");
    PatternCompileOptions popts;
    popts.sha256 = true;
    popts.base64 = true;
    popts.ignore_case = conf.ignore_case;
    popts.early_exit_r75 = true;
    popts.ssh_rsa_mode = is_rsa;
    const CompiledPattern compiled = compile_pattern_spec(conf.pattern, popts);

    const bool cpu_dialect = (conf.backend == "cpu");
    const GpuBackendKind backend_kind =
        cpu_dialect ? GpuBackendKind::Cuda
                    : gpu_backend_from_name(conf.backend == "auto" ? platform_default_gpu_backend()
                                                                   : conf.backend);

    const unsigned int rsa_bits =
        (algo == "ssh-rsa4096") ? 4096u : (algo == "ssh-rsa3072" ? 3072u : 2048u);
    const uint32_t rsa_blocks =
        (rsa_bits == 4096u) ? 9u : (rsa_bits == 3072u ? 7u : 5u);

    if (conf.dump_kernel) {
        if (cpu_dialect)
            throw std::runtime_error("--dump-kernel requires a GPU dialect (cuda|metal|vulkan|slang)");
        if (!is_rsa)
            throw std::runtime_error("--dump-kernel for SSH modes is supported on ssh-rsa/ssh-rsa2048/3072/4096");
        const char *sg = std::getenv("GPG_VULKAN_SUBGROUP");
        const bool vk_sub = backend_kind == GpuBackendKind::Vulkan && sg && std::atoi(sg) != 0;
        std::cout << generate_fused_kernel(backend_kind, rsa_blocks, compiled, vk_sub);
        return 0;
    }

    std::printf("SSH Mode  : %s (OpenSSH SHA256:<43-char Base64> fingerprint)\n", algo.c_str());
    std::printf("Pattern   : %zu clause%s | Round-60 Early-Exit: %s | Case: %s\n",
                compiled.clause_count(), compiled.clause_count() > 1 ? "s" : "",
                compiled.can_early_exit_r60 ? "ON" : "OFF",
                conf.ignore_case ? "insensitive" : "sensitive (Base64)");
    if (compiled.estimated_hit_probability > 0.0) {
        std::printf("Difficulty: %.2f bits (~%.3g candidates per match)\n",
                    std::max(0.0, compiled.estimated_difficulty_bits),
                    1.0 / compiled.estimated_hit_probability);
    }

    if (conf.dry_run) {
        std::printf("\n[Dry-run] Generated 6-bit Base64 SWAR predicates (%s dialect):\n%s",
                    gpu_backend_name(backend_kind),
                    generate_match_functions(backend_kind, compiled).c_str());
        return 0;
    }

    if (conf.backend == "slang" && !conf.dump_kernel && !conf.dry_run)
        throw std::runtime_error(
            "--backend slang is a shader codegen dialect for --dump-kernel/--dry-run; "
            "runtime execution uses --backend auto|cuda|metal|vulkan|cpu");

    if (conf.output_dir.empty())
        throw std::runtime_error("missing <output_dir> argument");
    std::error_code ec;
    fs::create_directories(conf.output_dir, ec);
    if (ec || !fs::is_directory(conf.output_dir))
        throw std::runtime_error("failed to create output directory: " + conf.output_dir);

    const std::string existing_pub =
        conf.ssh_pubkey_file.empty() ? "" : read_text_file(conf.ssh_pubkey_file);
    const std::string existing_ca =
        conf.ssh_ca_file.empty() ? "" : read_text_file(conf.ssh_ca_file);

    const uint64_t target = conf.target_count;
    uint64_t matched = 0;
    uint64_t total_tested = 0;
    const auto t0 = std::chrono::steady_clock::now();

    const bool is_cert_mode = (algo == "ssh-cert" || algo == "ssh-rsa-cert" ||
                               algo == "ssh-nistp256-cert" || algo == "ssh-nistp384-cert" ||
                               algo == "ssh-nistp521-cert");

    while ((target == 0 || matched < target) && !(stop_signal_ptr && *stop_signal_ptr)) {
        GeneratedSshMaterial mat;
        if (algo == "ssh-ed25519") {
            mat = search_ssh_ed25519_vanity(compiled, conf.threads, conf.key_id, stop_signal_ptr);
        } else if (algo == "ssh-nistp256") {
            mat = search_ssh_ecdsa_vanity(compiled, 256u, conf.threads, conf.key_id, stop_signal_ptr);
        } else if (algo == "ssh-nistp384") {
            mat = search_ssh_ecdsa_vanity(compiled, 384u, conf.threads, conf.key_id, stop_signal_ptr);
        } else if (algo == "ssh-nistp521") {
            mat = search_ssh_ecdsa_vanity(compiled, 521u, conf.threads, conf.key_id, stop_signal_ptr);
        } else if (is_cert_mode) {
            mat = search_ssh_cert_vanity(compiled, conf.threads, conf.principals, conf.key_id,
                                         conf.host_cert, existing_pub, existing_ca,
                                         conf.valid_after, conf.valid_before, algo,
                                         stop_signal_ptr, conf.backend, conf.device_spec,
                                         conf.thread_per_block);
        } else {
            mat = search_ssh_rsa_vanity(compiled, rsa_bits, conf.threads, conf.key_id,
                                        stop_signal_ptr, conf.backend, conf.device_spec,
                                        conf.thread_per_block);
        }
        total_tested += mat.attempts;
        if (mat.fingerprint.empty())
            break;

        matched++;
        std::string safe_tag = mat.fingerprint.substr(7);
        for (char &ch : safe_tag) {
            if (ch == '/')
                ch = '_';
        }
        const std::string stem =
            (fs::path(conf.output_dir) /
             (algo + "-" + std::to_string(matched) + "-" + safe_tag.substr(0, 12)))
                .string();

        if (is_cert_mode) {
            if (!mat.private_key_pem.empty()) {
                write_exclusive_file(stem, mat.private_key_pem.data(), mat.private_key_pem.size(), true);
                write_exclusive_file(stem + ".pub", mat.public_key_line.data(),
                                     mat.public_key_line.size(), false);
            }
            if (!mat.ca_private_key_pem.empty()) {
                write_exclusive_file(stem + "-ca", mat.ca_private_key_pem.data(),
                                     mat.ca_private_key_pem.size(), true);
                write_exclusive_file(stem + "-ca.pub", mat.ca_public_key_line.data(),
                                     mat.ca_public_key_line.size(), false);
            }
            const std::string cert_path = stem + "-cert.pub";
            write_exclusive_file(cert_path, mat.cert_line.data(), mat.cert_line.size(), false);
            std::printf("\n[SSH CERT MATCH #%llu] %s  (ssh-keygen -lf: %s | cert-blob: %s)\n  -> saved cert: %s\n",
                        static_cast<unsigned long long>(matched), mat.fingerprint.c_str(),
                        mat.openssh_key_fpr.c_str(), mat.cert_blob_fpr.c_str(), cert_path.c_str());
        } else {
            write_exclusive_file(stem, mat.private_key_pem.data(), mat.private_key_pem.size(), true);
            write_exclusive_file(stem + ".pub", mat.public_key_line.data(),
                                 mat.public_key_line.size(), false);
            std::printf("\n[SSH KEY MATCH #%llu] %s\n  -> saved key : %s (+ .pub)\n",
                        static_cast<unsigned long long>(matched), mat.fingerprint.c_str(),
                        stem.c_str());
        }
        std::fflush(stdout);
    }

    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double rate = elapsed > 0.0 ? static_cast<double>(total_tested) / elapsed : 0.0;
    std::printf("\nDone: %llu SSH match(es) in %.2fs (tested %llu candidates, avg %.2f MH/s)\n",
                static_cast<unsigned long long>(matched), elapsed,
                static_cast<unsigned long long>(total_tested), rate / 1e6);
    return 0;
}

} // namespace ssh_vanity
