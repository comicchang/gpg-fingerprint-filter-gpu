// Portable CPU backend: no SDK, no driver, no GPU. It evaluates the precomputed GF(2) SHA-1
// schedule (Sha1KeyPrecomp) or precomputed SHA-256 search job (Sha256SearchJob), using ARMv8
// Crypto SHA-256 instructions when available (`__ARM_FEATURE_SHA2`) and an unrolled register-
// resident precomputed + Round-60 `h7` early-exit scalar pipeline otherwise.

#include "gpu_runner.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__ARM_FEATURE_SHA2) && !defined(GPG_CPU_SCALAR_SHA256)
#include <arm_neon.h>
#define GPG_USE_ARM_SHA2 1
#else
#define GPG_USE_ARM_SHA2 0
#endif

#include "pattern_compiler.hpp"
#include "sha1_precomp.hpp"

namespace {

constexpr std::uint32_t kSha256IV[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
};

alignas(16) constexpr std::uint32_t kSha256K[64] = {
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

#if !GPG_USE_ARM_SHA2

inline std::uint32_t rotr32(std::uint32_t x, std::uint32_t n) {
    return (x >> n) | (x << (32u - n));
}
inline std::uint32_t sha256_ch(std::uint32_t x, std::uint32_t y, std::uint32_t z) {
    return z ^ (x & (y ^ z));
}
inline std::uint32_t sha256_maj(std::uint32_t x, std::uint32_t y, std::uint32_t z) {
    return (x & y) | (z & (x | y));
}
inline std::uint32_t big_s0(std::uint32_t x) {
    return rotr32(x, 2) ^ rotr32(x, 13) ^ rotr32(x, 22);
}
inline std::uint32_t big_s1(std::uint32_t x) {
    return rotr32(x, 6) ^ rotr32(x, 11) ^ rotr32(x, 25);
}
inline std::uint32_t small_s0(std::uint32_t x) {
    return rotr32(x, 7) ^ rotr32(x, 18) ^ (x >> 3);
}
inline std::uint32_t small_s1(std::uint32_t x) {
    return rotr32(x, 17) ^ rotr32(x, 19) ^ (x >> 10);
}

#define CPU_SHA256_STEP(a, b, c, d, e, f, g, h, wk)                              \
    do {                                                                         \
        const std::uint32_t _t1 = (h) + big_s1(e) + sha256_ch(e, f, g) + (wk);   \
        const std::uint32_t _t2 = big_s0(a) + sha256_maj(a, b, c);               \
        (h) = (g); (g) = (f); (f) = (e); (e) = (d) + _t1;                        \
        (d) = (c); (c) = (b); (b) = (a); (a) = _t1 + _t2;                        \
    } while (0)

#define CPU_SHA256_EXP_STEP(idx, j0, j2, j7, j15)                                \
    do {                                                                         \
        w##j0 = w##j0 + small_s1(w##j2) + w##j7 + small_s0(w##j15);              \
        CPU_SHA256_STEP(a, b, c, d, e, f, g, h, kSha256K[idx] + w##j0);          \
    } while (0)

// Register-resident scalar SHA-256 stripe evaluator (zero stack-array spills, full Block 0
// constant folding, precomputed Block 1 `b1_wk[64]`, and Round-60 `h7` early exit).
static void evaluate_sha256_scalar_stripe(const Sha256SearchJob &sjob,
                                          const CompiledPattern &pattern,
                                          u32 first, u32 stride, u32 total, u32 base_time,
                                          std::vector<u32> &local) {
    const Sha256Block0Precomp b0 = sjob.b0;
    const bool r60 = pattern.can_early_exit_r60;
    const bool single_fast_clause =
        (pattern.clauses.size() == 1 && pattern.clauses[0].last_word_mask != 0);
    const std::uint32_t fast_mask = single_fast_clause ? pattern.clauses[0].last_word_mask : 0u;
    const std::uint32_t fast_val = single_fast_clause ? pattern.clauses[0].last_word_val : 0u;

    if (pattern.ssh_rsa_mode || sjob.n_blocks > 2u) {
        for (u32 off = first; off < total; off += stride) {
            const u32 cand = pattern.ssh_rsa_mode ? (base_time - 2u * off) : (base_time - off);
            if (sha256_eval_and_match_cpu(sjob, cand, pattern))
                local.push_back(off);
        }
        return;
    }

    for (u32 off = first; off < total; off += stride) {
        const u32 ts = base_time - off;
        const std::uint32_t ts_hi = ts >> 16;
        const std::uint32_t ts_lo = ts << 16;
        const std::uint32_t t1_1 = b0.r1_t1_base + ts_hi;
        const std::uint32_t e2 = kSha256IV[2] + t1_1;
        const std::uint32_t a2 = t1_1 + b0.r1_t2;
        const std::uint32_t t1_2 =
            b0.r2_t1_base + ts_lo + big_s1(e2) + sha256_ch(e2, b0.e1, kSha256IV[4]);
        const std::uint32_t t2_2 = big_s0(a2) + sha256_maj(a2, b0.a1, kSha256IV[0]);

        std::uint32_t a = t1_2 + t2_2, b = a2, c = b0.a1, d = kSha256IV[0];
        std::uint32_t e = kSha256IV[1] + t1_2, f = e2, g = b0.e1, h = kSha256IV[4];

        for (int i = 0; i < 13; i++)
            CPU_SHA256_STEP(a, b, c, d, e, f, g, h, b0.wk_3_15[i]);

        std::uint32_t w0 = b0.w_base_16_30[0] + small_s0(b0.w1_base | ts_hi);
        CPU_SHA256_STEP(a, b, c, d, e, f, g, h, kSha256K[16] + w0);
        std::uint32_t w1 = b0.w_base_16_30[1] + ts_hi + small_s0(b0.w2_base | ts_lo);
        CPU_SHA256_STEP(a, b, c, d, e, f, g, h, kSha256K[17] + w1);
        std::uint32_t w2 = b0.w_base_16_30[2] + ts_lo + small_s1(w0);
        CPU_SHA256_STEP(a, b, c, d, e, f, g, h, kSha256K[18] + w2);
        std::uint32_t w3 = b0.w_base_16_30[3] + small_s1(w1);
        CPU_SHA256_STEP(a, b, c, d, e, f, g, h, kSha256K[19] + w3);
        std::uint32_t w4 = b0.w_base_16_30[4] + small_s1(w2);
        CPU_SHA256_STEP(a, b, c, d, e, f, g, h, kSha256K[20] + w4);
        std::uint32_t w5 = b0.w_base_16_30[5] + small_s1(w3);
        CPU_SHA256_STEP(a, b, c, d, e, f, g, h, kSha256K[21] + w5);
        std::uint32_t w6 = b0.w_base_16_30[6] + small_s1(w4);
        CPU_SHA256_STEP(a, b, c, d, e, f, g, h, kSha256K[22] + w6);
        std::uint32_t w7 = b0.w_base_16_30[7] + w0 + small_s1(w5);
        CPU_SHA256_STEP(a, b, c, d, e, f, g, h, kSha256K[23] + w7);
        std::uint32_t w8 = b0.w_base_16_30[8] + w1 + small_s1(w6);
        CPU_SHA256_STEP(a, b, c, d, e, f, g, h, kSha256K[24] + w8);
        std::uint32_t w9 = b0.w_base_16_30[9] + w2 + small_s1(w7);
        CPU_SHA256_STEP(a, b, c, d, e, f, g, h, kSha256K[25] + w9);
        std::uint32_t w10 = b0.w_base_16_30[10] + w3 + small_s1(w8);
        CPU_SHA256_STEP(a, b, c, d, e, f, g, h, kSha256K[26] + w10);
        std::uint32_t w11 = b0.w_base_16_30[11] + w4 + small_s1(w9);
        CPU_SHA256_STEP(a, b, c, d, e, f, g, h, kSha256K[27] + w11);
        std::uint32_t w12 = b0.w_base_16_30[12] + w5 + small_s1(w10);
        CPU_SHA256_STEP(a, b, c, d, e, f, g, h, kSha256K[28] + w12);
        std::uint32_t w13 = b0.w_base_16_30[13] + w6 + small_s1(w11);
        CPU_SHA256_STEP(a, b, c, d, e, f, g, h, kSha256K[29] + w13);
        std::uint32_t w14 = b0.w_base_16_30[14] + w7 + small_s1(w12);
        CPU_SHA256_STEP(a, b, c, d, e, f, g, h, kSha256K[30] + w14);
        std::uint32_t w15 = b0.w15 + small_s0(w0) + w8 + small_s1(w13);
        CPU_SHA256_STEP(a, b, c, d, e, f, g, h, kSha256K[31] + w15);

        CPU_SHA256_EXP_STEP(32, 0, 14, 9, 1);
        CPU_SHA256_EXP_STEP(33, 1, 15, 10, 2);
        CPU_SHA256_EXP_STEP(34, 2, 0, 11, 3);
        CPU_SHA256_EXP_STEP(35, 3, 1, 12, 4);
        CPU_SHA256_EXP_STEP(36, 4, 2, 13, 5);
        CPU_SHA256_EXP_STEP(37, 5, 3, 14, 6);
        CPU_SHA256_EXP_STEP(38, 6, 4, 15, 7);
        CPU_SHA256_EXP_STEP(39, 7, 5, 0, 8);
        CPU_SHA256_EXP_STEP(40, 8, 6, 1, 9);
        CPU_SHA256_EXP_STEP(41, 9, 7, 2, 10);
        CPU_SHA256_EXP_STEP(42, 10, 8, 3, 11);
        CPU_SHA256_EXP_STEP(43, 11, 9, 4, 12);
        CPU_SHA256_EXP_STEP(44, 12, 10, 5, 13);
        CPU_SHA256_EXP_STEP(45, 13, 11, 6, 14);
        CPU_SHA256_EXP_STEP(46, 14, 12, 7, 15);
        CPU_SHA256_EXP_STEP(47, 15, 13, 8, 0);

        CPU_SHA256_EXP_STEP(48, 0, 14, 9, 1);
        CPU_SHA256_EXP_STEP(49, 1, 15, 10, 2);
        CPU_SHA256_EXP_STEP(50, 2, 0, 11, 3);
        CPU_SHA256_EXP_STEP(51, 3, 1, 12, 4);
        CPU_SHA256_EXP_STEP(52, 4, 2, 13, 5);
        CPU_SHA256_EXP_STEP(53, 5, 3, 14, 6);
        CPU_SHA256_EXP_STEP(54, 6, 4, 15, 7);
        CPU_SHA256_EXP_STEP(55, 7, 5, 0, 8);
        CPU_SHA256_EXP_STEP(56, 8, 6, 1, 9);
        CPU_SHA256_EXP_STEP(57, 9, 7, 2, 10);
        CPU_SHA256_EXP_STEP(58, 10, 8, 3, 11);
        CPU_SHA256_EXP_STEP(59, 11, 9, 4, 12);

        if (sjob.n_blocks == 1u) {
            w12 = w12 + small_s1(w10) + w5 + small_s0(w13);
            const std::uint32_t t1_60 = h + big_s1(e) + sha256_ch(e, f, g) + kSha256K[60] + w12;
            const std::uint32_t h7_early = kSha256IV[7] + d + t1_60;
            if (single_fast_clause && (h7_early & fast_mask) != fast_val)
                continue;
            if (r60 && !pattern.matches_last_word_cpu(h7_early))
                continue;
            const std::uint32_t t2_60 = big_s0(a) + sha256_maj(a, b, c);
            h = g; g = f; f = e; e = d + t1_60; d = c; c = b; b = a; a = t1_60 + t2_60;
            CPU_SHA256_EXP_STEP(61, 13, 11, 6, 14);
            CPU_SHA256_EXP_STEP(62, 14, 12, 7, 15);
            CPU_SHA256_EXP_STEP(63, 15, 13, 8, 0);
            const std::uint32_t out[8] = {
                kSha256IV[0] + a, kSha256IV[1] + b, kSha256IV[2] + c, kSha256IV[3] + d,
                kSha256IV[4] + e, kSha256IV[5] + f, kSha256IV[6] + g, kSha256IV[7] + h,
            };
            if (pattern.matches_cpu(out))
                local.push_back(off);
        } else {
            CPU_SHA256_EXP_STEP(60, 12, 10, 5, 13);
            CPU_SHA256_EXP_STEP(61, 13, 11, 6, 14);
            CPU_SHA256_EXP_STEP(62, 14, 12, 7, 15);
            CPU_SHA256_EXP_STEP(63, 15, 13, 8, 0);
            const std::uint32_t st0 = kSha256IV[0] + a, st1 = kSha256IV[1] + b;
            const std::uint32_t st2 = kSha256IV[2] + c, st3 = kSha256IV[3] + d;
            const std::uint32_t st4 = kSha256IV[4] + e, st5 = kSha256IV[5] + f;
            const std::uint32_t st6 = kSha256IV[6] + g, st7 = kSha256IV[7] + h;
            a = st0; b = st1; c = st2; d = st3; e = st4; f = st5; g = st6; h = st7;
            for (int i = 0; i < 60; i++)
                CPU_SHA256_STEP(a, b, c, d, e, f, g, h, sjob.b1_wk[i]);
            const std::uint32_t t1_60 = h + big_s1(e) + sha256_ch(e, f, g) + sjob.b1_wk[60];
            const std::uint32_t h7_early = st7 + d + t1_60;
            if (single_fast_clause && (h7_early & fast_mask) != fast_val)
                continue;
            if (r60 && !pattern.matches_last_word_cpu(h7_early))
                continue;
            const std::uint32_t t2_60 = big_s0(a) + sha256_maj(a, b, c);
            h = g; g = f; f = e; e = d + t1_60; d = c; c = b; b = a; a = t1_60 + t2_60;
            CPU_SHA256_STEP(a, b, c, d, e, f, g, h, sjob.b1_wk[61]);
            CPU_SHA256_STEP(a, b, c, d, e, f, g, h, sjob.b1_wk[62]);
            CPU_SHA256_STEP(a, b, c, d, e, f, g, h, sjob.b1_wk[63]);
            const std::uint32_t out[8] = {
                st0 + a, st1 + b, st2 + c, st3 + d, st4 + e, st5 + f, st6 + g, st7 + h,
            };
            if (pattern.matches_cpu(out))
                local.push_back(off);
        }
    }
}

#else // GPG_USE_ARM_SHA2

#define ARM_SHA256_QUAD(abcd, efgh, wk)          \
    do {                                         \
        const uint32x4_t _tmp = (abcd);          \
        (abcd) = vsha256hq_u32((abcd), (efgh), (wk)); \
        (efgh) = vsha256h2q_u32((efgh), _tmp, (wk));  \
    } while (0)

// ARMv8 Crypto hardware SHA-256 evaluator: hoists Block 0 constant quads + constant `su0` steps
// and consumes precomputed `b1_wk[0..63]` directly (zero message-schedule expansion in Block 1!).
static void evaluate_sha256_arm_stripe(const Sha256SearchJob &sjob,
                                       const CompiledPattern &pattern,
                                       u32 first, u32 stride, u32 total, u32 base_time,
                                       std::vector<u32> &local) {
    if (pattern.ssh_rsa_mode || sjob.n_blocks > 2u) {
        for (u32 off = first; off < total; off += stride) {
            const u32 cand = pattern.ssh_rsa_mode ? (base_time - 2u * off) : (base_time - off);
            if (sha256_eval_and_match_cpu(sjob, cand, pattern))
                local.push_back(off);
        }
        return;
    }

    const uint32x4_t iv0 = vld1q_u32(&kSha256IV[0]);
    const uint32x4_t iv1 = vld1q_u32(&kSha256IV[4]);
    const uint32x4_t k0 = vld1q_u32(&kSha256K[0]);
    const uint32x4_t k4 = vld1q_u32(&kSha256K[16]);
    const uint32x4_t k5 = vld1q_u32(&kSha256K[20]);
    const uint32x4_t k6 = vld1q_u32(&kSha256K[24]);
    const uint32x4_t k7 = vld1q_u32(&kSha256K[28]);
    const uint32x4_t k8 = vld1q_u32(&kSha256K[32]);
    const uint32x4_t k9 = vld1q_u32(&kSha256K[36]);
    const uint32x4_t k10 = vld1q_u32(&kSha256K[40]);
    const uint32x4_t k11 = vld1q_u32(&kSha256K[44]);
    const uint32x4_t k12 = vld1q_u32(&kSha256K[48]);
    const uint32x4_t k13 = vld1q_u32(&kSha256K[52]);
    const uint32x4_t k14 = vld1q_u32(&kSha256K[56]);
    const uint32x4_t k15 = vld1q_u32(&kSha256K[60]);

    const uint32x4_t c_w1 = vld1q_u32(&sjob.w[0][4]);
    const uint32x4_t c_w2 = vld1q_u32(&sjob.w[0][8]);
    const uint32x4_t c_w3 = vld1q_u32(&sjob.w[0][12]);
    const uint32x4_t c_wk1 = vaddq_u32(c_w1, vld1q_u32(&kSha256K[4]));
    const uint32x4_t c_wk2 = vaddq_u32(c_w2, vld1q_u32(&kSha256K[8]));
    const uint32x4_t c_wk3 = vaddq_u32(c_w3, vld1q_u32(&kSha256K[12]));
    // Hoisted constant `su0` expansions for W[20..23] and W[24..27]!
    const uint32x4_t c_su0_12 = vsha256su0q_u32(c_w1, c_w2);
    const uint32x4_t c_su0_23 = vsha256su0q_u32(c_w2, c_w3);

    const std::uint32_t w0_0 = sjob.w[0][0];
    const std::uint32_t w0_1_base = sjob.w[0][1];
    const std::uint32_t w0_2_base = sjob.w[0][2];
    const std::uint32_t w0_3 = sjob.w[0][3];

    uint32x4_t b1_q[16];
    if (sjob.n_blocks == 2u) {
        for (int q = 0; q < 16; q++)
            b1_q[q] = vld1q_u32(&sjob.b1_wk[q * 4]);
    }

    const bool r60 = pattern.can_early_exit_r60;
    const bool single_fast_clause =
        (pattern.clauses.size() == 1 && pattern.clauses[0].last_word_mask != 0);
    const std::uint32_t fast_mask = single_fast_clause ? pattern.clauses[0].last_word_mask : 0u;
    const std::uint32_t fast_val = single_fast_clause ? pattern.clauses[0].last_word_val : 0u;

    for (u32 off = first; off < total; off += stride) {
        const u32 ts = base_time - off;
        const std::uint32_t w0_arr[4] = {w0_0, w0_1_base | (ts >> 16), w0_2_base | (ts << 16), w0_3};
        uint32x4_t w0 = vld1q_u32(w0_arr);
        uint32x4_t w1 = c_w1;
        uint32x4_t w2 = c_w2;
        uint32x4_t w3 = c_w3;

        uint32x4_t abcd = iv0;
        uint32x4_t efgh = iv1;

        ARM_SHA256_QUAD(abcd, efgh, vaddq_u32(w0, k0));
        ARM_SHA256_QUAD(abcd, efgh, c_wk1);
        ARM_SHA256_QUAD(abcd, efgh, c_wk2);
        ARM_SHA256_QUAD(abcd, efgh, c_wk3);

        w0 = vsha256su1q_u32(vsha256su0q_u32(w0, w1), w2, w3);
        ARM_SHA256_QUAD(abcd, efgh, vaddq_u32(w0, k4));
        w1 = vsha256su1q_u32(c_su0_12, w3, w0);
        ARM_SHA256_QUAD(abcd, efgh, vaddq_u32(w1, k5));
        w2 = vsha256su1q_u32(c_su0_23, w0, w1);
        ARM_SHA256_QUAD(abcd, efgh, vaddq_u32(w2, k6));
        w3 = vsha256su1q_u32(vsha256su0q_u32(w3, w0), w1, w2);
        ARM_SHA256_QUAD(abcd, efgh, vaddq_u32(w3, k7));

        w0 = vsha256su1q_u32(vsha256su0q_u32(w0, w1), w2, w3);
        ARM_SHA256_QUAD(abcd, efgh, vaddq_u32(w0, k8));
        w1 = vsha256su1q_u32(vsha256su0q_u32(w1, w2), w3, w0);
        ARM_SHA256_QUAD(abcd, efgh, vaddq_u32(w1, k9));
        w2 = vsha256su1q_u32(vsha256su0q_u32(w2, w3), w0, w1);
        ARM_SHA256_QUAD(abcd, efgh, vaddq_u32(w2, k10));
        w3 = vsha256su1q_u32(vsha256su0q_u32(w3, w0), w1, w2);
        ARM_SHA256_QUAD(abcd, efgh, vaddq_u32(w3, k11));

        w0 = vsha256su1q_u32(vsha256su0q_u32(w0, w1), w2, w3);
        ARM_SHA256_QUAD(abcd, efgh, vaddq_u32(w0, k12));
        w1 = vsha256su1q_u32(vsha256su0q_u32(w1, w2), w3, w0);
        ARM_SHA256_QUAD(abcd, efgh, vaddq_u32(w1, k13));
        w2 = vsha256su1q_u32(vsha256su0q_u32(w2, w3), w0, w1);
        ARM_SHA256_QUAD(abcd, efgh, vaddq_u32(w2, k14));
        w3 = vsha256su1q_u32(vsha256su0q_u32(w3, w0), w1, w2);
        ARM_SHA256_QUAD(abcd, efgh, vaddq_u32(w3, k15));

        abcd = vaddq_u32(abcd, iv0);
        efgh = vaddq_u32(efgh, iv1);

        if (sjob.n_blocks == 2u) {
            const uint32x4_t st0 = abcd;
            const uint32x4_t st1 = efgh;
            for (int q = 0; q < 16; q++)
                ARM_SHA256_QUAD(abcd, efgh, b1_q[q]);
            abcd = vaddq_u32(abcd, st0);
            efgh = vaddq_u32(efgh, st1);
        }

        const std::uint32_t h7 = vgetq_lane_u32(efgh, 3);
        if (single_fast_clause && (h7 & fast_mask) != fast_val)
            continue;
        if (r60 && !pattern.matches_last_word_cpu(h7))
            continue;

        alignas(16) std::uint32_t out[8];
        vst1q_u32(&out[0], abcd);
        vst1q_u32(&out[4], efgh);
        if (pattern.matches_cpu(out))
            local.push_back(off);
    }
}

#endif // GPG_USE_ARM_SHA2

} // namespace

std::vector<GpuDeviceInfo> list_cpu_devices() {
    GpuDeviceInfo info;
    info.ordinal = 0;
    info.backend = "cpu";
    info.name = "Host CPU";
    info.is_gpu = false;
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
#if GPG_USE_ARM_SHA2
    const char *accel = "ARMv8-SHA2+GF(2)+SWAR";
#else
    const char *accel = "GF(2)+SWAR";
#endif
    info.detail = std::to_string(hw) + " hardware threads, " + accel + ", zero driver dependencies";
    return {info};
}

namespace {

class CpuDeviceRunner final : public GpuDeviceRunner {
public:
    CpuDeviceRunner(int device_ordinal, u32 time_offset, u32 thread_per_block,
                    const CompiledPattern &pattern);
    ~CpuDeviceRunner() noexcept override;

    const GpuDeviceInfo &device_info() const override { return info_; }
    void ensure_kernel_compiled(u32 n_chunk) override;
    void submit_async(int slot, GPGKey &&key, u32 base_time) override;
    std::optional<CollectedBatch> collect_slot(int slot) override;
    void submit_async_job(int slot, const PreparedSearchJob &job) override;
    std::optional<CollectedJobBatch> collect_job_slot(int slot) override;
    bool slot_busy(int slot) const override { return slots_[slot].busy; }

private:
    struct Slot {
        std::optional<GPGKey> key;
        u32 base_time = 0;
        u32 total_offsets = 0;
        bool busy = false;
        std::vector<u32> offsets;
        std::mutex mutex;
        std::vector<std::thread> workers;
    };

    GpuDeviceInfo info_;
    u32 time_offset_;
    u32 n_workers_;
    CompiledPattern pattern_;
    Slot slots_[NUM_SLOTS];

    void evaluate_stripe(const PreparedSearchJob &job, u32 first, u32 stride, u32 total,
                         u32 base_time, Slot &slot) const;
};

CpuDeviceRunner::CpuDeviceRunner(int device_ordinal, u32 time_offset, u32 thread_per_block,
                                 const CompiledPattern &pattern)
    : time_offset_(time_offset), n_workers_(1), pattern_(pattern) {
    if (device_ordinal != 0)
        throw std::runtime_error("the CPU backend has exactly one device (ordinal 0)");
    if (time_offset_ == 0)
        throw std::runtime_error("time_offset must be >= 1");

    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    n_workers_ = std::max(1u, std::min(thread_per_block, hw));

    info_.ordinal = 0;
    info_.backend = "cpu";
    info_.name = "Host CPU";
    info_.is_gpu = false;
#if GPG_USE_ARM_SHA2
    const char *accel = "ARMv8-SHA2+GF(2)+SWAR";
#else
    const char *accel = "GF(2)+SWAR";
#endif
    info_.detail = std::to_string(hw) + " hardware threads, " + std::to_string(n_workers_) +
                   " workers, " + accel;
}

CpuDeviceRunner::~CpuDeviceRunner() noexcept {
    for (auto &slot : slots_) {
        for (auto &t : slot.workers) {
            if (t.joinable())
                t.join();
        }
        slot.workers.clear();
    }
}

void CpuDeviceRunner::ensure_kernel_compiled(u32 n_chunk) {
    if (pattern_.sha256) {
        if (n_chunk < 1 || n_chunk > kMaxSha256Blocks)
            throw std::runtime_error("SHA-256 (v6/v5/PQC) patterns require n_chunk 1..48");
    } else if (n_chunk < 1 || n_chunk > MAX_SHA1_CHUNKS) {
        throw std::runtime_error("invalid SHA-1 chunk count for the CPU backend");
    }
}

void CpuDeviceRunner::submit_async(int slot, GPGKey &&key, u32 base_time) {
    DIE_ON_ERR(slot >= 0 && slot < NUM_SLOTS);
    Slot &s = slots_[slot];
    DIE_ON_ERR(!s.busy);

    auto job = std::make_shared<PreparedSearchJob>(
        prepare_search_job(key, pattern_, base_time, time_offset_));
    const u32 effective_offsets = job->total_offsets;
    ensure_kernel_compiled(job->n_chunk);

    s.key.emplace(std::move(key));
    s.base_time = base_time;
    s.total_offsets = effective_offsets;
    s.offsets.clear();
    s.busy = true;

    try {
        s.workers.reserve(n_workers_);
        for (u32 t = 0; t < n_workers_; t++)
            s.workers.emplace_back([this, job, t, effective_offsets, base_time, &s] {
                evaluate_stripe(*job, t, n_workers_, effective_offsets, base_time, s);
            });
    } catch (...) {
        for (auto &t : s.workers) {
            if (t.joinable())
                t.join();
        }
        s.workers.clear();
        s.key.reset();
        s.offsets.clear();
        s.busy = false;
        throw;
    }
}

void CpuDeviceRunner::evaluate_stripe(const PreparedSearchJob &job, u32 first, u32 stride,
                                      u32 total, u32 base_time, Slot &slot) const {
    std::vector<u32> local;
    if (job.sha256) {
#if GPG_USE_ARM_SHA2
        evaluate_sha256_arm_stripe(job.sha256_job, pattern_, first, stride, total, base_time, local);
#else
        evaluate_sha256_scalar_stripe(job.sha256_job, pattern_, first, stride, total, base_time, local);
#endif
    } else {
        for (u32 off = first; off < total; off += stride) {
            const u32 ts = base_time - off;
            if (pattern_.matches_cpu(sha1_eval_precomp_cpu(job.sha1, ts)))
                local.push_back(off);
        }
    }
    if (local.empty())
        return;
    std::lock_guard<std::mutex> lock(slot.mutex);
    slot.offsets.insert(slot.offsets.end(), local.begin(), local.end());
}

std::optional<CpuDeviceRunner::CollectedBatch> CpuDeviceRunner::collect_slot(int slot) {
    DIE_ON_ERR(slot >= 0 && slot < NUM_SLOTS);
    Slot &s = slots_[slot];
    if (!s.busy)
        return std::nullopt;

    for (auto &t : s.workers) {
        if (t.joinable())
            t.join();
    }
    s.workers.clear();

    CollectedBatch batch{std::move(*s.key), {}, s.total_offsets};
    batch.matched_timestamps = collect_matched_timestamps(s.offsets, s.base_time, s.total_offsets);

    s.key.reset();
    s.offsets.clear();
    s.base_time = 0;
    s.total_offsets = 0;
    s.busy = false;
    return batch;
}

void CpuDeviceRunner::submit_async_job(int slot, const PreparedSearchJob &job) {
    DIE_ON_ERR(slot >= 0 && slot < NUM_SLOTS);
    Slot &s = slots_[slot];
    DIE_ON_ERR(!s.busy);
    if (job.total_offsets == 0)
        throw std::runtime_error("PreparedSearchJob::total_offsets must be >= 1");
    if (job.sha256 != pattern_.sha256)
        throw std::runtime_error("PreparedSearchJob hash mode does not match pattern");

    ensure_kernel_compiled(job.n_chunk);
    auto job_ptr = std::make_shared<PreparedSearchJob>(job);
    const u32 effective_offsets = job_ptr->total_offsets;
    const u32 base_time = job_ptr->base_time;

    s.key.reset();
    s.base_time = base_time;
    s.total_offsets = effective_offsets;
    s.offsets.clear();
    s.busy = true;

    try {
        s.workers.reserve(n_workers_);
        for (u32 t = 0; t < n_workers_; t++)
            s.workers.emplace_back([this, job_ptr, t, effective_offsets, base_time, &s] {
                evaluate_stripe(*job_ptr, t, n_workers_, effective_offsets, base_time, s);
            });
    } catch (...) {
        for (auto &t : s.workers) {
            if (t.joinable())
                t.join();
        }
        s.workers.clear();
        s.offsets.clear();
        s.busy = false;
        throw;
    }
}

std::optional<CpuDeviceRunner::CollectedJobBatch> CpuDeviceRunner::collect_job_slot(int slot) {
    DIE_ON_ERR(slot >= 0 && slot < NUM_SLOTS);
    Slot &s = slots_[slot];
    if (!s.busy)
        return std::nullopt;

    for (auto &t : s.workers) {
        if (t.joinable())
            t.join();
    }
    s.workers.clear();

    CollectedJobBatch batch{collect_matched_offsets(s.offsets, s.total_offsets),
                            s.base_time,
                            s.total_offsets};

    s.key.reset();
    s.offsets.clear();
    s.base_time = 0;
    s.total_offsets = 0;
    s.busy = false;
    return batch;
}

} // namespace

std::unique_ptr<GpuDeviceRunner> create_cpu_runner(int device_ordinal, u32 time_offset,
                                                   u32 thread_per_block,
                                                   const CompiledPattern &pattern) {
    return std::make_unique<CpuDeviceRunner>(device_ordinal, time_offset, thread_per_block,
                                             pattern);
}

const GpuBackendPluginV1 &gpg_filter_plugin_cpu() {
    static const GpuBackendPluginV1 plugin{GPG_FILTER_PLUGIN_ABI_VERSION, "cpu", &list_cpu_devices,
                                           &create_cpu_runner};
    return plugin;
}

#if defined(GPG_FILTER_PLUGIN) && GPG_FILTER_PLUGIN
extern "C" GPG_FILTER_PLUGIN_EXPORT const GpuBackendPluginV1 *gpg_filter_backend_v1() {
    return &gpg_filter_plugin_cpu();
}
#endif
