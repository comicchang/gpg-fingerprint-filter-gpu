typedef unsigned int u32;
typedef unsigned long long u64;

#ifndef CPU_SHIM_MODE
__device__ __forceinline__ u32 rotl32(u32 x, u32 n) {
    return __funnelshift_l(x, x, n);
}

// Inline PTX LOP3.B32: 1-cycle arbitrary 3-input bitwise logic on Volta/Turing/Ampere/Ada/Blackwell
__device__ __forceinline__ u32 lop3_ch(u32 b, u32 c, u32 d) {
    u32 r;
    asm("lop3.b32 %0, %1, %2, %3, 0xca;" : "=r"(r) : "r"(b), "r"(c), "r"(d));
    return r;
}

__device__ __forceinline__ u32 lop3_xor3(u32 a, u32 b, u32 c) {
    u32 r;
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__ u32 lop3_maj(u32 b, u32 c, u32 d) {
    u32 r;
    asm("lop3.b32 %0, %1, %2, %3, 0xe8;" : "=r"(r) : "r"(b), "r"(c), "r"(d));
    return r;
}

#endif

// Warp/SIMD-group-wide convergence primitive used by the Round-75 Early-Exit.
__device__ __forceinline__ bool warp_all(bool cond) {
    return __all_sync(0xffffffffu, cond);
}

static constexpr u32 SHA1_K0 = 0x5A827999u;
static constexpr u32 SHA1_K1 = 0x6ED9EBA1u;
static constexpr u32 SHA1_K2 = 0x8F1BBCDCu;
static constexpr u32 SHA1_K3 = 0xCA62C1D6u;
static constexpr u32 SHA1_IV0 = 0x67452301u;
static constexpr u32 SHA1_IV1 = 0xEFCDAB89u;
static constexpr u32 SHA1_IV2 = 0x98BADCFEu;
static constexpr u32 SHA1_IV3 = 0x10325476u;
static constexpr u32 SHA1_IV4 = 0xC3D2E1F0u;
static constexpr u32 MAX_MATCHES = 64u;

struct MatchBuffer {
    u32 count;
    u32 offsets[MAX_MATCHES];
};

struct Chunk0Args {
    u32 a1, b1, c1, d1, e1;
    u32 wk_2_15[14];
    u32 wbase_16_40[25];
};

struct ExtraChunkArgs {
    u32 wk[80];
};

struct KernelJobArgs {
    Chunk0Args c0;
};

__device__ __forceinline__ bool check_h4(u32 h4) {
    if ((((h4 ^ (h4 >> 4)) & 0x000000FFu) == 0u)) return true;
    if ((((h4 >> 8) & 0xFu) <= 13u && ((((h4 >> 4) & 0x0000000Fu) + 0x00000001u) == (h4 & 0x0000000Fu)) && ((((h4 >> 4) & 0x000000F0u) + 0x00000010u) == (h4 & 0x000000F0u)))) return true;
    return false;
}

__device__ __forceinline__ bool check_full(u32 h0, u32 h1, u32 h2, u32 h3, u32 h4) {
    (void)h0; (void)h1; (void)h2; (void)h3; (void)h4;
    if ((((h4 ^ (h4 >> 4)) & 0x000000FFu) == 0u)) {
        return true;
    }
    if ((((h4 >> 8) & 0xFu) <= 13u && ((((h4 >> 4) & 0x0000000Fu) + 0x00000001u) == (h4 & 0x0000000Fu)) && ((((h4 >> 4) & 0x000000F0u) + 0x00000010u) == (h4 & 0x000000F0u)))) {
        return true;
    }
    return false;
}


#define RND0_1(a,b,c,d,e,wk) do { u32 _t = rotl32(a, 5) + lop3_ch(b, c, d) + e + (wk); e = d; d = c; c = rotl32(b, 30); b = a; a = _t; } while(0)
#define RND1_1(a,b,c,d,e,wk) do { u32 _t = rotl32(a, 5) + lop3_xor3(b, c, d) + e + (wk); e = d; d = c; c = rotl32(b, 30); b = a; a = _t; } while(0)
#define RND2_1(a,b,c,d,e,wk) do { u32 _t = rotl32(a, 5) + lop3_maj(b, c, d) + e + (wk); e = d; d = c; c = rotl32(b, 30); b = a; a = _t; } while(0)

/* ---- 4-way ILP round macros: four independent lanes A/B/C/D per thread ---- */
#define RND0_4(wkA, wkB, wkC, wkD) do { \
    u32 _tA = rotl32(aA, 5) + lop3_ch(bA, cA, dA) + eA + (wkA); \
    u32 _tB = rotl32(aB, 5) + lop3_ch(bB, cB, dB) + eB + (wkB); \
    u32 _tC = rotl32(aC, 5) + lop3_ch(bC, cC, dC) + eC + (wkC); \
    u32 _tD = rotl32(aD, 5) + lop3_ch(bD, cD, dD) + eD + (wkD); \
    eA = dA; dA = cA; cA = rotl32(bA, 30); bA = aA; aA = _tA; \
    eB = dB; dB = cB; cB = rotl32(bB, 30); bB = aB; aB = _tB; \
    eC = dC; dC = cC; cC = rotl32(bC, 30); bC = aC; aC = _tC; \
    eD = dD; dD = cD; cD = rotl32(bD, 30); bD = aD; aD = _tD; \
} while(0)

#define RND1_4(wkA, wkB, wkC, wkD) do { \
    u32 _tA = rotl32(aA, 5) + lop3_xor3(bA, cA, dA) + eA + (wkA); \
    u32 _tB = rotl32(aB, 5) + lop3_xor3(bB, cB, dB) + eB + (wkB); \
    u32 _tC = rotl32(aC, 5) + lop3_xor3(bC, cC, dC) + eC + (wkC); \
    u32 _tD = rotl32(aD, 5) + lop3_xor3(bD, cD, dD) + eD + (wkD); \
    eA = dA; dA = cA; cA = rotl32(bA, 30); bA = aA; aA = _tA; \
    eB = dB; dB = cB; cB = rotl32(bB, 30); bB = aB; aB = _tB; \
    eC = dC; dC = cC; cC = rotl32(bC, 30); bC = aC; aC = _tC; \
    eD = dD; dD = cD; cD = rotl32(bD, 30); bD = aD; aD = _tD; \
} while(0)

#define RND2_4(wkA, wkB, wkC, wkD) do { \
    u32 _tA = rotl32(aA, 5) + lop3_maj(bA, cA, dA) + eA + (wkA); \
    u32 _tB = rotl32(aB, 5) + lop3_maj(bB, cB, dB) + eB + (wkB); \
    u32 _tC = rotl32(aC, 5) + lop3_maj(bC, cC, dC) + eC + (wkC); \
    u32 _tD = rotl32(aD, 5) + lop3_maj(bD, cD, dD) + eD + (wkD); \
    eA = dA; dA = cA; cA = rotl32(bA, 30); bA = aA; aA = _tA; \
    eB = dB; dB = cB; cB = rotl32(bB, 30); bB = aB; aB = _tB; \
    eC = dC; dC = cC; cC = rotl32(bC, 30); bC = aC; aC = _tC; \
    eD = dD; dD = cD; cD = rotl32(bD, 30); bD = aD; aD = _tD; \
} while(0)

#define EXPAND_W(w, i) (w[(i)&15] = rotl32(lop3_xor3(w[((i)-3)&15], w[((i)-8)&15], w[((i)-14)&15] ^ w[(i)&15]), 1))

__device__ __forceinline__ void record_match(MatchBuffer *out, u32 offset) {
    u32 slot = atomicAdd(&out->count, 1u);
    if (slot < MAX_MATCHES) {
        out->offsets[slot] = offset;
    }
}

extern "C" __global__
void sha1_vanity_fused(const KernelJobArgs job, u32 base_time, u32 total_offsets, MatchBuffer *out) {
    const u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 stride = gridDim.x * blockDim.x;

    // 4-way ILP grid-stride loop: each iteration evaluates four independent timestamps
    // (offA, offB, offC, offD) simultaneously with identical round math and the same
    // precomputed Chunk0Args job layout as the 2-way kernel.
    // Use 64-bit outer loop counters so total_offsets up to UINT32_MAX never overflows
    // loop_end or step. Round loop_end up to a multiple of 128 (32 lanes * 4 ILP) so all
    // 32 lanes of every warp/SIMD group stay converged on the final iteration (required
    // for the warp-wide __all_sync / simd_all early exit).

    const u64 total64  = (u64)total_offsets;
    const u64 loop_end = (total64 + 127ULL) & ~127ULL;
    const u64 step     = (u64)stride * 4ULL;
    for (u64 offA64 = (u64)tid * 4ULL; offA64 < loop_end; offA64 += step) {
        const u64 offB64 = offA64 + 1ULL;
        const u64 offC64 = offA64 + 2ULL;
        const u64 offD64 = offA64 + 3ULL;
        const bool hasA = (offA64 < total64);
        const bool hasB = (offB64 < total64);
        const bool hasC = (offC64 < total64);
        const bool hasD = (offD64 < total64);
        const u32 offA = (u32)offA64;
        const u32 offB = (u32)offB64;
        const u32 offC = (u32)offC64;
        const u32 offD = (u32)offD64;
        const u32 tA = hasA ? (base_time - offA) : base_time;
        const u32 tB = hasB ? (base_time - offB) : tA;
        const u32 tC = hasC ? (base_time - offC) : tA;
        const u32 tD = hasD ? (base_time - offD) : tA;

        // --- Chunk 0 (GF(2) linear schedule + precomputed Round 0) ---
        u32 aA = job.c0.a1, bA = job.c0.b1, cA = job.c0.c1, dA = job.c0.d1, eA = job.c0.e1;
        u32 aB = aA,        bB = bA,        cB = cA,        dB = dA,        eB = eA;
        u32 aC = aA,        bC = bA,        cC = cA,        dC = dA,        eC = eA;
        u32 aD = aA,        bD = bA,        cD = cA,        dD = dA,        eD = eA;

        const u32 r1A = rotl32(tA, 1), r1B = rotl32(tB, 1), r1C = rotl32(tC, 1), r1D = rotl32(tD, 1);
        const u32 r2A = rotl32(tA, 2), r2B = rotl32(tB, 2), r2C = rotl32(tC, 2), r2D = rotl32(tD, 2);
        const u32 r3A = rotl32(tA, 3), r3B = rotl32(tB, 3), r3C = rotl32(tC, 3), r3D = rotl32(tD, 3);
        const u32 r4A = rotl32(tA, 4), r4B = rotl32(tB, 4), r4C = rotl32(tC, 4), r4D = rotl32(tD, 4);
        const u32 r5A = rotl32(tA, 5), r5B = rotl32(tB, 5), r5C = rotl32(tC, 5), r5D = rotl32(tD, 5);
        const u32 r6A = rotl32(tA, 6), r6B = rotl32(tB, 6), r6C = rotl32(tC, 6), r6D = rotl32(tD, 6);
        const u32 r7A = rotl32(tA, 7), r7B = rotl32(tB, 7), r7C = rotl32(tC, 7), r7D = rotl32(tD, 7);
        const u32 r8A = rotl32(tA, 8), r8B = rotl32(tB, 8), r8C = rotl32(tC, 8), r8D = rotl32(tD, 8);

        // Round 1
        RND0_4(tA + SHA1_K0, tB + SHA1_K0, tC + SHA1_K0, tD + SHA1_K0);
        // Rounds 2..15 (shared pre-added constants)
        #pragma unroll
        for (int i = 0; i < 14; i++) {
            u32 wk = job.c0.wk_2_15[i];
            RND0_4(wk, wk, wk, wk);
        }

        // Rounds 16..24 (GF(2) sparse delta)
        RND0_4(job.c0.wbase_16_40[0], job.c0.wbase_16_40[0], job.c0.wbase_16_40[0], job.c0.wbase_16_40[0]);
        RND0_4((job.c0.wbase_16_40[1] ^ r1A) + SHA1_K0, (job.c0.wbase_16_40[1] ^ r1B) + SHA1_K0,
               (job.c0.wbase_16_40[1] ^ r1C) + SHA1_K0, (job.c0.wbase_16_40[1] ^ r1D) + SHA1_K0);
        RND0_4(job.c0.wbase_16_40[2], job.c0.wbase_16_40[2], job.c0.wbase_16_40[2], job.c0.wbase_16_40[2]);
        RND0_4(job.c0.wbase_16_40[3], job.c0.wbase_16_40[3], job.c0.wbase_16_40[3], job.c0.wbase_16_40[3]);
        RND1_4((job.c0.wbase_16_40[4] ^ r2A) + SHA1_K1, (job.c0.wbase_16_40[4] ^ r2B) + SHA1_K1,
               (job.c0.wbase_16_40[4] ^ r2C) + SHA1_K1, (job.c0.wbase_16_40[4] ^ r2D) + SHA1_K1);
        RND1_4(job.c0.wbase_16_40[5], job.c0.wbase_16_40[5], job.c0.wbase_16_40[5], job.c0.wbase_16_40[5]);
        RND1_4(job.c0.wbase_16_40[6], job.c0.wbase_16_40[6], job.c0.wbase_16_40[6], job.c0.wbase_16_40[6]);
        RND1_4((job.c0.wbase_16_40[7] ^ r3A) + SHA1_K1, (job.c0.wbase_16_40[7] ^ r3B) + SHA1_K1,
               (job.c0.wbase_16_40[7] ^ r3C) + SHA1_K1, (job.c0.wbase_16_40[7] ^ r3D) + SHA1_K1);
        RND1_4(job.c0.wbase_16_40[8], job.c0.wbase_16_40[8], job.c0.wbase_16_40[8], job.c0.wbase_16_40[8]);

        // Rounds 25..40: GF(2) direct schedule + seed 16-word rolling window
        u32 wA[16], wB[16], wC[16], wD[16];
        wA[9]  = job.c0.wbase_16_40[9]  ^ r2A; wB[9]  = job.c0.wbase_16_40[9]  ^ r2B;
        wC[9]  = job.c0.wbase_16_40[9]  ^ r2C; wD[9]  = job.c0.wbase_16_40[9]  ^ r2D;
        RND1_4(wA[9]  + SHA1_K1, wB[9]  + SHA1_K1, wC[9]  + SHA1_K1, wD[9]  + SHA1_K1);
        wA[10] = job.c0.wbase_16_40[10] ^ r4A; wB[10] = job.c0.wbase_16_40[10] ^ r4B;
        wC[10] = job.c0.wbase_16_40[10] ^ r4C; wD[10] = job.c0.wbase_16_40[10] ^ r4D;
        RND1_4(wA[10] + SHA1_K1, wB[10] + SHA1_K1, wC[10] + SHA1_K1, wD[10] + SHA1_K1);
        wA[11] = job.c0.wbase_16_40[11];       wB[11] = job.c0.wbase_16_40[11];
        wC[11] = job.c0.wbase_16_40[11];       wD[11] = job.c0.wbase_16_40[11];
        RND1_4(wA[11] + SHA1_K1, wB[11] + SHA1_K1, wC[11] + SHA1_K1, wD[11] + SHA1_K1);
        wA[12] = job.c0.wbase_16_40[12];       wB[12] = job.c0.wbase_16_40[12];
        wC[12] = job.c0.wbase_16_40[12];       wD[12] = job.c0.wbase_16_40[12];
        RND1_4(wA[12] + SHA1_K1, wB[12] + SHA1_K1, wC[12] + SHA1_K1, wD[12] + SHA1_K1);
        wA[13] = job.c0.wbase_16_40[13] ^ r5A; wB[13] = job.c0.wbase_16_40[13] ^ r5B;
        wC[13] = job.c0.wbase_16_40[13] ^ r5C; wD[13] = job.c0.wbase_16_40[13] ^ r5D;
        RND1_4(wA[13] + SHA1_K1, wB[13] + SHA1_K1, wC[13] + SHA1_K1, wD[13] + SHA1_K1);
        wA[14] = job.c0.wbase_16_40[14];       wB[14] = job.c0.wbase_16_40[14];
        wC[14] = job.c0.wbase_16_40[14];       wD[14] = job.c0.wbase_16_40[14];
        RND1_4(wA[14] + SHA1_K1, wB[14] + SHA1_K1, wC[14] + SHA1_K1, wD[14] + SHA1_K1);
        wA[15] = lop3_xor3(job.c0.wbase_16_40[15], r2A, r4A);
        wB[15] = lop3_xor3(job.c0.wbase_16_40[15], r2B, r4B);
        wC[15] = lop3_xor3(job.c0.wbase_16_40[15], r2C, r4C);
        wD[15] = lop3_xor3(job.c0.wbase_16_40[15], r2D, r4D);
        RND1_4(wA[15] + SHA1_K1, wB[15] + SHA1_K1, wC[15] + SHA1_K1, wD[15] + SHA1_K1);
        wA[0]  = job.c0.wbase_16_40[16] ^ r6A; wB[0]  = job.c0.wbase_16_40[16] ^ r6B;
        wC[0]  = job.c0.wbase_16_40[16] ^ r6C; wD[0]  = job.c0.wbase_16_40[16] ^ r6D;
        RND1_4(wA[0]  + SHA1_K1, wB[0]  + SHA1_K1, wC[0]  + SHA1_K1, wD[0]  + SHA1_K1);
        wA[1]  = lop3_xor3(job.c0.wbase_16_40[17], r2A, r3A);
        wB[1]  = lop3_xor3(job.c0.wbase_16_40[17], r2B, r3B);
        wC[1]  = lop3_xor3(job.c0.wbase_16_40[17], r2C, r3C);
        wD[1]  = lop3_xor3(job.c0.wbase_16_40[17], r2D, r3D);
        RND1_4(wA[1]  + SHA1_K1, wB[1]  + SHA1_K1, wC[1]  + SHA1_K1, wD[1]  + SHA1_K1);
        wA[2]  = job.c0.wbase_16_40[18];       wB[2]  = job.c0.wbase_16_40[18];
        wC[2]  = job.c0.wbase_16_40[18];       wD[2]  = job.c0.wbase_16_40[18];
        RND1_4(wA[2]  + SHA1_K1, wB[2]  + SHA1_K1, wC[2]  + SHA1_K1, wD[2]  + SHA1_K1);
        wA[3]  = job.c0.wbase_16_40[19] ^ r7A; wB[3]  = job.c0.wbase_16_40[19] ^ r7B;
        wC[3]  = job.c0.wbase_16_40[19] ^ r7C; wD[3]  = job.c0.wbase_16_40[19] ^ r7D;
        RND1_4(wA[3]  + SHA1_K1, wB[3]  + SHA1_K1, wC[3]  + SHA1_K1, wD[3]  + SHA1_K1);
        wA[4]  = job.c0.wbase_16_40[20] ^ r4A; wB[4]  = job.c0.wbase_16_40[20] ^ r4B;
        wC[4]  = job.c0.wbase_16_40[20] ^ r4C; wD[4]  = job.c0.wbase_16_40[20] ^ r4D;
        RND1_4(wA[4]  + SHA1_K1, wB[4]  + SHA1_K1, wC[4]  + SHA1_K1, wD[4]  + SHA1_K1);
        wA[5]  = lop3_xor3(job.c0.wbase_16_40[21], r4A, r6A);
        wB[5]  = lop3_xor3(job.c0.wbase_16_40[21], r4B, r6B);
        wC[5]  = lop3_xor3(job.c0.wbase_16_40[21], r4C, r6C);
        wD[5]  = lop3_xor3(job.c0.wbase_16_40[21], r4D, r6D);
        RND1_4(wA[5]  + SHA1_K1, wB[5]  + SHA1_K1, wC[5]  + SHA1_K1, wD[5]  + SHA1_K1);
        wA[6]  = job.c0.wbase_16_40[22] ^ r8A; wB[6]  = job.c0.wbase_16_40[22] ^ r8B;
        wC[6]  = job.c0.wbase_16_40[22] ^ r8C; wD[6]  = job.c0.wbase_16_40[22] ^ r8D;
        RND1_4(wA[6]  + SHA1_K1, wB[6]  + SHA1_K1, wC[6]  + SHA1_K1, wD[6]  + SHA1_K1);
        wA[7]  = job.c0.wbase_16_40[23] ^ r4A; wB[7]  = job.c0.wbase_16_40[23] ^ r4B;
        wC[7]  = job.c0.wbase_16_40[23] ^ r4C; wD[7]  = job.c0.wbase_16_40[23] ^ r4D;
        RND1_4(wA[7]  + SHA1_K1, wB[7]  + SHA1_K1, wC[7]  + SHA1_K1, wD[7]  + SHA1_K1);
        wA[8]  = job.c0.wbase_16_40[24];       wB[8]  = job.c0.wbase_16_40[24];
        wC[8]  = job.c0.wbase_16_40[24];       wD[8]  = job.c0.wbase_16_40[24];
        RND2_4(wA[8]  + SHA1_K2, wB[8]  + SHA1_K2, wC[8]  + SHA1_K2, wD[8]  + SHA1_K2);

        // Rounds 41..59
        #pragma unroll
        for (int i = 41; i < 60; i++) {
            u32 wiA = EXPAND_W(wA, i);
            u32 wiB = EXPAND_W(wB, i);
            u32 wiC = EXPAND_W(wC, i);
            u32 wiD = EXPAND_W(wD, i);
            RND2_4(wiA + SHA1_K2, wiB + SHA1_K2, wiC + SHA1_K2, wiD + SHA1_K2);
        }

        // Rounds 60..75 (after Round 75, e_80 = rotl32(a_76, 30) is already finalized!)
        #pragma unroll
        for (int i = 60; i < 76; i++) {
            u32 wiA = EXPAND_W(wA, i);
            u32 wiB = EXPAND_W(wB, i);
            u32 wiC = EXPAND_W(wC, i);
            u32 wiD = EXPAND_W(wD, i);
            RND1_4(wiA + SHA1_K3, wiB + SHA1_K3, wiC + SHA1_K3, wiD + SHA1_K3);
        }

        // Round-75 Early-Exit: h4 is known 4 rounds early!
        const u32 h4A_early = rotl32(aA, 30) + SHA1_IV4;
        const u32 h4B_early = rotl32(aB, 30) + SHA1_IV4;
        const u32 h4C_early = rotl32(aC, 30) + SHA1_IV4;
        const u32 h4D_early = rotl32(aD, 30) + SHA1_IV4;
        const bool passA = hasA && check_h4(h4A_early);
        const bool passB = hasB && check_h4(h4B_early);
        const bool passC = hasC && check_h4(h4C_early);
        const bool passD = hasD && check_h4(h4D_early);
        if (warp_all(!(passA || passB || passC || passD))) continue;

        // Only lanes with an h4 candidate finish Rounds 76..79!
        #pragma unroll
        for (int i = 76; i < 80; i++) {
            u32 wiA = EXPAND_W(wA, i);
            u32 wiB = EXPAND_W(wB, i);
            u32 wiC = EXPAND_W(wC, i);
            u32 wiD = EXPAND_W(wD, i);
            RND1_4(wiA + SHA1_K3, wiB + SHA1_K3, wiC + SHA1_K3, wiD + SHA1_K3);
        }
        if (passA && check_full(aA + SHA1_IV0, bA + SHA1_IV1, cA + SHA1_IV2, dA + SHA1_IV3, h4A_early))
            record_match(out, offA);
        if (passB && check_full(aB + SHA1_IV0, bB + SHA1_IV1, cB + SHA1_IV2, dB + SHA1_IV3, h4B_early))
            record_match(out, offB);
        if (passC && check_full(aC + SHA1_IV0, bC + SHA1_IV1, cC + SHA1_IV2, dC + SHA1_IV3, h4C_early))
            record_match(out, offC);
        if (passD && check_full(aD + SHA1_IV0, bD + SHA1_IV1, cD + SHA1_IV2, dD + SHA1_IV3, h4D_early))
            record_match(out, offD);
    }
}