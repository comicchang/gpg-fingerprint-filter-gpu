
#version 450

#define u32 uint

layout(local_size_x_id = 0) in;

const u32 MAX_MATCHES = 64u;

const u32 SHA1_K0 = 0x5A827999u;
const u32 SHA1_K1 = 0x6ED9EBA1u;
const u32 SHA1_K2 = 0x8F1BBCDCu;
const u32 SHA1_K3 = 0xCA62C1D6u;
const u32 SHA1_IV0 = 0x67452301u;
const u32 SHA1_IV1 = 0xEFCDAB89u;
const u32 SHA1_IV2 = 0x98BADCFEu;
const u32 SHA1_IV3 = 0x10325476u;
const u32 SHA1_IV4 = 0xC3D2E1F0u;

struct Chunk0Args {
    u32 a1, b1, c1, d1, e1;
    u32 wk_2_15[14];
    u32 wbase_16_40[25];
};

struct ExtraChunkArgs {
    u32 wk[80];
};

// std430 SSBO layout, layout-identical to the `c0 + extra[]` prefix of Sha1KeyPrecomp.
struct KernelJobArgs {
    Chunk0Args c0;

};

// 8-byte push constant: base_time + window size.
layout(push_constant) uniform PushConstants {
    u32 base_time;
    u32 total_offsets;
} params;

layout(set = 0, binding = 0) readonly buffer JobBuffer { KernelJobArgs job; };
layout(set = 0, binding = 1) buffer MatchBufferBlock { u32 count; u32 offsets[MAX_MATCHES]; } out_buf;

// GLSL has no LOP3 intrinsic; these boolean forms fold to the same 3-input logic.
u32 rotl32(u32 x, u32 n) {
    return (x << n) | (x >> (32u - n));
}

u32 lop3_ch(u32 b, u32 c, u32 d) {
    return d ^ (b & (c ^ d));
}

u32 lop3_xor3(u32 a, u32 b, u32 c) {
    return a ^ b ^ c;
}

u32 lop3_maj(u32 b, u32 c, u32 d) {
    return (b & c) | (b & d) | (c & d);
}
 bool check_h4(u32 h4) {
    if ((h4 == 0xDEADBEEFu)) return true;
    return false;
}

 bool check_full(u32 h0, u32 h1, u32 h2, u32 h3, u32 h4) {
    if ((h4 == 0xDEADBEEFu)) {
        if ((h3 == 0xDEADBEEFu)) return true;
    }
    return false;
}


#define RND0_1(a,b,c,d,e,wk) do { u32 _t = rotl32(a, 5) + lop3_ch(b, c, d) + e + (wk); e = d; d = c; c = rotl32(b, 30); b = a; a = _t; } while(false)
#define RND1_1(a,b,c,d,e,wk) do { u32 _t = rotl32(a, 5) + lop3_xor3(b, c, d) + e + (wk); e = d; d = c; c = rotl32(b, 30); b = a; a = _t; } while(false)
#define RND2_1(a,b,c,d,e,wk) do { u32 _t = rotl32(a, 5) + lop3_maj(b, c, d) + e + (wk); e = d; d = c; c = rotl32(b, 30); b = a; a = _t; } while(false)

#define RND0_2(wkA, wkB) do { \
    u32 _tA = rotl32(aA, 5) + lop3_ch(bA, cA, dA) + eA + (wkA); \
    u32 _tB = rotl32(aB, 5) + lop3_ch(bB, cB, dB) + eB + (wkB); \
    eA = dA; dA = cA; cA = rotl32(bA, 30); bA = aA; aA = _tA; \
    eB = dB; dB = cB; cB = rotl32(bB, 30); bB = aB; aB = _tB; \
} while(false)

#define RND1_2(wkA, wkB) do { \
    u32 _tA = rotl32(aA, 5) + lop3_xor3(bA, cA, dA) + eA + (wkA); \
    u32 _tB = rotl32(aB, 5) + lop3_xor3(bB, cB, dB) + eB + (wkB); \
    eA = dA; dA = cA; cA = rotl32(bA, 30); bA = aA; aA = _tA; \
    eB = dB; dB = cB; cB = rotl32(bB, 30); bB = aB; aB = _tB; \
} while(false)

#define RND2_2(wkA, wkB) do { \
    u32 _tA = rotl32(aA, 5) + lop3_maj(bA, cA, dA) + eA + (wkA); \
    u32 _tB = rotl32(aB, 5) + lop3_maj(bB, cB, dB) + eB + (wkB); \
    eA = dA; dA = cA; cA = rotl32(bA, 30); bA = aA; aA = _tA; \
    eB = dB; dB = cB; cB = rotl32(bB, 30); bB = aB; aB = _tB; \
} while(false)

#define EXPAND_W(w, i) (w[(i)&15] = rotl32(lop3_xor3(w[((i)-3)&15], w[((i)-8)&15], w[((i)-14)&15] ^ w[(i)&15]), 1))

void record_match(u32 offset) {
    // std430 SSBO atomic; atomicAdd returns the pre-increment count.
    u32 slot = atomicAdd(out_buf.count, 1u);
    if (slot < MAX_MATCHES) {
        out_buf.offsets[slot] = offset;
    }
}

// No Round-75 early exit: GLSL pruning would need a subgroup-ballot extension, and the spec
// keeps this dialect free of any GLSL extension dependency (pure 32-bit integer math).
void main() {
    const u32 base_time = params.base_time;
    const u32 total_offsets = params.total_offsets;
    const u32 tid = gl_GlobalInvocationID.x;
    const u32 stride = gl_WorkGroupSize.x * gl_NumWorkGroups.x;

    // 2-way ILP grid-stride loop: each iteration evaluates two independent timestamps (offA, offB)
    // simultaneously to hide ALU dependency latency on Ampere (sm_86) and saturate unified INT32
    // pipelines on Blackwell (sm_120).
    // Use 64-bit outer loop counters so total_offsets up to UINT32_MAX never overflows loop_end or step.
    // GLSL 4.50: pure 32-bit counters (no int64 extension); the loop tail breaks
    // before offA += step could wrap around 2^32.

    u32 offA = tid * 2u;
    const u32 step = stride * 2u;
    for (; offA < total_offsets; ) {
        const u32 offB = offA + 1u;
        const bool hasA = true;
        const bool hasB = (offB < total_offsets);
        const u32 tA = base_time - offA;
        const u32 tB = hasB ? (base_time - offB) : tA;

        // --- Chunk 0 (GF(2) linear schedule + precomputed Round 0) ---
        u32 aA = job.c0.a1, bA = job.c0.b1, cA = job.c0.c1, dA = job.c0.d1, eA = job.c0.e1;
        u32 aB = aA,        bB = bA,        cB = cA,        dB = dA,        eB = eA;

        const u32 r1A = rotl32(tA, 1), r1B = rotl32(tB, 1);
        const u32 r2A = rotl32(tA, 2), r2B = rotl32(tB, 2);
        const u32 r3A = rotl32(tA, 3), r3B = rotl32(tB, 3);
        const u32 r4A = rotl32(tA, 4), r4B = rotl32(tB, 4);
        const u32 r5A = rotl32(tA, 5), r5B = rotl32(tB, 5);
        const u32 r6A = rotl32(tA, 6), r6B = rotl32(tB, 6);
        const u32 r7A = rotl32(tA, 7), r7B = rotl32(tB, 7);
        const u32 r8A = rotl32(tA, 8), r8B = rotl32(tB, 8);

        // Round 1
        RND0_2(tA + SHA1_K0, tB + SHA1_K0);
        // Rounds 2..15 (shared pre-added constants)
        #pragma unroll
        for (int i = 0; i < 14; i++) {
            u32 wk = job.c0.wk_2_15[i];
            RND0_2(wk, wk);
        }

        // Rounds 16..24 (GF(2) sparse delta)
        RND0_2(job.c0.wbase_16_40[0], job.c0.wbase_16_40[0]);
        RND0_2((job.c0.wbase_16_40[1] ^ r1A) + SHA1_K0, (job.c0.wbase_16_40[1] ^ r1B) + SHA1_K0);
        RND0_2(job.c0.wbase_16_40[2], job.c0.wbase_16_40[2]);
        RND0_2(job.c0.wbase_16_40[3], job.c0.wbase_16_40[3]);
        RND1_2((job.c0.wbase_16_40[4] ^ r2A) + SHA1_K1, (job.c0.wbase_16_40[4] ^ r2B) + SHA1_K1);
        RND1_2(job.c0.wbase_16_40[5], job.c0.wbase_16_40[5]);
        RND1_2(job.c0.wbase_16_40[6], job.c0.wbase_16_40[6]);
        RND1_2((job.c0.wbase_16_40[7] ^ r3A) + SHA1_K1, (job.c0.wbase_16_40[7] ^ r3B) + SHA1_K1);
        RND1_2(job.c0.wbase_16_40[8], job.c0.wbase_16_40[8]);

        // Rounds 25..40: GF(2) direct schedule + seed 16-word rolling window
        u32 wA[16], wB[16];
        wA[9]  = job.c0.wbase_16_40[9]  ^ r2A; wB[9]  = job.c0.wbase_16_40[9]  ^ r2B; RND1_2(wA[9]  + SHA1_K1, wB[9]  + SHA1_K1);
        wA[10] = job.c0.wbase_16_40[10] ^ r4A; wB[10] = job.c0.wbase_16_40[10] ^ r4B; RND1_2(wA[10] + SHA1_K1, wB[10] + SHA1_K1);
        wA[11] = job.c0.wbase_16_40[11];       wB[11] = job.c0.wbase_16_40[11];       RND1_2(wA[11] + SHA1_K1, wB[11] + SHA1_K1);
        wA[12] = job.c0.wbase_16_40[12];       wB[12] = job.c0.wbase_16_40[12];       RND1_2(wA[12] + SHA1_K1, wB[12] + SHA1_K1);
        wA[13] = job.c0.wbase_16_40[13] ^ r5A; wB[13] = job.c0.wbase_16_40[13] ^ r5B; RND1_2(wA[13] + SHA1_K1, wB[13] + SHA1_K1);
        wA[14] = job.c0.wbase_16_40[14];       wB[14] = job.c0.wbase_16_40[14];       RND1_2(wA[14] + SHA1_K1, wB[14] + SHA1_K1);
        wA[15] = lop3_xor3(job.c0.wbase_16_40[15], r2A, r4A);
        wB[15] = lop3_xor3(job.c0.wbase_16_40[15], r2B, r4B); RND1_2(wA[15] + SHA1_K1, wB[15] + SHA1_K1);
        wA[0]  = job.c0.wbase_16_40[16] ^ r6A; wB[0]  = job.c0.wbase_16_40[16] ^ r6B; RND1_2(wA[0]  + SHA1_K1, wB[0]  + SHA1_K1);
        wA[1]  = lop3_xor3(job.c0.wbase_16_40[17], r2A, r3A);
        wB[1]  = lop3_xor3(job.c0.wbase_16_40[17], r2B, r3B); RND1_2(wA[1]  + SHA1_K1, wB[1]  + SHA1_K1);
        wA[2]  = job.c0.wbase_16_40[18];       wB[2]  = job.c0.wbase_16_40[18];       RND1_2(wA[2]  + SHA1_K1, wB[2]  + SHA1_K1);
        wA[3]  = job.c0.wbase_16_40[19] ^ r7A; wB[3]  = job.c0.wbase_16_40[19] ^ r7B; RND1_2(wA[3]  + SHA1_K1, wB[3]  + SHA1_K1);
        wA[4]  = job.c0.wbase_16_40[20] ^ r4A; wB[4]  = job.c0.wbase_16_40[20] ^ r4B; RND1_2(wA[4]  + SHA1_K1, wB[4]  + SHA1_K1);
        wA[5]  = lop3_xor3(job.c0.wbase_16_40[21], r4A, r6A);
        wB[5]  = lop3_xor3(job.c0.wbase_16_40[21], r4B, r6B); RND1_2(wA[5]  + SHA1_K1, wB[5]  + SHA1_K1);
        wA[6]  = job.c0.wbase_16_40[22] ^ r8A; wB[6]  = job.c0.wbase_16_40[22] ^ r8B; RND1_2(wA[6]  + SHA1_K1, wB[6]  + SHA1_K1);
        wA[7]  = job.c0.wbase_16_40[23] ^ r4A; wB[7]  = job.c0.wbase_16_40[23] ^ r4B; RND1_2(wA[7]  + SHA1_K1, wB[7]  + SHA1_K1);
        wA[8]  = job.c0.wbase_16_40[24];       wB[8]  = job.c0.wbase_16_40[24];       RND2_2(wA[8]  + SHA1_K2, wB[8]  + SHA1_K2);

        // Rounds 41..59
        #pragma unroll
        for (int i = 41; i < 60; i++) {
            u32 wiA = EXPAND_W(wA, i);
            u32 wiB = EXPAND_W(wB, i);
            RND2_2(wiA + SHA1_K2, wiB + SHA1_K2);
        }

        #pragma unroll
        for (int i = 60; i < 80; i++) {
            u32 wiA = EXPAND_W(wA, i);
            u32 wiB = EXPAND_W(wB, i);
            RND1_2(wiA + SHA1_K3, wiB + SHA1_K3);
        }
        if (hasA && check_full(aA + SHA1_IV0, bA + SHA1_IV1, cA + SHA1_IV2, dA + SHA1_IV3, eA + SHA1_IV4))
            record_match(offA);
        if (hasB && check_full(aB + SHA1_IV0, bB + SHA1_IV1, cB + SHA1_IV2, dB + SHA1_IV3, eB + SHA1_IV4))
            record_match(offB);
        if (offA > 0xFFFFFFFFu - step) break;
        offA += step;
    }
}
