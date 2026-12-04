// Slang port of the hand-written Vulkan ed25519 kernel (pattern deadbeefdeadbeef).
// This is a 1:1 structural port for a local A/B: same 2-way ILP, GF(2) schedule,
// 80 SHA-1 rounds, match ring, and host job layout. Not a production backend.
//
// The only interface difference from the GLSL is grid_stride: Slang has no
// gl_NumWorkGroups equivalent, so the host passes grid_blocks * local_size in
// the third push-constant word.

typedef uint u32;

struct Chunk0Args {
    u32 a1, b1, c1, d1, e1;
    u32 wk_2_15[14];
    u32 wbase_16_40[25];
};

struct KernelJobArgs {
    Chunk0Args c0;
};

struct PushConstants {
    u32 base_time;
    u32 total_offsets;
    u32 grid_stride;
};

struct MatchBuffer {
    u32 count;
    u32 offsets[64];
};

[[vk::binding(0, 0)]] StructuredBuffer<KernelJobArgs> job;
[[vk::binding(1, 0)]] RWStructuredBuffer<MatchBuffer> out_buf;
[[vk::push_constant]] ConstantBuffer<PushConstants> params;

[[vk::constant_id(0)]] const u32 local_size_x = 256;

static const u32 MAX_MATCHES = 64u;
static const u32 SHA1_K0 = 0x5A827999u;
static const u32 SHA1_K1 = 0x6ED9EBA1u;
static const u32 SHA1_K2 = 0x8F1BBCDCu;
static const u32 SHA1_K3 = 0xCA62C1D6u;
static const u32 SHA1_IV0 = 0x67452301u;
static const u32 SHA1_IV1 = 0xEFCDAB89u;
static const u32 SHA1_IV2 = 0x98BADCFEu;
static const u32 SHA1_IV3 = 0x10325476u;
static const u32 SHA1_IV4 = 0xC3D2E1F0u;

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
    return h4 == 0xDEADBEEFu;
}

bool check_full(u32 h0, u32 h1, u32 h2, u32 h3, u32 h4) {
    if (h4 == 0xDEADBEEFu) {
        if (h3 == 0xDEADBEEFu) return true;
    }
    return false;
}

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
    u32 slot;
    InterlockedAdd(out_buf[0].count, 1u, slot);
    if (slot < MAX_MATCHES) {
        out_buf[0].offsets[slot] = offset;
    }
}

[numthreads(local_size_x, 1, 1)]
[shader("compute")]
void main(uint3 tid : SV_DispatchThreadID) {
    const u32 base_time = params.base_time;
    const u32 total_offsets = params.total_offsets;
    const u32 stride = params.grid_stride;

    u32 offA = tid.x * 2u;
    const u32 step = stride * 2u;
    for (; offA < total_offsets; ) {
        const u32 offB = offA + 1u;
        const bool hasA = true;
        const bool hasB = (offB < total_offsets);
        const u32 tA = base_time - offA;
        const u32 tB = hasB ? (base_time - offB) : tA;

        u32 aA = job[0].c0.a1, bA = job[0].c0.b1, cA = job[0].c0.c1, dA = job[0].c0.d1, eA = job[0].c0.e1;
        u32 aB = aA, bB = bA, cB = cA, dB = dA, eB = eA;

        const u32 r1A = rotl32(tA, 1), r1B = rotl32(tB, 1);
        const u32 r2A = rotl32(tA, 2), r2B = rotl32(tB, 2);
        const u32 r3A = rotl32(tA, 3), r3B = rotl32(tB, 3);
        const u32 r4A = rotl32(tA, 4), r4B = rotl32(tB, 4);
        const u32 r5A = rotl32(tA, 5), r5B = rotl32(tB, 5);
        const u32 r6A = rotl32(tA, 6), r6B = rotl32(tB, 6);
        const u32 r7A = rotl32(tA, 7), r7B = rotl32(tB, 7);
        const u32 r8A = rotl32(tA, 8), r8B = rotl32(tB, 8);

        RND0_2(tA + SHA1_K0, tB + SHA1_K0);
        [ForceUnroll]
        for (int i = 0; i < 14; i++) {
            u32 wk = job[0].c0.wk_2_15[i];
            RND0_2(wk, wk);
        }

        RND0_2(job[0].c0.wbase_16_40[0], job[0].c0.wbase_16_40[0]);
        RND0_2((job[0].c0.wbase_16_40[1] ^ r1A) + SHA1_K0, (job[0].c0.wbase_16_40[1] ^ r1B) + SHA1_K0);
        RND0_2(job[0].c0.wbase_16_40[2], job[0].c0.wbase_16_40[2]);
        RND0_2(job[0].c0.wbase_16_40[3], job[0].c0.wbase_16_40[3]);
        RND1_2((job[0].c0.wbase_16_40[4] ^ r2A) + SHA1_K1, (job[0].c0.wbase_16_40[4] ^ r2B) + SHA1_K1);
        RND1_2(job[0].c0.wbase_16_40[5], job[0].c0.wbase_16_40[5]);
        RND1_2(job[0].c0.wbase_16_40[6], job[0].c0.wbase_16_40[6]);
        RND1_2((job[0].c0.wbase_16_40[7] ^ r3A) + SHA1_K1, (job[0].c0.wbase_16_40[7] ^ r3B) + SHA1_K1);
        RND1_2(job[0].c0.wbase_16_40[8], job[0].c0.wbase_16_40[8]);

        u32 wA[16], wB[16];
        wA[9]  = job[0].c0.wbase_16_40[9]  ^ r2A; wB[9]  = job[0].c0.wbase_16_40[9]  ^ r2B; RND1_2(wA[9]  + SHA1_K1, wB[9]  + SHA1_K1);
        wA[10] = job[0].c0.wbase_16_40[10] ^ r4A; wB[10] = job[0].c0.wbase_16_40[10] ^ r4B; RND1_2(wA[10] + SHA1_K1, wB[10] + SHA1_K1);
        wA[11] = job[0].c0.wbase_16_40[11];       wB[11] = job[0].c0.wbase_16_40[11];       RND1_2(wA[11] + SHA1_K1, wB[11] + SHA1_K1);
        wA[12] = job[0].c0.wbase_16_40[12];       wB[12] = job[0].c0.wbase_16_40[12];       RND1_2(wA[12] + SHA1_K1, wB[12] + SHA1_K1);
        wA[13] = job[0].c0.wbase_16_40[13] ^ r5A; wB[13] = job[0].c0.wbase_16_40[13] ^ r5B; RND1_2(wA[13] + SHA1_K1, wB[13] + SHA1_K1);
        wA[14] = job[0].c0.wbase_16_40[14];       wB[14] = job[0].c0.wbase_16_40[14];       RND1_2(wA[14] + SHA1_K1, wB[14] + SHA1_K1);
        wA[15] = lop3_xor3(job[0].c0.wbase_16_40[15], r2A, r4A);
        wB[15] = lop3_xor3(job[0].c0.wbase_16_40[15], r2B, r4B); RND1_2(wA[15] + SHA1_K1, wB[15] + SHA1_K1);
        wA[0]  = job[0].c0.wbase_16_40[16] ^ r6A; wB[0]  = job[0].c0.wbase_16_40[16] ^ r6B; RND1_2(wA[0]  + SHA1_K1, wB[0]  + SHA1_K1);
        wA[1]  = lop3_xor3(job[0].c0.wbase_16_40[17], r2A, r3A);
        wB[1]  = lop3_xor3(job[0].c0.wbase_16_40[17], r2B, r3B); RND1_2(wA[1]  + SHA1_K1, wB[1]  + SHA1_K1);
        wA[2]  = job[0].c0.wbase_16_40[18];       wB[2]  = job[0].c0.wbase_16_40[18];       RND1_2(wA[2]  + SHA1_K1, wB[2]  + SHA1_K1);
        wA[3]  = job[0].c0.wbase_16_40[19] ^ r7A; wB[3]  = job[0].c0.wbase_16_40[19] ^ r7B; RND1_2(wA[3]  + SHA1_K1, wB[3]  + SHA1_K1);
        wA[4]  = job[0].c0.wbase_16_40[20] ^ r4A; wB[4]  = job[0].c0.wbase_16_40[20] ^ r4B; RND1_2(wA[4]  + SHA1_K1, wB[4]  + SHA1_K1);
        wA[5]  = lop3_xor3(job[0].c0.wbase_16_40[21], r4A, r6A);
        wB[5]  = lop3_xor3(job[0].c0.wbase_16_40[21], r4B, r6B); RND1_2(wA[5]  + SHA1_K1, wB[5]  + SHA1_K1);
        wA[6]  = job[0].c0.wbase_16_40[22] ^ r8A; wB[6]  = job[0].c0.wbase_16_40[22] ^ r8B; RND1_2(wA[6]  + SHA1_K1, wB[6]  + SHA1_K1);
        wA[7]  = job[0].c0.wbase_16_40[23] ^ r4A; wB[7]  = job[0].c0.wbase_16_40[23] ^ r4B; RND1_2(wA[7]  + SHA1_K1, wB[7]  + SHA1_K1);
        wA[8]  = job[0].c0.wbase_16_40[24];       wB[8]  = job[0].c0.wbase_16_40[24];       RND2_2(wA[8]  + SHA1_K2, wB[8]  + SHA1_K2);

        [ForceUnroll]
        for (int i = 41; i < 60; i++) {
            u32 wiA = EXPAND_W(wA, i);
            u32 wiB = EXPAND_W(wB, i);
            RND2_2(wiA + SHA1_K2, wiB + SHA1_K2);
        }

        [ForceUnroll]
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