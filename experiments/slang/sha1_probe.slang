// Slang code-generation probe for the fused SHA-1 search kernel.
//
// This is NOT a production kernel and NOT a functional rewrite: the candidate math is a
// reduced/dummy version, and the pattern check is fixed. The point is to verify that Slang can
// express the production kernel's shape:
//   - 2-way ILP (two timestamps per thread)
//   - 80 SHA-1 rounds with the same rotate/Ch/xor3/Maj operations
//   - target-specific wave-wide all() for the Round-75 early exit
//   - a grid-stride loop and atomic match ring
//
// Compile (Slang v2026.23.1):
//   slangc sha1_probe.slang -target cuda   -entry main -stage compute -o sha1_probe.cu
//   slangc sha1_probe.slang -target spirv-asm -entry main -stage compute -o sha1_probe.spvasm
//   slangc sha1_probe.slang -target metal  -entry main -stage compute -o sha1_probe.metal
//
// Observed with target-specific intrinsics + [ForceUnroll]: 0 __ballot_sync in CUDA, one
// __all_sync / OpGroupNonUniformAll / simd_all, fully unrolled 80 rounds. Using the portable
// WaveActiveAnyTrue instead injects active-mask ballots; see docs/slang-rewrite-feasibility.md.

RWStructuredBuffer<uint> gOut;

uint rotl(uint x, uint n) { return (x << n) | (x >> (32 - n)); }
uint ch(uint x, uint y, uint z) { return (x & y) ^ (~x & z); }
uint maj(uint x, uint y, uint z) { return (x & y) ^ (x & z) ^ (y & z); }

// Target-specific subgroup-wide all(). The CUDA/Metal/SPIR-V branches are compiled away for the
// other targets; this avoids Slang's portable wave-intrinsic active-mask tracking.
bool warpAll(bool v)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__all_sync(0xffffffffu, $0)";
    case metal:
        __intrinsic_asm "simd_all($0)";
    case spirv:
        return WaveActiveAllTrue(v);
    default:
        return v;
    }
}

void record(uint off)
{
    uint slot;
    InterlockedAdd(gOut[0], 1, slot);
    if (slot < 64) gOut[1 + slot] = off;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID, uniform uint baseTime, uniform uint totalOffsets)
{
    uint stride = 256;
    uint offA = tid.x * 2;
    uint step = stride * 2;
    for (; offA < totalOffsets; offA += step)
    {
        uint offB = offA + 1;
        bool hasB = offB < totalOffsets;
        uint wA[16], wB[16];
        wA[0] = offA; wB[0] = offB;
        for (uint j = 1; j < 16; j++) { wA[j] = j * 0x9e3779b9u; wB[j] = wA[j]; }

        uint aA = 0x67452301u, bA = 0xefcdab89u, cA = 0x98badcfeu, dA = 0x10325476u, eA = 0xc3d2e1f0u;
        uint aB = aA, bB = bA, cB = cA, dB = dA, eB = eA;
        [ForceUnroll]
        for (uint i = 0; i < 80; i++)
        {
            uint fA, kA, fB, kB;
            if (i < 20) { fA = ch(bA, cA, dA); fB = ch(bB, cB, dB); kA = kB = 0x5a827999u; }
            else if (i < 40) { fA = bA ^ cA ^ dA; fB = bB ^ cB ^ dB; kA = kB = 0x6ed9eba1u; }
            else if (i < 60) { fA = maj(bA, cA, dA); fB = maj(bB, cB, dB); kA = kB = 0x8f1bbcdcu; }
            else { fA = bA ^ cA ^ dA; fB = bB ^ cB ^ dB; kA = kB = 0xca62c1d6u; }
            if (i >= 16)
            {
                wA[i & 15] = rotl(wA[(i + 13) & 15] ^ wA[(i + 8) & 15] ^ wA[(i + 2) & 15] ^ wA[i & 15], 1);
                wB[i & 15] = rotl(wB[(i + 13) & 15] ^ wB[(i + 8) & 15] ^ wB[(i + 2) & 15] ^ wB[i & 15], 1);
            }
            uint tA = rotl(aA, 5) + fA + eA + kA + wA[i & 15];
            uint tB = rotl(aB, 5) + fB + eB + kB + wB[i & 15];
            eA = dA; dA = cA; cA = rotl(bA, 30); bA = aA; aA = tA;
            eB = dB; dB = cB; cB = rotl(bB, 30); bB = aB; aB = tB;
        }

        bool passA = (eA & 0xffffu) == 0xbeefu;
        bool passB = hasB && (eB & 0xffffu) == 0xbeefu;
        if (warpAll(!(passA || passB))) continue;
        if (passA) record(offA);
        if (passB) record(offB);
    }
}