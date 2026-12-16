#ifndef GPG_FILTER_SHA1_PRECOMP_HPP_
#define GPG_FILTER_SHA1_PRECOMP_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

// Maximum supported SHA-1 chunks (RSA-4096 is 9 chunks = 576 bytes; 11 covers up to 704 bytes
// while keeping kernel parameter struct well below CUDA's 4096-byte parameter limit).
static constexpr uint32_t MAX_SHA1_CHUNKS = 11;
static constexpr uint32_t MAX_EXTRA_CHUNKS = MAX_SHA1_CHUNKS - 1;

// CPU-precomputed data for Chunk 0 (where only W[1] = timestamp varies per thread).
// Size: 81 * 4 = 324 bytes.
struct Sha1Chunk0Precomp {
    // Rounds 0..5 constant-folded precomputation (W[0], W[2..5] are constant across all timestamps):
    //   Round 1: a2 = r1_base + t
    //   Round 2: a3 = rotl32(a2, 5) + r2_base
    //   Round 3: a4 = rotl32(a3, 5) + Ch(a2, c3, d3) + r3_ek;  c4 = rotl32(a2, 30)
    //   Round 4: a5 = rotl32(a4, 5) + Ch(a3, c4, c3) + r4_ek;  c5 = rotl32(a3, 30)
    //   Round 5: a6 = rotl32(a5, 5) + Ch(a4, c5, c4) + r5_ek;  c6 = rotl32(a4, 30)
    uint32_t r1_base;
    uint32_t r2_base;
    uint32_t c3;
    uint32_t d3;
    uint32_t r3_ek;
    uint32_t r4_ek;
    uint32_t r5_ek;
    // W[6..15] + K0 (0x5A827999) pre-added
    uint32_t wk_6_15[10];
    // For i = 16..79 (indexed by i - 16):
    //   - i in {16,18,19,21,22,24,27,28,30,34,40,42,46,54,66,70,78} (zero dependence on W[1]):
    //     Wbase[i] + K[i] pre-added
    //   - all other i in 16..79: raw Wbase[i] (computed with W[1] = 0)
    uint32_t wbase_16_79[64];
};

// CPU-precomputed W[i] + K[i] for a constant extra chunk (Chunk 1..N-1).
// Size: 80 * 4 = 320 bytes.
struct Sha1ExtraChunk {
    uint32_t wk[80];
};

// Full precomputed key job sent by value to the fused CUDA kernel.
struct Sha1KeyPrecomp {
    uint32_t n_chunk = 0;
    Sha1Chunk0Precomp c0{};
    Sha1ExtraChunk extra[MAX_EXTRA_CHUNKS]{};
};

// Safely pads an OpenPGP v4 fingerprint packet (0x99 || len || body) into big-endian 32-bit words
// and precomputes Chunk 0 (Rounds 0..5 + GF(2) Wbase[16..79]) and all Extra Chunks (WK[0..79]).
Sha1KeyPrecomp build_sha1_precomp(const std::vector<uint8_t> &fpr_hash_packet);

// Returns exact SHA-1 padded chunk count for a given packet byte length (uses safe unsigned math).
uint32_t sha1_padded_chunk_count(size_t byte_len);

// Pure CPU execution of the exact same precomputed GF(2) algorithm (for unit testing / verification).
std::array<uint32_t, 5> sha1_eval_precomp_cpu(const Sha1KeyPrecomp &p, uint32_t timestamp);

#endif
