#ifndef _SHA1_PRECOMP_HPP_
#define _SHA1_PRECOMP_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

// Maximum supported SHA-1 chunks (RSA-4096 is 9 chunks = 576 bytes; 11 covers up to 704 bytes
// while keeping kernel parameter struct well below CUDA's 4096-byte parameter limit).
static constexpr uint32_t MAX_SHA1_CHUNKS = 11;
static constexpr uint32_t MAX_EXTRA_CHUNKS = MAX_SHA1_CHUNKS - 1;

// CPU-precomputed data for Chunk 0 (where only W[1] = timestamp varies per thread).
// Size: 44 * 4 = 176 bytes.
struct Sha1Chunk0Precomp {
    // SHA-1 state after Round 0 (which depends only on constant W[0])
    uint32_t a1, b1, c1, d1, e1;
    // W[2..15] + K0 (0x5A827999) pre-added
    uint32_t wk_2_15[14];
    // For i = 16..40 (indexed by i - 16):
    //   - i in {16, 18, 19, 21, 22, 24}: Wbase[i] + K[i] (pre-added; never needed for rolling window)
    //   - i in {17, 20, 23}: raw Wbase[i] (computed with W[1] = 0)
    //   - i in 25..40: raw Wbase[i] (used both in rounds 25..40 and to seed rolling window w[0..15])
    uint32_t wbase_16_40[25];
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
// and precomputes Chunk 0 (Round 0 + GF(2) Wbase[16..40]) and all Extra Chunks (WK[0..79]).
Sha1KeyPrecomp build_sha1_precomp(const std::vector<uint8_t> &fpr_hash_packet);

// Returns exact SHA-1 padded chunk count for a given packet byte length (uses safe unsigned math).
uint32_t sha1_padded_chunk_count(size_t byte_len);

// Pure CPU execution of the exact same precomputed GF(2) algorithm (for unit testing / verification).
std::array<uint32_t, 5> sha1_eval_precomp_cpu(const Sha1KeyPrecomp &p, uint32_t timestamp);

#endif
