#ifndef _PATTERN_COMPILER_HPP_
#define _PATTERN_COMPILER_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

// GPU kernel dialect / backend kind. The pattern frontend, probability estimation and CPU
// evaluator are shared; only the emitted kernel source differs.
enum class GpuBackendKind {
    Cuda,
    Metal,
    OpenCl,
    Hip,    // AMD ROCm/HIP: CUDA-shaped kernel without PTX, wave-wide __all() pruning
    Vulkan, // GLSL 4.50 compute: std430 buffers + push constants, pure 32-bit grid-stride loop
};

// "cuda" / "metal" / "opencl" / "hip" / "vulkan"
const char *gpu_backend_name(GpuBackendKind backend);
// Accepts the canonical names plus the aliases "rocm" (hip), "cl" (opencl) and "vk" (vulkan).
GpuBackendKind gpu_backend_from_name(const std::string &name); // throws std::runtime_error

// Compile-time kernel ablation macros (override via CXXFLAGS="-D..." for A/B benchmarks):
//   GPG_CUDA_USE_LOP3        : 1 (default) = inline PTX lop3.b32; 0 = portable boolean logic
//   GPG_CUDA_USE_FUNNEL      : 1 (default) = __funnelshift_l; 0 = bit shifts
//   GPG_UNROLL_EXTRA_CHUNKS  : 1 (default) = #pragma unroll extra SHA-1 chunks; 0 = #pragma unroll 1
//   GPG_EARLY_EXIT_MODE      : 0 (default) = auto (warp ballot ON except cv25519)
//                              1 = forced warp ballot ON for all eligible SHA-1 suffix patterns
//                              2 = forced OFF (always run all 80 SHA-1 rounds)
//                              3 = per-thread branch (`if (!(passA || passB)) continue;`)
#ifndef GPG_CUDA_USE_LOP3
#define GPG_CUDA_USE_LOP3 1
#endif
#ifndef GPG_CUDA_USE_FUNNEL
#define GPG_CUDA_USE_FUNNEL 1
#endif
#ifndef GPG_UNROLL_EXTRA_CHUNKS
#define GPG_UNROLL_EXTRA_CHUNKS 1
#endif
#ifndef GPG_EARLY_EXIT_MODE
#define GPG_EARLY_EXIT_MODE 0
#endif
static_assert(GPG_EARLY_EXIT_MODE >= 0 && GPG_EARLY_EXIT_MODE <= 3,
              "GPG_EARLY_EXIT_MODE must be 0 (auto), 1 (on), 2 (off), or 3 (thread)");

struct PatternCompileOptions {
    bool distinct_vars = false; // If true, distinct variable letters (e.g. x, y) must match distinct hex digits
    bool sha256 = false;        // If true, patterns target the 64-nibble (256-bit) OpenPGP v5/v6 SHA-256 fingerprint
    bool early_exit_r75 = true; // Algorithm-level hint used when GPG_EARLY_EXIT_MODE == 0 (auto)
};

// Represents one atomic anchored clause over the 40-nibble (160-bit) SHA-1 v4 or
// 64-nibble (256-bit) SHA-256 v5/v6 fingerprint. Only nibbles 0..39 are used in v4 mode.
struct PatternClause {
    // Bitmask of allowed hex digits (bits 0..15) per nibble position 0..63. 0xFFFF = any.
    std::array<uint16_t, 64> allowed{};
    // Backreference variable id per nibble position (-1 = none). Same id => equal nibbles.
    std::array<int, 64> var_id{};
    // Pairs of positions (p, p+1) that must satisfy nib(p+1) == nib(p) + 1 (delta=+1) or -1 (delta=-1).
    struct StepConstraint {
        int pos;      // 0..n_nibbles-2 (relates pos and pos+1)
        int delta;    // +1 for ascending, -1 for descending
    };
    std::vector<StepConstraint> steps;
    // Distinct variable pairs (rep_pos_a, rep_pos_b) when distinct_vars is enabled.
    std::vector<std::pair<int, int>> neq_pairs;
    // Bitmask of words h0..h7 touched by this clause (only h0..h4 in v4 mode).
    uint8_t touched_words = 0;
};

struct CompiledPattern {
    std::string raw_input;
    bool sha256 = false; // false => 40-nibble SHA-1 (v4), true => 64-nibble SHA-256 (v5 LibrePGP / v6 RFC 9580)
    std::vector<PatternClause> clauses;

    // Generated CUDA-dialect device functions (kept for backwards compatibility; the canonical
    // entry point is generate_match_functions(backend, compiled)):
    //   v4: __device__ __forceinline__ bool check_h4(u32 h4)
    //       __device__ __forceinline__ bool check_full(u32 h0, u32 h1, u32 h2, u32 h3, u32 h4)
    //   v5/v6: __device__ __forceinline__ bool check_full(u32 h0, ..., u32 h7)
    std::string cuda_match_functions;

    // True when every clause has a non-trivial h4-only necessary condition,
    // allowing the fused SHA-1 kernel to skip Rounds 76..79 via warp __all_sync pruning!
    // Always false for SHA-256 (v5/v6) patterns: SHA-256 has no Round-75 equivalent.
    bool can_early_exit_r75 = false;

    // Estimated probability of a random fingerprint matching this pattern
    // (160-bit for v4 SHA-1, 256-bit for v5/v6 SHA-256).
    double estimated_hit_probability = 0.0;
    double estimated_difficulty_bits = 0.0;

    // Reference CPU evaluator for testing & post-match verification.
    // h must point to 5 big-endian words for v4 or 8 big-endian words for v5/v6;
    // the width is implied by `sha256`.
    bool matches_cpu(const uint32_t *h) const;
    // Convenience overload for v4 (40-nibble) fingerprints.
    bool matches_cpu(const std::array<uint32_t, 5> &h) const { return matches_cpu(h.data()); }
};

// Parses the extended Pattern DSL (100% backward-compatible with original syntax):
//   - Alternatives separated by '|'
//   - Anchors: default suffix ('pat' == 'pat$'), prefix ('^pat'), exact ('^pat$'),
//              both ('^pre*suf$'), substring ('*pat*')
//   - Hex literals: 0-9, a-f, A-F
//   - Anonymous wildcard: '.' or '?' (no backreference)
//   - Character classes: [0-9], [a-f], [02468], [^0-9]
//   - Backreference variables: g-z / G-Z
//   - Nested groups & repeat: ((ab){2}c){2}
//   - Macros: @asc(N), @desc(N), @pal(N)
CompiledPattern compile_pattern_spec(const std::string &input,
                                     const PatternCompileOptions &opts = {});

// Loads and joins patterns from a file (one pattern per line, '#' comments and blank lines ignored).
std::string load_pattern_file(const std::string &path);

// Maximum SHA-256 fingerprint preimage size. 48 blocks (3072 bytes) covers the largest
// OpenPGP PQC subkey preimages (ML-DSA-87 is ~42 blocks) while keeping the by-value
// CUDA/HIP kernel argument below the 4 KiB parameter limit.
inline constexpr uint32_t kMaxSha256Blocks = 48;

// Padded SHA-256 search job for one fingerprint preimage (by-value kernel argument).
// Layout matches `KernelJobArgs` in the generated CUDA source exactly (4 + 48*64 bytes).
//   n_blocks: 1..kMaxSha256Blocks padded message blocks. Existing v6 preimages use 1 and
//             LibrePGP v5 uses 2; the loop exists for future PQC subkeys.
//   w[b][i]:  big-endian words of padded message block b; unused blocks stay zero.
// Block 0 holds the preimage with the creation-time bytes at offsets 6..9 zeroed, so the
// kernel can OR each candidate timestamp into W1 (ts >> 16) and W2 (ts << 16).
struct Sha256SearchJob {
    uint32_t n_blocks = 0;
    uint32_t w[kMaxSha256Blocks][16] = {};
};

// Builds the padded SHA-256 search job for a fingerprint preimage.
// `packet` must be the exact preimage bytes, 10..3063 bytes long (1..48 padded blocks):
// 47 bytes for RFC 9580 v6 (0x9B || 4-octet length || 42-byte key packet), LibrePGP v5
// public-key preimages such as 78/81 bytes for Ed448/X448 keys, or a future PQC subkey
// preimage. The creation-time bytes at offsets 6..9 are zeroed (the kernel ORs in the
// candidate time); standard SHA-256 padding (0x80 then the 64-bit big-endian bit length)
// closes the last block. Any other length throws std::runtime_error.
Sha256SearchJob build_sha256_search_block(const std::vector<uint8_t> &packet);

// Emits the SWAR pattern predicates (check_h4 / check_full) in the requested kernel dialect:
//   CUDA  : __device__ __forceinline__
//   HIP   : __device__ __forceinline__ (same GNU-style qualifiers as CUDA)
//   Metal : static inline (MSL, uses metal_stdlib / `using namespace metal;` at kernel scope)
//   OpenCL: static inline (OpenCL C, C99 linkage rules)
//   Vulkan: plain functions (GLSL 4.50 has no linkage qualifiers and no (void) casts)
std::string generate_match_functions(GpuBackendKind backend, const CompiledPattern &compiled);

// Generates the complete fused kernel source specialized for `n_chunk` and `compiled` in the
// requested dialect. The algorithm, SWAR predicates and 2-way ILP structure are identical; only
// the backend primitives differ.
//
// For v4 SHA-1 patterns (compiled.sha256 == false) `n_chunk` must be 1..11.
// For SHA-256 patterns (compiled.sha256 == true) `n_chunk` must be 1..kMaxSha256Blocks; the
// emitted source is identical for all values (the kernel compresses `job.n_blocks` blocks at
// run time), so any value is a safe kernel-cache key. The kernel is `sha256_vanity_fused` and
// writes no digest: the final 8 words are compared in registers.
// Features:
//   - Zero global memory fingerprint traffic (all words stay register-resident)
//   - 2-way ILP per thread (feeds Ampere sm_86 & Blackwell sm_120 dual/unified INT32 pipes)
//   - Precomputed Chunk 0 Round 0 + GF(2) Wbase[16..40] + constant extra-chunk WK[0..79]
//   - CUDA: inline PTX LOP3.B32 & funnel-shift SHF; Metal: MSL rotate() + boolean logic
//   - HIP: no PTX; plain shift/bitwise forms that clang lowers to v_lshlrev_b32/v_alignbit_b32
//     and v_lop3_32, with `loop_end` rounded to 128 so wave32 and wave64 stay converged
//   - Automatic Round-75 Early-Exit with warp __all_sync / __all / simd_all pruning when
//     can_early_exit_r75 == true
//   - SHA-256: 1..kMaxSha256Blocks padded blocks with chaining state carried across them,
//     static 64 rounds per block, candidate timestamp split across W1/W2 of block 0
//   - SWAR 32-bit bitwise pattern matching + atomic match ring buffer (no data race)
//   - Vulkan: GLSL 4.50 (`#version 450`), std430 storage buffers + 8-byte push constants,
//     `layout(local_size_x_id = 0)` specialization constant for the workgroup size, flat
//     `u32 w[768]` SHA-256 padding, and a pure 32-bit overflow-guarded grid-stride loop
//     (no GL_EXT_shader_explicit_arithmetic_types_int64 dependency)
std::string generate_fused_kernel(GpuBackendKind backend, uint32_t n_chunk,
                                  const CompiledPattern &compiled,
                                  bool vulkan_subgroup = false);

// Backwards-compatible CUDA-only entry point.
std::string generate_fused_cuda_kernel(uint32_t n_chunk, const CompiledPattern &compiled);

#endif
