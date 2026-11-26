#ifndef _PATTERN_COMPILER_HPP_
#define _PATTERN_COMPILER_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

struct PatternCompileOptions {
    bool distinct_vars = false; // If true, distinct variable letters (e.g. x, y) must match distinct hex digits
};

// Represents one atomic anchored clause over the 40-nibble (160-bit) SHA-1 fingerprint.
struct PatternClause {
    // Bitmask of allowed hex digits (bits 0..15) per nibble position 0..39. 0xFFFF = any.
    std::array<uint16_t, 40> allowed{};
    // Backreference variable id per nibble position (-1 = none). Same id => equal nibbles.
    std::array<int, 40> var_id{};
    // Pairs of positions (p, p+1) that must satisfy nib(p+1) == nib(p) + 1 (delta=+1) or -1 (delta=-1).
    struct StepConstraint {
        int pos;      // 0..38 (relates pos and pos+1)
        int delta;    // +1 for ascending, -1 for descending
    };
    std::vector<StepConstraint> steps;
    // Distinct variable pairs (rep_pos_a, rep_pos_b) when distinct_vars is enabled.
    std::vector<std::pair<int, int>> neq_pairs;
    // Bitmask of words h0..h4 touched by this clause.
    uint8_t touched_words = 0;
};

struct CompiledPattern {
    std::string raw_input;
    std::vector<PatternClause> clauses;

    // Generated CUDA device functions:
    //   __device__ __forceinline__ bool check_h4(u32 h4)
    //   __device__ __forceinline__ bool check_full(u32 h0, u32 h1, u32 h2, u32 h3, u32 h4)
    std::string cuda_match_functions;

    // True when every clause has a non-trivial h4-only necessary condition,
    // allowing the fused SHA-1 kernel to skip Rounds 76..79 via warp __all_sync pruning!
    bool can_early_exit_r75 = false;

    // Estimated probability of a random 160-bit fingerprint matching this pattern.
    double estimated_hit_probability = 0.0;
    double estimated_difficulty_bits = 0.0;

    // Reference CPU evaluator for testing & post-match verification.
    bool matches_cpu(const std::array<uint32_t, 5> &h) const;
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

// Generates the complete fused NVRTC CUDA kernel source specialized for `n_chunk` and `compiled`.
// Features:
//   - Zero global memory h[0..4] traffic (100% register-resident)
//   - 2-way ILP per thread (feeds Ampere sm_86 & Blackwell sm_120 dual/unified INT32 pipes)
//   - Precomputed Chunk 0 Round 0 + GF(2) Wbase[16..40] + constant extra-chunk WK[0..79]
//   - Inline PTX LOP3.B32 & funnel-shift SHF for SHA-1 rounds & message schedule
//   - Automatic Round-75 Early-Exit with warp __all_sync pruning when can_early_exit_r75 == true
//   - SWAR 32-bit bitwise pattern matching + atomic match ring buffer (no data race)
std::string generate_fused_cuda_kernel(uint32_t n_chunk, const CompiledPattern &compiled);

#endif
