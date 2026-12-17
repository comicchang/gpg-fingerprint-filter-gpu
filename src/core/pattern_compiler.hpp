#ifndef GPG_FILTER_PATTERN_COMPILER_HPP_
#define GPG_FILTER_PATTERN_COMPILER_HPP_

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
    Vulkan, // GLSL 4.50 compute: std430 buffers + push constants, pure 32-bit grid-stride loop
    Slang,  // Unified Slang compute shader (__target_switch CUDA PTX / SPIR-V / Metal + [ForceUnroll])
};

// "cuda" / "metal" / "vulkan" / "slang"
const char *gpu_backend_name(GpuBackendKind backend);
// Accepts the canonical names plus the alias "vk" (vulkan).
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
    bool sha256 = false;        // If true, patterns target a 256-bit SHA-256 fingerprint (OpenPGP v5/v6 or OpenSSH)
    bool early_exit_r75 = true; // Algorithm-level hint used when GPG_EARLY_EXIT_MODE == 0 (auto)
    bool base64 = false;        // If true, patterns target OpenSSH SHA256:<43-char Base64> (implies sha256=true)
    bool ignore_case = false;   // Fold ASCII A-Z / a-z in Base64 mode (--ssh-ignore-case)
    bool ssh_rsa_mode = false;  // Preimage variable is 4-byte odd RSA exponent e = base - 2*off at bytes 15..18
};

// Valid bitmask for the 43rd OpenSSH Base64 character (index 42: low 2 bits of the sextet are 0,
// leaving 16 reachable characters `AEIMQUYcgkosw048`).
inline constexpr uint64_t kSshBase64Pos42ValidMask = 0x1111111111111111ULL;

// One anchored clause over the 43-character unpadded RFC 4648 Base64 SHA-256 fingerprint
// (`SHA256:<43 chars>`, indices 0..25='A'..'Z', 26..51='a'..'z', 52..61='0'..'9', 62='+', 63='/').
struct Base64PatternClause {
    std::array<uint64_t, 43> allowed{};
    std::array<uint32_t, 8> word_mask{};
    std::array<uint32_t, 8> word_val{};
    std::vector<int> class_positions;
    bool h7_has_guard = false;
    bool h7_exact_only = false;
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
    // Precomputed fast-path SWAR filter on the trailing word (h4 for v4, h7 for v5/v6) for CPU early exit.
    uint32_t last_word_mask = 0;
    uint32_t last_word_val = 0;
    bool last_word_exact_only = false;
};

struct CompiledPattern {
    std::string raw_input;
    bool sha256 = false;       // false => 40-nibble SHA-1 (v4), true => 256-bit SHA-256 (v5/v6 or OpenSSH)
    bool base64 = false;       // false => 40/64-char Hex (OpenPGP), true => 43-char Base64 (OpenSSH SHA256:...)
    bool ignore_case = false;  // Base64 ASCII letter case-folding
    bool ssh_rsa_mode = false; // Preimage variable is 4-byte odd RSA exponent e = base - 2*off at bytes 15..18
    std::vector<PatternClause> clauses;
    std::vector<Base64PatternClause> b64_clauses;

    size_t clause_count() const noexcept { return base64 ? b64_clauses.size() : clauses.size(); }

    // Generated CUDA-dialect device functions (kept for backwards compatibility; the canonical
    // entry point is generate_match_functions(backend, compiled)):
    //   v4   : __device__ __forceinline__ bool check_h4(u32 h4)
    //          __device__ __forceinline__ bool check_full(u32 h0, u32 h1, u32 h2, u32 h3, u32 h4)
    //   SHA256: __device__ __forceinline__ bool check_h7(u32 h7)
    //           __device__ __forceinline__ bool check_full(u32 h0, ..., u32 h7)
    std::string cuda_match_functions;

    // True when every clause has a non-trivial last-word-only necessary condition,
    // allowing the fused kernel to skip trailing rounds via warp/SIMD-group ballot pruning:
    //   can_early_exit_r75: SHA-1 Round-75 h4 early exit (skips rounds 76..79)
    //   can_early_exit_r60: SHA-256 Round-60 h7 early exit (skips t2_60 and rounds 61..63)
    bool can_early_exit_r75 = false;
    bool can_early_exit_r60 = false;

    // Estimated probability of a random fingerprint matching this pattern
    // (160-bit for v4 SHA-1, 256-bit for v5/v6/OpenSSH SHA-256).
    double estimated_hit_probability = 0.0;
    double estimated_difficulty_bits = 0.0;

    // Fast trailing-word necessary condition (check_h4 for v4, check_h7 for SHA-256 Hex & Base64)
    // used by the portable CPU backend's Round-60 early-exit path.
    bool matches_last_word_cpu(uint32_t hw) const;

    // Reference CPU evaluator for testing & post-match verification.
    // h must point to 5 big-endian words for v4 or 8 big-endian words for SHA-256 (Hex or Base64).
    bool matches_cpu(const uint32_t *h) const;
    // Convenience overload for v4 (40-nibble) fingerprints.
    bool matches_cpu(const std::array<uint32_t, 5> &h) const { return matches_cpu(h.data()); }
    // Direct string check over a 43-char Base64 (or "SHA256:<43-char>") fingerprint in Base64 mode.
    bool matches_base64(const std::string &b64_43) const;
};

// Parses the extended Pattern DSL (Hex for OpenPGP, or 43-char Base64 when opts.base64 == true):
//   - Alternatives separated by '|'
//   - Anchors: default suffix ('pat' == 'pat$'), prefix ('^pat'), exact ('^pat$'),
//              both ('^pre*suf$'), substring ('*pat*')
//   - Hex mode: literals 0-9/a-f, wildcards ./?, classes [...], backrefs g-z, groups {N}, @asc/@desc/@pal
//   - Base64 mode: literals A-Z/a-z/0-9/+// (optional "SHA256:" prefix), wildcards ./?, classes [...],
//                  groups {N}, case-folding (opts.ignore_case), and 43rd-char 4-bit boundary validation
CompiledPattern compile_pattern_spec(const std::string &input,
                                     const PatternCompileOptions &opts = {});

// Loads and joins patterns from a file (one pattern per line, '#' comments and blank lines ignored).
std::string load_pattern_file(const std::string &path);

// Maximum SHA-256 fingerprint preimage size. 48 blocks (3072 bytes) covers the largest
// OpenPGP PQC subkey preimages (ML-DSA-87 is ~42 blocks) and OpenSSH RSA-4096 (9 blocks)
// while keeping the by-value CUDA kernel argument below the 4 KiB parameter limit.
inline constexpr uint32_t kMaxSha256Blocks = 48;

// CPU-precomputed constant folding for Block 0 of SHA-256. Size: 36 * 4 = 144 bytes.
//   - OpenPGP mode (!ssh_rsa_mode): bytes 6..9 = timestamp vary across W[1] low 16 & W[2] high 16.
//   - OpenSSH RSA mode (ssh_rsa_mode): bytes 15..18 = 4-byte odd exponent e vary across W[3] low 8
//     & W[4] high 24; a1..w15 hold Rounds 0..2 state r3[0..7], wk_3_15[0..10] hold W[5..15]+K[5..15],
//     wk_3_15[11..12] hold constant W[16..17], and w_base_16_30[0..13] hold W[18..31] bases.
struct Sha256Block0Precomp {
    uint32_t a1 = 0;               // Working state `a` after Round 0 (or r3_state[0] in ssh_rsa_mode)
    uint32_t e1 = 0;               // Working state `e` after Round 0 (or r3_state[1] in ssh_rsa_mode)
    uint32_t r1_t1_base = 0;       // IV6 + Sigma1(e1) + Ch(e1, IV4, IV5) + K[1] + w0_1 (or r3_state[2])
    uint32_t r1_t2 = 0;            // Sigma0(a1) + Maj(a1, IV0, IV1) (or r3_state[3])
    uint32_t r2_t1_base = 0;       // IV5 + K[2] + w0_2 (or r3_state[4])
    uint32_t w1_base = 0;          // w0_1 low-16 zeroed (or r3_state[5])
    uint32_t w2_base = 0;          // w0_2 high-16 zeroed (or r3_state[6])
    uint32_t w15 = 0;              // W[15] (or r3_state[7])
    uint32_t wk_3_15[13] = {};     // Pre-added W[3..15]+K[3..15] (or W[5..15]+K[5..15] & W[16..17])
    uint32_t w_base_16_30[15] = {}; // Constant portion of W[16..30] (or W[18..31] in ssh_rsa_mode)
};

// Padded & precomputed SHA-256 search job for one fingerprint preimage (by-value kernel argument).
// Layout matches `KernelJobArgs` in CUDA/MSL/GLSL/Slang (4 + 144 + 256 + 48*64 = 3,476 bytes < 4 KiB):
//   n_blocks: 1..kMaxSha256Blocks padded message blocks (v6 = 1, v5 = 2, ssh-rsa = 5/7/9, PQC <= 42).
//   b0      : Constant-folded Rounds 0..2 and schedule bases for Block 0.
//   b1_wk   : Pre-expanded W[0..63] + K[0..63] for Block 1 (eliminates Block 1 schedule expansion).
//   w[b][i] : Raw padded words for OpenPGP (0..n_blocks-1); in ssh_rsa_mode, w[0] holds raw Block 0
//             and w[2 + (blk-2)*4 + (r>>4)][r&15] holds pre-expanded WK[0..63] for Blocks 2..12!
struct Sha256SearchJob {
    uint32_t n_blocks = 0;
    Sha256Block0Precomp b0{};
    uint32_t b1_wk[64] = {};
    uint32_t w[kMaxSha256Blocks][16] = {};
};

// Builds the padded & precomputed SHA-256 search job for an OpenPGP or OpenSSH RSA preimage.
Sha256SearchJob build_sha256_search_block(const std::vector<uint8_t> &packet,
                                          bool ssh_rsa_mode = false);

// Pure CPU evaluation of the precomputed SHA-256 schedule for `cand_val` (`ts` for OpenPGP, or
// 4-byte odd exponent `e` when `ssh_rsa_mode == true`).
void sha256_eval_precomp_cpu(const Sha256SearchJob &job, uint32_t cand_val, uint32_t out[8],
                             bool ssh_rsa_mode = false);

// Fast CPU SHA-256 evaluator + matcher with Round-60 `h7` early exit (skips `t2_60` and Rounds
// 61..63 whenever `pattern.can_early_exit_r60` rejects `h7_early`).
bool sha256_eval_and_match_cpu(const Sha256SearchJob &job, uint32_t cand_val,
                               const CompiledPattern &pattern);

// Emits the SWAR pattern predicates (check_h4/check_h7 + check_full) in the requested kernel dialect
// (CUDA, Metal, Vulkan GLSL 4.50, or Slang).
std::string generate_match_functions(GpuBackendKind backend, const CompiledPattern &compiled);

// Generates the complete fused kernel source specialized for `n_chunk` and `compiled` in the
// requested dialect (CUDA, Metal, Vulkan GLSL 4.50, or Slang).
// `prefer_2way_ilp` selects the lower-register 2-way ILP SHA-1 CUDA kernel (optimal on Maxwell /
// Pascal sm_50..sm_62 where 4-way ILP drops SM occupancy from 6 to 5 blocks/SM).
std::string generate_fused_kernel(GpuBackendKind backend, uint32_t n_chunk,
                                  const CompiledPattern &compiled,
                                  bool vulkan_subgroup = false,
                                  bool prefer_2way_ilp = false);

// Backwards-compatible CUDA-only entry point.
std::string generate_fused_cuda_kernel(uint32_t n_chunk, const CompiledPattern &compiled,
                                       bool prefer_2way_ilp = false);

// Compiles a generated Slang compute shader via `slangc` (`$SLANGC` or `slangc` on PATH):
//   - `compile_slang_to_spirv`: emits Vulkan 1.1 SPIR-V words (`-target spirv -entry main`).
//   - `compile_slang_to_ptx`  : emits CUDA PTX text (`-target ptx -D__SLANG_CUDA__=1`).
// Returns empty output and populates `log` if `slangc` is unavailable or compilation fails.
std::vector<uint32_t> compile_slang_to_spirv(const std::string &slang_source, std::string &log,
                                             bool subgroup = false);
std::string compile_slang_to_ptx(const std::string &slang_source, int sm_arch,
                                 std::string &log);

#endif
