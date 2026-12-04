# Vulkan Subgroup Early-Exit (Experimental)

**Status:** experimental and **default-off** until native AMD/NVIDIA Vulkan hardware has been
measured. Enable it explicitly with `GPG_VULKAN_SUBGROUP=1`. This is an optimization of the
existing hand-written GLSL emitter — it is **not** the Slang rewrite.

## Why

The Vulkan dialect historically ran all 80 SHA-1 rounds because GLSL 4.50 had no portable
warp-wide ballot. Vulkan 1.1 exposes subgroup vote operations; when the device reports both
`VK_SUBGROUP_FEATURE_BASIC_BIT` and `VK_SUBGROUP_FEATURE_VOTE_BIT`, the Round-75 `h4` gate can
skip rounds 76–79 for a whole subgroup.

`subgroupAll` belongs to `GL_KHR_shader_subgroup_vote`, **not**
`GL_KHR_shader_subgroup_ballot`. The latter does not provide `subgroupAll` and fails to compile.

## Implementation

- `generate_fused_kernel(..., bool vulkan_subgroup = false)` grows an opt-in fourth argument;
  the Vulkan runner enables it only when `GPG_VULKAN_SUBGROUP=1` **and** the device reports
  `BASIC|VOTE` in `VkPhysicalDeviceSubgroupProperties`. Unset/0 keeps the full 80 rounds.
- The Vulkan prologue emits `#extension GL_KHR_shader_subgroup_vote : require` and
  `bool warp_all(bool cond) { return subgroupAll(cond); }` only when enabled.
- The Vulkan loop rounds `loop_end` up to a multiple of 64 (32 lanes × 2 ILP) and masks tail
  lanes with `hasA = offA < total_offsets`, so every subgroup stays converged for `subgroupAll`.
- The early-exit skip path advances `offA += step` before `continue`. The Vulkan loop keeps its
  increment in the body; a bare `continue` would otherwise loop forever.
- Runtime query requires `BASIC|VOTE`; if the shader fails to compile anyway, the runner falls
  back to the portable full-80-round kernel instead of failing the backend.
- `GPG_VULKAN_SUBGROUP=0|1` is the explicit opt-in/ablation switch; default is off.
  `--dump-kernel` honors it.
- The startup summary now reports the effective policy: Vulkan says
  `OFF (subgroup opt-in)` unless the env switch is set, OpenCL says `OFF (no ballot)`.
- Tests: `vk_ed25519_subgroup_r75` compiles the subgroup GLSL to SPIR-V, executes it through the
  CPU shim with a one-lane `subgroupAll` model, and checks a `*bee*` negative case.
  `tests/mock/vulkan/vulkan.h` gained the minimal subgroup query stubs.

## Measured A/B (MoltenVK, Apple M4 Pro, 11 s/run)

Same arguments for every run:
`--backend vulkan -a <ALGO> -b 4102444800 -t 200000000 -n 0 -w 256 deadbeefdeadbeef /tmp/vkout`

| Algorithm | subgroup=0 median | subgroup=1 median | Δ median | Early-exit eligible |
|---|---:|---:|---:|---|
| `ed25519` (1 SHA-1 chunk) | 690.14 MH/s | 735.97 MH/s | **+6.64%** | yes |
| `cv25519` (2 chunks) | 632.65 MH/s | 634.52 MH/s | +0.29% (noise) | no |
| `rsa2048` (5 chunks) | 444.51 MH/s | 450.32 MH/s | +1.31% (≈1σ) | yes |

ed25519 used interleaved ABBA `0,1,1,0,0,1`; all three pairs were positive (+6.64%, +7.86%,
+8.50%). Run-to-run spread was 1.8–2.4% for ed25519/cv25519 and up to 4.5% for rsa2048.

Compiled SPIR-V size (runtime log): ed25519 `65,784 → 70,676 B` (+4,892 B), rsa2048
`83,320 → 86,784 B` (+3,464 B), cv25519 `74,652 → 74,720 B` (+68 B). The +68 B is consistent
with no early-exit block being injected for cv25519.

## Caveats

- MoltenVK translates SPIR-V to Metal and emulates subgroup operations over Metal SIMD groups.
  Absolute throughput and the size of the win are properties of that translation stack, not of
  native AMD GCN/RDNA or NVIDIA Vulkan.
- No native AMD/NVIDIA GPU was available. The +6.64% is evidence that the optimization is
  correct and non-negative on a converged subgroup implementation; it is not a portable
  performance promise.
- The A/B was taken before the final `BASIC|VOTE` tightening. MoltenVK reports both bits, so the
  executed path is the same.
- No thermal/clock control on the passively cooled M4 Pro; only same-session interleaved
  comparisons are meaningful.

## Native-GPU test plan

1. Build on the target host with its native Vulkan loader and headers:
   `make -j BACKEND=vulkan`.
2. Verify `subgroupSupportedOperations` includes `VOTE` (e.g. `vulkaninfo`).
3. Run at least three interleaved A/B pairs for `ed25519` and `cv25519`, 10–15 s each:
   `GPG_VULKAN_SUBGROUP=0|1 ./gpg-fingerprint-filter-gpu --backend vulkan -a ed25519 -b 4102444800 -t 200000000 -n 0 -w 256 deadbeefdeadbeef /tmp/vkout`
4. Repeat for `rsa2048` if RSA is a target workload; expect a smaller win.
5. Run `make check` and one end-to-end key generation in both modes.
6. Acceptance: ed25519 ≥ baseline on the same GPU; cv25519 within run-to-run noise; no hangs;
   SPIR-V compiles; a VOTE-less device falls back to the full 80 rounds.

Engineering validation recommendation (not a user redline): native AMD RDNA and one NVIDIA
Vulkan GPU both show no regression on cv25519 and a positive ed25519 result outside variance; at
least one device exercises the compile-failure fallback or the VOTE-less path.

## Not included

- **4-way ILP**: study only; see [`cuda-4way-ilp-ablation.md`](cuda-4way-ilp-ablation.md).
  The standalone 4-way kernel compiles with 0 spills but needs 95/95/92 registers
  (sm_75/sm_86/sm_120) vs 40/40/56 for 2-way; inferred occupancy drops to 21 resident warps.
  Needs a real Blackwell/Ada A/B before touching the production kernel.
- **Slang rewrite**: separate branch `exp/slang-rewrite`; codegen/feasibility only, no native
  runtime benchmark yet.
