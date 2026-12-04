# Slang Experiments (Feasibility / Codegen Probes)

**Status:** research prototype only. This directory does **not** contain a Slang backend, a
build integration, or a functional rewrite of the search tool. It preserves the probes and the
evidence gathered while evaluating Slang as a future single-source kernel language.

The decision document is [`docs/slang-rewrite-feasibility.md`](../../docs/slang-rewrite-feasibility.md).

## Contents

| File | Purpose |
|---|---|
| `sha1_probe.slang` | SHA-1-shaped 2-way ILP probe with target-specific `warpAll` for CUDA/Metal/SPIR-V |
| `inline_ptx_probe.slang` | Verifies `lop3.b32` + `__funnelshift_l` survive Slang's CUDA target |
| `compile_probe.sh` | Compiles both probes to CUDA source, SPIR-V assembly, and Metal source |
| `ab/` | Runnable ed25519 Vulkan A/B: Slang vs production GLSL vs manually expanded GLSL |
| `ab/controls.sh` | `[ForceUnroll]` / `-O0` / via-GLSL controls; isolates the unroll factor |
| `ab/baseline_ed25519.glsl` | Pinned pre-unroll GLSL baseline (commit 2e5731f); keeps manual_unroll.py runnable after master's explicit-round change |
| `ab/fullhash.sh` | Generates a temporary all-hash-match variant and checks 1M/1M grid coverage |

## What the probes showed (Slang v2026.23.1)

- With `[ForceUnroll]` + `__target_switch` intrinsics, the 2-way/80-round probe generated:
  **0 `__ballot_sync`**, one `__all_sync` (CUDA), one `OpGroupNonUniformAll` (SPIR-V), one
  `simd_all` (Metal), and a fully unrolled kernel.
- Using the portable `WaveActiveAnyTrue` instead injected **14 `__ballot_sync`** into CUDA
  control flow; do not use portable wave intrinsics in the hot loop.
- `inline_ptx_probe.slang` generated the expected `asm("lop3.b32 ... 0xca")` and
  `__funnelshift_l` calls in CUDA source, so the hand-written CUDA hot-path is expressible.
- Slang target list: CUDA, Vulkan/SPIR-V, Metal, CPU, D3D12/11, WebGPU. **No HIP/ROCm and no
  OpenCL target**; `slang-rhi` also has no HIP/OpenCL backend.

## Local Vulkan A/B

`ab/` contains the runnable ed25519 comparison on MoltenVK (M4 Pro): old production GLSL
~0.70 GH/s, manually expanded GLSL ~3.6–3.9 GH/s, Slang ~3.8–3.9 GH/s. Slang is marginally ahead
of the manual control and gives a higher floor; manual expansion remains the regression guard.
`ab/controls.sh` removes `[ForceUnroll]` and drops Slang to ~0.75 GH/s; `-O0` still reaches
~3.8 GH/s when the attribute is present. `ab/fullhash.sh` checks the 1M/1M grid coverage with a
generated all-match variant. See [`ab/README.md`](ab/README.md).

## Run

```bash
# Requires a Slang binary release; v2026.23.1 was used.
export SLANGC=/path/to/slangc
./experiments/slang/compile_probe.sh /tmp/gpg-slang-probe
```

The script only emits source/assembly. It does not build the tool, run a GPU, or modify any
production file.

## What is missing

- The Vulkan A/B is local-only (MoltenVK); no native AMD/NVIDIA Vulkan, CUDA or Metal runtime A/B.
- No production Slang backend/runner in `src/backends/`.
- No pattern-specific SWAR code generation, no `fast_25519`/keygen integration, no host-side
  reflection/binding implementation.
- No AMD HIP path; a Slang-based AMD path would have to be Vulkan, not HIP.