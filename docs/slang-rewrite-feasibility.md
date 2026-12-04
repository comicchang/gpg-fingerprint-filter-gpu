# Slang Rewrite: Feasibility and Performance Assessment

**Status:** study/prototype on `exp/slang-rewrite`; the runnable local A/B is on
`exp/slang-vulkan-ab`. There is **no production Slang backend**; the A/B kernel is a 1:1 port
of the ed25519 Vulkan kernel. Probes and A/B sources live in
[`experiments/slang/`](../experiments/slang/). The optimization work (Vulkan subgroup
early-exit, CUDA 4-way study) is merged to master at `bec017d`; the Slang branch now includes that
master, with the A/B baseline pinned to the pre-unroll generator.

## Bottom line

| Question | Answer |
|---|---|
| Can Slang merge CUDA/ROCm/future backends? | **Partially.** CUDA + Vulkan + Metal + CPU + D3D12/WebGPU can share one source. Slang has **no HIP/ROCm and no OpenCL target**; AMD would have to use Vulkan. |
| Will Slang be faster than the hand-written kernels? | **On local MoltenVK Vulkan: yes, ~5.2× over the old GLSL path; marginally ahead of the manual-unroll control** (e.g. 3.85/3.87 vs 3.76/3.73 GH/s). The durable value is a higher floor and portability: no dependence on a compiler honoring a pragma. CUDA is not benchmarked; the hand-written CUDA kernel is already at 88–93% of the T4 INT32 issue ceiling. |
| Is it worse than hand-written? | **No.** With target-specific intrinsics it matches; portable wave intrinsics are a real regression (14 `__ballot_sync` in the probe). |

## Current tool baseline

The existing tool is already largely merged at the algorithm level: one `KernelDialect` table in
`src/core/pattern_compiler.cpp` emits five GPU dialects from a shared SHA-1/SHA-256 body. The
CUDA hot path is fused (zero intermediate VRAM), uses GF(2) precomputed schedules, 2-way ILP,
inline PTX `lop3.b32` + `__funnelshift_l`, and Round-75 early exit.

Measured CUDA baseline (repo `bench/README.md`): Tesla T4 `6.51–6.85 GH/s` Ed25519, with
**1,104 SASS instructions / 2 hashes, 56 registers, 0 spills, 88–93% of the T4 INT32 issue
ceiling**. This bounds what any language/compiler swap can gain from codegen alone: at most the
last ~7–12%, realistically 0–5%.

## Slang target support (v2026.23.1)

| Target | Status | Relevance |
|---|---|---|
| CUDA | supported; CUDA C++ source, PTX via NVRTC | usable; runtime JIT needs NVRTC + prelude |
| Vulkan | supported; SPIR-V/GLSL | usable; direct SPIR-V can replace glslang/shaderc |
| Metal | experimental/WIP | usable but risky; current Metal backend is already mature |
| HIP/ROCm | **no target** | cannot merge ROCm |
| OpenCL | **no target** | must keep the existing OpenCL backend |
| CPU | experimental | not production-ready |
| D3D12 / WebGPU | supported / experimental | adds coverage the tool lacks; WebGPU has limitations |

`__target_switch` supports `cpp/cuda/glsl/hlsl/metal/spirv/wgsl` — **no `hip` case**.
`__intrinsic_asm` can inject target code; `spirv_asm` can emit raw SPIR-V instructions.

## Codegen probe evidence

Probes: [`sha1_probe.slang`](../experiments/slang/sha1_probe.slang),
[`inline_ptx_probe.slang`](../experiments/slang/inline_ptx_probe.slang).

| Probe | Result |
|---|---|
| 2-way/80-round SHA-1 with portable `WaveActiveAnyTrue` | CUDA generated **14 `__ballot_sync`**, active-mask tracking in control flow |
| Same kernel with `__target_switch` → `__all_sync`/`simd_all`/`OpGroupNonUniformAll` + `[ForceUnroll]` | CUDA **0 ballots, 1 `__all_sync`**, fully unrolled (1,008 lines); SPIR-V 1 `OpGroupNonUniformAll`; Metal 1 `simd_all`; compile ~242 ms |
| Inline PTX probe | `asm("lop3.b32 ... 0xca/0x96/0xe8")` and `__funnelshift_l` survive in generated CUDA |

So Slang can express the hand-written CUDA hot path. The local Vulkan A/B now has a measured
result; the CUDA question still needs a GPU A/B.

## Local Vulkan A/B (2026-12-04)

Full setup/results: [`experiments/slang/ab/README.md`](../experiments/slang/ab/README.md).
The kernel is the ed25519 1-chunk fused SHA-1 search for `deadbeefdeadbeef`; the baseline is the
production GLSL path compiled by shaderc with `shaderc_optimization_level_performance`. The
benchmark pins the pre-unroll GLSL fixture `experiments/slang/ab/baseline_ed25519.glsl` because
master now emits explicit rounds; `manual_unroll.py` would reject a fresh dump.

| Variant | Representative throughput | vs baseline |
|---|---:|---:|
| Production GLSL (`#pragma unroll`) | ~0.70–0.74 GH/s | 1.00× |
| Same GLSL, manually expanded rounds | ~3.6–3.9 GH/s | ~5.2× |
| Slang `[ForceUnroll]` | ~3.6–3.9 GH/s | ~5.2× |
| Slang, no `[ForceUnroll]` (O3) | ~0.75 GH/s | ~1.0× |
| Slang `[ForceUnroll]`, `-O0` | ~3.8 GH/s | ~5.2× |
| Slang via GLSL (`-emit-spirv-via-glsl`) | ~3.8 GH/s | ~5.2× |

Root cause: shaderc `-O` leaves **33 `OpLoopMerge`** and dynamic `wA[(i)&15]` indexing in the
GLSL SPIR-V; Slang `[ForceUnroll]` produces **1 loop**, and the manually expanded GLSL produces
the same register-resident form. The control is decisive: removing the attribute yields 4 loops
and ~0.75 GH/s; `-O0` still unrolls when the attribute is present. `[[unroll]]` +
`GL_EXT_control_flow_attributes` also failed to unroll under glslc. Correctness: the original
16-bit `beef` match used a temporary predicate not committed to this branch; it is historical, not
rerunnable. `experiments/slang/ab/fullhash.sh` reproduces the 1,000,000/1,000,000 grid coverage
with a generated all-match variant. Caveat: MoltenVK on M4 Pro only; native AMD/NVIDIA Vulkan and
CUDA are not measured.

## Dependency and build cost

| Component | Size | Needed for |
|---|---:|---|
| `libslang-compiler` | ~30 MB | CUDA/MSL/SPIR-V code generation |
| `libslang-glslang` | ~7.5 MB | SPIR-V `spirv-opt` |
| `libslang-llvm` | ~103 MB | CPU/LLVM target; not needed for the CUDA/SPIR-V/Metal probes |
| Current host + 2 backends | ~1.1 MB | comparison |

A Slang backend would be a 30–40× larger plugin, plus a new runtime dependency, prelude
handling, Windows NVRTC naming, and a CI job. The existing plugin architecture makes an optional
`--backend slang` feasible without disturbing the current backends.

## Migration options

| Option | Scope | Risk / cost |
|---|---|---|
| **A. Spike** | Port one Ed25519 kernel; compile CUDA/SPIR-V/MSL and benchmark on real GPUs | 2–4 days; answers the performance question |
| **B. Optional backend** | Add `--backend slang`, keep current backends | 2–4 weeks; no forced cutover |
| **C. Full rewrite** | Replace the kernel emitter and all five dialects | 3–6 weeks; high risk; still no HIP/OpenCL |
| **D. Generic offline kernel** | Data-driven pattern matcher, no runtime JIT | architectural rewrite; unknown performance cost |

The recommended next step is **A**, not C. A real Slang backend would also need host-side
reflection/binding work (the current tool uses hand-maintained struct layouts), and a test strategy
that preserves the existing libgcrypt/RFC oracle tests.

## Test plan / merge gates

1. Port a single `ed25519` fused kernel to Slang, with target-specific `warpAll`, 2-way ILP,
   Round-75 early exit, and the same precomputed `Chunk0Args` layout.
2. Compile to CUDA source + NVRTC/CUBIN, SPIR-V, and MSL; run on T4/RTX 3080/5090 and one AMD
   Vulkan GPU.
3. Interleaved A/B against the current hand-written backend, same pattern and window; report
   median GH/s and variance.
4. Acceptance: ≥97–98% of the current GH/s on CUDA, no cv25519 regression, SPIR-V/MSL compile,
   JIT time ≤2×, and an acceptable plugin size.
5. Only then decide whether to keep it as an optional backend or use it as the primary emitter.

## Relation to the optimization branch

The Vulkan subgroup early-exit is **hand-written GLSL**, not Slang; it is merged to master at
`bec017d` and measured +6.64% Ed25519 on MoltenVK (cv25519 +0.29% noise). The 4-way ILP study is
still standalone, not integrated. Neither changes the other.

## Bottom line

Slang is a credible path to **one source for CUDA/Vulkan/Metal/CPU/D3D12/WebGPU**, but not to
**merging ROCm/OpenCL**. On MoltenVK it is ~5.2× faster than the old GLSL path and marginally
ahead of the manual-unroll control; the durable value is a higher floor (no pragma/compiler
dependency) plus future target coverage. Keep manual expansion as the regression control, not the
production target. The current CUDA kernel is too close to the hardware ceiling for a language
swap to matter there; Slang's value is maintainability, floor, and portability.