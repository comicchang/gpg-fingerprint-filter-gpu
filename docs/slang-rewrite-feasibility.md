# Slang Rewrite: Feasibility and Performance Assessment

**Status:** study/prototype on branch `exp/slang-rewrite`. There is **no functional Slang rewrite
or backend** in this branch. The probes live in [`experiments/slang/`](../experiments/slang/).
The optimization work (Vulkan subgroup early-exit, CUDA 4-way study) lives on
`exp/perf-optimizations`.

## Bottom line

| Question | Answer |
|---|---|
| Can Slang merge CUDA/ROCm/future backends? | **Partially.** CUDA + Vulkan + Metal + CPU + D3D12/WebGPU can share one source. Slang has **no HIP/ROCm and no OpenCL target**; AMD would have to use Vulkan. |
| Will Slang be faster than the hand-written kernels? | **No evidence of a win.** It can match the hand-written code structurally if target intrinsics + `[ForceUnroll]` are used; the CUDA kernel is already at 88–93% of the T4 INT32 issue ceiling. At best parity, with a ±5% codegen risk. |
| Is it worse than hand-written? | **Not by construction**, but unmeasured on a GPU. Portable wave intrinsics are a real regression risk (14 `__ballot_sync` in the probe); target-specific intrinsics avoid them. |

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

So Slang can express the hand-written CUDA hot path. The remaining performance question is
whether ptxas/LLPC/Apple's compiler schedules the Slang-generated source as well as the current
hand-written source; that is **not measurable without a GPU** and needs an interleaved A/B.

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

The Vulkan subgroup early-exit is **hand-written GLSL**, not Slang; it is on
`exp/perf-optimizations` and measured +6.64% Ed25519 on MoltenVK (cv25519 +0.29% noise). The
4-way ILP study is also there, not integrated. Neither branch changes the other.

## Bottom line

Slang is a credible path to **one source for CUDA/Vulkan/Metal/CPU/D3D12/WebGPU**, but not to
**merging ROCm/OpenCL** and not to a **free performance gain**. The current CUDA kernel is too
close to the hardware ceiling for a language swap to matter; the value is maintainability and
future target coverage. Keep this branch as the feasibility/prototype record until a real GPU
A/B says otherwise.