# Architecture & Kernel Design

[Back to README](../README.md) · [Docs Index](INDEX.md)

## 1. Three-Layer Modular Layout

```text
src/
├── main.cpp                    # CLI parser, worker pool orchestration & progress reporting
├── core/                       # Backend-agnostic cryptography, packet encoding & dialect compiler
│   ├── fast_25519.{hpp,cpp}    # Lock-free Ed25519 / Curve25519 fixed-base scalar multiplication
│   ├── gpg_helper.{hpp,cpp}    # OpenPGP v4, LibrePGP v5 & RFC 9580 v6 packet builder + GPGWorker
│   ├── sha1_precomp.{hpp,cpp}  # GF(2) Chunk-0 decomposition & CPU-precomputed WK[0..79] blocks
│   ├── pattern_compiler.*      # Pattern DSL -> SWAR AST + 5-dialect fused GPU kernel generator
│   ├── platform_compat.hpp     # POSIX / Win32 dynamic loader, 0600/DACL file creation, TTY & signals
│   └── safe_stack.hpp          # Thread-safe bounded keypair queue
└── backends/                   # Polymorphic runner contract + hot-loadable GPU plugins
    ├── gpu_runner.{hpp,cpp}    # GpuDeviceRunner interface, job preparation & dlopen plugin registry
    ├── cpu_runner.cpp          # Built-in multi-threaded GF(2) + SWAR fallback (zero external deps)
    ├── cuda_runner.{hpp,cpp}   # NVIDIA CUDA Driver API + NVRTC runtime JIT plugin
    ├── hip_runner.cpp          # AMD ROCm HIP + hiprtc runtime JIT plugin
    ├── metal_runner.mm         # Apple Metal MSL runtime JIT plugin (Objective-C++ ARC)
    ├── opencl_runner.cpp       # Cross-vendor OpenCL 1.2 clBuildProgram JIT plugin
    └── vulkan_runner.cpp       # Vulkan 1.1 Compute GLSL 4.50 -> SPIR-V JIT plugin
```

**Strict Dependency Direction**: `src/core/` has zero dependency on any GPU header or backend runner. The host binary links only `libgcrypt`, `pthread`, and `libdl`; every GPU SDK dependency (`libcuda`, `libnvrtc`, `libamdhip64`, `Metal.framework`, `OpenCL`, `libvulkan`) is isolated inside its own `backends/libgpg_backend_<name>.{dylib,so,dll}` module.

---

## 2. Fused Kernel Optimizations

Legacy GPU vanity tools run a two-stage pipeline that writes every 20-byte SHA-1 digest to global VRAM (`~40 GB` for a `2B` window) before launching a second filter kernel. `gpg-fingerprint-filter-gpu` compiles the user's pattern directly into a **single runtime-JIT fused kernel**:

1. **Zero Intermediate VRAM**: Candidate digests live purely in registers; only matched timestamp offsets (`<= 64` per batch, `260 bytes` total) touch global memory via atomic append.
2. **CPU-Side Schedule Precomputation**:
   - **Chunk 0 (timestamp-bearing)**: Uses linearity over $\text{GF}(2)$ to split `W[0..79]` into a key-constant base vector plus a lightweight 32-bit timestamp delta mask (~58% fewer schedule instructions).
   - **Extra Chunks (`1..8` for ECDH / RSA)**: Precomputes `W[t] + K[t]` (`WK[0..79]`) on the CPU once per keypair so the GPU performs zero message expansion on chunks `1..8`.
3. **2-Way ILP**: Each GPU thread evaluates two adjacent timestamps (`offA`, `offB`) simultaneously to hide integer ALU pipeline latency.
4. **SWAR Nibble Matching**: Arbitrary DSL clauses (literals, character classes, backreferences, `@asc`/`@desc`, `@pal`) compile into branchless 32-bit bitwise masks (`0x0F0F0F0Fu`, `0x11111111u`).
5. **Warp-Ballot Round-75 Early Exit**: For suffix patterns constraining the last SHA-1 word `h4`, threads reconstruct `h4` after round 75 and skip rounds 76–79 whenever the entire warp/wave/SIMD-group misses (`>99.9%` of warps on `>=4` nibble suffixes). Enabled automatically where beneficial (`GPG_EARLY_EXIT_MODE=0`).
6. **Lock-Free `fast_25519` Keygen**: Replaces `libgcrypt`'s mutex-serialized ECC key generator with an in-tree constant-time precomputed comb table (`~120,000–142,000 keys/s` per CPU core, ~300× faster than `libgcrypt`), preventing CPU keygen starvation even on multi-GPU rigs.

---

## 3. Backend Dialect Matrix

All five GPU dialects are emitted from a single data-driven `KernelDialect` descriptor in [`src/core/pattern_compiler.cpp`](../src/core/pattern_compiler.cpp) and verified on every `make test` run via CPU simulation shims against `libgcrypt` ground truth:

| Backend | Runtime JIT | Bitwise / Rotate Primitives | Unroll Directive | Round-75 Ballot |
|---|---|---|---|---|
| **CUDA** (`cuda`) | `libnvrtc` → CUBIN / PTX | Inline PTX `lop3.b32` + `__funnelshift_l` | `#pragma unroll` | `__all_sync(0xffffffffu, ...)` |
| **ROCm / HIP** (`hip`) | `libhiprtc` → HSACO | Shift/bitwise (`clang` emits `v_alignbit_b32` / `v_lop3_b32`) | `#pragma unroll` | `__all(...)` (128-aligned for wave32/64) |
| **Apple Metal** (`metal`) | `newLibraryWithSource:` (MSL) | Metal `rotate(x, n)` + `constant` buffer broadcast | `#pragma clang loop unroll(full)` | `simd_all(...)` |
| **OpenCL 1.2** (`opencl`) | `clBuildProgram` | OpenCL `rotate(x, n)` | `#pragma unroll` | Full 80 rounds (portable OpenCL 1.2) |
| **Vulkan 1.1** (`vulkan`) | GLSL 4.50 → SPIR-V (`shaderc` / `glslangValidator`) | Pure 32-bit GLSL + `std430` + push constants | Loop unrolled | `subgroupAll(...)` when `BASIC+VOTE`; full 80 rounds fallback |
| **Host CPU** (`cpu`) | Native C++17 (`std::thread`) | Shared `Sha1KeyPrecomp` + SWAR `matches_cpu()` | Compiler `-O3` | Early `h4` check per candidate |
