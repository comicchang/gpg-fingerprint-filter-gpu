# Architecture & Kernel Design

[Back to README](../README.md)

## 1. Three-Layer Modular Layout

```text
src/
├── main.cpp                    # CLI parser, worker pool orchestration & progress reporting
├── core/                       # Backend-agnostic cryptography, packet encoding & dialect compiler
│   ├── fast_25519.{hpp,cpp}    # Lock-free Ed25519 / Curve25519 fixed-base scalar multiplication
│   ├── gpg_helper.{hpp,cpp}    # OpenPGP v4, LibrePGP v5 & RFC 9580 v6 packet builder + GPGWorker
│   ├── ssh_vanity.{hpp,cpp}    # OpenSSH keypairs, RSA exponent stepping & Montgomery P-256 certs
│   ├── sha1_precomp.{hpp,cpp}  # GF(2) Chunk-0 decomposition & CPU-precomputed WK[0..79] / SHA-256 Block 0
│   ├── pattern_compiler.*      # Pattern DSL -> SWAR AST + 4-dialect fused GPU kernel generator
│   ├── platform_compat.hpp     # POSIX / Win32 dynamic loader, 0600/DACL file creation, TTY & signals
│   └── safe_stack.hpp          # Thread-safe bounded keypair queue
└── backends/                   # Polymorphic runner contract + hot-loadable GPU plugins
    ├── gpu_runner.{hpp,cpp}    # GpuDeviceRunner interface, job preparation & dlopen plugin registry
    ├── cpu_runner.cpp          # Built-in multi-threaded ARMv8-SHA2 + GF(2) + SWAR reference engine
    ├── cuda_runner.{hpp,cpp}   # NVIDIA CUDA Driver API + NVRTC runtime JIT plugin
    ├── metal_runner.mm         # Apple Metal MSL runtime JIT plugin (Objective-C++ ARC)
    └── vulkan_runner.cpp       # Vulkan 1.1 Compute GLSL 4.50 -> SPIR-V JIT plugin
```

**Strict Dependency Direction**: `src/core/` has zero dependency on any GPU header or backend runner. The host binary links only `libgcrypt`, `pthread`, and `libdl`; every GPU SDK dependency (`libcuda`, `libnvrtc`, `Metal.framework`, `libvulkan`) is isolated inside its own `backends/libgpg_backend_<name>.{dylib,so,dll}` module (or linked statically when `-DGPG_STATIC_BACKENDS=ON`).

---

## 2. Fused Kernel Optimizations

Legacy GPU vanity tools run a two-stage pipeline that writes every 20-byte SHA-1 digest to global VRAM (`~40 GB` for a `2B` window) before launching a second filter kernel. `gpg-fingerprint-filter-gpu` compiles the user's pattern directly into a **single runtime-JIT fused kernel**:

1. **Zero Intermediate VRAM**: Candidate digests live purely in registers; only matched timestamp offsets (`<= 64` per batch, `260 bytes` total) touch global memory via atomic append.
2. **CPU-Side Algebraic Schedule Precomputation**:
   - **SHA-1 Chunk 0 (timestamp-bearing)**: Folds Rounds 0–5 constants on the CPU and uses linearity over $\text{GF}(2)$ across all 80 rounds (`Wbase[16..79]` + sparse timestamp rotations), eliminating the 16-word rolling window (`wA[16]/wB[16]`). Adjacent even/odd timestamps (`tB = tA ^ 1u`) collapse Lane-B's GF(2) schedule into constant bit-0 XORs.
   - **SHA-1 Extra Chunks (`1..8` for ECDH / NIST / RSA)**: Precomputes `W[t] + K[t]` (`WK[0..79]`) on the CPU once per keypair so the GPU performs zero message expansion on chunks `1..8`.
   - **SHA-256 (v5 / v6 / OpenSSH)**: Constant-folds Block 0 schedule prefix and pre-expands extra blocks (`W[t] + K[t]`) on the CPU once per keypair. On Apple Silicon Metal (`n_chunk <= 2`), routes 1/3 of SHA-256 rotates/shifts (`Σ0` `rotr 2`, `Σ1` `rotr 6`, `σ0` `shr 3`) onto Apple GPU's independent 32×32→64 multiply pipe (`~402 G-ops/s`) via runtime-uniform `DispatchParams` multipliers to dual-issue 2:1 with the `extr` shift/rotate pipe (`~804 G-ops/s`), combined with Carry-Forward `Maj` (`b ^ ((a^b) & (b^c))`, saving 64 bitwise ops/block) and overflow-safe 32-bit `n_iters` hot loops (`+12.4%` GPU / `+10.4%` CLI on M4 Pro `ed25519-v6`, `+8.6%` GPU / `+5.8%` CLI on `ed448`).
3. **Architecture-Aware ILP & Wave-Aligned CUDA Grids**:
   - **`sm_70+` (Volta / Turing / Ampere / Ada / Hopper / Blackwell)**: 4-way ILP Chunk 0 (`t ^ {0,1,2,3}`) paired with full 4-way ILP Chunk 1 using `h4`-only register retention and cold single-lane recompute for selective 2-chunk patterns (`regs=40, lmem=0`, 100% Ada SM occupancy on NVIDIA L4).
   - **Pre-Volta (`sm_50..sm_62`, e.g. GTX 1080 Ti GP102)**: Automatically selects 2-way ILP with balanced `RND*_2` add trees (`regs=39, lmem=0`, 6 active blocks/SM = 48 warps/SM; `-31 IADD` / `+1.76%` IPC vs unbalanced). Real-silicon GP102 pipe probes confirm `IADD`/`LOP3` run full-rate (`~120 ops/clk/SM`) while `SHF`/`LEA.HI`/`IADD3` share the half-rate pipe (`~62–64 ops/clk/SM`); retaining inline PTX `lop3.b32` prevents `ptxas` from folding `e + wk + f` into half-rate `IADD3` (`-6.5%` if removed on Pascal), and `occ=6/8` already hides ALU latency without register-pressure serialization (`--maxrregcount=32` regresses `-0.9%`).
   - **Wave-Aligned Launch Grids**: When `GPG_CUDA_GRID_MULT` is unset, `cuda_runner` launches `2 × sm_count × occ_blocks` blocks per batch, eliminating partial tail-wave stalls on arbitrary SM counts.
4. **SWAR Matching & Logical Guard Pruning**: Arbitrary DSL clauses (hex literals, 6-bit OpenSSH Base64, character classes, backreferences, `@asc`/`@desc`, `@pal`) compile into branchless 32-bit bitwise masks (`0x0F0F0F0Fu`, `0x11111111u`). Multi-clause trailing guards (`check_h4` / `check_h7`) undergo exact logical subsumption pruning.
5. **Warp-Ballot Early Exit (Round-75 SHA-1 / Round-60 SHA-256)**: For suffix patterns constraining the final word (`h4` on SHA-1, `h7` on SHA-256), threads reconstruct that word early and skip the final 4 rounds whenever the entire warp/SIMD-group/subgroup misses (`>99.9%` rejection on `>=4`-nibble suffixes).
6. **Lock-Free `fast_25519` & ARMv8-SHA2 CPU**: Replaces `libgcrypt`'s mutex-serialized Curve25519 keygen with an in-tree constant-time precomputed comb table (`~120,000–142,000 keys/s` per core, ~300× faster than `libgcrypt`), and uses ARMv8-SHA2 hardware intrinsics on ARM64 / Apple Silicon (`~460 MH/s` `ed25519-v6`, `~218 MH/s` `ed448` on M4 Pro 12T CPU).

---

## 3. Backend Dialect Matrix

All four kernel dialects are emitted from a single data-driven `KernelDialect` descriptor in [`src/core/pattern_compiler.cpp`](../src/core/pattern_compiler.cpp) and verified on every `ctest` run via CPU simulation shims against `libgcrypt` ground truth:

| Backend | Runtime JIT | Bitwise / Rotate Primitives | Unroll Directive | Early-Exit Ballot |
|---|---|---|---|---|
| **CUDA** (`cuda`) | `libnvrtc` → CUBIN / PTX | Inline PTX `lop3.b32` + `__funnelshift_l` | `#pragma unroll` | `__all_sync(0xffffffffu, ...)` (R75 / R60) |
| **Apple Metal** (`metal`) | `newLibraryWithSource:` (MSL) | Metal `rotate(x, n)` + `constant` buffer broadcast | `#pragma clang loop unroll(full)` | `simd_all(...)` (R75 / R60) |
| **Vulkan 1.1** (`vulkan`) | GLSL 4.50 → SPIR-V (`shaderc` / `glslangValidator`) | Pure 32-bit GLSL + `std430` + 8B push constants | Constant-index unrolled | `subgroupAll(...)` when `GPG_VULKAN_SUBGROUP=1` + `BASIC+VOTE` |
| **Slang** (`slang`) | Codegen inspection (`--dump-kernel` / `--dry-run`) | Cross-target Slang shader syntax | `[ForceUnroll]` | `WaveActiveAllTrue(...)` |
| **Host CPU** (`cpu`) | Native C++17 (`std::thread`) | Shared `Sha1KeyPrecomp` + ARMv8-SHA2 + SWAR `matches_cpu()` | Compiler `-O3` | Per-candidate early `h4` / `h7` check |
