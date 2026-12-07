# Changelog

All notable changes to `gpg-fingerprint-filter-gpu` are documented in this file.

## [Unreleased]

### Removed
- **OpenCL and HIP/ROCm Backends**: Removed both from the codebase, build system, and tests. The
  runtime-selectable backend set is now CUDA, Vulkan, Apple Metal, and multi-threaded CPU.

### Changed
- **SHA-256 Multi-Block Preimages (PQC foundation)**: `Sha256SearchJob` now supports
  1..48 padded blocks (3076 bytes, under the CUDA 4 KiB by-value limit); kernels keep the
  1/2-block fast path and add a single 2..n_blocks copy loop. Synthetic 20/32/42-block Vulkan
  CPU-shim tests match libgcrypt; see [`docs/sha256-multiblock-preimage.md`](docs/sha256-multiblock-preimage.md).
- **Vulkan Explicit Round Unrolling**: The Vulkan dialect now emits constant-index SHA-1/SHA-256
  rounds instead of relying on `#pragma unroll`, which glslang/shaderc ignores. MoltenVK:
  `ed25519` 0.70–0.74 → 3.76–3.88 GH/s (~5.2×), `rsa2048` ~444 → 760 MH/s (~1.7×),
  SHA-256 v6 1.18 GH/s / v5 566 MH/s. The subgroup early-exit (+6.64% before unrolling) is
  neutral/slightly negative after unrolling on MoltenVK; native AMD/NVIDIA validation is still
  pending. See [`bench/experiments/vulkan-explicit-unroll.md`](bench/experiments/vulkan-explicit-unroll.md).
- **Modular Source & Docs Layout**: Reorganized root sources into `src/main.cpp`, `src/core/`, `src/backends/`, and `scripts/` (with Make objects isolated in `build/obj/`). Separated user reference guides (`docs/`) from benchmark and ablation records ([`bench/README.md`](bench/README.md)).
- **Kernel & Pipeline Defaults**: Fixed Apple Metal `#pragma clang loop unroll(full)` codegen (`4.83×` Ed25519 speedup), calibrated Round-75 early-exit `auto` policy, set single-slot execution (`GPG_PIPELINE_SLOTS=1`) as default, and moved kernel/pipeline ablation switches (`GPG_CUDA_USE_LOP3`, `GPG_CUDA_USE_FUNNEL`, `GPG_UNROLL_EXTRA_CHUNKS`, `GPG_EARLY_EXIT_MODE`, `GPG_PIPELINE_SLOTS`) to zero-overhead compile-time macros.

### Added
- **Experimental Vulkan Subgroup Early-Exit (default off)**: The Vulkan dialect can use
  `GL_KHR_shader_subgroup_vote`'s `subgroupAll` for the Round-75 `h4` gate when
  `GPG_VULKAN_SUBGROUP=1` and the device reports `BASIC+VOTE`. Runtime query +
  compile-failure fallback keep the portable full-80-round kernel for other devices. The
  default is off because the post-unroll MoltenVK A/B is neutral; native AMD/NVIDIA validation
  is still pending. Pre-unroll MoltenVK A/B: `ed25519` +6.64%, `cv25519` +0.29% (noise),
  `rsa2048` +1.31% (≈1σ); see
  [`bench/experiments/vulkan-subgroup-early-exit.md`](bench/experiments/vulkan-subgroup-early-exit.md).
- **Multi-Backend Plugin Architecture**: Thin host binary (`libgcrypt` + `pthread` + `dl`) with built-in multi-threaded `cpu` fallback and hot-loadable GPU plugins (`cuda`, `metal`, `vulkan`).
- **Cross-Platform Build & CI**: `src/core/platform_compat.hpp`, `CMakeLists.txt` (Linux, macOS, Windows MSYS2/MSVC), header-less `-Werror` Vulkan mocks (`make check`), fast PR CI, and release cross-platform/GHCR workflows.
- **OpenPGP v5 & v6 Support**: RFC 9580 v6 (`ed25519-v6`, `x25519-v6`) and LibrePGP v5 (`ed448`, `cv448`) 64-hex SHA-256 search with `--primary-key` subkey binding.

## [Prior Milestones]
- `a199f8f` — Decoupled GPU runner interface and Apple Metal runtime JIT backend.
- `a4a9097` — OpenPGP v6 (`Ed25519`/`X25519`) and LibrePGP v5 (`Ed448`/`Cv448`) support.
- `e150159` — Brainpool P256/P384/P512 (ECDSA + ECDH), NIST ECDH, and `secp256k1` support.
- `4b2e13c` — Fused single-kernel NVRTC SHA-1, SWAR pattern DSL, GF(2) Chunk-0 schedule, Round-75 early-exit, and lock-free `fast_25519`.
