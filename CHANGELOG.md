# Changelog

All notable changes to `gpg-fingerprint-filter-gpu` are documented in this file.

## [Unreleased]

### Added
- **Full 22-algorithm performance matrix**: T4 CUDA and M4 Pro Metal baselines, LOP3/funnel, block-size, early-exit and slot sweeps now cover all 22 algorithms, including ECDH-subkey and RFC 9580 v6 rows. Raw JSON and per-algorithm tables are in [`docs/performance-matrix.md`](docs/performance-matrix.md).
- **Performance & Ablation**: T4 measured V0→V5 table, fusion/early-exit attribution, 64-bit ETA and common-GPU mapping in [`docs/ablation-results.md`](docs/ablation-results.md).
- **Reproducible early-exit policy**: `--early-exit=auto|on|off`; `auto` keeps Round-75 pruning for ed25519 and disables it for cv25519 based on measured overhead. The single-slot slot-rotation assertion is fixed.
- **Pipeline and CUDA ablation controls**: `--slots=1|2` isolates the dual-stream pipeline; a fresh T4 measurement showed one slot is ~2.9% faster, so one slot is the new default. `--disable-lop3` and `--disable-funnel` isolate the CUDA LOP3 and funnel-shift codegen paths. `--early-exit=thread` uses a per-thread candidate branch instead of the warp ballot for Round-75 pruning.
- **Windows CI**: the Windows matrix builds with MSYS2 MinGW64 + libgcrypt instead of the unsupported vcpkg `libgpg-error` MSVC triplet; the POSIX urandom fallback is no longer compiled on Windows.
- **Modular Hot-Loadable Backend Architecture**: Thin host binary (`libgcrypt` + `pthread` + `dl`) with built-in multi-threaded `cpu` fallback and auto-detected dynamic plugins under `backends/` (`metal`, `cuda`, `hip`, `opencl`, `vulkan`).
- **Additional Compute Backends**:
  - Apple Metal runtime MSL JIT runner (`metal_runner.mm`) with `simd_all` Round-75 pruning.
  - AMD ROCm / HIP runtime `hiprtc` JIT runner (`hip_runner.cpp`) with 128-lane wave32/wave64 convergence.
  - Cross-vendor OpenCL 1.2 runtime JIT runner (`opencl_runner.cpp`).
  - Cross-platform Vulkan Compute GLSL 4.50 → SPIR-V runner (`vulkan_runner.cpp`, `libshaderc` / `glslangValidator`).
  - Portable multi-threaded CPU fallback runner (`cpu_runner.cpp`).
- **Cross-Platform & Build/CLI Improvements**:
  - `platform_compat.hpp` for macOS / Windows / Linux compatibility and `.github/workflows/cross-platform.yml` CI matrix.
  - `CMakeLists.txt` (Ninja / Make / CTest) alongside auto-detecting `Makefile` (`make info`, `make hip-mock`, `make vulkan-mock`).
  - `--device-info`, `--list-algorithms` / `-a list`, `--backend`, `--opt=val` syntax, and TTY-aware progress output.
- **OpenPGP v5 & v6 Support**:
  - RFC 9580 v6 (`ed25519-v6`, `x25519-v6`) and LibrePGP v5 (`ed448`, `cv448`/`x448`) with 64-hex SHA-256 search and `--primary-key` subkey binding.

### Changed
- Unified kernel codegen behind data-driven `KernelDialect` in `pattern_compiler.cpp` and shared runner helpers (`prepare_search_job`, `collect_matched_timestamps`) in `gpu_runner.cpp`.

## [Prior Milestones]
- `a199f8f` — Decoupled GPU runner interface and Apple Metal runtime JIT backend.
- `a4a9097` — OpenPGP v6 (`Ed25519`/`X25519`) and LibrePGP v5 (`Ed448`/`Cv448`) support.
- `e150159` — Brainpool P256/P384/P512 (ECDSA + ECDH), NIST ECDH, and `secp256k1` support.
- `4b2e13c` — Fused single-kernel NVRTC SHA-1, SWAR pattern DSL, GF(2) Chunk-0 schedule, Round-75 early-exit, and lock-free `fast_25519`.
