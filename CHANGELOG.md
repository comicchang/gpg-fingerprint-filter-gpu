# Changelog

## Unreleased

- Removed the OpenCL and HIP/ROCm backends. Supported runtime backends are CUDA, Vulkan, Metal,
  and CPU.
- Added OpenPGP v4, LibrePGP v5, and RFC 9580 v6 key generation. GnuPG 2.5.24 supports the v4/v5
  paths; RFC 9580 v6 algorithm IDs are not usable there.
- Switched the documented build and test path to CMake/CTest and removed the Makefile and Docker
  packaging.
- Consolidated user documentation to four guides: build, CLI/DSL, key import, and architecture.
- Removed checked-in benchmark results and experimental notes. `bench/bench.py` remains the
  benchmark runner.
- Extended Chunk 0 GF(2) linear schedule to all 80 SHA-1 rounds with Rounds 0–5 constant folding,
  eliminating the 16-word rolling-window register array across CUDA, Metal, and Vulkan.
- Added CUDA tuning controls (`GPG_CUDA_GRID_MULT`, `GPG_CUDA_MAXRREGCOUNT`), NVRTC register/occupancy
  diagnostics, and `bench/block_sweep.py`.
- Deduplicated shared core object compilation and fixed `GPG_STATIC_BACKENDS=ON` macro/include
  wiring in CMake.
