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
