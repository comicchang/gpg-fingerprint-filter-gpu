# Contributing

Thank you for contributing to `gpg-fingerprint-filter-gpu`!

## Architecture & Module Boundaries

- **Core Cryptography & Packets** (`src/core/gpg_helper.*`, `src/core/fast_25519.*`, `src/core/safe_stack.hpp`): Backend-agnostic key generation, RFC 4880 / LibrePGP v5 / RFC 9580 v6 packet serialization, and `GPGWorker`. Must never include GPU SDK headers.
- **Precomputation & Pattern DSL** (`src/core/sha1_precomp.*`, `src/core/pattern_compiler.*`): Pattern AST, SWAR bitmask compilation, and data-driven `KernelDialect` emitter for all GPU backends (`Cuda`, `Hip`, `Metal`, `OpenCl`, `Vulkan`).
- **Modular Backend Runners** (`src/backends/gpu_runner.*`, `src/backends/*_runner.*`): Shared `prepare_search_job()` / `collect_matched_timestamps()` contract + `gpg_filter_backend_v1()` hot-loadable plugin ABI.
- **Cross-Platform Layer** (`src/core/platform_compat.hpp`): Isolates POSIX vs Win32 APIs (`dlopen`/`LoadLibraryA`, `O_EXCL`/`CREATE_NEW`, signals, TTY).

## Verification Before Opening a PR

Run the offline verification suite (requires zero GPU hardware):

```bash
make clean && make check
make -j
cmake -S . -B build-cmake -G Ninja && cmake --build build-cmake && ctest --test-dir build-cmake --output-on-failure
rm -rf build-cmake
git diff --check
```

## Coding Rules

1. Never weaken cryptographic checks, packet checksums, or `0600` file-permission guarantees.
2. Keep `tests/test_all.cpp` deterministic and runnable with zero GPU drivers installed.
3. Never commit private keys (`*.gpg`, `*.pgp`, `*.asc`), build artifacts, or machine-specific home-directory paths.
