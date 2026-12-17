# Contributing

Thank you for contributing to `gpg-fingerprint-filter-gpu`!

## Architecture & Module Boundaries

- **Core Cryptography & Packets** (`src/core/gpg_helper.*`, `src/core/fast_25519.*`, `src/core/safe_stack.hpp`): Backend-agnostic key generation, RFC 4880 / LibrePGP v5 / RFC 9580 v6 packet serialization, and `GPGWorker`. Must never include GPU SDK headers.
- **Precomputation & Pattern DSL** (`src/core/sha1_precomp.*`, `src/core/pattern_compiler.*`): Pattern AST, SWAR bitmask compilation, and data-driven `KernelDialect` emitter for all GPU backends (`Cuda`, `Metal`, `Vulkan`).
- **Modular Backend Runners** (`src/backends/gpu_runner.*`, `src/backends/*_runner.*`): Shared `prepare_search_job()` / `collect_matched_timestamps()` contract + `gpg_filter_backend_v1()` hot-loadable plugin ABI.
- **Cross-Platform Layer** (`src/core/platform_compat.hpp`): Isolates POSIX vs Win32 APIs (`dlopen`/`LoadLibraryA`, `O_EXCL`/`CREATE_NEW`, signals, TTY).

## Verification Before Opening a PR

Run the offline verification suite and repository hygiene gate (requires zero GPU hardware):

```bash
cmake -S . -B build-cpu \
  -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_CUDA=OFF -DENABLE_METAL=OFF -DENABLE_VULKAN=OFF
cmake --build build-cpu --parallel
ctest --test-dir build-cpu --output-on-failure
python3 tests/repo_hygiene_check.py
git diff --check
```

## Coding Rules

1. Never weaken cryptographic checks, packet checksums, or `0600` file-permission guarantees.
2. Keep `tests/test_all.cpp` deterministic and runnable with zero GPU drivers installed.
3. Never commit private keys (`*.gpg`, `*.pgp`, `*.asc`), build artifacts, or machine-specific home-directory paths.
