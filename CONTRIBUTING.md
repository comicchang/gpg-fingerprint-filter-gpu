# Contributing

Thank you for contributing to `gpg-fingerprint-filter-gpu`!

## Architecture & Boundaries

- **Key & OpenPGP layer** (`gpg_helper.*`, `fast_25519.*`, `safe_stack.hpp`): Backend-agnostic key generation, RFC 4880 / LibrePGP v5 / RFC 9580 v6 packet serialization, and `GPGWorker`.
- **Precomputation & Pattern DSL** (`sha1_precomp.*`, `pattern_compiler.*`): Pattern AST, SWAR bitmask compilation, and data-driven `KernelDialect` emitter for all GPU backends (`Cuda`, `Hip`, `Metal`, `OpenCl`, `Vulkan`).
- **Modular Backend Runners** (`gpu_runner.*`, `cpu_runner.cpp`, `key_test.cpp`, `hip_runner.cpp`, `metal_runner.mm`, `opencl_runner.cpp`, `vulkan_runner.cpp`): Shared `prepare_search_job()` / `collect_matched_timestamps()` contract + `gpg_filter_backend_v1()` hot-loadable plugin ABI.
- **Cross-platform compatibility** (`platform_compat.hpp`): Isolates POSIX vs Win32 APIs (`dlopen`/`LoadLibraryA`, `O_EXCL`/`CREATE_NEW`, signals, TTY).

## Verification Before Opening a PR

Run the full offline CPU test suite (no GPU hardware required):

```bash
make clean && make test
```

If you modify backend runners or build files, also verify:

```bash
make
make hip-mock
make vulkan-mock
cmake -B build -G Ninja && cmake --build build && ctest --test-dir build --output-on-failure
git diff --check
```

## Coding Rules

1. Never weaken cryptographic checks, checksums, or `0600` file-permission guarantees.
2. Keep `tests/test_all.cpp` deterministic and runnable with zero GPU drivers installed.
3. Never commit private keys (`*.gpg`, `*.pgp`, `*.asc`), local binaries, or machine-specific paths.
