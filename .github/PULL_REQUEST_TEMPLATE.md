## Summary

<!-- Describe what this PR changes and why. -->

## Change Category

- [ ] Key generation / OpenPGP packet format (`src/core/gpg_helper.*`, `src/core/fast_25519.*`)
- [ ] Pattern DSL / KernelDialect codegen (`src/core/pattern_compiler.*`, `src/core/sha1_precomp.*`)
- [ ] Backend runner / Plugin ABI (`src/backends/gpu_runner.*`, `src/backends/*_runner.*`)
- [ ] Cross-platform / Build / CI (`src/core/platform_compat.hpp`, `Makefile`, `CMakeLists.txt`, `.github/`)
- [ ] Documentation / Tests (`README.md`, `docs/`, `tests/`)

## Checklist

- [ ] No private keys, hardcoded user paths (`/Users/`, `/home/`), or unapproved binaries are included.
- [ ] `cmake --build build-cpu` and `ctest --test-dir build-cpu` pass locally.
- [ ] `git diff --check` is clean.
- [ ] (Optional) My GPU fans spun up responsibly and no real private keys were harmed.

## Verification Output

```text
# Paste raw test / build output here
```
