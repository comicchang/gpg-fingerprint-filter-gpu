# Documentation Index

User and developer reference documentation lives in `docs/`. Hardware benchmark harnesses, raw JSON logs, and kernel ablation records live separately in [`../bench/README.md`](../bench/README.md).

### Reference Guides
- **[README](../README.md)** — Overview, supported algorithms & backends, multi-platform hashrate & vanity ETA charts, and quick start.
- **[Build, Installation & Docker](build-and-install.md)** — System packages (Linux/macOS/Windows), `Makefile` vs `CMake`, hot-loadable plugins vs `STATIC_BACKENDS=1`, and Docker/GHCR usage.
- **[CLI Usage & Pattern DSL](usage-and-dsl.md)** — CLI options, Pattern DSL syntax (`g-z` backrefs, character classes, anchors, `@asc`/`@pal`, `|`), and batch recipes.
- **[Importing & Binding Keys in GnuPG](gpg-import-guide.md)** — Importing OpenPGP v4 primary keys, attaching v4 ECDH subkeys (`cv25519`/NIST/Brainpool), OpenPGP v6 (`--allow-9980`), and LibrePGP v5.
- **[Architecture & Kernel Design](architecture.md)** — `src/core` + `src/backends` modular layout, fused kernel optimizations, `KernelDialect` matrix, and `dlopen` plugin ABI.

### Experiment Records & Project Governance
- **[Benchmark & Ablation Records (`bench/`)](../bench/README.md)** — Measured 22-algorithm T4 CUDA & M4 Pro Metal/OpenCL/CPU tables, V0→current ablations, and scaling model.
- **[Slang Rewrite Feasibility](slang-rewrite-feasibility.md)** — Target matrix, codegen probes, dependency cost, and the GPU A/B gate; study/prototype only.
- **[Slang Vulkan A/B (`experiments/slang/ab/`)](../experiments/slang/ab/README.md)** — Local MoltenVK comparison: production GLSL vs manually expanded GLSL vs Slang; unroll is the 5.2× factor.
- [CHANGELOG.md](../CHANGELOG.md) · [CONTRIBUTING.md](../CONTRIBUTING.md) · [SECURITY.md](../SECURITY.md) · [LICENSE](../LICENSE) · [NOTICE](../NOTICE)

### Visual Assets (`docs/assets/`)
- [`openpgp-vanity-keys.svg`](assets/openpgp-vanity-keys.svg) — Hero banner
- [`search-pipeline.svg`](assets/search-pipeline.svg) — CPU keygen → GPU fused timestamp search → CPU verification pipeline
- [`backend-eta-ladders.svg`](assets/backend-eta-ladders.svg) — 16-hex vanity ETA by backend (Metal / CUDA / ROCm), measured anchors + derived points
