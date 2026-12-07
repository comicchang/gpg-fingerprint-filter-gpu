# Documentation Index

User and developer reference documentation lives in `docs/`. Hardware benchmark harnesses, raw JSON logs, and kernel ablation records live separately in [`../bench/README.md`](../bench/README.md).

### Reference Guides
- **[README](../README.md)** — Overview, supported algorithms & backends, multi-platform hashrate & vanity ETA charts, and quick start.
- **[Build, Installation & Docker](build-and-install.md)** — System packages (Linux/macOS/Windows), `Makefile` vs `CMake`, hot-loadable plugins vs `STATIC_BACKENDS=1`, and Docker/GHCR usage.
- **[CLI Usage & Pattern DSL](usage-and-dsl.md)** — CLI options, Pattern DSL syntax (`g-z` backrefs, character classes, anchors, `@asc`/`@pal`, `|`), and batch recipes.
- **[Importing & Binding Keys in GnuPG](gpg-import-guide.md)** — Importing OpenPGP v4 primary keys, attaching v4 ECDH subkeys (`cv25519`/NIST/Brainpool), OpenPGP v6 (RFC 9580; not GnuPG 2.5), and LibrePGP v5.
- **[Architecture & Kernel Design](architecture.md)** — `src/core` + `src/backends` modular layout, fused kernel optimizations, `KernelDialect` matrix, and `dlopen` plugin ABI.

### Experiment Records & Project Governance
- **[Current Facts & Evidence](FACTS.md)** — what is measured, what is inferred, and what is still unverified, with evidence levels.
- **[Experiment Chronicle](CHRONICLE.md)** — append-only timeline of experiments, fixes, and merge decisions.
- **[项目规格说明书（红宝书）](GOLDEN-RULES.md)** — 用户目标、方法/红线、节奏与已被取代的旧规格；`[H]` 溯源，开工/评审前先读。
- **[疑难问题解决方法（升级锦囊）](TROUBLESHOOTING-PLAYBOOK.md)** — 跨 Agent 接手、性能争议、Slang/unroll 处置与已证伪方向。
- **[其他常青约束与来源台账](SPEC-APPENDIX.md)** — 协作偏好、环境隔离、待裁决项与 Agent 覆盖记录。
- **[Benchmark & Ablation Records (`bench/`)](../bench/README.md)** — Measured 22-algorithm T4 CUDA & M4 Pro Metal/CPU tables, V0→current ablations, and scaling model.
- **[Vulkan Subgroup Early-Exit (experimental)](../bench/experiments/vulkan-subgroup-early-exit.md)** — Runtime `BASIC+VOTE` gating, MoltenVK A/B results, native-GPU test plan, and merge criteria.
- **[Vulkan Explicit Round Unrolling](../bench/experiments/vulkan-explicit-unroll.md)** — Constant-index SHA-1/SHA-256 rounds; MoltenVK `ed25519` ~5.2×, RSA2048 ~1.7×, and the post-unroll subgroup A/B.
- **[GPU 搜索优化与 2026-12 PQC 评估（历史快照）](archive/2026-12-04-gpu-search-pqc.md)** — 学术界/工业界优化清单、RSA/ECC 新闻核实、OpenPGP PQC 适配优先级。
- **[SHA-256 Multi-Block Search Jobs](sha256-multiblock-preimage.md)** — 1..48-block preimages, 1/2-block fast path, synthetic 20/32/42-block Vulkan shim test.
- **[Kernel Provider Seam (P1)](kernel-seam.md)** — Output-neutral options/artifact contract; enum/ABI split and P1.5 deferred until a consumer exists.
- **[CUDA 4-way ILP Ablation](../bench/experiments/cuda-4way-ilp-ablation.md)** — Standalone 4-lane kernel register/PTX/occupancy study; not integrated.
- [CHANGELOG.md](../CHANGELOG.md) · [CONTRIBUTING.md](../CONTRIBUTING.md) · [SECURITY.md](../SECURITY.md) · [LICENSE](../LICENSE) · [NOTICE](../NOTICE)

### Visual Assets (`docs/assets/`)
- [`openpgp-vanity-keys.svg`](assets/openpgp-vanity-keys.svg) — Hero banner
- [`search-pipeline.svg`](assets/search-pipeline.svg) — CPU keygen → GPU fused timestamp search → CPU verification pipeline
- [`backend-eta-ladders.svg`](assets/backend-eta-ladders.svg) — 16-hex vanity ETA by backend (Metal / CUDA), measured anchors + derived points
