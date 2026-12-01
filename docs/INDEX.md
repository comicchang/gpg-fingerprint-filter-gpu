# Documentation Index

- **[README](../README.md)** — Quick start, multi-backend build/usage, Pattern DSL, and GnuPG import guide.
- **[Algorithm Cost Table](algorithm-costs.md)** — CPU keygen cost vs GPU per-timestamp SHA-1/SHA-256 block counts across all 22 algorithms.
- **[Performance & Ablation](ablation-results.md)** — Measured T4 endpoints, per-step attribution, GPU estimates, ETA tables, and the early-exit policy.
- **[Performance Matrix](performance-matrix.md)** — T4 CUDA and M4 Pro Metal/OpenCL measurements, ABBA/cooldown method, all-algorithm tables, and Apple/NVIDIA estimates.
- **Architecture & Backend Specifications**:
  - [Multi-Backend & Apple Metal Spec](multi-backend-metal-spec.md)
  - [Multi-Backend Expansion (OpenCL + CPU) & CLI Spec](multi-backend-v2-spec.md)
  - [ROCm / HIP Backend Spec](rocm-hip-spec.md)
  - [Modular Hot-Loadable Plugins, KernelDialect & Vulkan Compute Spec](vulkan-and-architecture-spec.md)
- **Visual Assets**:
  - `assets/openpgp-vanity-keys.svg`
  - `assets/search-pipeline.svg`
