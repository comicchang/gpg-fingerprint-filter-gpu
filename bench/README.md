# Benchmark & Ablation Records (`bench/`)

[Back to README](../README.md) · [User Docs](../docs/INDEX.md)

This directory holds **benchmark harnesses, raw JSON measurements (`bench/results/`), and ablation records** — kept separate from user reference documentation under [`docs/`](../docs/INDEX.md).

---

## 1. Testbed & Methodology

- **Standard Workload**: `-b 4102444800 -t 200000000 -w 256 -n 0` with 64-bit pattern `deadbeefdeadbeef` (ensures timed runs never exit early on a random match).
- **Thermal Drift Control (ABBA)**: Variants run in `A → B → B → A` order with idle cooldown between runs ([`abba_matrix.py`](abba_matrix.py)), cancelling linear clock/thermal drift.
- **Measured Reference Devices**:
  - **NVIDIA Tesla T4** (`sm_75`, 40 SMs, 16 GB GDDR6, CUDA 12.x, 2 vCPU Colab instance)
  - **Apple M4 Pro Laptop** (16-core GPU Metal & OpenCL 1.2, 12-core CPU, 24 GB unified memory)
- **Laptop Power / Battery Mode Caveat**: All Apple M4 Pro measurements (`Metal`, `OpenCL`, and `12-thread CPU`: `103.2 MH/s` Ed25519, `61.9 MH/s` Cv25519, `26.9 MH/s` RSA-2048) were collected on a **MacBook Pro notebook**. Laptop battery mode, macOS power-management policies, or mobile thermal envelopes can cap sustained multi-core CPU and GPU boost clocks; plugged-in High Power or desktop Apple Silicon systems may measure slightly higher.

---

## 2. End-to-End Speedup & Ablation Findings

### Legacy Two-Stage (`740efd8`) vs Current Fused Engine (Tesla T4 CUDA)

| Metric | Legacy (`740efd8`) | Current Engine | Gain |
|---|---:|---:|---:|
| **Ed25519 (v4, 1×SHA-1)** | 3.55 GH/s | **6.82 GH/s** (ABBA median `6.51`, peak `6.85`) | **1.92× (+92%)** |
| **Cv25519 (v4, 2×SHA-1)** | 1.49 GH/s | **3.64 GH/s** (ABBA median `3.40`) | **2.44× (+144%)** |
| **Intermediate VRAM (`-t 2B`)** | ~40 GB (OOM on 16 GB T4) | **260 B** (`GpuMatchBuffer` only) | **Eliminated** |
| **CPU 25519 Keygen (1 core)** | ~405 / 388 keys/s (`libgcrypt`) | **~119,500 / 142,000 keys/s** (`fast_25519`) | **295× / 367×** |

> `sm_75` SASS profile for `ed25519`: **1,104 instructions per 2 hashes, 56 registers, 0 spills** — reaching **~88–93%** of T4's theoretical INT32 issue ceiling (`7.37 GH/s`).

### Isolated Optimization Ablations

| Experiment | Measured Effect | Default Policy |
|---|---|---|
| **Single-kernel fusion + GF(2) Chunk-0 schedule** | **+50% (Ed25519) / +93% (Cv25519)** | Always enabled |
| **Metal `#pragma clang loop unroll(full)` fix** | **4.83× Ed25519** (`0.78 → 3.77 GH/s`), **3.13× Cv25519** (`0.66 → 2.08 GH/s`) | Always enabled (eliminates `wA`/`wB` thread-local spills; Metal beats Apple OpenCL by `1.02×`–`8.4×`) |
| **CUDA `LOP3.B32` + Funnel Shift** | **+6.5% to +13.6%** on Ed25519 (`6.03 → 6.85 GH/s`) | Enabled (`--disable-lop3`, `--disable-funnel` retained for A/B tests) |
| **Round-75 Warp-Ballot Early Exit** | **+1%..10.5%** on T4 Ed25519, **~3×** on Metal RSA; `-6%` on T4 Cv25519; per-thread branch `-6.1%` | `--early-exit=auto` (warp ballot ON except Cv25519; `--early-exit=thread` kept only for experiments) |
| **Pipeline Slots (`1` vs `2`)** | **1 slot is +2.9% faster** on T4 & M4 Pro fast curves | `--slots=1` default (`--slots=2` useful only when slow CPU keygen starves GPU) |
| **Block Size (`64..1024`)** | `256` best or tied across all 22 algorithms (`1024` hits T4 SHA-256 register launch limit) | `-w 256` default |
| **Unrolled vs Compact Extra Chunks** | Unrolled is **+6.8% (RSA-2048)** and **+17% (RSA-4096)** faster | Unrolled `WK[0..79]` default (`--no-unroll-extra` kept for A/B tests) |

---

## 3. Measured 22-Algorithm Hashrate & CPU Keygen Cost

| Algorithm (`-a`) | Packet & Hash Blocks | CPU Keygen (1T M4 Pro) | Tesla T4 CUDA | M4 Pro Metal | M4 Pro OpenCL | M4 Pro 12T CPU* |
|---|---|---:|---:|---:|---:|---:|
| `ed25519` | v4 · 1×SHA-1 | `8.4 µs` | **6.51 GH/s** | **3.77 GH/s** | 3.70 GH/s | 103.2 MH/s |
| `cv25519` (`x25519`) | v4 · 2×SHA-1 | `7.0 µs` | **3.40 GH/s** | **2.08 GH/s** | 1.67 GH/s | 61.9 MH/s |
| `secp256k1` | v4 · 2×SHA-1 | `~4.5 ms` | **3.39 GH/s** | **2.02 GH/s** | — | — |
| `nistp256` / `nistp256ecdh` | v4 · 2×SHA-1 | `~5.3 ms` | **3.37 / 3.37 GH/s** | **2.03 / 2.05 GH/s** | — | — |
| `nistp384` / `nistp384ecdh` | v4 · 2×SHA-1 | `~9.8 ms` | **3.37 / 3.35 GH/s** | **2.02 / 2.05 GH/s** | — | — |
| `nistp521` / `nistp521ecdh` | v4 · 3×SHA-1 | `~19.7 ms` | **2.33 / 2.30 GH/s** | **1.41 / 1.39 GH/s** | 0.69 GH/s | 44.3 MH/s |
| `brainpool256` / `*ecdh` | v4 · 2×SHA-1 | `~9.0 ms` | **3.33 / 3.27 GH/s** | **2.05 / 2.04 GH/s** | — | — |
| `brainpool384` / `*ecdh` | v4 · 2 / 3×SHA-1 | `~13.9 ms` | **3.32 / 2.30 GH/s** | **2.01 / 1.38 GH/s** | — | — |
| `brainpool512` / `*ecdh` | v4 · 3×SHA-1 | `~19.7 ms` | **2.29 / 2.30 GH/s** | **1.41 / 1.36 GH/s** | — | — |
| `rsa2048` | v4 · 5×SHA-1 | `~40 ms` | **0.85 GH/s** | **0.84 GH/s** | 0.20 GH/s | 26.9 MH/s |
| `rsa3072` | v4 · 7×SHA-1 | `~306 ms` | **0.28 GH/s** | **0.50 GH/s** | — | — |
| `rsa4096` (`rsa`) | v4 · 9×SHA-1 | `~384 ms` | **0.113 GH/s** | **0.26 GH/s** | 0.031 GH/s | 5.4 MH/s |
| `ed448` / `cv448` (`x448`) | v5 · 2×SHA-256 | `~3.8 / 5.2 ms` | **1.31 / 1.26 GH/s** | **0.78 / 0.78 GH/s** | 0.54 GH/s | 27.6 MH/s |
| `ed25519-v6` / `x25519-v6` | v6 · 1×SHA-256 | `8.4 / 7.0 µs` | **2.30 / 2.30 GH/s** | **1.35 / 1.35 GH/s** | 1.08 GH/s | 51.9 MH/s |

*\*Laptop CPU/GPU caveat applies (see §1).*

---

## 4. Cross-Hardware Scaling Model

Unmeasured GPUs and Apple Silicon models in the README charts are scaled from **measured Tesla T4 (`6.6 GH/s` Ed25519)** and **measured Apple M4 Pro (`3.77 GH/s` Ed25519)**:

- **NVIDIA CUDA**: proportional to `SMs × Boost Clock × INT32_per_SM` (`64` for Turing/Ampere/Ada; `128` for Blackwell `RTX 5090`).
- **AMD ROCm/HIP**: proportional to `CUs × Boost Clock × 64 × 0.85` (wave efficiency factor).
- **Apple Silicon Metal**: proportional to `GPU Cores × Architecture Factor` anchored to M4 Pro 16C (`0.60×` M4 10C, `1.30×` M1 Max 32C, `2.05×` M3 Max 40C, `2.25×` M4 Max 40C, `3.42×` M2 Ultra 76C).
- Uncertainty band: **±25–35%** depending on board power limits and thermal headroom.

---

## 5. Raw Data & Reproducibility

- **Raw JSON logs**: [`results/`](results/) (`t4-*.json` for Tesla T4 CUDA baselines/ablations; `local-m4pro-metal-*.json` for M4 Pro Metal baselines/sweeps).
- **Run local ABBA sweep**:
  ```bash
  python3 bench/abba_matrix.py --backend metal --algos ed25519,cv25519,rsa2048 --seconds 5 --cooldown 3
  ```
- **Run CUDA V0 vs Current comparison** (Linux GPU or [`colab_bench.ipynb`](colab_bench.ipynb)):
  ```bash
  python3 bench/bench.py --seconds 15 --runs 3 --out /tmp/gpg_bench.json
  ```
- **Internal CLI flags for kernel A/B ablation** (accepted by the binary, omitted from `--help` to keep everyday CLI usage clean):
  - `--disable-lop3` — emit portable boolean expressions instead of inline PTX `lop3.b32` (CUDA)
  - `--disable-funnel` — emit shifts instead of `__funnelshift_l` (CUDA)
  - `--no-unroll-extra` — emit `#pragma unroll 1` on extra SHA-1 chunks (CUDA/HIP)
  - `--early-exit=thread` — per-thread Round-75 branch instead of warp ballot
