# Benchmark & Ablation Records (`bench/`)

[Back to README](../README.md) · [User Docs](../docs/INDEX.md)

This directory holds **benchmark harnesses, raw JSON measurements (`bench/results/`), and
experiment records (`bench/experiments/`)** — kept separate from user reference documentation
under [`docs/`](../docs/INDEX.md). Current facts and the append-only experiment timeline live in
[`docs/FACTS.md`](../docs/FACTS.md) and [`docs/CHRONICLE.md`](../docs/CHRONICLE.md).

---

## 1. Testbed & Methodology

- **Standard Workload** (local ablation tables): `-b 4102444800 -t 200000000 -w 256 -n 0` with 64-bit pattern `deadbeefdeadbeef` (ensures timed runs never exit early on a random match). The Colab notebook uses `--window auto` instead.
- **Legacy baseline window**: the `740efd8` baseline is a two-stage kernel that allocates five host arrays of `window * 4` bytes (one per SHA-1 state word), so a 2e9 window needs ~40 GB and OOMs on 16 GB T4 / 24 GB L4 / 40 GB A100. `bench.py --window auto` caps the window at half the device memory (T4 ≈ 0.40e9, 80 GB ≈ 2e9) and records the effective window in JSON/`--plan`; use an explicit `--window N` only when the device has ≥80 GB or you intentionally accept the OOM risk.
- **Sequential & Thermal Control**: All benchmarks run strictly **one process at a time** with idle cooldown between runs ([`abba_matrix.py`](abba_matrix.py) and [`results/local-m4pro-ac-power-20261202.json`](results/local-m4pro-ac-power-20261202.json)), reporting the **median of 3 independent runs**.
- **Measured Reference Devices**:
  - **NVIDIA Tesla T4** (`sm_75`, 40 SMs, 16 GB GDDR6, CUDA 12.x, 2 vCPU Colab instance)
  - **Apple M4 Pro MacBook Pro on AC Power** (16-core GPU Metal, 12-core CPU, 24 GB unified memory — verified on `AC Power` via `pmset -g batt`; Apple Silicon maintains near-identical clocks on battery vs AC unless Low Power Mode is enabled, with ~4.5% variance between cold-start idle ABBA `3.77 GH/s` and sustained desktop AC sweeps `3.59 GH/s`).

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

### Isolated Optimization Ablations & Compile-Time Switches

Ablation variants are controlled via **compile-time preprocessor macros** (`CXXFLAGS="-D..."`), avoiding any runtime branching or extra stream/buffer allocations in production builds:

| Experiment | Measured Effect | Production Default & Compile-Time Macro |
|---|---|---|
| **Single-kernel fusion + GF(2) Chunk-0 schedule** | **+50% (Ed25519) / +93% (Cv25519)** | Always enabled |
| **Metal `#pragma clang loop unroll(full)` fix** | **4.83× Ed25519** (`0.78 → 3.77 GH/s`), **3.13× Cv25519** (`0.66 → 2.08 GH/s`) | Always enabled (eliminates `wA`/`wB` thread-local spills) |
| **CUDA `LOP3.B32` + Funnel Shift** | **+6.5% to +13.6%** on Ed25519 (`6.03 → 6.85 GH/s`) | `GPG_CUDA_USE_LOP3=1`, `GPG_CUDA_USE_FUNNEL=1` (`0` = portable logic/shifts) |
| **Round-75 Warp-Ballot Early Exit** | **+1%..10.5%** on T4 Ed25519, **~3×** on Metal RSA; `-6%` on T4 Cv25519; per-thread branch `-6.1%` | `GPG_EARLY_EXIT_MODE=0` (`0`=auto [ON except Cv25519], `1`=forced ON, `2`=forced OFF, `3`=per-thread branch) |
| **Pipeline Slots (`1` vs `2`)** | **1 slot is +2.9% faster** on T4 & M4 Pro fast curves | `GPG_PIPELINE_SLOTS=1` (`2` allocates dual streams/queues/buffers across all backends) |
| **Block Size (`64..1024`)** | `256` best or tied across all 22 algorithms (`1024` hits T4 SHA-256 register launch limit) | `-w 256` default |
| **Unrolled vs Compact Extra Chunks** | Unrolled is **+6.8% (RSA-2048)** and **+17% (RSA-4096)** faster | `GPG_UNROLL_EXTRA_CHUNKS=1` (`0` emits `#pragma unroll 1` on CUDA) |

---

## 3. Measured 22-Algorithm Hashrate & CPU Keygen Cost

Apple M4 Pro columns report **sequential 3-run medians on AC Power** ([`local-m4pro-ac-power-20261202.json`](results/local-m4pro-ac-power-20261202.json); ECDH subkey rows share packet sizes with their primary curve and were verified in [`local-m4pro-metal-full22-20261201.json`](results/local-m4pro-metal-full22-20261201.json)):

| Algorithm (`-a`) | Packet & Hash Blocks | CPU Keygen (1T M4 Pro) | Tesla T4 CUDA | M4 Pro Metal (AC) | M4 Pro 12T CPU (AC) |
|---|---|---:|---:|---:|---:|
| `ed25519` | v4 · 1×SHA-1 | `8.4 µs` | **6.51 GH/s** | **3.59 GH/s** *(3.77 idle)* | 101.3 MH/s |
| `cv25519` (`x25519`) | v4 · 2×SHA-1 | `7.0 µs` | **3.40 GH/s** | **1.98 GH/s** *(2.08 idle)* | 62.6 MH/s |
| `secp256k1` | v4 · 2×SHA-1 | `~4.5 ms` | **3.39 GH/s** | **1.89 GH/s** | — |
| `nistp256` / `nistp256ecdh` | v4 · 2×SHA-1 | `~5.3 ms` | **3.37 / 3.37 GH/s** | **1.97 / 2.05 GH/s** | — |
| `nistp384` / `nistp384ecdh` | v4 · 2×SHA-1 | `~9.8 ms` | **3.37 / 3.35 GH/s** | **1.97 / 2.05 GH/s** | — |
| `nistp521` / `nistp521ecdh` | v4 · 3×SHA-1 | `~19.7 ms` | **2.33 / 2.30 GH/s** | **1.34 / 1.39 GH/s** | 41.2 MH/s |
| `brainpool256` / `*ecdh` | v4 · 2×SHA-1 | `~9.0 ms` | **3.33 / 3.27 GH/s** | **1.89 / 2.04 GH/s** | — |
| `brainpool384` / `*ecdh` | v4 · 2 / 3×SHA-1 | `~13.9 ms` | **3.32 / 2.30 GH/s** | **1.96 / 1.34 GH/s** | — |
| `brainpool512` / `*ecdh` | v4 · 3×SHA-1 | `~19.7 ms` | **2.29 / 2.30 GH/s** | **1.34 / 1.36 GH/s** | — |
| `rsa2048` (`rsa`) | v4 · 5×SHA-1 | `~40 ms` | **0.85 GH/s** | **0.79 GH/s** | 23.5 MH/s |
| `rsa3072` | v4 · 7×SHA-1 | `~306 ms` | **0.28 GH/s** | **0.56 GH/s** | — |
| `rsa4096` | v4 · 9×SHA-1 | `~384 ms` | **0.113 GH/s** | **0.324 GH/s** | 5.51 MH/s |
| `ed448` / `cv448` (`x448`) | v5 · 2×SHA-256 | `~3.8 / 5.2 ms` | **1.31 / 1.26 GH/s** | **0.77 / 0.76 GH/s** | 24.3 MH/s |
| `ed25519-v6` / `x25519-v6` | v6 · 1×SHA-256 | `8.4 / 7.0 µs` | **2.30 / 2.30 GH/s** | **1.31 / 1.32 GH/s** | 47.0 MH/s |

**2026-12-08 representative ABBA medians** (M4 Pro, 8 s samples, 2 sequences; raw JSON:
`bench/results/local-m4pro-{metal,vulkan}-abba-20261208.json`):

| Algorithm | Metal | Vulkan (subgroup off) |
|---|---:|---:|
| `ed25519` | 3.805 GH/s | 3.855 GH/s |
| `nistp384` | 2.090 GH/s | 1.565 GH/s |
| `nistp521` | 1.415 GH/s | 0.845 GH/s |
| `ed448` | 0.780 GH/s | 0.594 GH/s |
| `ed25519-v6` | 1.340 GH/s | 1.230 GH/s |

---

## 4. Cross-Hardware ETA (`x{16}` and exact 16-hex)

Two backend lines, each with its own measured anchor. `x{16}` = 16 identical hex digits (60-bit, `1.153e18` hashes); exact 16-hex = one given value (64-bit, `1.845e19` hashes).

### Metal / Apple Silicon — anchor: M4 Pro 16C ★3.59 GH/s = 100%

| Chip | GPU | GH/s | vs M4 Pro | `x{16}` | 16-Hex == Given |
|---|---:|---:|---:|---:|---:|
| M1 Pro | 16C | ~2.15 | 60% | 17 yr | 272 yr |
| M2 Pro | 19C | ~2.77 | 77% | 13 yr | 211 yr |
| M3 Pro | 18C | ~3.06 | 85% | 12 yr | 191 yr |
| **M4 Pro** | 16C | **3.59** ★ | **100%** | **10 yr** | **163 yr** |
| M5 Pro | 20C | ~5.18 | 144% | 7.1 yr | 113 yr |
| M6 | 12C | ~3.65 | 102% | 10 yr | 160 yr |

### CUDA / NVIDIA — anchor: Tesla T4 ★6.51 GH/s = 100%

| GPU | SM | GH/s | vs T4 | `x{16}` | 16-Hex == Given |
|---|---:|---:|---:|---:|---:|
| **Tesla T4** | 40 | **6.51** ★ | **100%** | **5.6 yr** | **90 yr** |
| RTX 4060 | 24 | ~6.10 | 94% | 6.0 yr | 96 yr |
| RTX 4070 | 46 | ~11.8 | 181% | 3.1 yr | 49 yr |
| RTX 4090 | 128 | ~33.5 | 515% | 1.1 yr | 17 yr |
| RTX 5090 | 170 | ~84.7 | 1301% | 158 d | 6.9 yr |

★ measured in this repo · others derived: Apple via median of 3DMark Steel Nomad Lite / Wild Life Extreme / GB6 Compute ratios vs M4 Pro (±20%); NVIDIA via SM × clock scaling (±25–35%). CPU (M4 Pro 12T, 0.101 GH/s) is in §3.

Sources: [NanoReview](https://nanoreview.net/), [Notebookcheck](https://www.notebookcheck.net/), [3DMark](https://www.3dmark.com/).

## 5. Reproducing Ablations & Benchmarks

```bash
# Build baseline binary (A) and a compile-time ablation variant (B), e.g. 2 pipeline slots:
make clean && make -j
cp gpg-fingerprint-filter-gpu /tmp/gpg-bin-a && cp -R backends /tmp/backends-a

make clean && make -j CXXFLAGS="-O3 -std=c++17 -Wall -Wextra -pthread -DGPG_PIPELINE_SLOTS=2"
GPG_FILTER_BACKEND_DIR=/tmp/backends-a python3 bench/abba_matrix.py \
  --binary-a /tmp/gpg-bin-a --binary-b ./gpg-fingerprint-filter-gpu \
  --backend metal --algos ed25519,cv25519 --seconds 5 --cooldown 3

# CUDA V0 (740efd8) vs Current comparison (Linux GPU or bench/colab_bench.ipynb):
python3 bench/bench.py --seconds 15 --runs 3 --out /tmp/gpg_bench.json
```
