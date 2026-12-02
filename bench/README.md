# Benchmark & Ablation Records (`bench/`)

[Back to README](../README.md) · [User Docs](../docs/INDEX.md)

This directory holds **benchmark harnesses, raw JSON measurements (`bench/results/`), and ablation records** — kept separate from user reference documentation under [`docs/`](../docs/INDEX.md).

---

## 1. Testbed & Methodology

- **Standard Workload**: `-b 4102444800 -t 200000000 -w 256 -n 0` with 64-bit pattern `deadbeefdeadbeef` (ensures timed runs never exit early on a random match).
- **Sequential & Thermal Control**: All benchmarks run strictly **one process at a time** with idle cooldown between runs ([`abba_matrix.py`](abba_matrix.py) and [`results/local-m4pro-ac-power-20261202.json`](results/local-m4pro-ac-power-20261202.json)), reporting the **median of 3 independent runs**.
- **Measured Reference Devices**:
  - **NVIDIA Tesla T4** (`sm_75`, 40 SMs, 16 GB GDDR6, CUDA 12.x, 2 vCPU Colab instance)
  - **Apple M4 Pro MacBook Pro on AC Power** (16-core GPU Metal & OpenCL 1.2, 12-core CPU, 24 GB unified memory — verified on `AC Power` via `pmset -g batt`; Apple Silicon maintains near-identical clocks on battery vs AC unless Low Power Mode is enabled, with ~4.5% variance between cold-start idle ABBA `3.77 GH/s` and sustained desktop AC sweeps `3.59 GH/s`).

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
| **Metal `#pragma clang loop unroll(full)` fix** | **4.83× Ed25519** (`0.78 → 3.77 GH/s`), **3.13× Cv25519** (`0.66 → 2.08 GH/s`) | Always enabled (eliminates `wA`/`wB` thread-local spills; Metal beats Apple OpenCL by `1.03×`–`7.6×`) |
| **CUDA `LOP3.B32` + Funnel Shift** | **+6.5% to +13.6%** on Ed25519 (`6.03 → 6.85 GH/s`) | `GPG_CUDA_USE_LOP3=1`, `GPG_CUDA_USE_FUNNEL=1` (`0` = portable logic/shifts) |
| **Round-75 Warp-Ballot Early Exit** | **+1%..10.5%** on T4 Ed25519, **~3×** on Metal RSA; `-6%` on T4 Cv25519; per-thread branch `-6.1%` | `GPG_EARLY_EXIT_MODE=0` (`0`=auto [ON except Cv25519], `1`=forced ON, `2`=forced OFF, `3`=per-thread branch) |
| **Pipeline Slots (`1` vs `2`)** | **1 slot is +2.9% faster** on T4 & M4 Pro fast curves | `GPG_PIPELINE_SLOTS=1` (`2` allocates dual streams/queues/buffers across all backends) |
| **Block Size (`64..1024`)** | `256` best or tied across all 22 algorithms (`1024` hits T4 SHA-256 register launch limit) | `-w 256` default |
| **Unrolled vs Compact Extra Chunks** | Unrolled is **+6.8% (RSA-2048)** and **+17% (RSA-4096)** faster | `GPG_UNROLL_EXTRA_CHUNKS=1` (`0` emits `#pragma unroll 1` on CUDA/HIP) |

---

## 3. Measured 22-Algorithm Hashrate & CPU Keygen Cost

Apple M4 Pro columns report **sequential 3-run medians on AC Power** ([`local-m4pro-ac-power-20261202.json`](results/local-m4pro-ac-power-20261202.json); ECDH subkey rows share packet sizes with their primary curve and were verified in [`local-m4pro-metal-full22-20261201.json`](results/local-m4pro-metal-full22-20261201.json)):

| Algorithm (`-a`) | Packet & Hash Blocks | CPU Keygen (1T M4 Pro) | Tesla T4 CUDA | M4 Pro Metal (AC) | M4 Pro OpenCL (AC) | M4 Pro 12T CPU (AC) |
|---|---|---:|---:|---:|---:|---:|
| `ed25519` | v4 · 1×SHA-1 | `8.4 µs` | **6.51 GH/s** | **3.59 GH/s** *(3.77 idle)* | 3.49 GH/s | 101.3 MH/s |
| `cv25519` (`x25519`) | v4 · 2×SHA-1 | `7.0 µs` | **3.40 GH/s** | **1.98 GH/s** *(2.08 idle)* | 1.58 GH/s | 62.6 MH/s |
| `secp256k1` | v4 · 2×SHA-1 | `~4.5 ms` | **3.39 GH/s** | **1.89 GH/s** | — | — |
| `nistp256` / `nistp256ecdh` | v4 · 2×SHA-1 | `~5.3 ms` | **3.37 / 3.37 GH/s** | **1.97 / 2.05 GH/s** | — | — |
| `nistp384` / `nistp384ecdh` | v4 · 2×SHA-1 | `~9.8 ms` | **3.37 / 3.35 GH/s** | **1.97 / 2.05 GH/s** | — | — |
| `nistp521` / `nistp521ecdh` | v4 · 3×SHA-1 | `~19.7 ms` | **2.33 / 2.30 GH/s** | **1.34 / 1.39 GH/s** | 0.78 GH/s | 41.2 MH/s |
| `brainpool256` / `*ecdh` | v4 · 2×SHA-1 | `~9.0 ms` | **3.33 / 3.27 GH/s** | **1.89 / 2.04 GH/s** | — | — |
| `brainpool384` / `*ecdh` | v4 · 2 / 3×SHA-1 | `~13.9 ms` | **3.32 / 2.30 GH/s** | **1.96 / 1.34 GH/s** | — | — |
| `brainpool512` / `*ecdh` | v4 · 3×SHA-1 | `~19.7 ms` | **2.29 / 2.30 GH/s** | **1.34 / 1.36 GH/s** | — | — |
| `rsa2048` | v4 · 5×SHA-1 | `~40 ms` | **0.85 GH/s** | **0.79 GH/s** | 0.23 GH/s | 23.5 MH/s |
| `rsa3072` | v4 · 7×SHA-1 | `~306 ms` | **0.28 GH/s** | **0.56 GH/s** | — | — |
| `rsa4096` (`rsa`) | v4 · 9×SHA-1 | `~384 ms` | **0.113 GH/s** | **0.324 GH/s** | 42.8 MH/s | 5.51 MH/s |
| `ed448` / `cv448` (`x448`) | v5 · 2×SHA-256 | `~3.8 / 5.2 ms` | **1.31 / 1.26 GH/s** | **0.77 / 0.76 GH/s** | 0.55 GH/s | 24.3 MH/s |
| `ed25519-v6` / `x25519-v6` | v6 · 1×SHA-256 | `8.4 / 7.0 µs` | **2.30 / 2.30 GH/s** | **1.31 / 1.32 GH/s** | 1.08 GH/s | 47.0 MH/s |

---

## 4. Cross-Hardware Scaling & 16-Hex Vanity ETA (`x{16}` vs Exact `16-Hex`)

Unmeasured GPUs and Macs are scaled from **measured Tesla T4 (`6.6 GH/s` Ed25519)** and **measured AC-powered Apple M4 Pro (`3.59 GH/s` Ed25519)** via `SMs/CUs × Boost Clock × INT32_per_SM` (`64` for Turing/Ampere/Ada, `128` for Blackwell `RTX 5090`, `0.85` wave factor for AMD RDNA; **±25–35%**).

- **`x{N}` ($N$ identical hex digits, `0{N}|..|f{N}`)**: $16$ valid strings out of $16^N \implies E[H] = 16^{N-1} = 2^{4(N-1)}$ (**`60.0 bits`** for `x{16}`, $1.153 \times 10^{18}$ hashes).
- **Exact $N$-hex (`== given value`, e.g. `8888888888888888` or `deadbeefdeadbeef`)**: $1$ valid string out of $16^N \implies E[H] = 16^N = 2^{4N}$ (**`64.0 bits`** for 16-hex, $1.845 \times 10^{19}$ hashes — `×16` slower than `x{16}`).
- *(Contrast: `[0-9]{16}` — any 16 decimal digits merely excluding `a–f` — has probability $(10/16)^{16}$, i.e. only **`10.85 bits` / ~1,845 hashes**).*

| Device | Spec | Ed25519 | `x{10}` (`36-bit`) | `x{12}` (`44-bit`) | `x{16}` (`60-bit`, 16-Same) | `16-Hex == Given` (`64-bit`) |
|---|---|---:|---:|---:|---:|---:|
| **M4 Pro CPU (★ AC Measured)** | 12 Threads | 0.101 GH/s | 11 min | 48 hr | 361 yr | 5,771 yr |
| **Apple M4 (≈ Scaled)** | 10C Metal | ~2.15 GH/s | 32 s | 2.3 hr | 17.0 yr (6,208 d) | 272 yr (99,321 d) |
| **M4 Pro Metal (★ AC Measured)** | 16C Metal | **3.59 GH/s** | **19 s** | **1.4 hr** | **10.2 yr (3,717 d)** | **163 yr (59,472 d)** |
| **RTX 3060 (≈ Scaled)** | 28 SM · 1.78 GHz | ~5.2 GH/s | 13 s | 56 min | 7.0 yr (2,566 d) | 112 yr (41,055 d) |
| **RTX 4060 / RX 6600 (≈)** | 24 SM / 28 CU | ~6.1 GH/s | 11 s | 48 min | 6.0 yr (2,188 d) | 96 yr (35,001 d) |
| **Tesla T4 / 3060 Ti (★)** | 40 SM · 1.59 GHz | **6.6 GH/s** | **10 s** | **44 min** | **5.5 yr (2,022 d)** | **88.6 yr (32,349 d)** |
| **Apple M4 Max (≈ Scaled)** | 40C Metal | ~8.1 GH/s | 8.5 s | 36 min | 4.5 yr (1,651 d) | 72 yr (26,419 d) |
| **RTX 3080 / 4070 (≈)** | 68 / 46 SM | ~12.0 GH/s | 5.7 s | 24 min | 3.0 yr (1,112 d) | 49 yr (17,792 d) |
| **M2 Ultra / RX 7800 XT (≈)** | 76C / 60 CU | ~12.5 GH/s | 5.5 s | 23 min | 2.9 yr (1,068 d) | 47 yr (17,080 d) |
| **RTX 4080S / RX 7900 XTX** | 80 SM / 96 CU | ~21.2 GH/s | 3.2 s | 14 min | 1.7 yr (629 d) | 27.6 yr (10,071 d) |
| **RTX 4090 (≈ Scaled)** | 128 SM · 2.52 GHz | ~33.5 GH/s | 2.1 s | 8.8 min | **398 d (~1.1 yr)** | **17.4 yr (6,373 d)** |
| **RTX 5090 (≈ Scaled)** | 170 SM · 2.40 GHz | ~84.7 GH/s | 0.8 s | 3.5 min | **158 d (~5.2 mo)** | **6.9 yr (2,521 d)** |

---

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
