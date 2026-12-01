# GPU / Apple performance matrix

Measured 2026-12-01. This document records the T4 CUDA baseline, the M4 Pro
Metal/OpenCL runs, the cooldown/ABBA method, the Metal unroll bug fix, and
estimates for common GPUs and Apple GPUs.

Evidence labels:

- **MEASURED** — same-session timing with cooldown and ABBA.
- **INFERENCE** — scaled from a measured device; not a direct measurement.
- **A/A** — same binary and settings in both ABBA arms; estimates noise.
- **Unmeasured** — no current measurement; do not treat as zero.

## 1. Method

The benchmark runs a fixed pattern suffix (`deadbeefdeadbeef`), a 200,000,000
second window, base time 4102444800, and unlimited matches. Each run is stopped
with SIGINT so the tool prints its final average.

- **ABBA**: A B B A, so linear thermal drift cancels within an algorithm.
- **Cooldown**: idle before each timed run; T4 cooldown was 5–12 s, M4 Pro
  cooldown 1–2 s. A/A runs measured the residual noise.
- **T4**: 3–15 s timed runs, 2 vCPU, CUDA 12.x. Session clocks ranged
  1320–1590 MHz and temperature 57–79 °C; absolute values drift by ~4.5%
  between sessions. Only same-session ratios are used for decisions.
- **M4 Pro**: 16-core GPU, 12-core CPU, 24 GB unified memory, macOS 27.0.1.
  Metal backend with `-w 256`, one slot unless noted.
- **OpenCL**: Apple OpenCL 1.2, same machine and same settings.

Raw data:

- [`bench/results/t4-algorithm-abba-20261201.json`](../bench/results/t4-algorithm-abba-20261201.json)
- [`bench/results/local-m4pro-metal-full-abba-fixed.json`](../bench/results/local-m4pro-metal-full-abba-fixed.json)
- [`bench/results/local-m4pro-metal-ablation-fixed-20261201.json`](../bench/results/local-m4pro-metal-ablation-fixed-20261201.json)
- [`bench/abba_matrix.py`](../bench/abba_matrix.py)

The pre-fix full matrix is retained as
[`local-m4pro-metal-full-abba.json`](../bench/results/local-m4pro-metal-full-abba.json)
for the bug record; it is **not** the current performance table.

## 2. Metal unroll bug (fixed)

Metal's clang front end does not honor CUDA's `#pragma unroll` spelling. The
generated MSL kept the rolling `wA[16]`/`wB[16]` arrays in thread-local memory
and ran a dynamic-index schedule loop. On the M4 Pro this measured:

| Algorithm | Pre-fix Metal | Post-fix Metal | Speedup |
|---|---:|---:|---:|
| Ed25519 | 0.779 GH/s | **3.765 GH/s** | **4.83x** |
| Cv25519 | 0.664 GH/s | **2.075 GH/s** | **3.13x** |

The fix rewrites the generated MSL to
`#pragma clang loop unroll(full)` (including the SHA-256 path) and is covered by
a source-structure test. After the fix Metal is **faster than OpenCL** on the
same machine:

| Algorithm | Metal | OpenCL | Metal / OpenCL |
|---|---:|---:|---:|
| Ed25519 | 3.765 | 3.70 | 1.018x |
| Cv25519 | 2.075 | 1.67 | 1.242x |

## 3. T4 CUDA baseline (MEASURED)

All values are GH/s. `rsa3072` and `rsa4096` needed longer warm-up/JIT and are
long single averages rather than short ABBA runs.

| Algorithm | Median GH/s | Basis |
|---|---:|---|
| Ed25519 | 6.51 | ABBA |
| Cv25519 | 3.395 | ABBA |
| SECP-256K1 | 3.385 | ABBA |
| NIST P-256 | 3.37 | ABBA |
| NIST P-384 | 3.37 | ABBA |
| NIST P-521 | 2.325 | ABBA |
| Brainpool P-256 | 3.33 | ABBA |
| Brainpool P-384 | 3.315 | ABBA |
| Brainpool P-512 | 2.29 | ABBA |
| RSA-2048 | 0.846 | ABBA; off-path 0.856/0.843 |
| RSA-3072 | 0.284 | long average |
| RSA-4096 | 0.113 | long average |
| Ed448 | 1.313 | ABBA |
| Cv448 | 1.263 | ABBA |

The historic best ed25519 sample was **6.85 GH/s**; 6.51 is the ABBA median in
the later session. The SASS for ed25519 has **1104 instructions per two hashes,
56 registers, 0 spills**; the corresponding static issue roof is about
**7.37 GH/s**, so the measured value is ~88–93% of that roof.

## 4. M4 Pro Metal baseline (MEASURED, post-fix)

Full 14-algorithm run, one ABBA block, 3 s runs. Values are the mean of the
A and B medians; A/A differences were below 1%.

| Algorithm | GH/s | Algorithm | GH/s |
|---|---:|---|---:|
| Ed25519 | 3.765 | Brainpool P-256 | 2.045 |
| Cv25519 | 2.075 | Brainpool P-384 | 2.013 |
| SECP-256K1 | 2.015 | Brainpool P-512 | 1.407 |
| NIST P-256 | 2.027 | RSA-2048 | 0.838 |
| NIST P-384 | 2.018 | RSA-3072 | 0.499 |
| NIST P-521 | 1.407 | RSA-4096 | 0.260 |
| Ed448 | 0.780 | Cv448 | 0.780 |

## 5. T4 CUDA ablations

| Experiment | Result | Decision |
|---|---|---|
| One slot / two slots | 1 slot ~2.9% faster | one slot |
| LOP3 / funnel | +8.7% / +10.9%; both +13.6% on ed25519 | keep both |
| Early auto / off, ed25519 | +1% to +10.5% across sessions | keep auto |
| Early auto / off, Brainpool P-512 | auto +3–4% | keep auto |
| Early auto / off, NIST P-521 | auto +3–4% | keep auto |
| Early auto / off, RSA-2048 | off +1.1%, sign unstable | keep auto |
| Compact extra-chunk loop | RSA-2048 0.818 → 0.766; RSA-4096 0.113 → 0.0965 | keep unrolled |
| Block 64 / 128 / 256 | 256 best or tied in paired ABBA; 64 no stable gain | keep 256 |
| Block 512 / 256 | ed 0.979x, cv 0.990x | keep 256 |
| Block 1024 / 256 | ed 0.995x, cv 0.930x | keep 256 |

### T4 all-algorithm short sweeps

These are 3 s ABBA runs; RSA rows are noisy because keygen/JIT can exceed the
window. They are recorded for coverage, not used to change defaults.

| Algorithm | early auto / off | slots 1 / 2 |
|---|---:|---:|
| Ed25519 | 0.989x | 1.009x |
| Cv25519 | 1.002x | 0.950x |
| SECP-256K1 | 1.019x | 0.963x |
| NIST P-256 | 1.043x | 0.952x |
| NIST P-384 | 0.989x | 1.025x |
| NIST P-521 | 1.014x | 0.970x |
| Brainpool P-256 | 1.009x | 0.980x |
| Brainpool P-384 | 1.021x | 1.008x |
| Brainpool P-512 | 1.016x | 0.919x |
| RSA-2048 | 0.813x | 1.308x |
| RSA-3072 | 1.297x | 1.084x |
| RSA-4096 | null | 0.971x |

No default changes: RSA-2048's early result conflicts with the longer ABBA run
and the short window is not reliable; the slot sweep is mixed by algorithm.

## 6. Metal ablations (post-fix)

| Experiment | Ed25519 | Cv25519 | Decision |
|---|---:|---:|---|
| Block 128 / 256 | 1.0013x | 1.0024x | within noise; keep 256 |
| Block 512 / 256 | 1.0040x | 1.0000x | within noise; keep 256 |
| Block 1024 / 256 | 1.0095x | 1.0378x (thermal outlier) | no robust gain; keep 256 |
| Early auto / off | 0.9844x (off ~1.6% faster) | 0.9976x | small; keep auto, use `--early-exit=off` if desired |
| Slots 1 / 2 | 1.030x (1 slot) | thermal outlier | keep 1 slot |
| Slots 1 / 2, all algorithms | 1 slot generally faster; RSA-3072 2-slot outlier | — | keep 1 slot |
| Metal / OpenCL | 1.018x | 1.242x | Metal is now the faster path |

Metal all-algorithm early sweep (2 s ABBA, auto/off):

| Algorithm | auto/off | Algorithm | auto/off |
|---|---:|---|---:|
| Ed25519 | 0.971 | Brainpool P-256 | 0.926 |
| Cv25519 | 1.032 | Brainpool P-384 | 0.949 |
| SECP-256K1 | 0.945 | Brainpool P-512 | 0.970 |
| NIST P-256 | 1.014 | RSA-2048 | **2.97** |
| NIST P-384 | 0.940 | RSA-3072 | **3.19** |
| NIST P-521 | 1.004 | RSA-4096 | **3.35** |
| Ed448 | 1.006 | Cv448 | 1.008 |

For non-RSA algorithms, off is usually 3–7% faster; RSA is the opposite by
~3x. The current `auto` policy (on for RSA, off for cv25519) is retained; users
who want the last few percent on Metal can pass `--early-exit=off` for the
non-RSA algorithms. This is below the threshold for a silent platform default.

## 7. Common GPU estimate (INFERENCE)

Model: scale the T4 measured per-algorithm value by the GPU ed25519 estimate,
normalized to T4 ed25519 (6.51). This assumes the algorithm mix scales with the
same INT32 issue behavior; **±25–35%**, not a measurement.

| GPU | Ed25519 | Cv25519 | NIST P-521 | Brainpool P-512 | RSA-2048 | RSA-4096 |
|---|---:|---:|---:|---:|---:|---:|
| Tesla T4 (measured) | 6.51 | 3.40 | 2.33 | 2.29 | 0.85 | 0.113 |
| RTX 3060 | 5.2 | 2.71 | 1.86 | 1.83 | 0.68 | 0.090 |
| RTX 4060 | 6.1 | 3.18 | 2.18 | 2.15 | 0.79 | 0.106 |
| RTX 4070 | 11.8 | 6.15 | 4.21 | 4.15 | 1.53 | 0.205 |
| RTX 4080 | 19.8 | 10.33 | 7.07 | 6.97 | 2.57 | 0.344 |
| RTX 4090 | 33.5 | 17.47 | 11.96 | 11.78 | 4.35 | 0.581 |
| RTX 5090 | 84.7 | 44.17 | 30.25 | 29.80 | 11.00 | 1.47 |

## 8. Apple GPU estimate (INFERENCE)

M4 Pro is **MEASURED**; other rows are scaled by GPU-core count and an
architecture factor. Bandwidth, thermal limits and backend differences make
these ±30–40%. The M4 Pro row uses the post-fix Metal path.

| Apple GPU | Factor vs M4 Pro | Ed25519 | Cv25519 | NIST P-521 | Brainpool P-512 | RSA-2048 | RSA-4096 |
|---|---:|---:|---:|---:|---:|---:|---:|
| M4 (10-core) | 0.60 | 2.26 | 1.25 | 0.84 | 0.84 | 0.50 | 0.156 |
| M4 Pro (16-core, measured) | 1.00 | 3.77 | 2.08 | 1.41 | 1.41 | 0.84 | 0.260 |
| M4 Max (40-core) | 2.25 | 8.47 | 4.67 | 3.17 | 3.17 | 1.89 | 0.585 |
| M3 Max (40-core) | 2.05 | 7.72 | 4.25 | 2.89 | 2.89 | 1.72 | 0.533 |
| M2 Ultra (76-core) | 3.42 | 12.88 | 7.10 | 4.81 | 4.81 | 2.87 | 0.889 |
| M1 Max (32-core) | 1.30 | 4.89 | 2.70 | 1.83 | 1.83 | 1.09 | 0.338 |

## 9. Remaining data gaps

The bug fix and the post-fix all-algorithm Metal baseline are complete. The
following are still **not measured**, and should not be presented as covered:

- **CUDA**: block 128/512/1024 not ABBA-paired (only initial sequential runs);
  LOP3/funnel only measured on ed25519/cv25519; slots only ed25519/cv25519;
  early-exit only selected algorithms; no 1-way/4-way ILP, grid multiplier,
  maxrregcount/launch-bounds, shared-W staging, or 32-bit/full-body loop
  experiment; ed448/cv448/v6 not measured on T4.
- **Metal**: block 512/1024 and per-algorithm early/slots not measured; the
  post-fix table uses one ABBA block per algorithm.
- **Hardware estimates** are INFERENCE, not measured; M4/M4 Max/M3 Max/M2 Ultra
  and NVIDIA rows have no direct run.
