# GPU / Apple performance matrix

Measured 2026-12-01. This document records the T4 CUDA baseline, the M4 Pro
Metal/OpenCL runs, the cooldown/ABBA method, and estimates for common GPUs and
Apple GPUs.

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
- [`bench/results/local-m4pro-metal-full-abba.json`](../bench/results/local-m4pro-metal-full-abba.json)
- [`bench/results/local-m4pro-metal-ablation-20261201.json`](../bench/results/local-m4pro-metal-ablation-20261201.json)
- [`bench/abba_matrix.py`](../bench/abba_matrix.py)

## 2. T4 CUDA baseline (MEASURED)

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

The historic best ed25519 sample was **6.85 GH/s**; 6.51 is the ABBA median in
the later session. The SASS for ed25519 has **1104 instructions per two hashes,
56 registers, 0 spills**; the corresponding static issue roof is about
**7.37 GH/s**, so the measured value is ~88–93% of that roof.

## 3. M4 Pro Metal baseline (MEASURED)

Full 14-algorithm run, one ABBA block, 3 s runs. Values are the mean of the
A and B medians; A/A differences were below 1%.

| Algorithm | GH/s | Algorithm | GH/s |
|---|---:|---|---:|
| Ed25519 | 0.779 | Brainpool P-256 | 0.649 |
| Cv25519 | 0.664 | Brainpool P-384 | 0.652 |
| SECP-256K1 | 0.651 | Brainpool P-512 | 0.585 |
| NIST P-256 | 0.649 | RSA-2048 | 0.389 |
| NIST P-384 | 0.651 | RSA-3072 | 0.170 |
| NIST P-521 | 0.584 | RSA-4096 | 0.086 |
| Ed448 | 0.454 | Cv448 | 0.451 |

## 4. Metal/OpenCL and Metal ablations

### 4.1 Critical finding: Metal is far slower than OpenCL

Direct ABBA on the same M4 Pro:

| Algorithm | Metal GH/s | OpenCL GH/s | OpenCL / Metal |
|---|---:|---:|---:|
| Ed25519 | 0.776–0.782 | 3.70–3.72 | **4.75x** |
| Cv25519 | 0.661 | 1.67–1.68 | **2.54x** |

`--backend auto` chooses the first registered backend, which is **Metal** on
macOS. Therefore the default M4 Pro path is currently the slow path; use
`--backend opencl` explicitly until the Metal kernel is fixed. OpenCL 1.2 is
deprecated by Apple but is present and usable on this machine.

### 4.2 Metal ablation

| Experiment | Ed25519 | Cv25519 | Conclusion |
|---|---:|---:|---|
| Block 128 / 256 | 0.9998x | 1.0226x | within noise; keep 256 |
| Early auto / off | **1.0888x** | 1.0226x (both paths are off) | keep auto |
| Slots 1 / 2 | 0.9784x (2 slots faster) | **1.0587x** (1 slot faster) | do not change default; algorithm-dependent |
| Metal / OpenCL | **0.21x** | **0.39x** | Metal needs investigation |

The Metal block sweep only covered 128 and 256; 512/1024 and all-algorithm
ablations are still unmeasured.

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

## 6. Common GPU estimate (INFERENCE)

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

## 7. Apple GPU estimate (INFERENCE)

M4 Pro is **MEASURED**; other rows are scaled by GPU-core count and an
architecture factor. Bandwidth, thermal limits and Metal/OpenCL differences
make these ±30–40%. Use `--backend opencl` on M4 Pro for the measured fast path;
the table uses the **Metal** measured baseline, so OpenCL is ~2.5–4.7x higher
for the 2 algorithms tested.

| Apple GPU | Factor vs M4 Pro | Ed25519 | Cv25519 | NIST P-521 | Brainpool P-512 | RSA-2048 | RSA-4096 |
|---|---:|---:|---:|---:|---:|---:|---:|
| M4 (10-core) | 0.60 | 0.47 | 0.40 | 0.35 | 0.35 | 0.23 | 0.052 |
| M4 Pro (16-core, measured) | 1.00 | 0.78 | 0.66 | 0.58 | 0.59 | 0.39 | 0.086 |
| M4 Max (40-core) | 2.25 | 1.75 | 1.49 | 1.31 | 1.32 | 0.88 | 0.193 |
| M3 Max (40-core) | 2.05 | 1.60 | 1.36 | 1.20 | 1.20 | 0.80 | 0.176 |
| M2 Ultra (76-core) | 3.42 | 2.66 | 2.27 | 2.00 | 2.00 | 1.33 | 0.294 |
| M1 Max (32-core) | 1.30 | 1.01 | 0.86 | 0.76 | 0.76 | 0.51 | 0.112 |

## 8. Completeness audit

This is **not** an exhaustive ablation matrix. Missing or incomplete items:

- **CUDA**: block 128/512/1024 not ABBA-paired (only initial sequential runs);
  LOP3/funnel only measured on ed25519/cv25519; slots only ed25519/cv25519;
  early-exit only selected algorithms; no 1-way/4-way ILP, grid multiplier,
  maxrregcount/launch-bounds, shared-W staging, or 32-bit/full-body loop
  experiment; ed448/cv448/v6 not measured on T4.
- **Metal**: only block 128/256, early and slots on ed25519/cv25519; no
  all-algorithm option matrix, no 512/1024 block sweep, no Metal-specific
  codegen comparison beyond OpenCL, and no Metal/CPU comparison.
- **Critical gap**: `--backend auto` selects Metal on macOS, but OpenCL is
  4.75x (ed25519) and 2.54x (cv25519) faster on this M4 Pro. Metal must be
  fixed or the auto policy changed before claiming the Apple path is optimal.

What is solid: the T4 ed25519/cv25519 codegen/early/slot/slot-size results,
T4 multi-chunk early/compact results, the full M4 Pro Metal algorithm baseline,
and the Metal/OpenCL gap.
