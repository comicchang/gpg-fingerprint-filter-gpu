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

All **22** algorithms, one 2 s A/A ABBA block. This closes the ECDH-subkey and
v6 rows; RSA values are short-run and noisy, so the longer values above remain
the authoritative RSA rows.

| Algorithm | GH/s | Algorithm | GH/s |
|---|---:|---|---:|
| Ed25519 | 6.323 | NIST P-256 ECDH | 3.365 |
| Cv25519 | 3.473 | NIST P-384 ECDH | 3.345 |
| SECP-256K1 | 3.498 | NIST P-521 ECDH | 2.298 |
| NIST P-256 | 3.415 | Brainpool P-256 ECDH | 3.265 |
| NIST P-384 | 3.365 | Brainpool P-384 ECDH | 2.295 |
| NIST P-521 | 2.423 | Brainpool P-512 ECDH | 2.298 |
| Brainpool P-256 | 3.290 | RSA-2048 | 0.725 (noisy) |
| Brainpool P-384 | 3.340 | RSA-3072 | 0.172 (noisy) |
| Brainpool P-512 | 2.245 | RSA-4096 | 0.034 (noisy) |
| Ed448 | 1.400 | Cv448 | 1.375 |
| Ed25519-v6 | 2.300 | X25519-v6 | 2.300 |

The ECDH fingerprints use the same packet sizes and chunk counts as their
signing counterparts; measured values agree within the session noise. The v6
rows use one SHA-256 block instead of two and land at ~2.3 GH/s.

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

The ECDH-subkey and v6 rows are from a separate 2 s A/A block on the same
machine; the 14-algorithm table above remains the longer-run baseline.

| Algorithm | GH/s | Algorithm | GH/s |
|---|---:|---|---:|
| NIST P-256 ECDH | 2.045 | Brainpool P-384 ECDH | 1.378 |
| NIST P-384 ECDH | 2.048 | Brainpool P-512 ECDH | 1.363 |
| NIST P-521 ECDH | 1.393 | Ed25519-v6 | 1.353 |
| Brainpool P-256 ECDH | 2.043 | X25519-v6 | 1.353 |

The ECDH packet sizes match their signing counterparts and land in the same
range; the v6 rows use one SHA-256 block and land at ~1.35 GH/s.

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

These are 3–5 s interleaved/ABBA runs; RSA rows are noisy because keygen/JIT
can exceed the window. They are recorded for coverage, not used to change
defaults.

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
| RSA-4096 | 1.322x | 0.971x |
| Ed448 | 1.007x | 0.979x |
| Cv448 | 1.000x | 0.972x |
| NIST P-256 ECDH | 1.039x | 0.999x |
| NIST P-384 ECDH | 1.015x | 0.965x |
| NIST P-521 ECDH | 1.009x | 0.948x |
| Brainpool P-256 ECDH | 0.998x | 0.985x |
| Brainpool P-384 ECDH | 1.023x | 0.958x |
| Brainpool P-512 ECDH | 1.059x | 0.973x |
| Ed25519-v6 | 1.000x | 0.978x |
| X25519-v6 | 1.000x | 0.978x |

No default changes: RSA-2048's early result conflicts with the longer ABBA run
and the short window is not reliable; the slot sweep is mixed by algorithm.
Raw data:
[`t4-allalg-early-slots-20261201.json`](../bench/results/t4-allalg-early-slots-20261201.json),
[`t4-codegen-block-all-20261201.json`](../bench/results/t4-codegen-block-all-20261201.json),
[`t4-codegen-block-extra-20261201.json`](../bench/results/t4-codegen-block-extra-20261201.json),
[`t4-early-rsa4096-followup-20261201.json`](../bench/results/t4-early-rsa4096-followup-20261201.json).
The RSA-4096 early row uses the 12 s follow-up; the other rows use the 3–5 s
sweep.

### 5.1 All-algorithm codegen and block coverage

Interleaved 4–5 s runs, two rounds; ratio is `default / variant`, so >1 means
the optimized default is faster. The first 14 rows are signing/448 algorithms; the
ECDH-subkey and v6 rows follow. RSA rows are short-run and noisy; their
directions are not used for defaults.

**LOP3 / funnel**

| Algorithm | LOP3 | Funnel | Both |
|---|---:|---:|---:|
| Ed25519 | 1.059 | 1.056 | 1.065 |
| Cv25519 | 1.012 | 1.018 | 1.029 |
| SECP-256K1 | 1.011 | 1.011 | 1.018 |
| NIST P-256 | 1.000 | 1.006 | 1.011 |
| NIST P-384 | 1.006 | 1.012 | 1.012 |
| NIST P-521 | 0.972 | 1.008 | 0.990 |
| Brainpool P-256 | 0.999 | 1.004 | 1.010 |
| Brainpool P-384 | 0.997 | 1.001 | 1.003 |
| Brainpool P-512 | 0.981 | 1.000 | 0.998 |
| RSA-2048 | 0.716 | 1.094 | 0.803 |
| RSA-3072 | 0.736 | 1.323 | 0.914 |
| RSA-4096 | 0.720 | 0.787 | 1.114 |
| Ed448 | 0.990 | 0.990 | 0.990 |
| Cv448 | 1.000 | 1.000 | 1.004 |
| NIST P-256 ECDH | 1.038 | 1.022 | 1.032 |
| NIST P-384 ECDH | 1.037 | 1.037 | 1.046 |
| NIST P-521 ECDH | 1.000 | 1.049 | 1.011 |
| Brainpool P-256 ECDH | 1.025 | 1.008 | 1.009 |
| Brainpool P-384 ECDH | 1.009 | 1.022 | 1.015 |
| Brainpool P-512 ECDH | 0.991 | 1.002 | 0.991 |
| Ed25519-v6 | 1.000 | 1.000 | 1.000 |
| X25519-v6 | 1.000 | 1.011 | 1.000 |

**Block 128 / 512 / 1024 vs 256**

| Algorithm | 128 | 512 | 1024 |
|---|---:|---:|---:|
| Ed25519 | 1.008 | 1.014 | 1.014 |
| Cv25519 | 1.000 | 1.012 | 1.049 |
| SECP-256K1 | 1.012 | 1.018 | 1.054 |
| NIST P-256 | 1.006 | 1.012 | 1.048 |
| NIST P-384 | 1.012 | 1.024 | 1.062 |
| NIST P-521 | 1.022 | 1.017 | 1.140 |
| Brainpool P-256 | 1.012 | 1.012 | 1.050 |
| Brainpool P-384 | 1.000 | 1.012 | 1.042 |
| Brainpool P-512 | 1.017 | 1.017 | 1.135 |
| RSA-2048 | 1.203 | 1.039 | 1.304 |
| RSA-3072 | 1.502 | 0.893 | 1.468 |
| RSA-4096 | 0.824 | 1.567 | 1.655 |
| Ed448 | 1.017 | 1.032 | fail |
| Cv448 | 1.007 | 1.021 | fail |
| NIST P-256 ECDH | 1.008 | 1.014 | 1.046 |
| NIST P-384 ECDH | 0.991 | 1.008 | 1.046 |
| NIST P-521 ECDH | 1.024 | 1.007 | 1.139 |
| Brainpool P-256 ECDH | 1.015 | 1.015 | 1.056 |
| Brainpool P-384 ECDH | 1.022 | 1.036 | 1.150 |
| Brainpool P-512 ECDH | 1.045 | 1.018 | 1.165 |
| Ed25519-v6 | 1.009 | 1.032 | fail |
| X25519-v6 | 1.025 | 1.048 | fail |

For non-RSA curves the differences are at or below the run noise. Ed25519 and
the 448 algorithms favor 256; 1024 is not a stable win. RSA rows are dominated
by keygen/JIT variance. **256 remains the default.** The `fail` cells are a
hardware launch limit, not a timing: T4's SHA-256 kernels need more resources
than 1024 threads allow and return `CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES`; 256 and
512 work. The limit is recorded in
[`t4-block1024-limit-20261201.json`](../bench/results/t4-block1024-limit-20261201.json).
Raw data:
[`t4-codegen-block-all-20261201.json`](../bench/results/t4-codegen-block-all-20261201.json)
and
[`t4-codegen-block-extra-20261201.json`](../bench/results/t4-codegen-block-extra-20261201.json).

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

### 6.1 All-22 Metal block and extra early/slots

Block was measured for all **22** algorithms at 128/256/512/1024 threads,
2 s interleaved, two rounds. Ratios are `default / variant`; >1 means 256 is
faster. Most non-RSA rows are within ±5%; the only large deviations are RSA-3072
and RSA-4096, where key generation noise dominates 2 s runs. **256 remains the
default**; no block size wins consistently.

The ECDH/v6 early sweep found `--early-exit=off` 5–6% faster for NIST P-521
ECDH, Brainpool P-384 ECDH, and Brainpool P-512 ECDH; the other ECDH/v6 rows
were within noise. The slot sweep found one slot faster on all eight extra rows
(1–8%, except v6 at 1%). These are recorded but do not change the platform
defaults. Raw data:
[`local-m4pro-metal-block-all22-20261201.json`](../bench/results/local-m4pro-metal-block-all22-20261201.json),
[`local-m4pro-metal-early-extra-20261201.json`](../bench/results/local-m4pro-metal-early-extra-20261201.json),
[`local-m4pro-metal-slots-extra-20261201.json`](../bench/results/local-m4pro-metal-slots-extra-20261201.json).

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

## 9. Coverage and limits

The supported benchmark matrix is closed for **all 22 algorithms** on both
measured devices:

- **T4 CUDA**: 22-algorithm baseline; LOP3/funnel and both-disabled variants on
  all 22; block 128/512/1024 on all 22; early-exit off and two-slot variants on
  all 22.
- **M4 Pro Metal**: 22-algorithm baseline; block 128/512/1024 on all 22;
  early-exit off and two-slot variants on all 22.
- **Cross-backend check**: Metal vs OpenCL on Ed25519/Cv25519; the Metal unroll
  bug is fixed and covered by a source-structure test.
- **Hardware estimates**: the NVIDIA and non-M4 Pro Apple rows remain
  **INFERENCE**, not measurements. M4/M4 Max/M3 Max/M2 Ultra are scaled from the
  measured M4 Pro; NVIDIA rows from the measured T4. They are labeled as such.

The current source does **not** implement 1-way/4-way ILP, a grid multiplier,
`maxrregcount`/launch bounds, shared-W staging, or a 32-bit/full-body loop
switch. Those are feature experiments, not unmeasured options; adding them
would change the kernel generator and CLI. No result above depends on them.

RSA-2048/3072/4096 remain the noisiest rows because key generation and JIT can
consume a short timed window; the longer ABBA values in §3 are the authoritative
RSA baseline. All other rows use the same-session ratio and are within the
recorded A/A noise. T4 SHA-256 kernels cannot launch 1024 threads; that cell is
marked `fail`, not zero, and 256/512 are the supported block sizes.
