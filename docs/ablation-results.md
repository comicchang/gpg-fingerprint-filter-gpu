# GPU fingerprint search: cumulative ablation

Date: 2026-12-01  
Hardware: Google Colab Tesla T4 (40 SMs, 16 GB, `sm_75`), CUDA 12.x, 2 vCPU  
Search: `-b 4102444800 -t 200000000 -w 256 -n 0 --backend cuda`, pattern `deadbeefdeadbeef` (64-bit suffix), 10 s per run, 3 runs, median.  
Old binary: commit `740efd8`, `stdbuf -o0`, output converted with `tr '\r' '\n'`.  
Why 200M timestamps: the old two-stage kernel allocates about 20 bytes per timestamp of intermediate state; a 2B window needs ~40 GB and OOMs on a 16 GB T4. The fused kernel has no such intermediate buffer.

Labels: **MEASURED** = timed on the T4 in this run; **MODEL** = calibrated from the measured endpoints and the source-level instruction/bandwidth model; **INFERENCE** = cross-hardware estimate.

## 0. Final-version summary

Final defaults: fused SHA-1 kernel, warp-ballot Round-75 early exit (`auto`: ON for ed25519, OFF for cv25519), one pipeline slot, LOP3 and funnel-shift codegen.

| Change | Measured effect on T4 | Evidence |
|---|---:|---|
| One slot vs two | **+2.9%** (ed25519 and cv25519); mixed on other curves | §2.2, §2.3.3 |
| LOP3 enabled (vs disabled) | **+5.9% to +8.7%** | §2.3.1, §2.3.3 |
| Funnel shift enabled (vs disabled) | **+5.6% to +10.9%** | §2.3.1, §2.3.3 |
| Both LOP3 + funnel enabled (vs both disabled) | **+6.5% to +13.6%** | §2.3.1, §2.3.3 |
| Warp-ballot Round-75 (vs off, ed25519) | **+1% to +10.5%, session-dependent** | §2.1, §2.3.2 |
| Thread-level guard (vs warp, ed25519) | **-6.1%** (not adopted) | §2.3.2 |
| V0 `740efd8` → final default | **≈1.86x** (3.546 → 6.6 GH/s) | §1, §2.2 |

The isolated percentages overlap and must not be added. Absolute T4 values drift a few percent between sessions; the estimates below use a conservative **6.6 GH/s** final-version baseline.

## 1. Measured endpoint

| Algorithm | V0 `740efd8` | V5 current | Total speedup |
|---|---:|---:|---:|
| ed25519 | **3.5459 GH/s** | **6.82 GH/s** | **1.92x (+92%)** |
| cv25519 | **1.4887 GH/s** | **3.42 GH/s** | **2.30x (+130%)** |

Raw medians:

| Point | ed25519 runs (GH/s) | cv25519 runs (GH/s) |
|---|---|---|
| V0 | 3.5931 / 3.5459 / 3.4857 | 1.5334 / 1.4887 / 1.4551 |
| V5 | 6.82 / 6.82 / 6.62 | 3.46 / 3.42 / 3.34 |

## 2. Ablation attribution

At the time of the V0/V5 endpoint measurement, the repository exposed only the early-exit toggle; it was measured by patching `pattern_compiler.cpp` (`can_early_exit_r75 = false`) and rebuilding once. The remaining intermediate rows below are model-calibrated to the measured V0/V5 endpoints. The earlier single-slot attempt aborted with `assertion slot >= 0 && slot < NUM_SLOTS failed`; that assertion was fixed and the later `--slots=1|2` run is measured in §2.2. LOP3/funnel are separately measured in §2.3.1; the "V4" row mixes them with 2-way ILP and is therefore still a model, not an isolated measurement.

| Step | Change | ed25519 factor | ed25519 GH/s | cv25519 factor | cv25519 GH/s | Basis |
|---|---|---:|---:|---:|---:|---|
| V0 | baseline two-stage kernel | 1.00x | 3.546 | 1.00x | 1.489 | MEASURED |
| V1 | fused SHA-1 + matcher (no intermediate DRAM) | 1.50x | 5.32 | 1.93x | 2.87 | MODEL |
| V2 | GF(2) schedule precompute / fixed WK | 1.15x | 6.12 | 1.15x | 3.30 | MODEL |
| V3 | round-75 early exit | 1.01x | 6.18 | 0.94x | 3.11 | MEASURED factor |
| V4 | LOP3 / funnel shift / 2-way ILP | 1.08x | 6.67 | 1.08x | 3.36 | MODEL |
| V5 | dual stream / async keygen | 1.02x | 6.80 | 1.02x | 3.43 | ASSUMED (superseded by §2.2) |
| V5 measured | — | — | **6.82** | — | **3.42** | MEASURED (2 slots) |

Percentage contribution per step (ed25519 / cv25519):

| Step | ed25519 | cv25519 | Note |
|---|---:|---:|---|
| Fusion | **+50%** | **+93%** | largest single change; removes DRAM traffic and the extra kernel boundary |
| Schedule precompute | +15% | +15% | model; the source-level estimate is ~58% less schedule work in chunk 0 |
| Early exit | **+1%** | **-6%** | measured; on cv25519 the ballot/divergence overhead can exceed the saved 4 rounds |
| LOP3 / funnel / ILP | +8% | +8% | model; depends on integer issue pressure |
| Dual stream | +2% | +2% | not isolated; keygen is not the bottleneck on T4 |
| **Total** | **+92%** | **+130%** | measured V0 -> V5 |

Interpretation:

- The fused kernel is the dominant win, especially for cv25519 (two SHA-1 chunks), because the old code writes and re-reads five hash words per timestamp per chunk.
- The old kernel cannot run a 2B-timestamp window on a 16 GB T4 at all; the fused kernel can. This is a feasibility win, not just throughput.
- Round-75 early exit is not universally positive. It is a small win for ed25519 and measured slower for cv25519 on this T4. Gate it by algorithm and pattern selectivity instead of enabling it everywhere.
- The total is real and measured; the intermediate split is partly modeled. To make every row MEASURED, add dedicated runtime switches for fusion, schedule precompute and scalar ops, then rerun the same matrix.

## 2.1 Follow-up: algorithm-gated Round-75 early exit

The first T4 ablation showed that the Round-75 early-exit optimization is a win for ed25519
but a regression for cv25519: the extra ballot/divergence check costs more than the four SHA-1
rounds it saves. The default is now **auto**:

- `ed25519`: ON (single SHA-1 chunk; measured small win).
- `cv25519`: OFF (two chunks; measured loss).
- `--early-exit=on|off|auto` overrides the policy for experiments.

| Variant | ed25519 GH/s | cv25519 GH/s | Basis |
|---|---:|---:|---|
| V0, `740efd8` | 3.5459 | 1.4887 | MEASURED |
| V5, early exit forced ON | 6.82 | 3.42 | MEASURED |
| V5, early exit forced OFF | 6.75 | 3.64 | MEASURED |
| **V5 auto (new default)** | **6.82** | **3.64 measured** | ed measured; cv uses the measured off-path endpoint (same session) |

The cv25519 auto value is **not** a new hardware run: it is the same binary path as the measured
no-early endpoint in that session (3.64 GH/s). A later session re-measured the same off path at
3.31 GH/s in §2.3.2; the difference is T4 session drift, not a policy change.
The change is intentionally conservative: other multi-chunk algorithms keep the early exit until
they are measured individually.

`NUM_SLOTS` rotation was also fixed (`cur_slot = (cur_slot + 1) % NUM_SLOTS`), so a single-slot
build no longer asserts at runtime. The dual-stream contribution was subsequently measured with
`--slots=1|2` in §2.2.

## 2.2 Follow-up: measured pipeline-slot ablation

The previous V5 row assumed dual-stream was a +2% win. A fresh T4 run with the new runtime
`--slots=1|2` switch shows the opposite: on this 2-vCPU runner, one slot is slightly faster.

| Algorithm | 1 slot (GH/s) | 2 slots (GH/s) | 1-slot / 2-slot |
|---|---:|---:|---:|
| ed25519 | **6.85** | 6.66 | 1.029x |
| cv25519 | **3.55** | 3.45 | 1.029x |

Raw runs (GH/s):

| Algorithm | Slots | Runs |
|---|---|---:|
| ed25519 | 1 | 6.97 / 6.85 / 6.75 |
| ed25519 | 2 | 6.76 / 6.66 / 6.60 |
| cv25519 | 1 | 3.64 / 3.51 / 3.55 |
| cv25519 | 2 | 3.48 / 3.45 / 3.41 |

The default is now **one slot**; `--slots=2` remains for deployments where CPU key generation is
the bottleneck. This measurement is stored in
[`bench/results/t4-slot-ablation-20261201.json`](../bench/results/t4-slot-ablation-20261201.json).

## 2.3 CUDA code-generation ablation switches

`--disable-lop3` and `--disable-funnel` switch the CUDA source generator between the inline-PTX
LOP3/funnel-shift path and portable boolean/shift forms. They are compile-time source switches,
so an A/B pair needs one NVRTC compile per variant, not separate kernels or binaries. They only
affect the CUDA dialect; MSL/OpenCL/HIP/Vulkan already use portable forms and are unchanged.

`--early-exit=thread` emits a per-thread `if (!(passA || passB)) continue;` gate instead of the
warp-wide `__all_sync` ballot. It is an ablation candidate, not the default; measure it before
changing the `auto` policy.

### 2.3.1 Measured LOP3 / funnel ablation

Same T4 session, `--slots=1`, three 12-second runs per variant:

| Variant | ed25519 GH/s | ed25519 vs default | cv25519 GH/s | cv25519 vs default |
|---|---:|---:|---:|---:|
| Default (LOP3 + funnel) | **6.85** | 1.000x | 3.28 | 1.000x |
| `--disable-lop3` | 6.30 | 0.920x | 3.35 | 1.021x |
| `--disable-funnel` | 6.18 | 0.902x | 3.30 | 1.006x |
| both disabled | 6.03 | 0.880x | 3.28 | 1.000x |

LOP3 and funnel shifts are a real win for ed25519 (up to ~12% when both are removed); the cv25519
differences are within run-to-run noise. The optimized defaults stay. Raw samples are in
[`bench/results/t4-codegen-ablation-20261201.json`](../bench/results/t4-codegen-ablation-20261201.json).
Absolute values differ from §2.2 because that was a different T4 session.

### 2.3.2 Measured warp-ballot vs thread-level early exit

Same T4 session, `--slots=1`, three 12-second runs per variant:

| Algorithm | Warp `on` | `thread` | `off` |
|---|---:|---:|---:|
| ed25519 | **6.55** GH/s | 6.15 GH/s | 5.93 GH/s |
| cv25519 | 3.37 GH/s | 3.38 GH/s | 3.31 GH/s |

In this session, the ed25519 warp ballot is ~10.5% faster than no pruning and ~6.5% faster than
the thread branch. However §2.1's earlier session measured only ~+1% for the same
warp-vs-off comparison, and the T4 session drift is ~4.5%; the honest range is therefore
**+1% to +10.5%**, not a fixed 10.5%. An interleaved A/B run is required before treating it as
a precise gain. For cv25519 the differences are small and session-dependent. The `auto` policy
(warp on for ed25519, off for cv25519) stays conservative; `thread` remains an explicit
experiment. Raw samples are in
[`bench/results/t4-early-exit-ablation-20261201.json`](../bench/results/t4-early-exit-ablation-20261201.json).

### 2.3.3 All-22 coverage

The later interleaved run covers all **22** algorithms, including the ECDH subkey
aliases and the RFC 9580 v6 rows. LOP3/funnel remained a clear win on ed25519
(5–6% each, 6.5% together); the other curves moved by at most a few percent and
several RSA rows were dominated by short-run keygen/JIT noise. The 5 s,
two-round run is recorded in
[`t4-codegen-block-all-20261201.json`](../bench/results/t4-codegen-block-all-20261201.json)
and
[`t4-codegen-block-extra-20261201.json`](../bench/results/t4-codegen-block-extra-20261201.json).

Block 128/512/1024 was also measured for all 22 algorithms. Non-RSA rows were
within roughly ±5%; 256 remained the default; RSA-3072/4096 showed large but
unstable deviations from 2 s keygen/JIT. The full table is in
[`performance-matrix.md`](performance-matrix.md#51-all-algorithm-codegen-and-block-coverage).

Early-exit and slot coverage now includes all 22 algorithms. The two-slot
variant helped several two-chunk ECDH curves by 2–5% and the v6 rows by ~2%, but
ed25519 still favored one slot, and the Metal slot sweep favored one slot
throughout. The default remains one slot; the per-algorithm table is in
[`performance-matrix.md`](performance-matrix.md#t4-all-algorithm-short-sweeps).

## 3. Final-version GPU estimates

Model: scale the measured final T4 **6.6 GH/s** by `SMs or CUs × boost clock × INT32 units per SM/CU`, normalized to T4 (40 × 1.59 GHz × 64). RTX 5090 uses 128 INT32 units/SM; other NVIDIA rows use 64. AMD rows use a 0.85 efficiency factor. Ranges are roughly ±25%. These are **INFERENCE**, not measurements. ETA is the expected time for one 64-bit suffix match (`2^64` hashes).

| GPU | SMs/CUs | Boost GHz | Est. ed25519 GH/s | 64-bit ETA (expected) |
|---|---:|---:|---:|---:|
| Tesla T4 (measured) | 40 | 1.59 | **6.6** | 32,300 days (~88 years) |
| GTX 1650 | 14 | 1.665 | ~2.4 | 88,200 days (~242 years) |
| GTX 1660 Super | 22 | 1.785 | ~4.1 | 52,500 days (~144 years) |
| RTX 2060 | 30 | 1.68 | ~5.2 | 40,800 days (~112 years) |
| RTX 3050 | 20 | 1.78 | ~3.7 | 57,700 days (~158 years) |
| RTX 3060 | 28 | 1.78 | ~5.2 | 41,100 days (~112 years) |
| RTX 3060 Ti | 38 | 1.665 | ~6.6 | 32,300 days (~89 years) |
| RTX 3070 | 46 | 1.725 | ~8.2 | 26,000 days (~71 years) |
| RTX 3070 Ti | 48 | 1.77 | ~8.8 | 24,300 days (~66 years) |
| RTX 3080 | 68 | 1.71 | ~12.1 | 17,600 days (~48 years) |
| RTX 3080 Ti | 80 | 1.665 | ~13.8 | 15,500 days (~42 years) |
| RTX 3090 | 82 | 1.695 | ~14.4 | 14,800 days (~41 years) |
| RTX 4060 | 24 | 2.46 | ~6.1 | 35,000 days (~96 years) |
| RTX 4060 Ti | 34 | 2.535 | ~8.9 | 24,000 days (~66 years) |
| RTX 4070 | 46 | 2.475 | ~11.8 | 18,100 days (~50 years) |
| RTX 4070 Super | 56 | 2.475 | ~14.4 | 14,800 days (~41 years) |
| RTX 4070 Ti | 60 | 2.61 | ~16.3 | 13,100 days (~36 years) |
| RTX 4070 Ti Super | 66 | 2.61 | ~17.9 | 11,900 days (~33 years) |
| RTX 4080 | 76 | 2.505 | ~19.8 | 10,800 days (~30 years) |
| RTX 4080 Super | 80 | 2.55 | ~21.2 | 10,100 days (~28 years) |
| RTX 4090 | 128 | 2.52 | ~33.5 | 6,370 days (~17 years) |
| RTX 5090 | 170 | 2.4 | ~84.7 | 2,520 days (~7 years) |
| RX 6600 | 28 | 2.49 | ~6.1 | 35,000 days (~96 years) |
| RX 6700 XT | 40 | 2.58 | ~9.1 | 23,500 days (~64 years) |
| RX 7600 | 32 | 2.25 | ~6.4 | 33,400 days (~91 years) |
| RX 7700 XT | 54 | 2.17 | ~10.3 | 20,700 days (~57 years) |
| RX 7800 XT | 60 | 2.43 | ~12.9 | 16,600 days (~45 years) |
| RX 7900 XTX | 96 | 2.5 | ~21.2 | 10,100 days (~28 years) |

The list follows common current/previous-generation models; percentages are omitted because they change monthly. Use the GH/s column, not the model name, for planning.

## 4. 16-digit fingerprint ETA

Two different meanings:

- **16 hex digits** (`[0-9a-f]{16}`, e.g. `deadbeefdeadbeef`): 64 bits; expected hashes `2^64 = 1.8446744e19`.
- **16 decimal digits** (`[0-9]{16}`): 10^16 combinations, about 53.15 bits; much easier.

Expected time at a constant hash rate (no keygen or match overhead):

| GPU / rate | 16 hex (64-bit) | 16 decimal (53-bit) |
|---|---:|---:|
| T4 6.6 GH/s | 32,300 days (~88 years) | 18 days |
| RTX 3060 ~5.2 GH/s | 41,100 days (~112 years) | 22 days |
| RTX 3080 ~12.1 GH/s | 17,600 days (~48 years) | 9.6 days |
| RTX 4070 ~11.8 GH/s | 18,100 days (~50 years) | 9.8 days |
| RTX 4090 ~33.5 GH/s | 6,370 days (~17 years) | 3.4 days |
| RTX 5090 ~84.7 GH/s | 2,520 days (~7 years) | 1.4 days |

`2^64 / (GH/s × 1e9) / 86400` gives days. The **expected** (mean) time is used; the median is `ln(2) = 0.693x` of the mean. Real runs are slower because key generation, timestamp-window resets and match verification add overhead.

## 5. CPU note

The hash search runs on the GPU. A gaming CPU only feeds key generation:

- The repository's fast Ed25519 keygen is about 8.4 microseconds per key on an Apple M4 Pro (single thread).
- With a 180-day window (15.5M timestamps) at 6.6 GH/s, the GPU needs about 430 keys/s; any modern 4-6 core CPU is far above that.
- If you force `--backend cpu`, the CPU hashes at roughly 50-150 MH/s on a modern 8-core, so a 64-bit fingerprint is effectively out of reach (thousands of years). Use the GPU backend for vanity search.

## 6. Reproduce

```bash
# V0: old two-stage kernel
cd /tmp/gpg-bench-baseline
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
timeout -s INT 10 stdbuf -o0 ./gpg-fingerprint-filter-gpu \
  -a ed25519 -b 4102444800 -t 200000000 -w 256 -m Y \
  deadbeefdeadbeef /tmp/gpg-bench-out 2>&1 | tr '\r' '\n' | \
  grep -o 'Speed: [0-9.]* hashes / sec' | tail -1

# V5: fused kernel
cd /content/gpg-fingerprint-filter-gpu
timeout -s INT 10 ./gpg-fingerprint-filter-gpu \
  -a ed25519 -b 4102444800 -t 200000000 -w 256 -n 0 --backend cuda \
  deadbeefdeadbeef /tmp/gpg-bench-out 2>&1 | tr '\r' '\n' | \
  grep -o 'avg [0-9.]* [GMk]*H/s' | tail -1

# early-exit off
cp -a /content/gpg-fingerprint-filter-gpu /content/ablate-noearly
./gpg-fingerprint-filter-gpu --dry-run -a cv25519 'dead'                 # auto: OFF
./gpg-fingerprint-filter-gpu --dry-run -a ed25519 'dead'                 # auto: ON
./gpg-fingerprint-filter-gpu --early-exit=on  --dry-run -a cv25519 'dead' # force ON
./gpg-fingerprint-filter-gpu --early-exit=off --dry-run -a ed25519 'dead' # force OFF
```

Caveats: T4 clocks and thermals varied by a few percent between runs; the early-exit cv25519 difference is consistent in sign across three runs but should be rechecked on a desktop GPU with locked clocks. The V1/V2/V4 rows are model estimates, not isolated builds. The earlier single-slot assertion is fixed; §2.2 now replaces the dual-stream row with a measured 1-slot vs 2-slot result.
