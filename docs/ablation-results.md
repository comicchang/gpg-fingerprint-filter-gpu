# GPU fingerprint search: cumulative ablation

Date: 2026-12-01  
Hardware: Google Colab Tesla T4 (40 SMs, 16 GB, `sm_75`), CUDA 12.x, 2 vCPU  
Search: `-b 4102444800 -t 200000000 -w 256 -n 0 --backend cuda`, pattern `deadbeefdeadbeef` (64-bit suffix), 10 s per run, 3 runs, median.  
Old binary: commit `740efd8`, `stdbuf -o0`, output converted with `tr '\r' '\n'`.  
Why 200M timestamps: the old two-stage kernel allocates about 20 bytes per timestamp of intermediate state; a 2B window needs ~40 GB and OOMs on a 16 GB T4. The fused kernel has no such intermediate buffer.

Labels: **MEASURED** = timed on the T4 in this run; **MODEL** = calibrated from the measured endpoints and the source-level instruction/bandwidth model; **INFERENCE** = cross-hardware estimate.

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

The current repository does not expose per-optimization build switches. We measured the early-exit toggle by patching `pattern_compiler.cpp` (`can_early_exit_r75 = false`) and rebuilt once; the remaining intermediate rows are model-calibrated to the measured V0/V5 endpoints. The single-slot build was attempted but aborts with `assertion slot >= 0 && slot < NUM_SLOTS failed`, so the dual-stream contribution is not isolated.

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
| **V5 auto (new default)** | **6.82** | **3.64 expected** | ed measured; cv uses the measured no-early endpoint |

The cv25519 auto value is **not a new hardware run**: it is the same binary path as the measured
no-early endpoint. A fresh T4/desktop run should replace “expected” with a measured number.
The change is intentionally conservative: other multi-chunk algorithms keep the early exit until
they are measured individually.

`NUM_SLOTS` rotation was also fixed (`cur_slot = (cur_slot + 1) % NUM_SLOTS`), so a single-slot
build no longer asserts at runtime; this makes the dual-stream contribution measurable in a
future ablation.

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

For ed25519, the warp ballot is ~10.5% faster than no pruning and ~6.5% faster than the
thread-level branch. For cv25519 the differences are small and session-dependent. The `auto`
policy (warp on for ed25519, off for cv25519) stays unchanged; `thread` remains an explicit
experiment. Raw samples are in
[`bench/results/t4-early-exit-ablation-20261201.json`](../bench/results/t4-early-exit-ablation-20261201.json).

## 3. Common gaming GPU estimate

Model: scale the measured T4 6.82 GH/s by `SMs or CUs × boost clock × INT32 units per SM/CU`, normalized to T4 (40 × 1.59 GHz × 64). AMD rows use a 0.85 efficiency factor. Ranges are roughly ±25%. These are **INFERENCE**, not measurements.

| GPU | SMs/CUs | Boost GHz | Est. ed25519 GH/s | 64-bit fingerprint ETA (expected) |
|---|---:|---:|---:|---:|
| Tesla T4 (measured) | 40 | 1.59 | **6.82** | 31,300 days (~86 years) |
| GTX 1650 | 14 | 1.665 | ~2.5 | 85,400 days (~234 years) |
| GTX 1660 Super | 22 | 1.785 | ~4.2 | 50,700 days (~139 years) |
| RTX 2060 | 30 | 1.68 | ~5.4 | 39,500 days (~108 years) |
| RTX 3060 | 28 | 1.78 | ~5.3 | 39,900 days (~109 years) |
| RTX 3060 Ti | 38 | 1.665 | ~6.8 | 31,500 days (~86 years) |
| RTX 3070 | 46 | 1.725 | ~8.5 | 25,100 days (~69 years) |
| RTX 3080 | 68 | 1.71 | ~12.5 | 17,100 days (~47 years) |
| RTX 4060 | 24 | 2.46 | ~6.3 | 33,700 days (~92 years) |
| RTX 4060 Ti | 34 | 2.535 | ~9.2 | 23,100 days (~63 years) |
| RTX 4070 | 46 | 2.475 | ~12.2 | 17,500 days (~48 years) |
| RTX 4080 | 76 | 2.505 | ~20.4 | 10,460 days (~29 years) |
| RTX 4090 | 128 | 2.52 | ~34.6 | 6,170 days (~17 years) |
| RTX 5090 | 170 | 2.4 | ~87.5 | 2,440 days (~6.7 years) |
| RX 6600 | 28 | 2.49 | ~6.4 | 33,600 days (~92 years) |
| RX 6700 XT | 40 | 2.58 | ~9.4 | 22,700 days (~62 years) |
| RX 7800 XT | 60 | 2.43 | ~13.3 | 16,100 days (~44 years) |
| RX 7900 XTX | 96 | 2.5 | ~21.9 | 9,760 days (~27 years) |

The list follows the common models in the Steam Hardware Survey; percentages are omitted because they change monthly. Use the GH/s column, not the model name, for planning.

## 4. 16-digit fingerprint ETA

Two different meanings:

- **16 hex digits** (`[0-9a-f]{16}`, e.g. `deadbeefdeadbeef`): 64 bits; expected hashes `2^64 = 1.8446744e19`.
- **16 decimal digits** (`[0-9]{16}`): 10^16 combinations, about 53.15 bits; much easier.

Expected time at a constant hash rate (no keygen or match overhead):

| GPU / rate | 16 hex (64-bit) | 16 decimal (53-bit) |
|---|---:|---:|
| T4 6.82 GH/s | 31,300 days (~86 years) | 17.0 days |
| RTX 3060 ~5.3 GH/s | 39,900 days (~109 years) | 21.8 days |
| RTX 3080 ~12.5 GH/s | 17,100 days (~47 years) | 9.3 days |
| RTX 4070 ~12.2 GH/s | 17,500 days (~48 years) | 9.5 days |
| RTX 4090 ~34.6 GH/s | 6,170 days (~17 years) | 3.4 days |
| RTX 5090 ~87.5 GH/s | 2,440 days (~6.7 years) | 1.3 days |

`2^64 / (GH/s × 1e9) / 86400` gives days. The **expected** (mean) time is used; the median is `ln(2) = 0.693x` of the mean. Real runs are slower because key generation, timestamp-window resets and match verification add overhead.

## 5. CPU note

The hash search runs on the GPU. A gaming CPU only feeds key generation:

- The repository's fast Ed25519 keygen is about 8.4 microseconds per key on an Apple M4 Pro (single thread).
- With a 180-day window (15.5M timestamps) at 7 GH/s, the GPU needs about 450 keys/s; any modern 4-6 core CPU is far above that.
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
