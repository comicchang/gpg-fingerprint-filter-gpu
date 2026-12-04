# CUDA 4-way ILP Ablation (Study Only)

**Status:** measurement/study. No production code change. The 4-way kernel is a standalone
artifact, not wired into `src/core/pattern_compiler.cpp`.

## Why

The production CUDA kernel evaluates two timestamps per thread (2-way ILP). The 2-way kernel is
already close to the Turing INT32 issue ceiling; Blackwell's unified INT32 pipes might benefit
from more independent lanes, but the extra live state could cost occupancy.

## Measured (Godbolt nvcc, no NVIDIA GPU)

Source: [`bench/experiments/cuda-4way/sha1_4way.cu`](../bench/experiments/cuda-4way/sha1_4way.cu)
(same round macros, job layout and Round-75 early exit as the production kernel, four lanes A/B/C/D).

`-Xptxas=-v`:

| kernel | sm_75 | sm_86 | sm_120 |
|---|---:|---:|---:|
| 2-way registers | 56 | 40 | 40 |
| 4-way registers | **95** | **95** | **92** |
| spill stores/loads (both) | 0 / 0 | 0 / 0 | 0 / 0 |
| stack frame (both) | 0 B | 0 B | 0 B |

- No spills and no local-memory traffic; the 4-way kernel is genuinely register-resident.
- Inferred occupancy: 21 resident warps for 4-way, i.e. **43.8%** of the sm_86/sm_120 maximum
  (48 warps) and **65.6%** of the sm_75 maximum (32 warps). This is arithmetic from the register
  counts, not a profiler measurement.
- Independent-chain budget per SM: 2-way `48 × 2 = 96`; 4-way `21 × 4 = 84` on Ampere/Blackwell.
  The 4-way version buys fewer in-flight independent chains in this register budget.

## PTX findings

- `lop3.b32` immediates survive: `0xca` (Ch), `0x96` (xor3), `0xe8` (Maj).
- `__funnelshift_l` survives as `shf.l.wrap.b32`; no `shl`/`shr`/`or` rotation fallback on
  sm_75/sm_86.
- PTX totals scale 1.94× (`1,542 → 2,994` on sm_75/86; `1,441 → 2,791` on sm_120); per-lane
  `shf`/`add`/`and` counts are exactly 2.00×. `ld.param` is unchanged, confirming the same job
  layout.

## Not available

- **SASS instruction counts and ptxas scheduling**: the Compiler Explorer API returns host x86-64
  assembly, not SASS. No local `nvcc`/`cuobjdump`/`nvdisasm` and no NVIDIA GPU.
- **Runtime throughput/occupancy**: requires real sm_86/sm_120 hardware.

## Decision

Do not integrate 4-way ILP yet. The 2-way kernel is already at 88–93% of the T4 INT32 issue
ceiling; the 4-way version raises register pressure roughly 2× and lowers inferred occupancy.
Revisit only with an interleaved A/B on a real RTX 4090/5090 (and ideally the same 22-algorithm
matrix) before touching `pattern_compiler.cpp`.

## Reproduce

```bash
# Local CUDA toolkit:
nvcc -arch=sm_120 -Xptxas=-v -std=c++17 -c bench/experiments/cuda-4way/sha1_4way.cu -o /tmp/4way.o
nvcc -arch=sm_120 -ptx -std=c++17 bench/experiments/cuda-4way/sha1_4way.cu -o /tmp/4way.ptx
```

The measurement used Compiler Explorer `nvcc128u1` for sm_75/sm_86 and `nvcc134u2` for sm_120;
the report is in `/tmp/cuda-ilp-report.md` in the experiment session (not committed).
