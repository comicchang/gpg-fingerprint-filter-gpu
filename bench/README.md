# Benchmarks

`bench.py` compares the current checkout with the pre-refactor baseline (`740efd8`) on the same
logical workload. It builds both, runs the CUDA backend, and reports median hashes per second and
end-to-end speedup.

## Requirements

- Linux with a working CUDA runtime
- CMake, a C++17 compiler, `libgcrypt`
- A GPU with enough memory for the selected window

The baseline commit is checked out into a temporary worktree; it is not part of this branch.

## Run

```bash
python3 bench/bench.py \
  --algos ed25519,cv25519 \
  --seconds 15 \
  --runs 3 \
  --window auto \
  --out /tmp/bench.json
```

Current-only run:

```bash
python3 bench/bench.py \
  --algos nistp384,nistp521 \
  --seconds 10 \
  --runs 2 \
  --window auto \
  --skip-baseline \
  --out /tmp/bench-current.json
```

`--window auto` sizes the legacy baseline to the GPU's memory. The effective window is written to
the JSON and printed in `--plan`. An explicit oversized window can OOM the baseline; the script
warns before it runs.

## Output

The JSON contains:

- `parameters`: algorithms, window, sample duration, runs, backend, host
- `summary`: per-algorithm median/min/max hashes per second
- `speedups`: current vs baseline where both ran
- `baseline_build_failed`: true when the baseline could not be built

Each measured run is a fixed-duration process; the 64-bit pattern is not expected to match. A
benchmark number is only meaningful with the machine, backend, window, and commit recorded
alongside it.

## Launch-Parameter Sweep (`block_sweep.py`)

`bench/block_sweep.py` sweeps `-w` (block size), `GPG_CUDA_GRID_MULT` (blocks per SM), and
`GPG_CUDA_MAXRREGCOUNT` against a dedicated GPU and records kernel-reported `GH/s` over a PTY:

```bash
python3 bench/block_sweep.py \
  --binary ./build/gpg-fingerprint-filter-gpu \
  --backend cuda \
  --algo nistp384 \
  --blocks 64,128,256,512 \
  --grid-mults 8,16 \
  --seconds 5
```
