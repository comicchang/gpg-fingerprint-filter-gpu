# Slang vs Hand-Written GLSL: Local Vulkan A/B

**Machine:** Apple M4 Pro, MoltenVK (Vulkan 1.1 → Metal), 2026-12-04.
**Kernel:** the ed25519 1-chunk fused SHA-1 search, pattern `deadbeefdeadbeef` (no matches), 2-way
ILP, same `Chunk0Args`/push-constant layout.
**Tool:** `experiments/slang/ab/ed25519.slang` compiled with Slang v2026.23.1; the baseline is
the production `generate_fused_kernel(Vulkan, ...)` path, compiled by shaderc with
`shaderc_optimization_level_performance`.

## Result

| Variant | Representative runs (GH/s) | Median | vs baseline |
|---|---|---:|---:|
| Production GLSL (`#pragma unroll`) | 0.699, 0.698, 0.691; later 0.743, 0.743 | **~0.70–0.74** | 1.00× |
| Same GLSL, **manually expanded rounds** | 3.60, 3.62, 3.72; later 3.86, 3.87 | **~3.6–3.9** | **~5.2×** |
| Slang (`[ForceUnroll]`) | 3.63, 3.61, 3.65, 3.74, 3.67; later 3.85, 3.87 | **~3.6–3.9** | **~5.2×** |

Absolute throughput drifts ~5–10% with GPU clocks. Across the recorded samples Slang is
marginally ahead of the manually expanded control (e.g. 3.85/3.87 vs 3.76/3.73 GH/s); keep the
manual path as the control/lower bound, not the target. Slang's practical value is the higher
floor: the kernel no longer depends on the production shader's pragma/compiler behavior.

## Controls: `[ForceUnroll]` is the switch

Same binary, same 5 s runs, `controls.sh` (2026-12-04). Removing the three `[ForceUnroll]` lines
from the Slang source drops it back to the production GLSL band; `-O0` does not rescue it.

| Variant | SPIR-V | `OpLoopMerge` | GH/s |
|---|---:|---:|---:|
| Slang, `-O3`, `[ForceUnroll]` | 64,112 B | 1 | 3.87 |
| Slang, `-O3`, no `[ForceUnroll]` | 32,756 B | 4 | **0.749** |
| Slang, `-O0`, `[ForceUnroll]` | 47,852 B | 1 | 3.82 |
| Slang, `-O0`, no `[ForceUnroll]` | 27,628 B | 4 | **0.586** |
| Slang, `-emit-spirv-via-glsl`, `[ForceUnroll]` | 68,016 B | 1 | 3.80 |

The O3 with/without-attribute SPIR-V is **not** identical (64,112 vs 32,756 bytes; 1 vs 4
loops). The attribute is decisive; direct SPIR-V is not (via-GLSL also unrolls and reaches
3.80 GH/s). Single runs have ~5–10% clock drift; the 5× gap is far outside that.

## Root cause

The production GLSL uses `#pragma unroll` before the 14-, 19- and 20-round loops. glslang/shaderc
does **not** honor it for this shader:

| Variant | SPIR-V size | `OpLoopMerge` | `OpFunctionCall` | `OpIAdd` |
|---|---:|---:|---:|---:|
| GLSL, shaderc `-O` | 34,964 B | 33 | 0 | 227 |
| Slang `[ForceUnroll]` | 64,112 B | 1 | 0 | 572 |
| GLSL, manually expanded | 83,416 B | 80 | 0 | 593 |

The dynamic `for (int i = ...)` keeps `wA[(i)&15]` as a variable index; the compiler cannot
promote the 16-word schedule to registers and leaves loop/control overhead in place. Slang's
`[ForceUnroll]` makes `i` a constant, so the code becomes register-resident. The manual expansion
is retained as a control; Slang remains marginally ahead in the recorded A/B.

`[[unroll]]` + `GL_EXT_control_flow_attributes` was also tried; glslc still produced 33 loops.
The reliable fix is to **emit the rounds explicitly** (or use a compiler that honors the unroll),
not to rely on `#pragma unroll`.

## Correctness checks

- The original 16-bit `beef` run used a temporary predicate that is **not committed**; it is not
  reproducible from this branch as-is. Treat it as historical evidence, not a rerunnable test.
- Grid coverage: `fullhash.sh` generates a temporary variant whose predicate accepts every
  `h0..h4`, runs a 1M window with `GPG_VULKAN_DEBUG_COUNT`, and requires the raw match count to
  equal `total_offsets`. This is a coverage check, not a hash oracle; the committed shader still
  has the fixed DEADBEEF predicate.
- The manual-unroll variant is generated from the exact pinned baseline by `manual_unroll.py`;
  only the three loops are expanded, no semantic changes.

## Reproduce

```bash
# 1. Build the experiment branch's Vulkan backend (shaderc -O + external SPIR-V hook).
make -j4 BACKEND=vulkan VULKAN_SDK=/opt/homebrew

# 2. Build the Slang SPIR-V, use the pinned pre-unroll baseline, then run interleaved A/B.
SLANGC=/path/to/slangc ./experiments/slang/ab/bench.sh
```

`bench.sh` runs 2 interleaved pairs (glsl, manual, slang, slang, manual, glsl), 9 s each. It
writes `results.tsv` and fails on a missing `Done:` line. A `PAIRS=1` smoke run measured
0.743 / 3.86 / 3.86 GH/s (glsl / manual / slang), same ~5.2× ratio.

`baseline_ed25519.glsl` is the pre-unroll production dump pinned for reproducibility. Master now
emits explicit rounds; `manual_unroll.py` would reject a fresh dump. To refresh the fixture
deliberately, run `BASELINE=generate ./experiments/slang/ab/bench.sh` and inspect the diff.

The committed Slang shader only supports `deadbeefdeadbeef`; the script rejects other
`PATTERN` values instead of silently comparing different predicates.

The unroll control is separate:

```bash
SLANGC=/path/to/slangc RUN=1 ./experiments/slang/ab/controls.sh
```

It compiles with/without `[ForceUnroll]` at `-O3` and `-O0`, compiles via GLSL, compares the
SPIR-V loop counts, and runs each variant through the external-SPIR-V hook.

## Caveats

- MoltenVK translates SPIR-V to Metal; absolute numbers and the 5.2× ratio are properties of this
  translation stack. Native AMD/NVIDIA Vulkan is not measured.
- Only ed25519; cv25519/RSA and SHA-256 are not covered.
- The Slang kernel is a 1:1 port for this one pattern, not a production backend.
- The experiment branch adds a 12-byte push constant (`grid_stride`), an external-SPIR-V hook
  (`GPG_VULKAN_SPIRV`), and a debug count (`GPG_VULKAN_DEBUG_COUNT`). None are merged.
- This branch is based on the pre-unroll master. When merging master, combine the external-SPIR-V
  branch with the subgroup generation/fallback path in `ensure_kernel_compiled`; do not replace
  `vulkan_runner.cpp` wholesale. The pinned baseline keeps this A/B stable across that merge.
- Other GLSL compilers/drivers may honor `#pragma unroll`; this result is specific to the current
  shaderc/glslang + MoltenVK path.

## Conclusion

Slang is marginally ahead of the manual-unroll control in this A/B and gives a higher, more
stable floor: the result no longer depends on a compiler honoring a pragma. Manual expansion is
the control, not the recommended production path. Slang is the better place to carry the Vulkan
hot path forward, with the manual path kept as a regression guard.
