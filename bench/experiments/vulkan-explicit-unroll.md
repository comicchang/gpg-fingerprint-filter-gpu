# Vulkan Explicit Round Unrolling

**Status:** experimental branch `exp/vulkan-unroll` (based on `exp/perf-optimizations`).
This is the P0 fix from the Slang evaluation: it captures the unroll win without adding Slang
or any new runtime dependency.

## Why

shaderc/glslang does not honor `#pragma unroll` for the generated Vulkan SHA-1/SHA-256 loops.
The SPIR-V keeps dynamic `i` indices (`EXPAND_W(wA, i)`, `w[(i)&15]`), so the rolling schedule
stays in thread-local memory. The same class of bug was already fixed for Metal in
`pattern_compiler.cpp` (`#pragma clang loop unroll(full)`, ~4.7× on M4 Pro); Vulkan repeated it.

## Implementation

- `src/core/pattern_compiler.cpp` emits **constant-index rounds** when `dialect == Vulkan`:
  - `emit_vulkan_expand_rounds` for SHA-1 `EXPAND_W` rounds (41..59, 60..79, early-exit 60..75 /
    76..79) and the final extra-chunk rounds;
  - `emit_vulkan_wk_rounds` for the 14 precomputed rounds 2..15;
  - `emit_vulkan_extra_rounds` for intermediate SHA-1 chunks (the outer `for ch` remains, so
    code size does not multiply by `n_chunk`);
  - SHA-256's 64-round compression is expanded into 16 + 48 constant-index blocks.
- Non-Vulkan dialects keep the existing `#pragma unroll` loops unchanged.
- The generated SHA-1 Vulkan kernel now has only the grid-stride loop (and, for multi-chunk
  algorithms, the outer chunk loop); `EXPAND_W(wA, i)` is gone.

## Measured results (Apple M4 Pro, MoltenVK)

| Algorithm | Before | After | Δ |
|---|---:|---:|---:|
| `ed25519` (1 chunk) | ~0.70–0.74 GH/s | **3.76–3.88 GH/s** | **~5.2×** |
| `rsa2048` (5 chunks) | ~444–450 MH/s | **760 MH/s** | **~1.7×** |
| `ed25519-v6` (SHA-256, 1 block) | not measured | **1.18 GH/s** | — |
| `ed448` (SHA-256, 2 blocks) | not measured | **566 MH/s** | — |

Interleaved subgroup A/B after unrolling (`ed25519`, off/on/on/off/off/on, 8 s):
off median **3.79 GH/s**, on median **3.76 GH/s**. The early-exit vote is neutral/slightly
negative on MoltenVK once the shader is unrolled; the earlier **+6.64%** was measured on the
un-unrolled shader and is not additive here. Native AMD/NVIDIA Vulkan remains the deciding test
for keeping subgroup early-exit enabled by default.

Verified:
- `make check`: passes (see [`docs/FACTS.md`](../../docs/FACTS.md) for the current count), including the GLSL→SPIR-V compile and CPU shim for
  `vk_ed25519`, `vk_cv25519_2chunk`, `vk_rsa2048_5chunk`, SHA-256 v5/v6, and subgroup paths.
- 16-bit `beef` match found and host-verified on ed25519 (subgroup off/on), rsa2048,
  ed25519-v6, ed448.
- `--dump-kernel` for ed25519: 0 `#pragma unroll`, 0 `EXPAND_W(wA, i)`, only the grid loop.

## Reproduce

```bash
make -j4 BACKEND=vulkan VULKAN_SDK=/opt/homebrew
export VK_ICD_FILENAMES=/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json

# Performance (deadbeefdeadbeef has no match in the window)
GPG_VULKAN_SUBGROUP=0 ./gpg-fingerprint-filter-gpu --backend vulkan \
  -a ed25519 -b 4102444800 -t 200000000 -n 0 -w 256 deadbeefdeadbeef /tmp/vkout

# Correctness (16-bit pattern finds a host-verified match quickly)
./gpg-fingerprint-filter-gpu --backend vulkan \
  -a ed25519 -b 4102444800 -t 2000000 -n 1 -w 256 beef /tmp/vkout
```

## Caveats

- MoltenVK only; native AMD/NVIDIA and CUDA are not measured.
- Source/SPIR-V size grows: ed25519 ~177 KB, RSA2048 ~443 KB, SHA-256 ~101 KB. Compile time
  was acceptable locally but should be checked on CI and native drivers.
- The subgroup early-exit remains in the branch, but is **default-off** (`GPG_VULKAN_SUBGROUP=1`
  to opt in); its post-unroll gain is unproven on MoltenVK. Do not claim the old +6.64% on top
  of this change.
- This is an experimental branch, pushed as `origin/exp/vulkan-unroll`; not merged to master.