# Kernel Provider Seam (P1)

**Status:** design note only. No code or ABI change yet. Oracle re-scoped P1 from a multi-day
enum/ABI refactor to an output-neutral seam, and P1.5 (external SPIR-V / Slang provider) is
deferred until there is a consumer.

## Decision

Do **not** split `GpuBackendKind` into separate identity/dialect enums, bump the plugin ABI, or
add a manifest contract now. The existing `KernelDialect` table already covers the five
dialects; the only real duplication is the backend JIT/cache/job-upload skeleton, and P2 did not
need that refactor. Adding a seam without a caller would be dead code.

Add the seam when one of these appears:

1. an external SPIR-V provider (Slang or another offline compiler) is actually callable;
2. a native backend needs to pass job-layout/capability data across the plugin boundary;
3. a second consumer of the generated kernel artifact (cache, validator, or CI) exists.

## Contract to add then

Keep the job layout single-owned by `pattern_compiler.hpp` + the generated `KernelJobArgs`
structs + the per-backend `static_assert`s.

```cpp
struct KernelOptions {
    GpuBackendKind dialect;   // codegen dialect, not runtime/plugin identity
    uint32_t n_chunk;         // SHA-1 chunks or SHA-256 blocks
    bool vulkan_subgroup;     // explicit opt-in; default false
};

struct KernelArtifact {
    std::string source;                 // generated GLSL/CUDA/MSL
    std::optional<std::vector<uint32_t>> spirv; // only for an offline SPIR-V provider
};
```

- `GpuBackendKind` stays the runtime/plugin identity for now; it is also the current codegen
  selector. Do not bump the plugin ABI unless `GpuBackendPluginV1` or `GpuDeviceInfo` changes.
- `n_chunk` is the cache key. SHA-256 source has a 1/2-block fast path and a 2..48-block path;
  do not compile one kernel per block count.
- Any external SPIR-V path must carry a digest over
  `{dialect, pattern, sha256, n_chunk, caps}`; without it a stale/wrong kernel can produce false
  matches. No `GPG_VULKAN_SPIRV`-style CLI is added until the digest and load path are defined.

## Gate before accepting P1 code

- `--dump-kernel` byte-identical for the existing Vulkan cases and all four dialects.
- Existing source-text assertions stay green.
- No ABI bump; no CLI change; no new runtime dependency.
- `make check` (current baseline; exact assertion count lives in [`FACTS.md`](FACTS.md)).
- If external SPIR-V is enabled: SHA-256/SPIR-V validation plus a negative stale-kernel test.

## Deferred

- **P1.5**: manifest/Slang provider. No consumer; defer until native/CI shader compile time or
  an offline codegen requirement is measured.
- **P3**: native AMD/NVIDIA Vulkan validation is a P0 merge gate (protocol in
  `bench/experiments/vulkan-subgroup-early-exit.md`); 4-way CUDA ILP stays standalone until Ada/Blackwell hardware
  exists.