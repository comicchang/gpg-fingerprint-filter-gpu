# Modular Hot-Loadable Backend Plugins, KernelDialect & Vulkan Compute Spec

## 1. Objective

Make `gpg-fingerprint-filter-gpu` genuinely modular, zero-bloat at runtime, and cleanly decoupled:

1. **Hot-Loadable Backend Plugin Modules (`dlopen` / `backends/libgpg_backend_<name>.{so,dylib}`)**:
   - **Main binary (`gpg-fingerprint-filter-gpu`)** links ONLY `libgcrypt`, `pthread`, `libdl` (`-ldl` on Linux), and embeds the zero-dependency **`cpu`** backend as a built-in fallback.
   - **GPU backends** (`metal`, `cuda`, `hip`, `opencl`, `vulkan`) are compiled as **independent shared modules** (`backends/libgpg_backend_<name>.dylib` on macOS, `.so` on Linux) **only for SDKs auto-detected at build time**.
   - At runtime, `gpu_runner.cpp` discovers plugins in `<exe_dir>/backends/` (or `GPG_FILTER_BACKEND_DIR`), loads them via `dlopen(..., RTLD_NOW | RTLD_LOCAL)`, and queries a versioned C ABI symbol `gpg_filter_backend_v1()`.
   - **Driver-fault isolation**: If a plugin's runtime driver (`libcuda.so.1`, `libamdhip64.so`, `libvulkan.so.1`, etc.) is absent on the target host, `dlopen` fails gracefully for *that* plugin without breaking the main executable or other backends!
   - Also support `STATIC_BACKENDS=1` (optional compile flag) for single-binary builds if ever needed.

2. **Clean Frontend / Backend Decoupling**:
   - **Shared Runner Utilities** in `gpu_runner.hpp/.cpp`: `GpuMatchBuffer`, `PreparedSearchJob`, `prepare_search_job()`, and `collect_matched_timestamps()` — shared by all 6 backends (`cuda`, `hip`, `metal`, `opencl`, `vulkan`, `cpu`).
   - **Data-Driven `KernelDialect`** in `pattern_compiler.cpp`: parameterizes all 5 GPU dialects (`Cuda`, `Hip`, `Metal`, `OpenCl`, `Vulkan`) with a single `KernelDialect` table and clean `JOB_C0` / field-access helpers (eliminating fragile post-hoc string replacement like `opencl_deref_job()`).
   - **Zero hot-path overhead**: `GpuDeviceRunner` virtual calls and `dlopen` happen only at startup / per-batch submission; GPU kernels remain 100% static JIT-specialized fused code.

3. **Add Vulkan Compute Backend (`vulkan`)**:
   - `GpuBackendKind::Vulkan` emitting **pure GLSL 4.50** (pure 32-bit grid-stride loop — no `int64` extension required; `layout(local_size_x_id = 0) in;` specialization constant; `std430` buffers + 8-byte push constants; `atomicAdd`).
   - `vulkan_runner.cpp` compiled as `backends/libgpg_backend_vulkan.{so,dylib}` with runtime GLSL→SPIR-V compilation (`libshaderc` when detected, or `glslangValidator -V --stdin -S comp` fallback).

---

## 2. Plugin C ABI & Hot-Loading (`gpu_runner.hpp` / `gpu_runner.cpp`)

### Plugin ABI (`gpu_backend_plugin.hpp` or inside `gpu_runner.hpp`)
```cpp
#define GPG_FILTER_PLUGIN_ABI_VERSION 1u

struct GpuBackendPluginV1 {
    uint32_t abi_version; // must equal GPG_FILTER_PLUGIN_ABI_VERSION
    const char *name;     // "cuda" | "hip" | "metal" | "opencl" | "vulkan"
    std::vector<GpuDeviceInfo> (*list_devices)();
    std::unique_ptr<GpuDeviceRunner> (*create_runner)(int device_ordinal,
                                                      u32 time_offset,
                                                      u32 thread_per_block,
                                                      const CompiledPattern &pattern);
};

extern "C" const GpuBackendPluginV1 *gpg_filter_backend_v1();
```
*(Note: `list_devices` and `create_runner` are called from the same C++17 standard library toolchain on the host; `abi_version` guards against stale plugin binaries.)*

### Discovery & Lifecycle (`gpu_runner.cpp`)
1. Determine plugin search directory:
   - `GPG_FILTER_BACKEND_DIR` environment variable (if non-empty)
   - `<executable_dir>/backends` (resolved via `_NSGetExecutablePath` on macOS, `/proc/self/exe` on Linux)
   - `./backends` fallback
2. Scan for `libgpg_backend_*.dylib` (macOS) or `libgpg_backend_*.so` (Linux) matching known backend probe order (`metal`, `cuda`, `hip`, `opencl`, `vulkan`).
3. `dlopen(path, RTLD_NOW | RTLD_LOCAL)`:
   - On failure: record diagnostic string (`dlerror()`) per backend name so `--device-info` or explicit `--backend <name>` can explain *why* a plugin couldn't load (e.g. missing driver), while `auto` silently skips it and falls back cleanly.
   - Lookup `gpg_filter_backend_v1`, verify `abi_version == GPG_FILTER_PLUGIN_ABI_VERSION`, register in the runtime backend table.
   - Always register built-in `"cpu"` last as the guaranteed fallback.
4. Note on `Dockerfile`: Update `Dockerfile` runtime stage (if `Dockerfile` builds the binary) to also `COPY --from=builder /src/backends /usr/local/bin/backends` (and keep `ldd` smoke test passing, or note `backends/libgpg_backend_cuda.so` carries the `-lnvrtc -lcuda` dependency!).

---

## 3. Shared Runner Utilities & `KernelDialect`

### Shared Helpers (`gpu_runner.hpp/.cpp`)
- `GpuMatchBuffer` (`u32 count; u32 offsets[64];`)
- `PreparedSearchJob` + `prepare_search_job(key, pattern, base_time, time_offset)`
- `collect_matched_timestamps(mb, base_time, total_offsets)`

### `KernelDialect` (`pattern_compiler.cpp`)
Unify `Cuda`, `Hip`, `Metal`, `OpenCl`, `Vulkan` under a `KernelDialect` struct:
- Avoid string-replacement hacks (`opencl_deref_job`) by using dialect-aware field accessors (`job_c0`, `job_extra`, `last_wk`) directly during emission.
- For `Vulkan` (`#version 450`):
  - Flat `u32 w[32]` in `Sha256JobBuf` (`std430`) instead of `u32 w[2][16]`.
  - Pure 32-bit overflow-safe grid-stride loop (`u32 offA = tid * 2u; ... if (offA > 0xFFFFFFFFu - step) break; offA += step;`).
  - `layout(local_size_x_id = 0) in;` specialization constant for `thread_per_block`.
  - `layout(push_constant) uniform Push { uint base_time; uint total_offsets; } params;`.

---

## 4. Build System Auto-Detection (`Makefile` & `CMakeLists.txt`)

- **Auto-detected plugins**:
  - `metal` (`backends/libgpg_backend_metal.dylib`): Darwin
  - `opencl` (`backends/libgpg_backend_opencl.{dylib,so}`): OpenCL framework (Darwin) or `CL/cl.h` + `-lOpenCL` (Linux)
  - `cuda` (`backends/libgpg_backend_cuda.so`): `cuda.h` + `nvrtc.h`
  - `hip` (`backends/libgpg_backend_hip.so`): `hip/hip_runtime.h` + `hip/hiprtc.h`
  - `vulkan` (`backends/libgpg_backend_vulkan.{dylib,so}`): `vulkan/vulkan.h` + `-lvulkan`
- **`make` / `cmake` targets**:
  - Default `make` builds `gpg-fingerprint-filter-gpu` (thin host binary with built-in `cpu`) + all auto-detected `backends/libgpg_backend_*.{dylib,so}` modules!
  - `make info` prints detected SDKs & plugin targets.
  - `make test` remains pure CPU + libgcrypt (tests all 5 GPU dialects' generated code + `CpuDeviceRunner`, plus `glslangValidator` SPIR-V compilation check if `glslangValidator` is installed).

---

## 5. Acceptance Criteria
1. `make clean && make test` passes 100% (testing CUDA, HIP, Metal, OpenCL, Vulkan GLSL dialects + `CpuDeviceRunner` + plugin loader).
2. `make clean && make` on macOS builds thin `gpg-fingerprint-filter-gpu` + `backends/libgpg_backend_metal.dylib` + `backends/libgpg_backend_opencl.dylib`, with `otool -L gpg-fingerprint-filter-gpu` showing **no** Metal/OpenCL linkage on the main binary!
3. `cmake -B /tmp/gpg-cmake-build -G Ninja && cmake --build /tmp/gpg-cmake-build && ctest` passes cleanly.
4. `--device-info`, `--backend metal`, `--backend opencl`, `--backend cpu` all hot-load and pass E2E keygen + `gpg` import on Apple M4 Pro.
5. If `glslangValidator` is present, generated Vulkan GLSL shaders (SHA-1 & SHA-256) compile cleanly to SPIR-V (`glslangValidator -V --stdin -S comp`).
6. Strict `-Wall -Wextra -Werror` mock builds pass for `vulkan_runner.cpp`, `hip_runner.cpp`, and `key_test.cpp` (CUDA).
