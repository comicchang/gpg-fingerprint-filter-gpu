# Multi-Backend Expansion (OpenCL + CPU) & Build/CLI Experience Spec

## 1. Goals

1. **More Common Backends (Runtime-Selectable in One Binary)**:
   - Keep **CUDA** (Linux/NVIDIA NVRTC) and **Apple Metal** (macOS runtime MSL JIT).
   - Add **OpenCL** (`opencl_runner.cpp` + OpenCL C dialect in `pattern_compiler.cpp`) for cross-vendor GPUs/accelerators (AMD, Intel, NVIDIA, Apple) using runtime `clBuildProgram` JIT (zero external shader compiler).
   - Add **Portable Multi-Threaded CPU** (`cpu_runner.cpp`) using `std::thread` + `Sha1KeyPrecomp` / `Sha256SearchJob` + `CompiledPattern::matches_cpu()` so the binary works on **any** machine with zero GPU drivers/SDKs.
   - Support **multiple backends compiled into one binary** with runtime `--backend auto|cuda|metal|opencl|cpu`:
     - `auto` probes compiled backends in order: `cuda` / `metal` -> `opencl` -> `cpu` (whichever has >= 1 usable device).
2. **Build Experience**:
   - Upgrade `Makefile` with automatic SDK detection (`ENABLE_METAL`, `ENABLE_OPENCL`, `ENABLE_CUDA`, `ENABLE_CPU=1`), `make help` / `make info`, and clean `BACKEND=all|auto|cpu|opencl|metal|cuda` overrides.
   - Add `CMakeLists.txt` (C++17, auto-detects Metal / OpenCL / CUDA / libgcrypt, works with Ninja/Make/IDEs).
   - Keep `make test` pure CPU + libgcrypt, covering **CUDA, Metal, and OpenCL** kernel dialects + **CpuDeviceRunner** execution.
3. **CLI Experience (`main.cpp`)**:
   - `--backend` works for **actual execution**, `--device-info`, `--dry-run`, and `--dump-kernel`.
   - `--device-info` lists devices across **all** compiled backends (or the selected `--backend`).
   - `--list-algorithms` (and `-a list`) prints a clean, categorized table of all v4 / v5 / v6 algorithms, aliases, hash algorithm, and chunk counts.
   - Support `--opt=val` syntax for value flags (e.g. `--algorithm=ed25519`, `--backend=cpu`, `--count=2`).
   - TTY-aware progress reporting (`isatty(STDOUT_FILENO)`): `\r` in-place refresh on interactive terminals; clean periodic/summary lines when piped/redirected.
   - Replace stale `"CUDA device ..."` wording in `parse_device_list()` with backend-neutral `"GPU device ..."` messages.

---

## 2. Detailed Design

### A. Kernel Dialect: OpenCL C (`GpuBackendKind::OpenCl`)
In `pattern_compiler.hpp/.cpp`:
- Extend `enum class GpuBackendKind { Cuda, Metal, OpenCl };`
- Extend `generate_match_functions(GpuBackendKind, const CompiledPattern &)` and `generate_fused_kernel(GpuBackendKind, uint32_t n_chunk, const CompiledPattern &)`:
  - **OpenCL C dialect rules**:
    - Types: `typedef uint u32; typedef ulong u64;`
    - Qualifiers: `inline` helper functions; `__kernel void sha1_vanity_fused(...)` / `sha256_vanity_fused(...)`
    - Rotation: OpenCL built-in `rotate(x, n)` for `rotl32`, `rotate(x, 32u - n)` for `rotr32`
    - Bitwise ops: standard C bitwise expressions (same as Metal)
    - Address spaces: `__constant const KernelJobArgs *job` (or `__global const` if `sizeof(KernelJobArgs)` exceeds OpenCL `__constant` limit — **NOTE**: `Sha1KeyPrecomp` for RSA-4096 is 9 chunks × 80 × 4 ≈ 2.9 KB, well under OpenCL's minimum 64 KB `__constant` limit! Using `__global const KernelJobArgs *job` is even safer across quirky OpenCL drivers and still cached in L1/L2) + `u32 base_time, u32 total_offsets, __global MatchBuffer *out`
    - Atomics: `atomic_inc(&out->count)` (OpenCL 1.2 built-in, no OpenCL 2.0 required!)
    - Work-item IDs: `get_global_id(0)` and `get_global_size(0)`
    - **Round-75 Early-Exit**: OpenCL 1.2 has no universal portable warp-ballot (`sub_group_all` requires `cl_khr_subgroups` which is optional in OpenCL 1.2). Therefore, in OpenCL dialect, run the full 80 rounds cleanly without `__all_sync` / `simd_all` divergence hazards (it's already 2-way ILP + GF(2) scheduled + SWAR!).

### B. Multi-Backend Registry (`gpu_runner.hpp` + `gpu_runner.cpp`)
Replace single-backend link-time symbols with a lightweight registry in `gpu_runner.hpp/.cpp`:
- Conditional compile macros: `ENABLE_CUDA`, `ENABLE_METAL`, `ENABLE_OPENCL`, and `ENABLE_CPU` (always 1).
- Each backend file (`key_test.cpp`, `metal_runner.mm`, `opencl_runner.cpp`, `cpu_runner.cpp`) exposes:
  - `list_<backend>_devices()`
  - `create_<backend>_runner(int ordinal, u32 time_offset, u32 thread_per_block, const CompiledPattern &pattern)`
- `gpu_runner.cpp` implements:
  - `available_gpu_backends()` -> `std::vector<std::string>` (e.g. `{"metal", "opencl", "cpu"}` on macOS)
  - `resolve_gpu_backend(const std::string &requested)` -> resolves `"auto"` by probing backends in order `metal` -> `cuda` -> `opencl` -> `cpu` until one has `>= 1` device (always falls back to `"cpu"` if no GPU is found!).
  - `list_gpu_devices(const std::string &backend = "all")`
  - `create_gpu_runner(const std::string &backend, int ordinal, u32 time_offset, u32 thread_per_block, const CompiledPattern &pattern)`

### C. OpenCL Runner (`opencl_runner.cpp`)
- Include `#ifdef __APPLE__ <OpenCL/opencl.h> #else <CL/cl.h> #endif` with `#define CL_TARGET_OPENCL_VERSION 120`.
- Enumerate all OpenCL GPU devices across all platforms (if no GPU device exists, enumerate CPU/Accelerator OpenCL devices only if no GPU devices exist, or keep `list_opencl_devices()` returning all OpenCL devices with `CL_DEVICE_TYPE_GPU` prioritized).
- Runtime JIT via `clCreateProgramWithSource` + `clBuildProgram` (printing build log on failure).
- Dual-slot async command queue (`clEnqueueWriteBuffer` + `clEnqueueNDRangeKernel` + `clEnqueueReadBuffer` with `CL_FALSE` / `clFinish` in `collect_slot`, or 2 queues/events).

### D. CPU Runner (`cpu_runner.cpp`)
- Always compiled, zero external dependencies.
- `list_cpu_devices()` returns 1 virtual device: `ordinal=0, backend="cpu", name="Host CPU", detail="<N> hardware threads, GF(2)+SWAR"`.
- `CpuDeviceRunner`:
  - Uses `thread_per_block` / `std::thread::hardware_concurrency()` worker threads (or a persistent thread pool of `N` threads) to evaluate `[0, effective_offsets)` using exact `Sha1KeyPrecomp` (2-way or direct GF(2)/standard block) or `Sha256SearchJob` + `pattern_.matches_cpu()`.
  - Implements `submit_async(slot, key, base_time)` / `collect_slot(slot)` using `std::async` / thread pool so `main.cpp` needs **zero** special-case logic for CPU!

### E. Build Files (`Makefile` & `CMakeLists.txt`)
- `Makefile`:
  - Auto-detects:
    - `ENABLE_METAL := 1` on Darwin
    - `ENABLE_OPENCL := 1` if `/System/Library/Frameworks/OpenCL.framework` exists (Darwin) or `CL/cl.h` + `libOpenCL` exist (Linux)
    - `ENABLE_CUDA := 1` on non-Darwin when `cuda.h` exists (or `BACKEND=cuda`)
    - `ENABLE_CPU := 1` always
  - `make info` / `make help` targets showing configuration & common commands.
- `CMakeLists.txt`:
  - Mirrors the exact same backend auto-detection (`ENABLE_CUDA`, `ENABLE_METAL`, `ENABLE_OPENCL`, `ENABLE_CPU`) and builds both `gpg-fingerprint-filter-gpu` and `test_all` (with `enable_testing()` / `ctest`).

---

## 3. Acceptance Criteria
1. `make clean && make test` passes 100% (including OpenCL C dialect tests + `CpuDeviceRunner` end-to-end test).
2. `make clean && make` on macOS builds a single binary with `metal` + `opencl` + `cpu` all enabled!
3. `cmake -B /tmp/gpg-cmake-build -G Ninja && cmake --build /tmp/gpg-cmake-build && ctest --test-dir /tmp/gpg-cmake-build --output-on-failure` succeeds cleanly.
4. `--device-info` lists Metal, OpenCL, and CPU devices; `--list-algorithms` prints the algorithm table; `--algorithm=ed25519` (`=` syntax) works.
5. Real end-to-end key generation works on **all three** local backends (`--backend metal`, `--backend opencl`, `--backend cpu`) and generated keys import cleanly into `gpg 2.5.24`.
6. Strict mock-CUDA `-Wall -Wextra -Werror` compile check passes on Linux/CUDA path.
