# ROCm / HIP Backend Specification (`hip`)

## 1. Goal & Scope

Add native **AMD ROCm / HIP** support (`--backend hip`) alongside `cuda`, `metal`, `opencl`, and `cpu`, using runtime `hiprtc` JIT + HIP Module/Stream dual-slot async pipelining (`hip_runner.cpp` + `GpuBackendKind::Hip`).

Because the development host (macOS) has no AMD ROCm hardware, acceptance covers:
- Full **HIP kernel dialect CPU simulation** in `tests/test_all.cpp` (SHA-1 1/2/5 chunks + Round-75 `__all(...)` + SHA-256 1/2 blocks).
- Full **strict `-Wall -Wextra -Werror` compile & link verification** using mock `hip/hip_runtime.h` and `hip/hiprtc.h` headers (`-DENABLE_HIP=1 -DENABLE_CPU=1 -DENABLE_CUDA=0 -DENABLE_METAL=0 -DENABLE_OPENCL=0`).
- Zero regression on `make test`, `make`, `CMakeLists.txt`, and existing Metal/OpenCL/CPU/CUDA paths.

---

## 2. Design Details

### A. Kernel Dialect: HIP (`GpuBackendKind::Hip`)
In `pattern_compiler.hpp/.cpp`:
- Extend `enum class GpuBackendKind { Cuda, Metal, OpenCl, Hip };`
- `gpu_backend_name(GpuBackendKind::Hip)` -> `"hip"`
- `gpu_backend_from_name(...)` accepts `"hip"`, `"rocm"` (case-insensitive).
- **HIP kernel dialect rules**:
  - Mostly shares the CUDA kernel structure (`__device__ __forceinline__`, `extern "C" __global__`, `atomicAdd`, `blockIdx.x * blockDim.x + threadIdx.x`, `gridDim.x * blockDim.x`).
  - **No NVIDIA PTX**:
    - `rotl32(x, n)`: `(x << n) | (x >> (32u - n))` (HIP/clang compiles this to AMD `v_lshlrev_b32` / `v_alignbit_b32` directly, no `__funnelshift_l`).
    - `lop3_ch(b, c, d)` -> `((b & c) ^ (~b & d))` (or `d ^ (b & (c ^ d))`)
    - `lop3_xor3(a, b, c)` -> `(a ^ b ^ c)`
    - `lop3_maj(b, c, d)` -> `((b & c) | (b & d) | (c & d))`
  - **Round-75 Early-Exit**:
    - On AMD ROCm (both wave32 RDNA and wave64 CDNA), `__all(int predicate)` is the portable HIP warp/wave-wide ballot across all active lanes in the wavefront!
    - Keep `loop_end` rounded up to a multiple of `128` (64-lane wavefront × 2-way ILP, which is also a multiple of 64 and 32!) or `64`? Rounding `loop_end` to `128ULL` (`(total64 + 127ULL) & ~127ULL`) guarantees convergence on **both** wave32 (RDNA) and wave64 (CDNA/GCN) GPUs! And in `hip_runner.cpp`, validate `thread_per_block` as a multiple of 64 (or 32, and clamp/warn or keep `[32, 1024]` multiple of 32 while `grid_blocks * thread_per_block` handles convergence via `loop_end` multiple of 128).
    - Emit `if (__all(!(passA || passB))) continue;` for `Hip` (and `__all_sync(0xffffffffu, !(passA || passB))` for `Cuda`).
  - Note: in `generate_sha256_kernel_impl` / `generate_sha1_kernel_impl`:
    - `hiprtc` compiles standard C++/HIP without needing `#include <hip/hip_runtime.h>` if `typedef unsigned int u32; typedef unsigned long long u64;` and built-ins (`__all`, `atomicAdd`, `blockIdx`, `blockDim`, `threadIdx`, `gridDim`) are available; `#include <hip/hip_runtime.h>` is **not** needed in `hiprtc` (in fact `hiprtc` works fastest and avoids header-path issues when minimal, just like NVRTC!).

### B. Multi-Backend Registry (`gpu_runner.hpp` + `gpu_runner.cpp`)
- Add `ENABLE_HIP` support:
  ```cpp
  #if defined(ENABLE_HIP) && ENABLE_HIP
  std::vector<GpuDeviceInfo> list_hip_devices();
  std::unique_ptr<GpuDeviceRunner> create_hip_runner(int device_ordinal,
                                                     u32 time_offset,
                                                     u32 thread_per_block,
                                                     const CompiledPattern &pattern);
  #endif
  ```
- Probe order in `gpu_runner.cpp`:
  - macOS: `metal` -> `cuda` -> `hip` -> `opencl` -> `cpu`
  - Linux/other: `cuda` -> `hip` -> `metal` -> `opencl` -> `cpu`
- `--backend` in `main.cpp` accepts `hip` / `rocm` (normalized to `"hip"`).

### C. HIP Runner (`hip_runner.cpp`)
- Define `#define __HIP_PLATFORM_AMD__` (if not already defined) before including `<hip/hip_runtime.h>` and `<hip/hiprtc.h>`.
- `list_hip_devices()`:
  - `hipInit(0)` (if it returns an error because no AMD driver/GPU is present, return empty vector cleanly or only throw if `hip` was explicitly requested? Returning empty vector when `hipGetDeviceCount` fails or returns 0 lets `--backend auto` and `--device-info` gracefully skip `hip` when no AMD GPU is present, just like OpenCL!).
  - Query `hipDeviceGetName`, `hipDeviceProp_t` (`gcnArchName`, `multiProcessorCount`, `warpSize`).
- `HipDeviceRunner final : public GpuDeviceRunner`:
  - Dual-slot async pipeline (`hipStream_t`, device `MatchBuffer *d_matches`, pinned host `MatchBuffer *h_matches`, `hipMalloc` / `hipHostMalloc` / `hipMemcpyDtoHAsync` / `hipStreamSynchronize`).
  - Runtime JIT via `hiprtcCreateProgram` -> `hiprtcCompileProgram` (with `--offload-arch=<gcnArchName>` if available, or default) -> `hiprtcGetCodeSize` / `hiprtcGetCode` -> `hipModuleLoadData` -> `hipModuleGetFunction`.
  - Clean RAII `cleanup() noexcept` in destructor.

### D. Build System (`Makefile` & `CMakeLists.txt`)
- `Makefile`:
  - Auto-detect `ROCM_PATH` (`/opt/rocm` or `HIP_PATH` or `which hipconfig`).
  - Enable `ENABLE_HIP := 1` on non-Darwin when `$(ROCM_PATH)/include/hip/hip_runtime.h` and `$(ROCM_PATH)/include/hip/hiprtc.h` exist (or when `BACKEND=hip` / `BACKEND=all`).
  - Link flags: `-L$(ROCM_PATH)/lib -Wl,-rpath,$(ROCM_PATH)/lib -lamdhip64 -lhiprtc`.
  - `make info` / `make help` updated to display `hip` status.
- `CMakeLists.txt`:
  - Add `ENABLE_HIP` auto-detection (checking `ROCM_PATH` / `/opt/rocm` for `hip/hip_runtime.h` + `hip/hiprtc.h` and `amdhip64` + `hiprtc`), `hip_runner.cpp`, and `target_compile_definitions`.

### E. Tests & Docs (`tests/test_all.cpp` & `README.md`)
- `tests/test_all.cpp`:
  - Add `[8/10]` (or extend kernel suite) **HIP kernel CPU simulation** tests:
    - Verify generated HIP source contains `__device__ __forceinline__`, `__all(`, `atomicAdd`, and does **NOT** contain `lop3.b32` or `__funnelshift_l`.
    - Compile & run generated HIP source with a tiny C++ HIP shim (`#define __all(x) (x)` etc.) against `libgcrypt` reference for SHA-1 (1/2/5 chunks, r75 ON & OFF) and SHA-256 (v5 2-block & v6 1-block).
  - Verify `gpu_backend_from_name("hip")` and `gpu_backend_from_name("rocm")`.
- `README.md`:
  - Document `--backend hip` (ROCm / AMD GPU) build & usage alongside CUDA, Metal, OpenCL, and CPU.
