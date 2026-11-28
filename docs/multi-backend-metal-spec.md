# Multi-Backend × Multi-Algorithm Architecture Specification (CUDA + Apple Metal)

## 1. Goal & Scope

Decouple `gpg-fingerprint-filter-gpu` into an orthogonal **Backend × Algorithm** architecture so that **all** existing and future OpenPGP algorithms (v4 RSA/Ed25519/Cv25519/NIST/Brainpool/secp256k1, LibrePGP v5 Ed448/Cv448, RFC 9580 v6 Ed25519/X25519) and the full SWAR Pattern DSL run identically on both:
- **CUDA** (`NVRTC` JIT + `CUstream` dual-stream pipeline on Linux/NVIDIA GPUs)
- **Apple Metal** (Runtime MSL JIT via `[MTLDevice newLibraryWithSource:options:error:]` + dual-slot `MTLCommandBuffer` pipeline on macOS Apple Silicon, **no external `.metallib` or `MetalToolchain` required**)

Non-goals:
- Do NOT downgrade to the legacy `GpuBackend` synchronous single-stream / 40-byte nibble-loop design from `dotfrankruan/gpg-fingerprint-filter`.
- Do NOT duplicate algorithm logic (`gpg_helper.*`, `fast_25519.*`, `sha1_precomp.*`) or pattern parsing/probability/CPU evaluation (`pattern_compiler.*` frontend) per backend.

---

## 2. Orthogonal Architecture

### Layer 1 — Backend-Agnostic Core (100% Shared)
- `gpg_helper.hpp` / `gpg_helper.cpp`, `fast_25519.*`, `safe_stack.hpp`: all key generation, packet encoding, `GPGWorker`, and v4/v5/v6 certificate binding.
- `sha1_precomp.hpp` / `sha1_precomp.cpp`: `Sha1Chunk0Precomp`, `ExtraChunkArgs`, `Sha1KeyPrecomp`, GF(2) scheduling.
- `pattern_compiler.hpp` / `pattern_compiler.cpp` frontend:
  - `compile_pattern_spec()` → produces `PatternClause` AST, `can_early_exit_r75`, `estimated_hit_probability`, `estimated_difficulty_bits`, and `matches_cpu()`.
  - `build_sha256_search_block()` → produces `Sha256SearchJob`.

### Layer 2 — Kernel Dialect Codegen (`pattern_compiler.*`)
Add:
```cpp
enum class GpuBackendKind {
    Cuda,
    Metal,
};

std::string generate_fused_kernel(GpuBackendKind backend,
                                  uint32_t n_chunk,
                                  const CompiledPattern &compiled);
```
Keep `generate_fused_cuda_kernel(uint32_t n_chunk, const CompiledPattern &compiled)` as a thin inline/forwarding wrapper for backwards compatibility with existing tests and callers.

In `CompiledPattern`:
- Keep `cuda_match_functions` (or generate on demand via `generate_match_functions(GpuBackendKind, const CompiledPattern &)` so `--dry-run` works cleanly for whichever backend is active without breaking `tests/test_all.cpp`).

Dialect differences between **CUDA** and **Metal (MSL)**:
1. **SWAR Match Functions** (`check_h4`, `check_full`):
   - Same 32-bit SWAR bitwise predicates (`0x0F0F0F0Fu`, `0x11111111u`, etc.).
   - CUDA qualifier: `__device__ __forceinline__`
   - Metal qualifier: `static inline` (and `#include <metal_stdlib>` / `using namespace metal;` at top of kernel).
2. **Bitwise & Rotation Primitives**:
   - CUDA: `__funnelshift_l(x, x, n)` (`rotl32`), `rotr32`, PTX `lop3.b32` (`lop3_ch`, `lop3_xor3`, `lop3_maj`).
   - Metal: `rotate(x, n)` for `rotl32`, `rotate(x, 32u - n)` (or `(x >> n) | (x << (32u - n))`) for `rotr32`, standard boolean expressions `(b & c) ^ (~b & d)` / `d ^ (b & (c ^ d))`, `a ^ b ^ c`, `(b & c) | (b & d) | (c & d)`.
3. **Round-75 Early-Exit**:
   - CUDA: `if (__all_sync(0xffffffffu, !(passA || passB))) continue;`
   - Metal: `if (simd_all(!(passA || passB))) continue;`
   - **Important Metal SIMD-group requirement**: Like CUDA's 32-lane warp convergence, Metal's `simd_all` requires all active lanes in the SIMD-group (execution width, typically 32 on Apple Silicon) to reach the `simd_all` barrier uniformly. Keep `loop_end` rounded up to a multiple of `64` (2-way ILP × 32 lanes) so no thread exits early before `simd_all`! (And check `total_threads = grid_blocks * thread_per_group` is a multiple of 32/64; `thread_per_group` validated as multiple of 32 in `[32, 1024]`).
4. **Buffer & Kernel Signature**:
   - **Metal `KernelJobArgs` layout**: Must match host C++ `Sha1KeyPrecomp` (for v4) or `Sha256SearchJob` (for v5/v6) byte-for-byte! Note:
     - Metal `constant const KernelJobArgs &job [[buffer(0)]]` (for read-only uniform broadcast, cached in Apple GPU constant cache!)
     - `constant const u32 &base_time [[buffer(1)]]` (or pack `base_time` and `total_offsets` into a small `DispatchParams` struct at `[[buffer(1)]]`)
     - `device MatchBuffer *out [[buffer(2)]]` where `MatchBuffer` has `atomic_uint count; uint offsets[64];`
     - `uint tid [[thread_position_in_grid]]`, `uint stride [[threads_per_grid]]`
     - `record_match`: `uint slot = atomic_fetch_add_explicit(&out->count, 1u, memory_order_relaxed); if (slot < MAX_MATCHES) out->offsets[slot] = offset;`
   - **2-way ILP**: Keep 2-way ILP (`offA`, `offB`) in Metal SHA-1 & SHA-256 kernels as well (or test/verify identical semantics with `tests/test_all.cpp`).
   - **SHA-256 (`sha256_vanity_fused`)**: Emit Metal MSL version of `sha256_vanity_fused` using `constant const KernelJobArgs &job` (matching `Sha256SearchJob`), `rotr32`, `check_full(st[0]..st[7])`, and `record_match`.

### Layer 3 — Unified Async GPU Runner (`gpu_runner.hpp` + Backend Implementations)
Replace direct `CudaDeviceRunner` coupling in `main.cpp` with a clean polymorphic interface in `gpu_runner.hpp` (or `key_test.hpp`):

```cpp
struct GpuDeviceInfo {
    int ordinal = 0;
    std::string backend; // "cuda" or "metal"
    std::string name;
    std::string detail;  // e.g. "CC 8.6, 68 SMs, target sm_86" or "Apple M4 Pro, 1024 max threads/group"
};

class GpuDeviceRunner {
public:
    static constexpr u32 MAX_MATCHES = 64u;
    static constexpr int NUM_SLOTS = 2;

    struct CollectedBatch {
        GPGKey key;
        std::vector<u32> matched_timestamps;
        u32 tested_count = 0;
    };

    virtual ~GpuDeviceRunner() noexcept = default;
    virtual const GpuDeviceInfo &device_info() const = 0;
    virtual void ensure_kernel_compiled(u32 n_chunk) = 0;
    virtual void submit_async(int slot, GPGKey &&key, u32 base_time) = 0;
    virtual std::optional<CollectedBatch> collect_slot(int slot) = 0;
    virtual bool slot_busy(int slot) const = 0;
};
```
Factory & discovery functions:
- `std::vector<GpuDeviceInfo> list_gpu_devices();`
- `std::unique_ptr<GpuDeviceRunner> create_gpu_runner(int device_ordinal, u32 time_offset, u32 thread_per_block, const CompiledPattern &pattern);`

#### Backend A: `key_test.cpp` (`CudaDeviceRunner final : public GpuDeviceRunner`)
- Minimal refactor of existing `CudaDeviceRunner` to inherit `GpuDeviceRunner` and implement `list_gpu_devices()` / `create_gpu_runner()`.
- Preserves 100% of existing CUDA/NVRTC behavior, PTX/CUBIN, Docker CI, and Linux builds.

#### Backend B: `metal_runner.mm` (`MetalDeviceRunner final : public GpuDeviceRunner`)
- Compiled with `clang++ -fobjc-arc -framework Foundation -framework Metal` on macOS (`UNAME_S == Darwin`).
- Uses `MTLCopyAllDevices()` (or `MTLCreateSystemDefaultDevice()` fallback) to enumerate Metal devices cleanly.
- **Runtime JIT**: Calls `generate_fused_kernel(GpuBackendKind::Metal, n_chunk, pattern_)` and compiles with `[device newLibraryWithSource:src options:compileOpts error:&err]`, caching `id<MTLComputePipelineState>` per `n_chunk` in `std::map<u32, id<MTLComputePipelineState>>`.
- **Dual-slot Async Pipeline**:
  - Pre-allocate 2 `PipelineSlot`s at construction, each with:
    - `id<MTLBuffer> job_buf` (`MTLResourceStorageModeShared`, sized `std::max(sizeof(Sha1KeyPrecomp), sizeof(Sha256SearchJob))`)
    - `id<MTLBuffer> out_buf` (`MTLResourceStorageModeShared`, sized `sizeof(MatchBuffer)`)
    - `id<MTLCommandBuffer> cmd_buf`
    - `std::optional<GPGKey> key; u32 base_time; u32 total_offsets; bool busy;`
  - `submit_async(slot, key, base_time)`:
    1. Build `Sha256SearchJob` (if `pattern_.sha256`) or `Sha1KeyPrecomp` (if v4 SHA-1) and `memcpy` into `[slot.job_buf contents]`.
    2. Zero `count` in `[slot.out_buf contents]`.
    3. Encode compute command (`setComputePipelineState`, `setBuffer:job_buf`, `setBytes:&params`, `setBuffer:out_buf`, `dispatchThreadgroups:MTLSizeMake(grid_blocks_, 1, 1) threadsPerThreadgroup:MTLSizeMake(thread_per_block_, 1, 1)`), `[encoder endEncoding]`, `[cmd_buf commit]` (non-blocking!).
  - `collect_slot(slot)`:
    1. `[cmd_buf waitUntilCompleted]`, check `MTLCommandBufferStatusError`.
    2. Read `MatchBuffer` from `[slot.out_buf contents]`, convert offsets to sorted deduplicated timestamps `base_time - off`, return `CollectedBatch`.

### Layer 4 — Build System (`Makefile`) & CLI (`main.cpp`)
- `Makefile`:
  - Detect `UNAME_S := $(shell uname -s)`.
  - On `Darwin` (unless `BACKEND=cuda` is explicitly forced): compile `metal_runner.mm` with `$(CXX) -fobjc-arc`, link `-framework Foundation -framework Metal`, build `gpg-fingerprint-filter-gpu` natively on macOS!
  - On Linux / non-Darwin (or `BACKEND=cuda`): keep exact existing CUDA/NVRTC build (`key_test.cpp`, `-lnvrtc -lcuda`, `stubs`, `rpath`).
  - `make test` (`tests/test_all`): remains pure CPU + libgcrypt (no GPU required) and works on both macOS and Linux!
- `main.cpp`:
  - Replace `CudaDeviceRunner` / `list_cuda_devices()` with `GpuDeviceRunner` / `list_gpu_devices()` / `create_gpu_runner()`.
  - Add `--device-info` (optional convenience flag to list detected GPUs and exit 0, matching `dotfrankruan` UX) or print clean `GPU #%d` info using `di.backend`, `di.name`, `di.detail`.
  - Keep `--dump-kernel` emitting the active platform's kernel (or `--backend cuda|metal` flag for `--dump-kernel` / `--dry-run` inspection on any OS!).

---

## 3. Execution Plan & Acceptance Criteria

1. **Step 1 — Kernel Dialect & Pattern Compiler (`pattern_compiler.hpp/.cpp`)**
   - Add `GpuBackendKind` (`Cuda`, `Metal`) and `generate_fused_kernel(GpuBackendKind, n_chunk, compiled)`.
   - Implement Metal MSL emission for both SHA-1 (`sha1_vanity_fused` with GF(2) schedule, 2-way ILP, `simd_all` Round-75 Early-Exit) and SHA-256 (`sha256_vanity_fused` for 1 or 2 blocks).
   - Keep `generate_fused_cuda_kernel` working with zero regression.
2. **Step 2 — Unified Runner Interface & CUDA Adapter (`gpu_runner.hpp`, `key_test.hpp/.cpp`, `main.cpp`)**
   - Introduce `GpuDeviceRunner` + `list_gpu_devices()` + `create_gpu_runner()`.
   - Adapt `CudaDeviceRunner` to implement `GpuDeviceRunner`.
   - Update `main.cpp` to use `GpuDeviceRunner` and support `--dump-kernel` / `--backend` (defaulting to Metal on macOS, CUDA elsewhere).
3. **Step 3 — Apple Metal Runner (`metal_runner.mm`) & `Makefile`**
   - Implement `MetalDeviceRunner` with runtime MSL JIT (`newLibraryWithSource`) and dual-slot `MTLCommandBuffer` async pipeline.
   - Update `Makefile` with `Darwin` Metal vs Linux CUDA auto-detection.
4. **Step 4 — Tests & Verification**
   - Extend `tests/test_all.cpp` to verify Metal MSL codegen (`--dump-kernel` / `generate_fused_kernel(GpuBackendKind::Metal, ...)` for v4 1-chunk, v4 multi-chunk, and v5/v6 SHA-256).
   - Run `make clean && make test` (must pass 100%).
   - Run `make clean && make` on macOS to build native Metal binary `gpg-fingerprint-filter-gpu`.
   - Run real Metal GPU end-to-end verification on this Mac (Apple M4 Pro) for:
     - v4 (`ed25519`, `cv25519`, `rsa`)
     - LibrePGP v5 (`ed448`)
     - RFC 9580 v6 (`ed25519-v6`)
     and verify generated keys import cleanly into `gpg`.
   - Also run strict mock-CUDA `-Wall -Wextra -Werror` compile check to guarantee Linux/CUDA build is unbroken.
