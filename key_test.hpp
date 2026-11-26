#ifndef _KEY_TEST_HPP_
#define _KEY_TEST_HPP_

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include <cuda.h>

#include "error_check.hpp"
#include "gpg_helper.hpp"
#include "pattern_compiler.hpp"
#include "sha1_precomp.hpp"

#define CU_CALL(func, ...) \
    error_wrapper<CUresult>(#func, (func)(__VA_ARGS__), CUDA_SUCCESS, cuGetErrorName_wrapper)

using u32 = std::uint32_t;
using u8 = std::uint8_t;

const char *cuGetErrorName_wrapper(CUresult err);

struct GpuDeviceInfo {
    int ordinal = 0;
    std::string name;
    int major = 0;
    int minor = 0;
    int sm_count = 0;
};

// Queries available CUDA devices (safe to call once at startup).
std::vector<GpuDeviceInfo> list_cuda_devices();

// Per-GPU asynchronous dual-stream fused SHA-1 + SWAR pattern runner.
// Zero VRAM allocated for intermediate hashes (h[0..4] stay 100% in registers).
class CudaDeviceRunner {
public:
    static constexpr u32 MAX_MATCHES = 64u;
    static constexpr int NUM_SLOTS = 2;

    struct MatchBuffer {
        u32 count;
        u32 offsets[MAX_MATCHES];
    };

    struct CollectedBatch {
        GPGKey key;
        std::vector<u32> matched_timestamps;
        u32 tested_count = 0;
    };

    CudaDeviceRunner(int device_ordinal,
                     u32 time_offset,
                     u32 thread_per_block,
                     const CompiledPattern &pattern);

    CudaDeviceRunner(const CudaDeviceRunner &) = delete;
    CudaDeviceRunner &operator=(const CudaDeviceRunner &) = delete;

    // Guaranteed noexcept: logs cleanup errors to stderr without terminating.
    ~CudaDeviceRunner() noexcept;

    const GpuDeviceInfo &device_info() const { return info_; }
    const std::string &compiled_arch() const { return compiled_arch_; }

    // Pre-compiles the fused kernel for a specific chunk count (e.g. 1 for ed25519, 2 for cv25519).
    void ensure_kernel_compiled(u32 n_chunk);

    // Submits a key to pipeline slot `slot` (0 or 1) asynchronously.
    // The caller must collect any previously busy slot before re-submitting to it.
    void submit_async(int slot, GPGKey &&key, u32 base_time);

    // Waits for pipeline slot `slot` to finish and returns the key + all matched timestamps.
    std::optional<CollectedBatch> collect_slot(int slot);

    bool slot_busy(int slot) const { return slots_[slot].busy; }

private:
    struct CompiledKernel {
        CUmodule module = nullptr;
        CUfunction func = nullptr;
    };

    struct PipelineSlot {
        CUstream stream = nullptr;
        CUdeviceptr d_matches = 0;
        MatchBuffer *h_matches = nullptr;
        std::optional<GPGKey> key;
        u32 base_time = 0;
        u32 total_offsets = 0;
        bool busy = false;
    };

    GpuDeviceInfo info_;
    u32 time_offset_;
    u32 thread_per_block_;
    u32 grid_blocks_;
    CompiledPattern pattern_;
    std::string compiled_arch_;

    CUdevice cu_device_ = 0;
    CUcontext cu_context_ = nullptr;
    std::map<u32, CompiledKernel> kernel_cache_;
    PipelineSlot slots_[NUM_SLOTS];

    void bind_ctx() const;
    void cleanup() noexcept;
    CompiledKernel compile_fused_kernel(u32 n_chunk);
};

#endif
