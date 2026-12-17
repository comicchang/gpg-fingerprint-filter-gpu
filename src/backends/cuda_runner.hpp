#ifndef GPG_FILTER_CUDA_RUNNER_HPP_
#define GPG_FILTER_CUDA_RUNNER_HPP_

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <cuda.h>

#include "error_check.hpp"
#include "gpg_helper.hpp"
#include "gpu_runner.hpp"
#include "pattern_compiler.hpp"
#include "sha1_precomp.hpp"

#define CU_CALL(func, ...) \
    error_wrapper<CUresult>(#func, (func)(__VA_ARGS__), CUDA_SUCCESS, cuGetErrorName_wrapper)

using u8 = std::uint8_t;

const char *cuGetErrorName_wrapper(CUresult err);

// Per-GPU asynchronous fingerprint search and pattern matching (CUDA/NVRTC, 1..2 pipeline slots).
// Fingerprint words remain in registers until a match is found.
class CudaDeviceRunner final : public GpuDeviceRunner {
public:
    using MatchBuffer = GpuMatchBuffer;
    using CollectedBatch = GpuDeviceRunner::CollectedBatch;

    CudaDeviceRunner(int device_ordinal,
                     u32 time_offset,
                     u32 thread_per_block,
                     const CompiledPattern &pattern);

    CudaDeviceRunner(const CudaDeviceRunner &) = delete;
    CudaDeviceRunner &operator=(const CudaDeviceRunner &) = delete;

    // Guaranteed noexcept: logs cleanup errors to stderr without terminating.
    ~CudaDeviceRunner() noexcept override;

    const GpuDeviceInfo &device_info() const override { return info_; }

    // Pre-compiles the hash kernel for the pattern's fingerprint format and chunk count.
    void ensure_kernel_compiled(u32 n_chunk) override;

    // Submits a key to pipeline slot `slot` (0 or 1) asynchronously.
    // The caller must collect any previously busy slot before re-submitting to it.
    void submit_async(int slot, GPGKey &&key, u32 base_time) override;

    // Waits for pipeline slot `slot` to finish and returns the key + all matched timestamps.
    std::optional<CollectedBatch> collect_slot(int slot) override;

    // Submits a pre-built PreparedSearchJob asynchronously and returns raw matched offsets.
    void submit_async_job(int slot, const PreparedSearchJob &job) override;
    std::optional<CollectedJobBatch> collect_job_slot(int slot) override;

    bool slot_busy(int slot) const override { return slots_[slot].busy; }

private:
    struct CompiledKernel {
        CUmodule module = nullptr;
        CUfunction func = nullptr;
        u32 launch_grid_blocks = 1;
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
    int cc_major_ = 0;
    int cc_minor_ = 0;
    int sm_count_ = 0;
    u32 time_offset_;
    u32 thread_per_block_;
    u32 grid_blocks_;
    CompiledPattern pattern_;

    CUdevice cu_device_ = 0;
    CUcontext cu_context_ = nullptr;
    std::map<u32, CompiledKernel> kernel_cache_;
    PipelineSlot slots_[NUM_SLOTS];

    void bind_ctx() const;
    void cleanup() noexcept;
    CompiledKernel compile_fused_kernel(u32 n_chunk);
};

#endif