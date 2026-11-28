#ifndef _GPU_RUNNER_HPP_
#define _GPU_RUNNER_HPP_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "gpg_helper.hpp"
#include "pattern_compiler.hpp"

using u32 = std::uint32_t;

// Backend-agnostic description of one detected GPU.
struct GpuDeviceInfo {
    int ordinal = 0;
    std::string backend; // "cuda" or "metal"
    std::string name;
    std::string detail;  // e.g. "CC 8.6, 68 SMs, target sm_86" or "Apple GPU, 1024 max threads/group"
};

// Per-GPU asynchronous dual-slot fingerprint search and pattern matching.
// Fingerprint words remain in registers until a match is found.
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

    // Pre-compiles the hash kernel for the pattern's fingerprint format and chunk count.
    virtual void ensure_kernel_compiled(u32 n_chunk) = 0;

    // Submits a key to pipeline slot `slot` (0 or 1) asynchronously.
    // The caller must collect any previously busy slot before re-submitting to it.
    virtual void submit_async(int slot, GPGKey &&key, u32 base_time) = 0;

    // Waits for pipeline slot `slot` to finish and returns the key + all matched timestamps.
    virtual std::optional<CollectedBatch> collect_slot(int slot) = 0;

    virtual bool slot_busy(int slot) const = 0;
};

// Backend compiled into this binary ("cuda" or "metal").
const char *compiled_gpu_backend();

// Queries the GPU devices of the compiled backend (safe to call once at startup).
std::vector<GpuDeviceInfo> list_gpu_devices();

// Creates the runner for one device ordinal of the compiled backend.
std::unique_ptr<GpuDeviceRunner> create_gpu_runner(int device_ordinal,
                                                   u32 time_offset,
                                                   u32 thread_per_block,
                                                   const CompiledPattern &pattern);

// Backend the current OS builds by default: Metal on macOS, CUDA elsewhere.
inline const char *platform_default_gpu_backend() {
#if defined(__APPLE__)
    return "metal";
#else
    return "cuda";
#endif
}

#endif