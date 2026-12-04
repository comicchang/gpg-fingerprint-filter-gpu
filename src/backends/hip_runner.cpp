// AMD ROCm / HIP backend: runtime hiprtc JIT plus a HIP Module/Stream dual-slot async pipeline.
// The kernel source is the HIP dialect from pattern_compiler.cpp (no PTX, standard shift/bitwise
// rotate and LOP3 forms, wave-wide __all() Round-75 pruning), compiled at run time with hiprtc
// and loaded through the HIP module API, so no offline hipcc / --genco step is needed.
//
// Like the OpenCL backend, device enumeration is failure-tolerant: on a machine without the AMD
// driver (or without ROCm at all) list_hip_devices() returns an empty vector so --backend auto
// and --device-info skip HIP instead of aborting.

#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__
#endif

#include <hip/hip_runtime.h>
#include <hip/hiprtc.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "error_check.hpp"
#include "gpg_helper.hpp"
#include "gpu_runner.hpp"
#include "pattern_compiler.hpp"
#include "sha1_precomp.hpp"

#define HIP_CALL(func, ...) \
    error_wrapper<hipError_t>(#func, (func)(__VA_ARGS__), hipSuccess, hipGetErrorString)
#define HIPRTC_CALL(func, ...) \
    error_wrapper<hiprtcResult>(#func, (func)(__VA_ARGS__), HIPRTC_SUCCESS, hiprtcGetErrorString)

namespace {

// Buffer 2 layout, must match struct MatchBuffer in the generated HIP source.
static_assert(sizeof(Sha256SearchJob) == 4 + kMaxSha256Blocks * 16 * 4,
              "Sha256SearchJob must stay layout-identical to the HIP KernelJobArgs");

struct HipDeviceRef {
    int ordinal = 0;
    hipDeviceProp_t props{};
};

// Enumerates AMD GPU devices. Any driver/runtime error (no ROCm installed, no AMD GPU, broken
// kfd, container without /dev/kfd) degrades to an empty list: HIP is optional for --backend auto.
std::vector<HipDeviceRef> enumerate_hip_devices() {
    std::vector<HipDeviceRef> refs;
    if (hipInit(0) != hipSuccess)
        return refs;
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess)
        return refs;
    refs.reserve(static_cast<size_t>(std::max(count, 0)));
    for (int i = 0; i < count; i++) {
        HipDeviceRef ref;
        ref.ordinal = i;
        if (hipGetDeviceProperties(&ref.props, i) != hipSuccess)
            continue;
        refs.push_back(ref);
    }
    return refs;
}

std::string hip_device_detail(const hipDeviceProp_t &props) {
    std::string arch = props.gcnArchName;
    if (arch.empty())
        arch = "ROCm";
    return arch + ", " + std::to_string(props.multiProcessorCount) + " CUs, wave" +
           std::to_string(props.warpSize);
}

} // namespace

std::vector<GpuDeviceInfo> list_hip_devices() {
    std::vector<GpuDeviceInfo> devs;
    for (const HipDeviceRef &ref : enumerate_hip_devices()) {
        GpuDeviceInfo info;
        info.ordinal = ref.ordinal;
        info.backend = "hip";
        info.name = ref.props.name;
        if (info.name.empty())
            info.name = "AMD GPU #" + std::to_string(ref.ordinal);
        info.detail = hip_device_detail(ref.props);
        devs.push_back(std::move(info));
    }
    return devs;
}

namespace {

class HipDeviceRunner final : public GpuDeviceRunner {
public:
    HipDeviceRunner(int device_ordinal, u32 time_offset, u32 thread_per_block,
                    const CompiledPattern &pattern);

    HipDeviceRunner(const HipDeviceRunner &) = delete;
    HipDeviceRunner &operator=(const HipDeviceRunner &) = delete;

    // Guaranteed noexcept: logs cleanup errors to stderr without terminating.
    ~HipDeviceRunner() noexcept override;

    const GpuDeviceInfo &device_info() const override { return info_; }

    void ensure_kernel_compiled(u32 n_chunk) override;
    void submit_async(int slot, GPGKey &&key, u32 base_time) override;
    std::optional<CollectedBatch> collect_slot(int slot) override;
    bool slot_busy(int slot) const override { return slots_[slot].busy; }

private:
    struct CompiledKernel {
        hipModule_t module = nullptr;
        hipFunction_t func = nullptr;
    };

    struct PipelineSlot {
        hipStream_t stream = nullptr;
        void *d_matches = nullptr;
        GpuMatchBuffer *h_matches = nullptr; // pinned host memory (hipHostMalloc)
        std::optional<GPGKey> key;
        u32 base_time = 0;
        u32 total_offsets = 0;
        bool busy = false;
    };

    GpuDeviceInfo info_;
    int device_ = 0;
    int wave_size_ = 64;
    int cu_count_ = 1;
    std::string gcn_arch_;
    u32 time_offset_;
    u32 thread_per_block_;
    u32 grid_blocks_;
    CompiledPattern pattern_;

    std::map<u32, CompiledKernel> kernel_cache_;
    PipelineSlot slots_[NUM_SLOTS];
    bool cleanup_done_ = false;

    void cleanup() noexcept;
    CompiledKernel compile_fused_kernel(u32 n_chunk);
};

HipDeviceRunner::HipDeviceRunner(int device_ordinal, u32 time_offset, u32 thread_per_block,
                                 const CompiledPattern &pattern)
    : time_offset_(time_offset),
      thread_per_block_(thread_per_block),
      grid_blocks_(1),
      pattern_(pattern) {
    if (time_offset_ == 0)
        throw std::runtime_error("time_offset must be >= 1");
    // Threads per block stay a multiple of 32 in [32, 1024]; wave convergence does not depend on
    // it because the emitted loop_end is rounded up to a multiple of 128 (see pattern_compiler).
    if (thread_per_block_ == 0 || (thread_per_block_ % 32u) != 0 || thread_per_block_ > 1024u)
        throw std::runtime_error("thread_per_block must be a multiple of 32 in [32, 1024]");

    try {
        HIP_CALL(hipInit, 0);
        int count = 0;
        HIP_CALL(hipGetDeviceCount, &count);
        if (count <= 0)
            throw std::runtime_error("no AMD ROCm/HIP device on this machine");
        if (device_ordinal < 0 || device_ordinal >= count)
            throw std::runtime_error("HIP device ordinal " + std::to_string(device_ordinal) +
                                     " out of range (found " + std::to_string(count) + ")");
        device_ = device_ordinal;
        HIP_CALL(hipSetDevice, device_);

        hipDeviceProp_t props{};
        HIP_CALL(hipGetDeviceProperties, &props, device_);
        info_.ordinal = device_;
        info_.backend = "hip";
        info_.name = props.name;
        if (info_.name.empty())
            info_.name = "AMD GPU #" + std::to_string(device_);
        cu_count_ = std::max(props.multiProcessorCount, 1);
        wave_size_ = props.warpSize > 0 ? props.warpSize : 64;
        gcn_arch_ = props.gcnArchName;
        info_.detail = hip_device_detail(props);

        // 2-way ILP grid-stride loop: saturate every CU (16 waves per CU, like the CUDA runner),
        // bounded by the work actually needed. 64-bit math avoids overflow near UINT32_MAX.
        const uint64_t per_block = static_cast<uint64_t>(thread_per_block_) * 2ULL;
        const uint64_t max_needed_blocks =
            (static_cast<uint64_t>(time_offset_) + per_block - 1ULL) / per_block;
        const uint64_t target_blocks = static_cast<uint64_t>(cu_count_) * 16ULL;
        grid_blocks_ = static_cast<u32>(
            std::max<uint64_t>(1ULL, std::min(max_needed_blocks, target_blocks)));

        // Tiny per-slot async resources: 260 bytes of VRAM plus a pinned mirror each.
        for (int i = 0; i < NUM_SLOTS; i++) {
            PipelineSlot &s = slots_[i];
            HIP_CALL(hipStreamCreateWithFlags, &s.stream, hipStreamNonBlocking);
            HIP_CALL(hipMalloc, &s.d_matches, sizeof(GpuMatchBuffer));
            HIP_CALL(hipMemset, s.d_matches, 0, sizeof(GpuMatchBuffer));
            HIP_CALL(hipHostMalloc, reinterpret_cast<void **>(&s.h_matches), sizeof(GpuMatchBuffer),
                     hipHostMallocDefault);
            std::memset(s.h_matches, 0, sizeof(GpuMatchBuffer));
        }
    } catch (...) {
        cleanup();
        throw;
    }
}

HipDeviceRunner::~HipDeviceRunner() noexcept {
    cleanup();
}

void HipDeviceRunner::cleanup() noexcept {
    if (cleanup_done_)
        return;
    cleanup_done_ = true;
    for (int i = 0; i < NUM_SLOTS; i++) {
        PipelineSlot &s = slots_[i];
        if (s.stream) {
            if (hipStreamSynchronize(s.stream) != hipSuccess)
                std::fprintf(stderr, "[WARN] hipStreamSynchronize failed during cleanup\n");
            if (hipStreamDestroy(s.stream) != hipSuccess)
                std::fprintf(stderr, "[WARN] hipStreamDestroy failed\n");
            s.stream = nullptr;
        }
        if (s.d_matches) {
            if (hipFree(s.d_matches) != hipSuccess)
                std::fprintf(stderr, "[WARN] hipFree(matches) failed\n");
            s.d_matches = nullptr;
        }
        if (s.h_matches) {
            if (hipHostFree(s.h_matches) != hipSuccess)
                std::fprintf(stderr, "[WARN] hipHostFree(matches) failed\n");
            s.h_matches = nullptr;
        }
        s.key.reset();
        s.busy = false;
    }
    for (auto &entry : kernel_cache_) {
        if (entry.second.module && hipModuleUnload(entry.second.module) != hipSuccess)
            std::fprintf(stderr, "[WARN] hipModuleUnload failed\n");
    }
    kernel_cache_.clear();
}

HipDeviceRunner::CompiledKernel HipDeviceRunner::compile_fused_kernel(u32 n_chunk) {
    HIP_CALL(hipSetDevice, device_);
    const std::string src = generate_fused_kernel(GpuBackendKind::Hip, n_chunk, pattern_);
    const char *kernel_name = pattern_.sha256 ? "sha256_vanity_fused" : "sha1_vanity_fused";

    hiprtcProgram prog = nullptr;
    HIPRTC_CALL(hiprtcCreateProgram, &prog, src.c_str(), kernel_name, 0, nullptr, nullptr);

    struct ProgGuard {
        hiprtcProgram prog = nullptr;
        ~ProgGuard() {
            if (prog)
                hiprtcDestroyProgram(&prog);
        }
    };
    ProgGuard guard{prog};

    // Minimal compile line: the emitted HIP source is self-contained (typedefs + builtins), so no
    // hip/hip_runtime.h include or -I path is needed. Pin the exact gfx target when the device
    // reports one, otherwise let hiprtc use its default architecture.
    std::vector<std::string> opts = {"-std=c++17"};
    if (!gcn_arch_.empty())
        opts.push_back("--offload-arch=" + gcn_arch_);
    std::vector<const char *> argv;
    argv.reserve(opts.size());
    for (const std::string &opt : opts)
        argv.push_back(opt.c_str());

    const hiprtcResult res =
        hiprtcCompileProgram(prog, static_cast<int>(argv.size()), argv.data());
    if (res != HIPRTC_SUCCESS) {
        size_t log_size = 0;
        std::string log;
        if (hiprtcGetProgramLogSize(prog, &log_size) == HIPRTC_SUCCESS && log_size > 1) {
            log.assign(log_size, '\0');
            if (hiprtcGetProgramLog(prog, log.data()) != HIPRTC_SUCCESS)
                log.clear();
            while (!log.empty() && (log.back() == '\0' || log.back() == '\n'))
                log.pop_back();
        }
        throw std::runtime_error("hiprtc compilation failed on '" + info_.name + "' (" +
                                 hiprtcGetErrorString(res) + "):\n" + log);
    }

    size_t code_size = 0;
    HIPRTC_CALL(hiprtcGetCodeSize, prog, &code_size);
    std::vector<char> code(code_size);
    HIPRTC_CALL(hiprtcGetCode, prog, code.data());

    CompiledKernel ck;
    HIP_CALL(hipModuleLoadData, &ck.module, code.data());
    const hipError_t fn_res = hipModuleGetFunction(&ck.func, ck.module, kernel_name);
    if (fn_res != hipSuccess) {
        hipModuleUnload(ck.module);
        throw std::runtime_error(std::string("hipModuleGetFunction failed: ") +
                                 hipGetErrorString(fn_res));
    }
    std::fprintf(stderr, "[hip] JIT compiled %s (chunk=%u) for %s%swave%d\n", kernel_name, n_chunk,
                 info_.name.c_str(), gcn_arch_.empty() ? "" : (gcn_arch_ + ", ").c_str(),
                 wave_size_);
    return ck;
}

void HipDeviceRunner::ensure_kernel_compiled(u32 n_chunk) {
    if (kernel_cache_.find(n_chunk) == kernel_cache_.end())
        kernel_cache_.emplace(n_chunk, compile_fused_kernel(n_chunk));
}

void HipDeviceRunner::submit_async(int slot, GPGKey &&key, u32 base_time) {
    DIE_ON_ERR(slot >= 0 && slot < NUM_SLOTS);
    PipelineSlot &s = slots_[slot];
    DIE_ON_ERR(!s.busy);

    HIP_CALL(hipSetDevice, device_);

    // Shared host-side preparation: underflow guard, v4/v5/v6 tag validation, padded job bytes.
    const PreparedSearchJob job = prepare_search_job(key, pattern_, base_time, time_offset_);
    const u32 chunks = job.n_chunk;

    ensure_kernel_compiled(chunks);
    const hipFunction_t func = kernel_cache_.at(chunks).func;
    s.key.emplace(std::move(key));
    s.base_time = base_time;
    s.total_offsets = job.total_offsets;
    s.busy = true;

    HIP_CALL(hipMemsetAsync, s.d_matches, 0, sizeof(GpuMatchBuffer), s.stream);
    // The module API copies the by-value job argument before returning.
    const void *payload = job.payload();
    u32 total_offsets = job.total_offsets; // hipModuleLaunchKernel takes non-const arg pointers
    void *args[] = {const_cast<void *>(payload), &base_time, &total_offsets, &s.d_matches};
    HIP_CALL(hipModuleLaunchKernel, func, grid_blocks_, 1, 1, thread_per_block_, 1, 1, 0,
             s.stream, args, nullptr);
    HIP_CALL(hipMemcpyDtoHAsync, s.h_matches, s.d_matches, sizeof(GpuMatchBuffer), s.stream);
}

std::optional<HipDeviceRunner::CollectedBatch> HipDeviceRunner::collect_slot(int slot) {
    DIE_ON_ERR(slot >= 0 && slot < NUM_SLOTS);
    PipelineSlot &s = slots_[slot];
    if (!s.busy)
        return std::nullopt;

    HIP_CALL(hipSetDevice, device_);
    HIP_CALL(hipStreamSynchronize, s.stream);

    CollectedBatch batch{std::move(*s.key), {}, s.total_offsets};
    s.key.reset();
    s.busy = false;

    batch.matched_timestamps =
        collect_matched_timestamps(*s.h_matches, s.base_time, s.total_offsets);
    return batch;
}

} // namespace

std::unique_ptr<GpuDeviceRunner> create_hip_runner(int device_ordinal, u32 time_offset,
                                                   u32 thread_per_block,
                                                   const CompiledPattern &pattern) {
    return std::make_unique<HipDeviceRunner>(device_ordinal, time_offset, thread_per_block,
                                             pattern);
}

const GpuBackendPluginV1 &gpg_filter_plugin_hip() {
    static const GpuBackendPluginV1 plugin{GPG_FILTER_PLUGIN_ABI_VERSION, "hip", &list_hip_devices,
                                           &create_hip_runner};
    return plugin;
}

#if defined(GPG_FILTER_PLUGIN) && GPG_FILTER_PLUGIN
extern "C" GPG_FILTER_PLUGIN_EXPORT const GpuBackendPluginV1 *gpg_filter_backend_v1() {
    return &gpg_filter_plugin_hip();
}
#endif
