// Apple Metal backend: runtime MSL JIT ([MTLDevice newLibraryWithSource:]) plus a dual-slot
// MTLCommandBuffer async pipeline. No external .metallib and no MetalToolchain at run time.
// Built only on Darwin; the CUDA backend lives in cuda_runner.cpp.

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "error_check.hpp"
#include "gpg_helper.hpp"
#include "gpu_runner.hpp"
#include "pattern_compiler.hpp"
#include "sha1_precomp.hpp"

namespace {

// Buffer 1 layout, must match struct DispatchParams in the generated MSL.
struct DispatchParams {
    u32 base_time;
    u32 total_offsets;
    u32 m30; // 1u << 30: rotr32(x, 2) via Apple GPU mul pipe
    u32 m26; // 1u << 26: rotr32(x, 6) via Apple GPU mul pipe
    u32 m29; // 1u << 29: (x >> 3) via Apple GPU mulhi pipe
};

static_assert(sizeof(DispatchParams) == 20, "DispatchParams must stay 20 bytes (MSL layout)");
static_assert(offsetof(Sha1KeyPrecomp, c0) == sizeof(u32),
              "the MSL KernelJobArgs starts at the c0 member");
static_assert(offsetof(Sha1KeyPrecomp, extra) - offsetof(Sha1KeyPrecomp, c0) ==
                  sizeof(Sha1Chunk0Precomp),
              "c0 and extra must stay contiguous (MSL KernelJobArgs prefix)");
static_assert(sizeof(Sha256Block0Precomp) == 36 * 4,
              "Sha256Block0Precomp must stay 144 bytes (MSL layout)");
static_assert(sizeof(Sha256SearchJob) ==
                  4 + sizeof(Sha256Block0Precomp) + 64 * 4 + kMaxSha256Blocks * 16 * 4,
              "Sha256SearchJob must stay layout-identical to MSL KernelJobArgs");

std::string ns_error(NSError *err) {
    if (!err)
        return "unknown error";
    NSString *desc = [err localizedDescription];
    return desc ? std::string([desc UTF8String]) : "unknown error";
}

} // namespace

std::vector<GpuDeviceInfo> list_metal_devices() {
    std::vector<GpuDeviceInfo> devs;
    @autoreleasepool {
        NSArray<id<MTLDevice>> *mtl_devs = MTLCopyAllDevices();
        if (mtl_devs.count == 0) {
            id<MTLDevice> fallback = MTLCreateSystemDefaultDevice();
            mtl_devs = fallback ? @[ fallback ] : @[];
        }
        for (NSUInteger i = 0; i < mtl_devs.count; i++) {
            id<MTLDevice> dev = mtl_devs[i];
            GpuDeviceInfo info;
            info.ordinal = static_cast<int>(i);
            info.backend = "metal";
            info.name = [dev.name UTF8String];
            info.detail = "Apple GPU, " + std::to_string([dev maxThreadsPerThreadgroup].width) +
                          " max threads/group, " +
                          ([dev hasUnifiedMemory] ? "unified memory" : "discrete memory");
            devs.push_back(std::move(info));
        }
    }
    return devs;
}

namespace {

class MetalDeviceRunner final : public GpuDeviceRunner {
public:
    MetalDeviceRunner(int device_ordinal, u32 time_offset, u32 thread_per_block,
                      const CompiledPattern &pattern);
    ~MetalDeviceRunner() noexcept override;

    const GpuDeviceInfo &device_info() const override { return info_; }
    void ensure_kernel_compiled(u32 n_chunk) override;
    void submit_async(int slot, GPGKey &&key, u32 base_time) override;
    std::optional<CollectedBatch> collect_slot(int slot) override;
    void submit_async_job(int slot, const PreparedSearchJob &job) override;
    std::optional<CollectedJobBatch> collect_job_slot(int slot) override;
    bool slot_busy(int slot) const override { return slots_[slot].busy; }

private:
    struct PipelineSlot {
        id<MTLBuffer> job_buf = nil;
        id<MTLBuffer> out_buf = nil;
        id<MTLCommandBuffer> cmd_buf = nil;
        std::optional<GPGKey> key;
        u32 base_time = 0;
        u32 total_offsets = 0;
        bool busy = false;
    };

    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    GpuDeviceInfo info_;
    u32 time_offset_;
    u32 thread_per_block_;
    u32 grid_blocks_;
    CompiledPattern pattern_;
    std::map<u32, id<MTLComputePipelineState>> kernel_cache_;
    PipelineSlot slots_[NUM_SLOTS];

    void reset_slot(PipelineSlot &s) noexcept;
};

// Apple GPUs have no CUDA-style SM count; 16384 threadgroups keeps Apple9 Dynamic Caching and
// multi-core work-stealing saturated across 16–40 GPU cores while bounding dispatch overhead.
constexpr uint64_t kMetalTargetBlocks = 16384ULL;

MetalDeviceRunner::MetalDeviceRunner(int device_ordinal, u32 time_offset, u32 thread_per_block,
                                     const CompiledPattern &pattern)
    : time_offset_(time_offset),
      thread_per_block_(thread_per_block),
      grid_blocks_(1),
      pattern_(pattern) {
    if (time_offset_ == 0)
        throw std::runtime_error("time_offset must be >= 1");
    if (thread_per_block_ == 0 || (thread_per_block_ % 32u) != 0 || thread_per_block_ > 1024u)
        throw std::runtime_error("thread_per_block must be a multiple of 32 in [32, 1024]");

    @autoreleasepool {
        NSArray<id<MTLDevice>> *mtl_devs = MTLCopyAllDevices();
        if (mtl_devs.count == 0) {
            id<MTLDevice> fallback = MTLCreateSystemDefaultDevice();
            if (!fallback)
                throw std::runtime_error("no Metal device available on this Mac");
            device_ = fallback;
        } else {
            if (device_ordinal < 0 || static_cast<NSUInteger>(device_ordinal) >= mtl_devs.count)
                throw std::runtime_error("Metal device ordinal " + std::to_string(device_ordinal) +
                                         " out of range (found " +
                                         std::to_string(mtl_devs.count) + ")");
            device_ = mtl_devs[static_cast<NSUInteger>(device_ordinal)];
        }

        info_.ordinal = device_ordinal;
        info_.backend = "metal";
        info_.name = [device_.name UTF8String];
        const NSUInteger max_tpg = [device_ maxThreadsPerThreadgroup].width;
        info_.detail = "Apple GPU, " + std::to_string(max_tpg) + " max threads/group, " +
                       ([device_ hasUnifiedMemory] ? "unified memory" : "discrete memory");
        if (static_cast<NSUInteger>(thread_per_block_) > max_tpg)
            throw std::runtime_error("thread_per_block " + std::to_string(thread_per_block_) +
                                     " exceeds this Metal device's max threads/group " +
                                     std::to_string(max_tpg));

        // Grid size for the 2-way ILP grid-stride loop (64-bit math avoids overflow near UINT32_MAX).
        const uint64_t per_block = static_cast<uint64_t>(thread_per_block_) * 2ULL;
        const uint64_t max_needed_blocks =
            (static_cast<uint64_t>(time_offset_) + per_block - 1ULL) / per_block;
        grid_blocks_ = static_cast<u32>(
            std::max<uint64_t>(1ULL, std::min(max_needed_blocks, kMetalTargetBlocks)));

        queue_ = [device_ newCommandQueue];
        if (!queue_)
            throw std::runtime_error("failed to create Metal command queue");

        const size_t job_size = std::max(sizeof(Sha1KeyPrecomp), sizeof(Sha256SearchJob));
        for (int i = 0; i < NUM_SLOTS; i++) {
            PipelineSlot &s = slots_[i];
            s.job_buf = [device_ newBufferWithLength:job_size
                                             options:MTLResourceStorageModeShared];
            s.out_buf = [device_ newBufferWithLength:sizeof(GpuMatchBuffer)
                                             options:MTLResourceStorageModeShared];
            if (!s.job_buf || !s.out_buf)
                throw std::runtime_error("failed to allocate Metal pipeline slot resources");
            std::memset([s.job_buf contents], 0, job_size);
            std::memset([s.out_buf contents], 0, sizeof(GpuMatchBuffer));
        }
    }
}

MetalDeviceRunner::~MetalDeviceRunner() noexcept {
    @autoreleasepool {
        for (int i = 0; i < NUM_SLOTS; i++) {
            if (slots_[i].cmd_buf)
                [slots_[i].cmd_buf waitUntilCompleted];
            reset_slot(slots_[i]);
        }
        kernel_cache_.clear();
        queue_ = nil;
        device_ = nil;
    }
}

void MetalDeviceRunner::reset_slot(PipelineSlot &s) noexcept {
    s.cmd_buf = nil;
    s.key.reset();
    s.base_time = 0;
    s.total_offsets = 0;
    s.busy = false;
}

void MetalDeviceRunner::ensure_kernel_compiled(u32 n_chunk) {
    if (kernel_cache_.find(n_chunk) != kernel_cache_.end())
        return;

    @autoreleasepool {
        const std::string src = generate_fused_kernel(GpuBackendKind::Metal, n_chunk, pattern_);
        NSString *nsrc = [NSString stringWithUTF8String:src.c_str()];
        if (!nsrc)
            throw std::runtime_error("generated MSL source is not valid UTF-8");

        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        NSError *err = nil;
        id<MTLLibrary> lib = [device_ newLibraryWithSource:nsrc options:opts error:&err];
        if (!lib)
            throw std::runtime_error("Metal MSL JIT compilation failed on '" + info_.name +
                                     "':\n" + ns_error(err));

        NSString *kname = pattern_.sha256 ? @"sha256_vanity_fused" : @"sha1_vanity_fused";
        id<MTLFunction> fn = [lib newFunctionWithName:kname];
        if (!fn)
            throw std::runtime_error(std::string("Metal kernel function not found: ") +
                                     [kname UTF8String]);

        err = nil;
        id<MTLComputePipelineState> pso =
            [device_ newComputePipelineStateWithFunction:fn error:&err];
        if (!pso)
            throw std::runtime_error("Metal compute pipeline creation failed:\n" + ns_error(err));

        kernel_cache_.emplace(n_chunk, pso);
    }
}

void MetalDeviceRunner::submit_async(int slot, GPGKey &&key, u32 base_time) {
    DIE_ON_ERR(slot >= 0 && slot < NUM_SLOTS);
    PipelineSlot &s = slots_[slot];
    DIE_ON_ERR(!s.busy);

    // Prevent timestamp underflow below 0 (UNIX epoch 1970)
    const PreparedSearchJob job = prepare_search_job(key, pattern_, base_time, time_offset_);
    const u32 chunks = job.n_chunk;
    const size_t payload_bytes = job.payload_bytes();
    DIE_ON_ERR(payload_bytes <= [s.job_buf length]);
    std::memcpy([s.job_buf contents], job.payload(), payload_bytes);

    ensure_kernel_compiled(chunks);
    id<MTLComputePipelineState> pso = kernel_cache_.at(chunks);

    // Zero only the match count word before dispatch (offsets[0..count-1] are written on match).
    std::memset([s.out_buf contents], 0, sizeof(u32));

    @autoreleasepool {
        const DispatchParams params{base_time, job.total_offsets, 1u << 30, 1u << 26, 1u << 29};
        id<MTLCommandBuffer> cmd = [queue_ commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:s.job_buf offset:0 atIndex:0];
        [enc setBytes:&params length:sizeof(params) atIndex:1];
        [enc setBuffer:s.out_buf offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(grid_blocks_, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(thread_per_block_, 1, 1)];
        [enc endEncoding];

        s.key.emplace(std::move(key));
        s.base_time = base_time;
        s.total_offsets = job.total_offsets;
        s.cmd_buf = cmd;
        s.busy = true;

        // Non-blocking: the GPU runs concurrently with CUDA-style slot 0/1 pipelining.
        [cmd commit];
    }
}

std::optional<MetalDeviceRunner::CollectedBatch> MetalDeviceRunner::collect_slot(int slot) {
    DIE_ON_ERR(slot >= 0 && slot < NUM_SLOTS);
    PipelineSlot &s = slots_[slot];
    if (!s.busy)
        return std::nullopt;

    @autoreleasepool {
        [s.cmd_buf waitUntilCompleted];
        if (s.cmd_buf.status == MTLCommandBufferStatusError) {
            NSError *err = s.cmd_buf.error;
            reset_slot(s);
            throw std::runtime_error("Metal command buffer failed: " + ns_error(err));
        }
    }

    CollectedBatch batch{std::move(*s.key), {}, s.total_offsets};
    const auto *mb = static_cast<const GpuMatchBuffer *>([s.out_buf contents]);
    batch.matched_timestamps = collect_matched_timestamps(*mb, s.base_time, s.total_offsets);

    reset_slot(s);
    return batch;
}

void MetalDeviceRunner::submit_async_job(int slot, const PreparedSearchJob &job) {
    DIE_ON_ERR(slot >= 0 && slot < NUM_SLOTS);
    PipelineSlot &s = slots_[slot];
    DIE_ON_ERR(!s.busy);
    if (job.total_offsets == 0)
        throw std::runtime_error("PreparedSearchJob::total_offsets must be >= 1");
    if (job.sha256 != pattern_.sha256)
        throw std::runtime_error("PreparedSearchJob hash mode does not match pattern");

    const u32 chunks = job.n_chunk;
    const size_t payload_bytes = job.payload_bytes();
    DIE_ON_ERR(payload_bytes <= [s.job_buf length]);
    std::memcpy([s.job_buf contents], job.payload(), payload_bytes);

    ensure_kernel_compiled(chunks);
    id<MTLComputePipelineState> pso = kernel_cache_.at(chunks);

    std::memset([s.out_buf contents], 0, sizeof(u32));

    @autoreleasepool {
        const DispatchParams params{job.base_time, job.total_offsets, 1u << 30, 1u << 26, 1u << 29};
        id<MTLCommandBuffer> cmd = [queue_ commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:s.job_buf offset:0 atIndex:0];
        [enc setBytes:&params length:sizeof(params) atIndex:1];
        [enc setBuffer:s.out_buf offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(grid_blocks_, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(thread_per_block_, 1, 1)];
        [enc endEncoding];

        s.key.reset();
        s.base_time = job.base_time;
        s.total_offsets = job.total_offsets;
        s.cmd_buf = cmd;
        s.busy = true;
        [cmd commit];
    }
}

std::optional<MetalDeviceRunner::CollectedJobBatch> MetalDeviceRunner::collect_job_slot(int slot) {
    DIE_ON_ERR(slot >= 0 && slot < NUM_SLOTS);
    PipelineSlot &s = slots_[slot];
    if (!s.busy)
        return std::nullopt;

    @autoreleasepool {
        [s.cmd_buf waitUntilCompleted];
        if (s.cmd_buf.status == MTLCommandBufferStatusError) {
            NSError *err = s.cmd_buf.error;
            reset_slot(s);
            throw std::runtime_error("Metal command buffer failed: " + ns_error(err));
        }
    }

    const auto *mb = static_cast<const GpuMatchBuffer *>([s.out_buf contents]);
    CollectedJobBatch batch{collect_matched_offsets(*mb, s.total_offsets),
                            s.base_time,
                            s.total_offsets};
    reset_slot(s);
    return batch;
}

} // namespace

std::unique_ptr<GpuDeviceRunner> create_metal_runner(int device_ordinal,
                                                     u32 time_offset,
                                                     u32 thread_per_block,
                                                     const CompiledPattern &pattern) {
    return std::make_unique<MetalDeviceRunner>(device_ordinal, time_offset, thread_per_block,
                                               pattern);
}

const GpuBackendPluginV1 &gpg_filter_plugin_metal() {
    static const GpuBackendPluginV1 plugin{GPG_FILTER_PLUGIN_ABI_VERSION, "metal",
                                           &list_metal_devices, &create_metal_runner};
    return plugin;
}

#if defined(GPG_FILTER_PLUGIN) && GPG_FILTER_PLUGIN
extern "C" GPG_FILTER_PLUGIN_EXPORT const GpuBackendPluginV1 *gpg_filter_backend_v1() {
    return &gpg_filter_plugin_metal();
}
#endif