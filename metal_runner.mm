// Apple Metal backend: runtime MSL JIT ([MTLDevice newLibraryWithSource:]) plus a dual-slot
// MTLCommandBuffer async pipeline. No external .metallib and no MetalToolchain at run time.
// Built only on Darwin (see Makefile); the CUDA backend lives in key_test.cpp.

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
};

// Buffer 2 layout, must match struct MatchBuffer in the generated MSL.
struct MatchBuffer {
    u32 count;
    u32 offsets[GpuDeviceRunner::MAX_MATCHES];
};

static_assert(sizeof(DispatchParams) == 8, "DispatchParams must stay 8 bytes (MSL layout)");
static_assert(offsetof(MatchBuffer, offsets) == 4 && sizeof(MatchBuffer) == 4 + 64 * 4,
              "MatchBuffer must stay layout-identical to MSL atomic_uint count + uint offsets[64]");
static_assert(offsetof(Sha1KeyPrecomp, c0) == sizeof(u32),
              "the MSL KernelJobArgs starts at the c0 member");
static_assert(offsetof(Sha1KeyPrecomp, extra) - offsetof(Sha1KeyPrecomp, c0) ==
                  sizeof(Sha1Chunk0Precomp),
              "c0 and extra must stay contiguous (MSL KernelJobArgs prefix)");
static_assert(sizeof(Sha256SearchJob) == 4 + 2 * 16 * 4,
              "Sha256SearchJob must stay layout-identical to MSL KernelJobArgs");

std::string ns_error(NSError *err) {
    if (!err)
        return "unknown error";
    NSString *desc = [err localizedDescription];
    return desc ? std::string([desc UTF8String]) : "unknown error";
}

} // namespace

const char *compiled_gpu_backend() { return "metal"; }

std::vector<GpuDeviceInfo> list_gpu_devices() {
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
            info.backend = compiled_gpu_backend();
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
    bool slot_busy(int slot) const override { return slots_[slot].busy; }

private:
    struct PipelineSlot {
        id<MTLBuffer> job_buf = nil;
        id<MTLBuffer> out_buf = nil;
        id<MTLCommandQueue> queue = nil;
        id<MTLCommandBuffer> cmd_buf = nil;
        std::optional<GPGKey> key;
        u32 base_time = 0;
        u32 total_offsets = 0;
        bool busy = false;
    };

    id<MTLDevice> device_ = nil;
    GpuDeviceInfo info_;
    u32 time_offset_;
    u32 thread_per_block_;
    u32 grid_blocks_;
    CompiledPattern pattern_;
    std::map<u32, id<MTLComputePipelineState>> kernel_cache_;
    PipelineSlot slots_[NUM_SLOTS];

    void reset_slot(PipelineSlot &s) noexcept;
};

// Apple GPUs have no CUDA-style SM count; this target keeps enough threadgroups in flight to
// saturate the GPU while bounding dispatch overhead. Small windows are clamped by max_needed.
constexpr uint64_t kMetalTargetBlocks = 4096ULL;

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
        info_.backend = compiled_gpu_backend();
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

        const size_t job_size = std::max(sizeof(Sha1KeyPrecomp), sizeof(Sha256SearchJob));
        for (int i = 0; i < NUM_SLOTS; i++) {
            PipelineSlot &s = slots_[i];
            s.job_buf = [device_ newBufferWithLength:job_size
                                             options:MTLResourceStorageModeShared];
            s.out_buf = [device_ newBufferWithLength:sizeof(MatchBuffer)
                                             options:MTLResourceStorageModeShared];
            s.queue = [device_ newCommandQueue];
            if (!s.job_buf || !s.out_buf || !s.queue)
                throw std::runtime_error("failed to allocate Metal pipeline slot resources");
            std::memset([s.job_buf contents], 0, job_size);
            std::memset([s.out_buf contents], 0, sizeof(MatchBuffer));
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
    u32 effective_offsets = std::min(time_offset_, base_time);
    if (effective_offsets == 0)
        effective_offsets = 1;

    // v4 preimages are 0x99-tagged (SHA-1); v5 (LibrePGP, 0x9A) and v6 (RFC 9580, 0x9B)
    // preimages are SHA-256. Mismatches would silently hash with the wrong algorithm.
    const auto packet = key.load_fpr_hash_packet();
    DIE_ON_ERR(!packet.empty());
    DIE_ON_ERR((packet[0] == 0x9A || packet[0] == 0x9B) == pattern_.sha256);

    u32 chunks = 0;
    size_t payload_bytes = 0;
    if (pattern_.sha256) {
        const Sha256SearchJob job = build_sha256_search_block(packet);
        chunks = job.n_blocks;
        payload_bytes = sizeof(job);
        std::memcpy([s.job_buf contents], &job, sizeof(job));
    } else {
        const Sha1KeyPrecomp precomp = build_sha1_precomp(packet);
        chunks = precomp.n_chunk;
        payload_bytes = sizeof(precomp.c0) + (chunks - 1) * sizeof(precomp.extra[0]);
        DIE_ON_ERR(payload_bytes <= [s.job_buf length]);
        std::memcpy([s.job_buf contents], &precomp.c0, payload_bytes);
    }
    DIE_ON_ERR(payload_bytes <= [s.job_buf length]);

    ensure_kernel_compiled(chunks);
    id<MTLComputePipelineState> pso = kernel_cache_.at(chunks);

    // Zero the match ring buffer count before the dispatch.
    std::memset([s.out_buf contents], 0, sizeof(MatchBuffer));

    @autoreleasepool {
        const DispatchParams params{base_time, effective_offsets};
        id<MTLCommandBuffer> cmd = [s.queue commandBuffer];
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
        s.total_offsets = effective_offsets;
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
    const MatchBuffer *mb = static_cast<const MatchBuffer *>([s.out_buf contents]);
    const u32 n = std::min(mb->count, MAX_MATCHES);
    batch.matched_timestamps.reserve(n);
    for (u32 i = 0; i < n; i++) {
        const u32 off = mb->offsets[i];
        if (off < s.total_offsets)
            batch.matched_timestamps.push_back(s.base_time - off);
    }
    // Sort descending (newest timestamp first) & deduplicate.
    std::sort(batch.matched_timestamps.begin(), batch.matched_timestamps.end(),
              std::greater<u32>());
    batch.matched_timestamps.erase(
        std::unique(batch.matched_timestamps.begin(), batch.matched_timestamps.end()),
        batch.matched_timestamps.end());

    reset_slot(s);
    return batch;
}

} // namespace

std::unique_ptr<GpuDeviceRunner> create_gpu_runner(int device_ordinal,
                                                   u32 time_offset,
                                                   u32 thread_per_block,
                                                   const CompiledPattern &pattern) {
    return std::make_unique<MetalDeviceRunner>(device_ordinal, time_offset, thread_per_block,
                                               pattern);
}