#include "cuda_runner.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <vector>

#include <nvrtc.h>

#define NVRTC_CALL(func, ...) \
    error_wrapper<nvrtcResult>(#func, (func)(__VA_ARGS__), NVRTC_SUCCESS, nvrtcGetErrorString)

static_assert(offsetof(Sha1KeyPrecomp, extra) - offsetof(Sha1KeyPrecomp, c0) == sizeof(Sha1Chunk0Precomp),
              "Sha1KeyPrecomp must pack c0 and extra contiguously with zero padding");

static std::optional<u32> cuda_grid_multiplier_override() {
    const char *raw = std::getenv("GPG_CUDA_GRID_MULT");
    if (raw == nullptr || *raw == '\0')
        return std::nullopt;
    char *end = nullptr;
    const unsigned long value = std::strtoul(raw, &end, 10);
    if (end == raw || *end != '\0' || value < 1UL || value > 64UL)
        throw std::runtime_error("GPG_CUDA_GRID_MULT must be an integer in [1, 64]");
    return static_cast<u32>(value);
}

static std::string cuda_maxrregcount_flag() {
    const char *raw = std::getenv("GPG_CUDA_MAXRREGCOUNT");
    if (raw == nullptr || *raw == '\0')
        return {};
    char *end = nullptr;
    const unsigned long value = std::strtoul(raw, &end, 10);
    if (end == raw || *end != '\0' || value < 16UL || value > 255UL)
        throw std::runtime_error("GPG_CUDA_MAXRREGCOUNT must be an integer in [16, 255]");
    return "--maxrregcount=" + std::to_string(value);
}

const char *cuGetErrorName_wrapper(CUresult err) {
    const char *msg = nullptr;
    if (cuGetErrorName(err, &msg) != CUDA_SUCCESS || msg == nullptr)
        return "UNKNOWN_CUDA_ERROR";
    return msg;
}

std::vector<GpuDeviceInfo> list_cuda_devices() {
    CU_CALL(cuInit, 0);
    int count = 0;
    CU_CALL(cuDeviceGetCount, &count);
    std::vector<GpuDeviceInfo> devs;
    devs.reserve(static_cast<size_t>(std::max(count, 0)));
    for (int i = 0; i < count; i++) {
        CUdevice dev;
        CU_CALL(cuDeviceGet, &dev, i);
        char name_buf[256] = {};
        CU_CALL(cuDeviceGetName, name_buf, sizeof(name_buf), dev);
        int major = 0, minor = 0, sm_count = 0;
        CU_CALL(cuDeviceGetAttribute, &major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
        CU_CALL(cuDeviceGetAttribute, &minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
        CU_CALL(cuDeviceGetAttribute, &sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
        GpuDeviceInfo info;
        info.ordinal = i;
        info.backend = "cuda";
        info.name = name_buf;
        info.detail = "CC " + std::to_string(major) + "." + std::to_string(minor) + ", " +
                      std::to_string(sm_count) + " SMs";
        devs.push_back(std::move(info));
    }
    return devs;
}

std::unique_ptr<GpuDeviceRunner> create_cuda_runner(int device_ordinal,
                                                    u32 time_offset,
                                                    u32 thread_per_block,
                                                    const CompiledPattern &pattern) {
    return std::make_unique<CudaDeviceRunner>(device_ordinal, time_offset, thread_per_block, pattern);
}

CudaDeviceRunner::CudaDeviceRunner(int device_ordinal,
                                   u32 time_offset,
                                   u32 thread_per_block,
                                   const CompiledPattern &pattern)
    : time_offset_(time_offset),
      thread_per_block_(thread_per_block),
      grid_blocks_(1),
      pattern_(pattern) {
    if (time_offset_ == 0)
        throw std::runtime_error("time_offset must be >= 1");
    if (thread_per_block_ == 0 || (thread_per_block_ % 32u) != 0 || thread_per_block_ > 1024u)
        throw std::runtime_error("thread_per_block must be a multiple of 32 in [32, 1024]");

    try {
        CU_CALL(cuInit, 0);
        CU_CALL(cuDeviceGet, &cu_device_, device_ordinal);

        char name_buf[256] = {};
        CU_CALL(cuDeviceGetName, name_buf, sizeof(name_buf), cu_device_);
        info_.ordinal = device_ordinal;
        info_.backend = "cuda";
        info_.name = name_buf;
        CU_CALL(cuDeviceGetAttribute, &cc_major_, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, cu_device_);
        CU_CALL(cuDeviceGetAttribute, &cc_minor_, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, cu_device_);
        CU_CALL(cuDeviceGetAttribute, &sm_count_, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, cu_device_);
        info_.detail = "CC " + std::to_string(cc_major_) + "." + std::to_string(cc_minor_) + ", " +
                       std::to_string(sm_count_) + " SMs";

        CU_CALL(cuDevicePrimaryCtxRetain, &cu_context_, cu_device_);
        bind_ctx();

        // Baseline fallback grid size; refined per compiled kernel to an exact occupancy wave
        // multiple (2 * sm_count * occ_blocks) inside compile_fused_kernel().
        const u32 init_mult = cuda_grid_multiplier_override().value_or(16u);
        uint64_t per_block = static_cast<uint64_t>(thread_per_block_) * 2ULL;
        uint64_t max_needed_blocks = (static_cast<uint64_t>(time_offset_) + per_block - 1ULL) / per_block;
        uint64_t target_blocks = static_cast<uint64_t>(std::max(sm_count_, 1)) * init_mult;
        grid_blocks_ = static_cast<u32>(std::max<uint64_t>(1ULL, std::min(max_needed_blocks, target_blocks)));

        // Allocate tiny per-slot async resources (only 260 bytes VRAM per slot — 0 bytes for h[0..4]!)
        for (int i = 0; i < NUM_SLOTS; i++) {
            CU_CALL(cuStreamCreate, &slots_[i].stream, CU_STREAM_NON_BLOCKING);
            CU_CALL(cuMemAlloc, &slots_[i].d_matches, sizeof(MatchBuffer));
            CU_CALL(cuMemsetD32, slots_[i].d_matches, 0u, 1);
            CU_CALL(cuMemAllocHost, reinterpret_cast<void **>(&slots_[i].h_matches), sizeof(MatchBuffer));
            *slots_[i].h_matches = MatchBuffer{};
        }
    } catch (...) {
        cleanup();
        throw;
    }
}

void CudaDeviceRunner::cleanup() noexcept {
    if (cu_context_ != nullptr) {
        if (cuCtxSetCurrent(cu_context_) == CUDA_SUCCESS) {
            for (int i = 0; i < NUM_SLOTS; i++) {
                if (slots_[i].stream) {
                    cuStreamSynchronize(slots_[i].stream);
                    cuStreamDestroy(slots_[i].stream);
                    slots_[i].stream = nullptr;
                }
                if (slots_[i].d_matches) {
                    cuMemFree(slots_[i].d_matches);
                    slots_[i].d_matches = 0;
                }
                if (slots_[i].h_matches) {
                    cuMemFreeHost(slots_[i].h_matches);
                    slots_[i].h_matches = nullptr;
                }
                slots_[i].busy = false;
            }
            for (auto &kv : kernel_cache_) {
                if (kv.second.module)
                    cuModuleUnload(kv.second.module);
            }
            kernel_cache_.clear();
        }
        CUresult r = cuDevicePrimaryCtxRelease(cu_device_);
        if (r != CUDA_SUCCESS) {
            fprintf(stderr, "warning: cuDevicePrimaryCtxRelease failed: %s\n",
                    cuGetErrorName_wrapper(r));
        }
        cu_context_ = nullptr;
    }
}

CudaDeviceRunner::~CudaDeviceRunner() noexcept {
    cleanup();
}

void CudaDeviceRunner::bind_ctx() const {
    CU_CALL(cuCtxSetCurrent, cu_context_);
}

CudaDeviceRunner::CompiledKernel CudaDeviceRunner::compile_fused_kernel(u32 n_chunk) {
    bind_ctx();
    const char *kernel_name = pattern_.sha256 ? "sha256_vanity_fused" : "sha1_vanity_fused";
    const int dev_cc = cc_major_ * 10 + cc_minor_;
    // Pre-Volta GPUs (Maxwell sm_5x / Pascal sm_6x) benefit from the lower-register 2-way ILP
    // SHA-1 kernel (38 regs, occ=6 on sm_61 vs 48 regs, occ=5 for 4-way), while Volta+ (sm_70+)
    // keeps 4-way ILP.
    const bool prefer_2way = !pattern_.sha256 && (dev_cc < 70);
    std::string cuda_src = generate_fused_cuda_kernel(n_chunk, pattern_, prefer_2way);

    // Build candidate architecture list:
    // 1) Native SASS CUBIN for exact GPU (sm_86 for RTX 3080, sm_89 for 4090, sm_120 for 5090, etc.)
    // 2) Native PTX (compute_XX)
    // 3) Forward-compatible fallback PTX targets if running an older CUDA Toolkit on a newer GPU
    struct Target {
        std::string flag;
        bool is_cubin;
    };
    std::vector<Target> candidates;
    candidates.push_back({"-arch=sm_" + std::to_string(dev_cc), true});
    candidates.push_back({"-arch=compute_" + std::to_string(dev_cc), false});

    static const int kFallbackCCs[] = {120, 100, 90, 89, 86, 80, 75, 70, 61, 52};
    for (int cc : kFallbackCCs) {
        if (cc < dev_cc)
            candidates.push_back({"-arch=compute_" + std::to_string(cc), false});
    }

#if defined(CUDA_VERSION) && CUDA_VERSION >= 11000
    const char *std_flag = "--std=c++17";
#else
    const char *std_flag = "--std=c++14";
#endif

    struct ProgGuard {
        nvrtcProgram prog = nullptr;
        ~ProgGuard() {
            if (prog) nvrtcDestroyProgram(&prog);
        }
    };

    std::string first_log;
    std::string last_log;
    for (const auto &cand : candidates) {
        ProgGuard pg;
        NVRTC_CALL(nvrtcCreateProgram, &pg.prog, cuda_src.c_str(), kernel_name, 0, nullptr, nullptr);

        const std::string maxrreg_flag = cuda_maxrregcount_flag();
        const char *opts[3] = {cand.flag.c_str(), std_flag, nullptr};
        int opt_count = 2;
        if (!maxrreg_flag.empty())
            opts[opt_count++] = maxrreg_flag.c_str();
        nvrtcResult res = nvrtcCompileProgram(pg.prog, opt_count, opts);
        if (res != NVRTC_SUCCESS) {
            size_t log_size = 0;
            if (nvrtcGetProgramLogSize(pg.prog, &log_size) == NVRTC_SUCCESS && log_size > 1) {
                std::vector<char> log(log_size);
                nvrtcGetProgramLog(pg.prog, log.data());
                last_log = cand.flag + ": " + std::string(log.data());
                if (first_log.empty())
                    first_log = last_log;
            }
            continue;
        }

        std::vector<char> image;
        bool got_image = false;
#if defined(CUDA_VERSION) && CUDA_VERSION >= 11010
        if (cand.is_cubin) {
            size_t cubin_size = 0;
            if (nvrtcGetCUBINSize(pg.prog, &cubin_size) == NVRTC_SUCCESS && cubin_size > 0) {
                image.resize(cubin_size);
                if (nvrtcGetCUBIN(pg.prog, image.data()) == NVRTC_SUCCESS)
                    got_image = true;
            }
        }
#endif
        if (!got_image) {
            size_t ptx_size = 0;
            NVRTC_CALL(nvrtcGetPTXSize, pg.prog, &ptx_size);
            image.resize(ptx_size);
            NVRTC_CALL(nvrtcGetPTX, pg.prog, image.data());
        }

        CompiledKernel ck;
        CUresult load_res = cuModuleLoadData(&ck.module, image.data());
        if (load_res != CUDA_SUCCESS) {
            last_log = std::string("cuModuleLoadData failed for ") + cand.flag + ": " +
                       cuGetErrorName_wrapper(load_res);
            if (first_log.empty())
                first_log = last_log;
            continue;
        }
        CUresult fn_res = cuModuleGetFunction(&ck.func, ck.module, kernel_name);
        if (fn_res != CUDA_SUCCESS) {
            cuModuleUnload(ck.module);
            throw std::runtime_error(std::string("cuModuleGetFunction failed: ") +
                                     cuGetErrorName_wrapper(fn_res));
        }
        int regs = 0, local_bytes = 0, occ_blocks = 0;
        const CUresult reg_res =
            cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, ck.func);
        const CUresult lmem_res =
            cuFuncGetAttribute(&local_bytes, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, ck.func);
        const CUresult occ_res = cuOccupancyMaxActiveBlocksPerMultiprocessor(
            &occ_blocks, ck.func, thread_per_block_, 0);
        // Align auto grid size to 2 exact full GPU waves (2 * sm_count * occ_blocks) to eliminate
        // tail-wave quantization stalls (+5%..+15% when occ_blocks does not divide a power of 2).
        const uint64_t ilp_ways = (!pattern_.sha256 && !prefer_2way) ? 4ULL : 2ULL;
        const uint64_t per_block = static_cast<uint64_t>(thread_per_block_) * ilp_ways;
        const uint64_t max_needed =
            (static_cast<uint64_t>(time_offset_) + per_block - 1ULL) / per_block;
        const std::optional<u32> user_mult = cuda_grid_multiplier_override();
        uint64_t target_blocks = grid_blocks_;
        if (user_mult.has_value()) {
            target_blocks = static_cast<uint64_t>(std::max(sm_count_, 1)) * (*user_mult);
        } else if (occ_res == CUDA_SUCCESS && occ_blocks > 0) {
            target_blocks = static_cast<uint64_t>(std::max(sm_count_, 1)) *
                            static_cast<uint64_t>(occ_blocks) * 2ULL;
        }
        ck.launch_grid_blocks =
            static_cast<u32>(std::max<uint64_t>(1ULL, std::min(max_needed, target_blocks)));
        if (reg_res == CUDA_SUCCESS && lmem_res == CUDA_SUCCESS && occ_res == CUDA_SUCCESS)
            std::fprintf(stderr,
                         "cuda: regs=%d lmem=%d occ_blocks=%d block=%u grid=%u\n",
                         regs, local_bytes, occ_blocks, thread_per_block_,
                         ck.launch_grid_blocks);
        else
            std::fprintf(stderr, "cuda: occupancy query failed\n");
        const std::string arch = cand.flag.substr(6); // strip "-arch="
        info_.detail = "CC " + std::to_string(cc_major_) + "." + std::to_string(cc_minor_) + ", " +
                       std::to_string(sm_count_) + " SMs, target " + arch;
        return ck;
    }

    throw std::runtime_error("NVRTC compilation failed for GPU sm_" + std::to_string(dev_cc) +
                             ":\n" + (first_log.empty() ? last_log : first_log));
}

void CudaDeviceRunner::ensure_kernel_compiled(u32 n_chunk) {
    if (kernel_cache_.find(n_chunk) == kernel_cache_.end()) {
        kernel_cache_[n_chunk] = compile_fused_kernel(n_chunk);
    }
}

void CudaDeviceRunner::submit_async(int slot, GPGKey &&key, u32 base_time) {
    DIE_ON_ERR(slot >= 0 && slot < NUM_SLOTS);
    DIE_ON_ERR(!slots_[slot].busy);

    bind_ctx();

    PipelineSlot &s = slots_[slot];
    // Shared host-side preparation: underflow guard, v4/v5/v6 tag validation, padded job bytes.
    const PreparedSearchJob job = prepare_search_job(key, pattern_, base_time, time_offset_);
    const u32 chunks = job.n_chunk;

    ensure_kernel_compiled(chunks);
    const CompiledKernel &ck = kernel_cache_.at(chunks);
    s.key.emplace(std::move(key));
    s.base_time = base_time;
    s.total_offsets = job.total_offsets;
    s.busy = true;

    CU_CALL(cuMemsetD32Async, s.d_matches, 0u, 1, s.stream);

    // The driver copies the by-value job argument before returning.
    const void *payload = job.payload();
    u32 total_offsets = job.total_offsets; // cuLaunchKernel takes non-const argument pointers
    void *args[] = {const_cast<void *>(payload), &base_time, &total_offsets, &s.d_matches};
    CU_CALL(cuLaunchKernel, ck.func, ck.launch_grid_blocks, 1, 1, thread_per_block_, 1, 1,
            0, s.stream, args, nullptr);

    // 3. Async D2H copy of match buffer into pinned host memory
    CU_CALL(cuMemcpyDtoHAsync, s.h_matches, s.d_matches, sizeof(GpuMatchBuffer), s.stream);
}

std::optional<CudaDeviceRunner::CollectedBatch> CudaDeviceRunner::collect_slot(int slot) {
    DIE_ON_ERR(slot >= 0 && slot < NUM_SLOTS);
    PipelineSlot &s = slots_[slot];
    if (!s.busy)
        return std::nullopt;

    bind_ctx();
    CU_CALL(cuStreamSynchronize, s.stream);

    CollectedBatch batch{std::move(*s.key), {}, s.total_offsets};
    s.key.reset();
    s.busy = false;

    batch.matched_timestamps =
        collect_matched_timestamps(*s.h_matches, s.base_time, s.total_offsets);
    return batch;
}

void CudaDeviceRunner::submit_async_job(int slot, const PreparedSearchJob &job) {
    DIE_ON_ERR(slot >= 0 && slot < NUM_SLOTS);
    DIE_ON_ERR(!slots_[slot].busy);
    if (job.total_offsets == 0)
        throw std::runtime_error("PreparedSearchJob::total_offsets must be >= 1");
    if (job.sha256 != pattern_.sha256)
        throw std::runtime_error("PreparedSearchJob hash mode does not match pattern");

    bind_ctx();

    PipelineSlot &s = slots_[slot];
    const u32 chunks = job.n_chunk;
    ensure_kernel_compiled(chunks);
    const CompiledKernel &ck = kernel_cache_.at(chunks);

    s.key.reset();
    s.base_time = job.base_time;
    s.total_offsets = job.total_offsets;
    s.busy = true;

    CU_CALL(cuMemsetD32Async, s.d_matches, 0u, 1, s.stream);

    const void *payload = job.payload();
    u32 base_time = job.base_time;
    u32 total_offsets = job.total_offsets;
    void *args[] = {const_cast<void *>(payload), &base_time, &total_offsets, &s.d_matches};
    CU_CALL(cuLaunchKernel, ck.func, ck.launch_grid_blocks, 1, 1, thread_per_block_, 1, 1,
            0, s.stream, args, nullptr);
    CU_CALL(cuMemcpyDtoHAsync, s.h_matches, s.d_matches, sizeof(GpuMatchBuffer), s.stream);
}

std::optional<CudaDeviceRunner::CollectedJobBatch> CudaDeviceRunner::collect_job_slot(int slot) {
    DIE_ON_ERR(slot >= 0 && slot < NUM_SLOTS);
    PipelineSlot &s = slots_[slot];
    if (!s.busy)
        return std::nullopt;

    bind_ctx();
    CU_CALL(cuStreamSynchronize, s.stream);

    s.key.reset();
    s.busy = false;

    return CollectedJobBatch{collect_matched_offsets(*s.h_matches, s.total_offsets),
                             s.base_time,
                             s.total_offsets};
}

const GpuBackendPluginV1 &gpg_filter_plugin_cuda() {
    static const GpuBackendPluginV1 plugin{GPG_FILTER_PLUGIN_ABI_VERSION, "cuda",
                                           &list_cuda_devices, &create_cuda_runner};
    return plugin;
}

#if defined(GPG_FILTER_PLUGIN) && GPG_FILTER_PLUGIN
extern "C" GPG_FILTER_PLUGIN_EXPORT const GpuBackendPluginV1 *gpg_filter_backend_v1() {
    return &gpg_filter_plugin_cuda();
}
#endif
