#include "key_test.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <vector>

#include <nvrtc.h>

#define NVRTC_CALL(func, ...) \
    error_wrapper<nvrtcResult>(#func, (func)(__VA_ARGS__), NVRTC_SUCCESS, nvrtcGetErrorString)

static_assert(offsetof(Sha1KeyPrecomp, extra) - offsetof(Sha1KeyPrecomp, c0) == sizeof(Sha1Chunk0Precomp),
              "Sha1KeyPrecomp must pack c0 and extra contiguously with zero padding");

const char *cuGetErrorName_wrapper(CUresult err) {
    const char *msg = nullptr;
    if (cuGetErrorName(err, &msg) != CUDA_SUCCESS || msg == nullptr)
        return "UNKNOWN_CUDA_ERROR";
    return msg;
}

std::vector<GpuDeviceInfo> list_gpu_devices() {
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
        info.backend = compiled_gpu_backend();
        info.name = name_buf;
        info.detail = "CC " + std::to_string(major) + "." + std::to_string(minor) + ", " +
                      std::to_string(sm_count) + " SMs";
        devs.push_back(std::move(info));
    }
    return devs;
}

const char *compiled_gpu_backend() { return "cuda"; }

std::unique_ptr<GpuDeviceRunner> create_gpu_runner(int device_ordinal,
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
        info_.backend = compiled_gpu_backend();
        info_.name = name_buf;
        CU_CALL(cuDeviceGetAttribute, &cc_major_, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, cu_device_);
        CU_CALL(cuDeviceGetAttribute, &cc_minor_, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, cu_device_);
        CU_CALL(cuDeviceGetAttribute, &sm_count_, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, cu_device_);
        info_.detail = "CC " + std::to_string(cc_major_) + "." + std::to_string(cc_minor_) + ", " +
                       std::to_string(sm_count_) + " SMs";

        CU_CALL(cuDevicePrimaryCtxRetain, &cu_context_, cu_device_);
        bind_ctx();

        // Choose grid size for 2-way ILP grid-stride loop (64-bit math avoids overflow near UINT32_MAX):
        // Saturate all SMs (e.g., 68 SMs on RTX 3080 -> 1088 blocks, 170 SMs on RTX 5090 -> 2720 blocks).
        uint64_t per_block = static_cast<uint64_t>(thread_per_block_) * 2ULL;
        uint64_t max_needed_blocks = (static_cast<uint64_t>(time_offset_) + per_block - 1ULL) / per_block;
        uint64_t target_blocks = static_cast<uint64_t>(std::max(sm_count_, 1)) * 16ULL;
        grid_blocks_ = static_cast<u32>(std::max<uint64_t>(1ULL, std::min(max_needed_blocks, target_blocks)));

        // Allocate tiny per-slot async resources (only 260 bytes VRAM per slot — 0 bytes for h[0..4]!)
        for (int i = 0; i < NUM_SLOTS; i++) {
            CU_CALL(cuStreamCreate, &slots_[i].stream, CU_STREAM_NON_BLOCKING);
            CU_CALL(cuMemAlloc, &slots_[i].d_matches, sizeof(MatchBuffer));
            CU_CALL(cuMemsetD32, slots_[i].d_matches, 0u, 1);
            CU_CALL(cuMemAllocHost, reinterpret_cast<void **>(&slots_[i].h_matches), sizeof(MatchBuffer));
            std::memset(slots_[i].h_matches, 0, sizeof(MatchBuffer));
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
    std::string cuda_src = generate_fused_cuda_kernel(n_chunk, pattern_);
    const char *kernel_name = pattern_.sha256 ? "sha256_vanity_fused" : "sha1_vanity_fused";

    // Build candidate architecture list:
    // 1) Native SASS CUBIN for exact GPU (sm_86 for RTX 3080, sm_89 for 4090, sm_120 for 5090, etc.)
    // 2) Native PTX (compute_XX)
    // 3) Forward-compatible fallback PTX targets if running an older CUDA Toolkit on a newer GPU
    const int dev_cc = cc_major_ * 10 + cc_minor_;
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

    std::string last_log;
    for (const auto &cand : candidates) {
        ProgGuard pg;
        NVRTC_CALL(nvrtcCreateProgram, &pg.prog, cuda_src.c_str(), kernel_name, 0, nullptr, nullptr);

        const char *opts[] = {cand.flag.c_str(), std_flag};
        nvrtcResult res = nvrtcCompileProgram(pg.prog, 2, opts);
        if (res != NVRTC_SUCCESS) {
            size_t log_size = 0;
            if (nvrtcGetProgramLogSize(pg.prog, &log_size) == NVRTC_SUCCESS && log_size > 1) {
                std::vector<char> log(log_size);
                nvrtcGetProgramLog(pg.prog, log.data());
                last_log = log.data();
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
            continue;
        }
        CUresult fn_res = cuModuleGetFunction(&ck.func, ck.module, kernel_name);
        if (fn_res != CUDA_SUCCESS) {
            cuModuleUnload(ck.module);
            throw std::runtime_error(std::string("cuModuleGetFunction failed: ") +
                                     cuGetErrorName_wrapper(fn_res));
        }
        const std::string arch = cand.flag.substr(6); // strip "-arch="
        info_.detail = "CC " + std::to_string(cc_major_) + "." + std::to_string(cc_minor_) + ", " +
                       std::to_string(sm_count_) + " SMs, target " + arch;
        return ck;
    }

    throw std::runtime_error("NVRTC compilation failed for GPU sm_" + std::to_string(dev_cc) +
                             ":\n" + last_log);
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

    // Prevent timestamp underflow below 0 (UNIX epoch 1970)
    u32 effective_offsets = std::min(time_offset_, base_time);
    if (effective_offsets == 0)
        effective_offsets = 1;

    // v4 preimages are 0x99-tagged (SHA-1); v5 (LibrePGP, 0x9A) and v6 (RFC 9580, 0x9B)
    // preimages are SHA-256. Mismatches would silently hash with the wrong algorithm.
    const auto packet = key.load_fpr_hash_packet();
    DIE_ON_ERR(!packet.empty());
    DIE_ON_ERR((packet[0] == 0x9A || packet[0] == 0x9B) == pattern_.sha256);
    PipelineSlot &s = slots_[slot];
    auto launch = [&](u32 chunks, const void *payload) {
        ensure_kernel_compiled(chunks);
        CUfunction func = kernel_cache_.at(chunks).func;
        s.key.emplace(std::move(key));
        s.base_time = base_time;
        s.total_offsets = effective_offsets;
        s.busy = true;

        CU_CALL(cuMemsetD32Async, s.d_matches, 0u, 1, s.stream);

        // The driver copies the by-value job argument before returning.
        void *args[] = {const_cast<void *>(payload), &base_time, &effective_offsets, &s.d_matches};
        CU_CALL(cuLaunchKernel, func, grid_blocks_, 1, 1, thread_per_block_, 1, 1,
                0, s.stream, args, nullptr);
    };

    if (pattern_.sha256) {
        // 1 padded block for RFC 9580 v6, 2 for LibrePGP v5 (e.g. Ed448/X448). The block
        // count is both the kernel-cache key and the runtime KernelJobArgs.n_blocks, and the
        // whole job is passed by value exactly like the SHA-1 c0/extra payload.
        const Sha256SearchJob job = build_sha256_search_block(packet);
        launch(job.n_blocks, &job);
    } else {
        const Sha1KeyPrecomp precomp = build_sha1_precomp(packet);
        launch(precomp.n_chunk, &precomp.c0);
    }

    // 3. Async D2H copy of match buffer into pinned host memory
    CU_CALL(cuMemcpyDtoHAsync, s.h_matches, s.d_matches, sizeof(MatchBuffer), s.stream);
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

    u32 n = std::min(s.h_matches->count, MAX_MATCHES);
    if (n > 0) {
        batch.matched_timestamps.reserve(n);
        for (u32 i = 0; i < n; i++) {
            u32 off = s.h_matches->offsets[i];
            if (off < s.total_offsets)
                batch.matched_timestamps.push_back(s.base_time - off);
        }
        // Sort descending (newest timestamp first) & deduplicate
        std::sort(batch.matched_timestamps.begin(), batch.matched_timestamps.end(), std::greater<u32>());
        batch.matched_timestamps.erase(
            std::unique(batch.matched_timestamps.begin(), batch.matched_timestamps.end()),
            batch.matched_timestamps.end());
    }
    return batch;
}
