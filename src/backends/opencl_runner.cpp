// OpenCL backend: cross-vendor GPU/accelerator support through the OpenCL 1.2 C API only.
// Programs are JIT-compiled at run time (clCreateProgramWithSource + clBuildProgram), so no
// offline shader compiler, no .cl file and no SDK headers beyond CL/cl.h are needed. Each
// pipeline slot owns a command queue, an in-order queue that serializes host writes, the kernel
// dispatch and the match read-back; submit_async() returns immediately and collect_slot()
// finishes the queue.

#define CL_TARGET_OPENCL_VERSION 120

#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif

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

#include "error_check.hpp"
#include "gpg_helper.hpp"
#include "gpu_runner.hpp"
#include "pattern_compiler.hpp"
#include "sha1_precomp.hpp"

namespace {

struct ClDeviceRef {
    cl_platform_id platform = nullptr;
    cl_device_id device = nullptr;
};

// Buffer 1 layout, must match struct MatchBuffer in the generated OpenCL source.
static_assert(sizeof(Sha256SearchJob) == 4 + kMaxSha256Blocks * 16 * 4,
              "Sha256SearchJob must stay layout-identical to OpenCL KernelJobArgs");

const char *cl_error_name(cl_int err) {
    switch (err) {
    case CL_SUCCESS: return "CL_SUCCESS";
    case CL_DEVICE_NOT_FOUND: return "CL_DEVICE_NOT_FOUND";
    case CL_DEVICE_NOT_AVAILABLE: return "CL_DEVICE_NOT_AVAILABLE";
    case CL_COMPILER_NOT_AVAILABLE: return "CL_COMPILER_NOT_AVAILABLE";
    case CL_MEM_OBJECT_ALLOCATION_FAILURE: return "CL_MEM_OBJECT_ALLOCATION_FAILURE";
    case CL_OUT_OF_RESOURCES: return "CL_OUT_OF_RESOURCES";
    case CL_OUT_OF_HOST_MEMORY: return "CL_OUT_OF_HOST_MEMORY";
    case CL_BUILD_PROGRAM_FAILURE: return "CL_BUILD_PROGRAM_FAILURE";
    case CL_INVALID_VALUE: return "CL_INVALID_VALUE";
    case CL_INVALID_DEVICE: return "CL_INVALID_DEVICE";
    case CL_INVALID_CONTEXT: return "CL_INVALID_CONTEXT";
    case CL_INVALID_KERNEL: return "CL_INVALID_KERNEL";
    case CL_INVALID_MEM_OBJECT: return "CL_INVALID_MEM_OBJECT";
    case CL_INVALID_PLATFORM: return "CL_INVALID_PLATFORM";
    case CL_INVALID_WORK_GROUP_SIZE: return "CL_INVALID_WORK_GROUP_SIZE";
    case CL_INVALID_WORK_ITEM_SIZE: return "CL_INVALID_WORK_ITEM_SIZE";
    case CL_INVALID_COMMAND_QUEUE: return "CL_INVALID_COMMAND_QUEUE";
    case CL_INVALID_ARG_SIZE: return "CL_INVALID_ARG_SIZE";
    case CL_INVALID_ARG_INDEX: return "CL_INVALID_ARG_INDEX";
    default: return "CL_ERROR";
    }
}

void cl_check(const char *what, cl_int err) {
    if (err != CL_SUCCESS)
        throw std::runtime_error(std::string(what) + " failed: " + cl_error_name(err) + " (" +
                                 std::to_string(err) + ")");
}

std::string cl_info_string(cl_device_id dev, cl_device_info param) {
    size_t size = 0;
    if (clGetDeviceInfo(dev, param, 0, nullptr, &size) != CL_SUCCESS || size == 0)
        return {};
    std::string value(size, '\0');
    if (clGetDeviceInfo(dev, param, size, &value[0], nullptr) != CL_SUCCESS)
        return {};
    while (!value.empty() && value.back() == '\0')
        value.pop_back();
    // Some drivers pad CL_DEVICE_VERSION with a trailing space.
    while (!value.empty() && (value.back() == ' ' || value.back() == '\t'))
        value.pop_back();
    return value;
}

template <typename T>
T cl_info_scalar(cl_device_id dev, cl_device_info param, T fallback = T{}) {
    T value{};
    if (clGetDeviceInfo(dev, param, sizeof(T), &value, nullptr) != CL_SUCCESS)
        return fallback;
    return value;
}

std::vector<ClDeviceRef> enumerate_cl_devices(cl_device_type type) {
    std::vector<ClDeviceRef> out;
    cl_uint num_platforms = 0;
    if (clGetPlatformIDs(0, nullptr, &num_platforms) != CL_SUCCESS || num_platforms == 0)
        return out;
    std::vector<cl_platform_id> platforms(num_platforms);
    if (clGetPlatformIDs(num_platforms, platforms.data(), nullptr) != CL_SUCCESS)
        return out;

    for (cl_platform_id platform : platforms) {
        cl_uint num_devices = 0;
        // Not every platform has a GPU: CL_DEVICE_NOT_FOUND is expected and skipped.
        if (clGetDeviceIDs(platform, type, 0, nullptr, &num_devices) != CL_SUCCESS ||
            num_devices == 0)
            continue;
        std::vector<cl_device_id> devices(num_devices);
        if (clGetDeviceIDs(platform, type, num_devices, devices.data(), nullptr) != CL_SUCCESS)
            continue;
        for (cl_device_id device : devices)
            out.push_back({platform, device});
    }
    return out;
}

// All GPU devices across platforms; if the machine exposes no OpenCL GPU at all, fall back to
// every OpenCL device (e.g. an OpenCL CPU runtime) so the backend stays usable.
std::vector<ClDeviceRef> enumerate_opencl_devices() {
    std::vector<ClDeviceRef> gpus = enumerate_cl_devices(CL_DEVICE_TYPE_GPU);
    if (!gpus.empty())
        return gpus;
    return enumerate_cl_devices(CL_DEVICE_TYPE_ALL);
}

std::string cl_device_detail(const ClDeviceRef &ref) {
    const std::string version = cl_info_string(ref.device, CL_DEVICE_VERSION);
    const cl_uint compute_units = cl_info_scalar<cl_uint>(ref.device, CL_DEVICE_MAX_COMPUTE_UNITS);
    const size_t max_wg = cl_info_scalar<size_t>(ref.device, CL_DEVICE_MAX_WORK_GROUP_SIZE);
    std::string detail = version.empty() ? "OpenCL" : version;
    detail += ", " + std::to_string(compute_units) + " CUs, " + std::to_string(max_wg) +
              " max work-items/group";
    char pname[256] = {};
    if (clGetPlatformInfo(ref.platform, CL_PLATFORM_NAME, sizeof(pname), pname, nullptr) ==
            CL_SUCCESS &&
        pname[0] != '\0') {
        detail += ", platform: ";
        detail += pname;
    }
    return detail;
}

// A compute-unit-saturating grid, bounded like the Metal backend so dispatch overhead stays low
// while every CU has enough work to chew on.
constexpr u32 kOpenClTargetBlocks = 4096u;

} // namespace

std::vector<GpuDeviceInfo> list_opencl_devices() {
    std::vector<GpuDeviceInfo> devs;
    const std::vector<ClDeviceRef> refs = enumerate_opencl_devices();
    devs.reserve(refs.size());
    for (size_t i = 0; i < refs.size(); i++) {
        GpuDeviceInfo info;
        info.ordinal = static_cast<int>(i);
        info.backend = "opencl";
        info.name = cl_info_string(refs[i].device, CL_DEVICE_NAME);
        if (info.name.empty())
            info.name = "OpenCL device #" + std::to_string(i);
        const cl_device_type type = cl_info_scalar<cl_device_type>(refs[i].device, CL_DEVICE_TYPE);
        info.is_gpu = (type & CL_DEVICE_TYPE_GPU) != 0;
        info.detail = cl_device_detail(refs[i]);
        devs.push_back(std::move(info));
    }
    return devs;
}

namespace {

class OpenClDeviceRunner final : public GpuDeviceRunner {
public:
    OpenClDeviceRunner(int device_ordinal, u32 time_offset, u32 thread_per_block,
                       const CompiledPattern &pattern);
    ~OpenClDeviceRunner() noexcept override;

    const GpuDeviceInfo &device_info() const override { return info_; }
    void ensure_kernel_compiled(u32 n_chunk) override;
    void submit_async(int slot, GPGKey &&key, u32 base_time) override;
    std::optional<CollectedBatch> collect_slot(int slot) override;
    bool slot_busy(int slot) const override { return slots_[slot].busy; }

private:
    struct CompiledKernel {
        cl_program program = nullptr;
        cl_kernel kernel = nullptr;
    };

    struct PipelineSlot {
        cl_command_queue queue = nullptr;
        cl_mem job_buf = nullptr;
        cl_mem out_buf = nullptr;
        // Host staging memory for CL_FALSE writes: must outlive the enqueue until clFinish().
        std::vector<uint8_t> host_job;
        GpuMatchBuffer host_matches{};
        std::optional<GPGKey> key;
        u32 base_time = 0;
        u32 total_offsets = 0;
        bool busy = false;
    };

    GpuDeviceInfo info_;
    u32 time_offset_;
    u32 thread_per_block_;
    u32 grid_blocks_;
    size_t job_bytes_;
    CompiledPattern pattern_;
    cl_device_id device_ = nullptr;
    cl_context context_ = nullptr;
    std::map<u32, CompiledKernel> kernel_cache_;
    PipelineSlot slots_[NUM_SLOTS];
    bool cleanup_done_ = false;

    void cleanup() noexcept;
    void reset_slot(PipelineSlot &s) noexcept;
};

OpenClDeviceRunner::OpenClDeviceRunner(int device_ordinal, u32 time_offset, u32 thread_per_block,
                                       const CompiledPattern &pattern)
    : time_offset_(time_offset),
      thread_per_block_(thread_per_block),
      grid_blocks_(1),
      job_bytes_(std::max(sizeof(Sha1KeyPrecomp), sizeof(Sha256SearchJob))),
      pattern_(pattern) {
    if (time_offset_ == 0)
        throw std::runtime_error("time_offset must be >= 1");
    if (thread_per_block_ == 0 || (thread_per_block_ % 32u) != 0 || thread_per_block_ > 1024u)
        throw std::runtime_error("thread_per_block must be a multiple of 32 in [32, 1024]");

    const std::vector<ClDeviceRef> refs = enumerate_opencl_devices();
    if (refs.empty())
        throw std::runtime_error("no usable OpenCL device on this machine");
    if (device_ordinal < 0 || static_cast<size_t>(device_ordinal) >= refs.size())
        throw std::runtime_error("OpenCL device ordinal " + std::to_string(device_ordinal) +
                                 " out of range (found " + std::to_string(refs.size()) + ")");

    const ClDeviceRef &ref = refs[static_cast<size_t>(device_ordinal)];
    device_ = ref.device;

    info_.ordinal = device_ordinal;
    info_.backend = "opencl";
    info_.name = cl_info_string(device_, CL_DEVICE_NAME);
    if (info_.name.empty())
        info_.name = "OpenCL device #" + std::to_string(device_ordinal);
    info_.is_gpu = (cl_info_scalar<cl_device_type>(device_, CL_DEVICE_TYPE) & CL_DEVICE_TYPE_GPU) != 0;
    info_.detail = cl_device_detail(ref);

    const size_t max_wg = cl_info_scalar<size_t>(device_, CL_DEVICE_MAX_WORK_GROUP_SIZE);
    if (max_wg > 0 && static_cast<size_t>(thread_per_block_) > max_wg)
        throw std::runtime_error("thread_per_block " + std::to_string(thread_per_block_) +
                                 " exceeds this OpenCL device's max work-group size " +
                                 std::to_string(max_wg));

    // 2-way ILP grid-stride loop: 64-bit math keeps time_offset = UINT32_MAX from overflowing.
    const uint64_t per_block = static_cast<uint64_t>(thread_per_block_) * 2ULL;
    const uint64_t max_needed_blocks =
        (static_cast<uint64_t>(time_offset_) + per_block - 1ULL) / per_block;
    grid_blocks_ = static_cast<u32>(std::max<uint64_t>(
        1ULL, std::min<uint64_t>(max_needed_blocks, static_cast<uint64_t>(kOpenClTargetBlocks))));

    try {
        cl_int err = CL_SUCCESS;
        context_ = clCreateContext(nullptr, 1, &device_, nullptr, nullptr, &err);
        if (!context_)
            cl_check("clCreateContext", err == CL_SUCCESS ? CL_INVALID_CONTEXT : err);

        for (int i = 0; i < NUM_SLOTS; i++) {
            PipelineSlot &s = slots_[i];
            s.queue = clCreateCommandQueue(context_, device_, 0, &err);
            cl_check("clCreateCommandQueue", err);
            s.job_buf = clCreateBuffer(context_, CL_MEM_READ_ONLY, job_bytes_, nullptr, &err);
            cl_check("clCreateBuffer(job)", err);
            s.out_buf =
                clCreateBuffer(context_, CL_MEM_READ_WRITE, sizeof(GpuMatchBuffer), nullptr, &err);
            cl_check("clCreateBuffer(matches)", err);
            s.host_job.assign(job_bytes_, 0);
        }
    } catch (...) {
        cleanup();
        throw;
    }
}

OpenClDeviceRunner::~OpenClDeviceRunner() noexcept {
    cleanup();
}

void OpenClDeviceRunner::reset_slot(PipelineSlot &s) noexcept {
    s.key.reset();
    s.base_time = 0;
    s.total_offsets = 0;
    s.busy = false;
}

void OpenClDeviceRunner::cleanup() noexcept {
    if (cleanup_done_)
        return;
    cleanup_done_ = true;
    for (auto &entry : kernel_cache_) {
        if (entry.second.kernel && clReleaseKernel(entry.second.kernel) != CL_SUCCESS)
            std::fprintf(stderr, "[WARN] clReleaseKernel failed\n");
        if (entry.second.program && clReleaseProgram(entry.second.program) != CL_SUCCESS)
            std::fprintf(stderr, "[WARN] clReleaseProgram failed\n");
    }
    kernel_cache_.clear();
    for (auto &s : slots_) {
        if (s.queue) {
            if (clFinish(s.queue) != CL_SUCCESS)
                std::fprintf(stderr, "[WARN] clFinish failed during cleanup\n");
            if (s.out_buf && clReleaseMemObject(s.out_buf) != CL_SUCCESS)
                std::fprintf(stderr, "[WARN] clReleaseMemObject(matches) failed\n");
            if (s.job_buf && clReleaseMemObject(s.job_buf) != CL_SUCCESS)
                std::fprintf(stderr, "[WARN] clReleaseMemObject(job) failed\n");
            if (clReleaseCommandQueue(s.queue) != CL_SUCCESS)
                std::fprintf(stderr, "[WARN] clReleaseCommandQueue failed\n");
        }
        s.out_buf = nullptr;
        s.job_buf = nullptr;
        s.queue = nullptr;
        reset_slot(s);
    }
    if (context_) {
        if (clReleaseContext(context_) != CL_SUCCESS)
            std::fprintf(stderr, "[WARN] clReleaseContext failed\n");
        context_ = nullptr;
    }
}

void OpenClDeviceRunner::ensure_kernel_compiled(u32 n_chunk) {
    if (kernel_cache_.find(n_chunk) != kernel_cache_.end())
        return;

    const std::string src = generate_fused_kernel(GpuBackendKind::OpenCl, n_chunk, pattern_);
    const char *source = src.c_str();
    size_t source_len = src.size();

    cl_int err = CL_SUCCESS;
    cl_program program = clCreateProgramWithSource(context_, 1, &source, &source_len, &err);
    if (!program) {
        cl_check("clCreateProgramWithSource", err == CL_SUCCESS ? CL_OUT_OF_HOST_MEMORY : err);
    }

    err = clBuildProgram(program, 1, &device_, "", nullptr, nullptr);
    if (err != CL_SUCCESS) {
        size_t log_size = 0;
        std::string log;
        if (clGetProgramBuildInfo(program, device_, CL_PROGRAM_BUILD_LOG, 0, nullptr,
                                  &log_size) == CL_SUCCESS &&
            log_size > 0) {
            log.assign(log_size, '\0');
            if (clGetProgramBuildInfo(program, device_, CL_PROGRAM_BUILD_LOG, log_size, &log[0],
                                      nullptr) != CL_SUCCESS)
                log.clear();
            while (!log.empty() && (log.back() == '\0' || log.back() == '\n'))
                log.pop_back();
        }
        clReleaseProgram(program);
        throw std::runtime_error("OpenCL kernel build failed on '" + info_.name + "' (" +
                                 cl_error_name(err) + "):\n" + log);
    }

    const char *kernel_name = pattern_.sha256 ? "sha256_vanity_fused" : "sha1_vanity_fused";
    cl_kernel kernel = clCreateKernel(program, kernel_name, &err);
    if (!kernel) {
        clReleaseProgram(program);
        throw std::runtime_error(std::string("OpenCL kernel function not found: ") + kernel_name +
                                 " (" + cl_error_name(err) + ")");
    }

    kernel_cache_.emplace(n_chunk, CompiledKernel{program, kernel});
    std::fprintf(stderr, "[opencl] JIT compiled %s (chunk=%u) for %s\n", kernel_name, n_chunk,
                 info_.name.c_str());
}

void OpenClDeviceRunner::submit_async(int slot, GPGKey &&key, u32 base_time) {
    DIE_ON_ERR(slot >= 0 && slot < NUM_SLOTS);
    PipelineSlot &s = slots_[slot];
    DIE_ON_ERR(!s.busy);

    // Shared host-side preparation: underflow guard, v4/v5/v6 tag validation, padded job bytes.
    const PreparedSearchJob job = prepare_search_job(key, pattern_, base_time, time_offset_);
    const u32 chunks = job.n_chunk;
    const size_t payload_bytes = job.payload_bytes();
    DIE_ON_ERR(payload_bytes <= job_bytes_);
    std::memset(s.host_job.data(), 0, job_bytes_);
    std::memcpy(s.host_job.data(), job.payload(), payload_bytes);

    ensure_kernel_compiled(chunks);
    const CompiledKernel &compiled = kernel_cache_.at(chunks);

    // Zero the match ring buffer count before the dispatch (host staging is reused).
    std::memset(&s.host_matches, 0, sizeof(s.host_matches));

    cl_int err = CL_SUCCESS;
    err = clEnqueueWriteBuffer(s.queue, s.job_buf, CL_FALSE, 0, payload_bytes, s.host_job.data(),
                               0, nullptr, nullptr);
    cl_check("clEnqueueWriteBuffer(job)", err);
    err = clEnqueueWriteBuffer(s.queue, s.out_buf, CL_FALSE, 0, sizeof(GpuMatchBuffer),
                               &s.host_matches, 0, nullptr, nullptr);
    cl_check("clEnqueueWriteBuffer(matches)", err);

    err = clSetKernelArg(compiled.kernel, 0, sizeof(cl_mem), &s.job_buf);
    cl_check("clSetKernelArg(job)", err);
    err = clSetKernelArg(compiled.kernel, 1, sizeof(u32), &base_time);
    cl_check("clSetKernelArg(base_time)", err);
    err = clSetKernelArg(compiled.kernel, 2, sizeof(u32), &job.total_offsets);
    cl_check("clSetKernelArg(total_offsets)", err);
    err = clSetKernelArg(compiled.kernel, 3, sizeof(cl_mem), &s.out_buf);
    cl_check("clSetKernelArg(matches)", err);

    const size_t global_size =
        static_cast<size_t>(grid_blocks_) * static_cast<size_t>(thread_per_block_);
    const size_t local_size = static_cast<size_t>(thread_per_block_);
    err = clEnqueueNDRangeKernel(s.queue, compiled.kernel, 1, nullptr, &global_size, &local_size,
                                 0, nullptr, nullptr);
    cl_check("clEnqueueNDRangeKernel", err);

    s.key.emplace(std::move(key));
    s.base_time = base_time;
    s.total_offsets = job.total_offsets;
    s.busy = true;
}

std::optional<OpenClDeviceRunner::CollectedBatch> OpenClDeviceRunner::collect_slot(int slot) {
    DIE_ON_ERR(slot >= 0 && slot < NUM_SLOTS);
    PipelineSlot &s = slots_[slot];
    if (!s.busy)
        return std::nullopt;

    cl_check("clFinish", clFinish(s.queue));
    cl_check("clEnqueueReadBuffer(matches)",
             clEnqueueReadBuffer(s.queue, s.out_buf, CL_TRUE, 0, sizeof(GpuMatchBuffer),
                                 &s.host_matches, 0, nullptr, nullptr));

    CollectedBatch batch{std::move(*s.key), {}, s.total_offsets};
    batch.matched_timestamps =
        collect_matched_timestamps(s.host_matches, s.base_time, s.total_offsets);

    reset_slot(s);
    return batch;
}

} // namespace

std::unique_ptr<GpuDeviceRunner> create_opencl_runner(int device_ordinal, u32 time_offset,
                                                      u32 thread_per_block,
                                                      const CompiledPattern &pattern) {
    return std::make_unique<OpenClDeviceRunner>(device_ordinal, time_offset, thread_per_block,
                                                pattern);
}

const GpuBackendPluginV1 &gpg_filter_plugin_opencl() {
    static const GpuBackendPluginV1 plugin{GPG_FILTER_PLUGIN_ABI_VERSION, "opencl",
                                           &list_opencl_devices, &create_opencl_runner};
    return plugin;
}

#if defined(GPG_FILTER_PLUGIN) && GPG_FILTER_PLUGIN
extern "C" GPG_FILTER_PLUGIN_EXPORT const GpuBackendPluginV1 *gpg_filter_backend_v1() {
    return &gpg_filter_plugin_opencl();
}
#endif
