#ifndef GPG_FILTER_GPU_RUNNER_HPP_
#define GPG_FILTER_GPU_RUNNER_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "gpg_helper.hpp"
#include "pattern_compiler.hpp"
#include "sha1_precomp.hpp"

using u32 = std::uint32_t;

// Backends compiled directly into the binary instead of being hot-loaded (STATIC_BACKENDS=1).
// ENABLE_CPU is always defined: the portable CPU runner needs no SDK and is the last resort.
#ifndef ENABLE_CPU
#define ENABLE_CPU 1
#endif

// Compile-time pipeline slot count per device (1 = single-stream default, 2 = dual-stream overlap).
#ifndef GPG_PIPELINE_SLOTS
#define GPG_PIPELINE_SLOTS 1
#endif
static_assert(GPG_PIPELINE_SLOTS >= 1 && GPG_PIPELINE_SLOTS <= 2,
              "GPG_PIPELINE_SLOTS must be 1 or 2");

// Backend-agnostic description of one detected device.
struct GpuDeviceInfo {
    int ordinal = 0;
    std::string backend; // "cuda", "metal", "vulkan", or "cpu"
    std::string name;
    std::string detail;  // e.g. "CC 8.6, 68 SMs, target sm_86" or "12 hardware threads, GF(2)+SWAR"
    bool is_gpu = true;  // false for the host-CPU fallback device
};

// Match ring buffer, layout-identical to the on-device MatchBuffer of every kernel dialect
// (4 + 64 * 4 bytes): `atomicAdd(&count, 1)` then `offsets[slot] = off` for slot < 64.
constexpr u32 GPU_MAX_MATCHES = 64u;

struct GpuMatchBuffer {
    u32 count = 0;
    u32 offsets[GPU_MAX_MATCHES] = {};
};

static_assert(offsetof(GpuMatchBuffer, offsets) == 4 &&
                  sizeof(GpuMatchBuffer) == 4 + GPU_MAX_MATCHES * 4,
              "GpuMatchBuffer must stay layout-identical to the emitted device MatchBuffer");

struct PreparedSearchJob;

// Per-device asynchronous fingerprint search and pattern matching (NUM_SLOTS = 1 or 2).
// Fingerprint words remain in registers until a match is found.
class GpuDeviceRunner {
public:
    static constexpr u32 MAX_MATCHES = GPU_MAX_MATCHES;
    static constexpr int NUM_SLOTS = GPG_PIPELINE_SLOTS;

    struct CollectedBatch {
        GPGKey key;
        std::vector<u32> matched_timestamps;
        u32 tested_count = 0;
    };

    // Result of a raw PreparedSearchJob submission (e.g. OpenSSH RSA exponent search).
    // `matched_offsets` contains raw kernel offsets in [0, total_offsets), sorted ascending.
    struct CollectedJobBatch {
        std::vector<u32> matched_offsets;
        u32 base_time = 0;
        u32 tested_count = 0;
    };

    virtual ~GpuDeviceRunner() noexcept = default;

    virtual const GpuDeviceInfo &device_info() const = 0;

    // Pre-compiles the hash kernel for the pattern's fingerprint format and chunk count.
    // The CPU backend has no kernel to build and treats this as a validation-only call.
    virtual void ensure_kernel_compiled(u32 n_chunk) = 0;

    // Submits a key to pipeline slot `slot` (0 or 1) asynchronously.
    // The caller must collect any previously busy slot before re-submitting to it.
    virtual void submit_async(int slot, GPGKey &&key, u32 base_time) = 0;

    // Waits for pipeline slot `slot` to finish and returns the key + all matched timestamps.
    virtual std::optional<CollectedBatch> collect_slot(int slot) = 0;

    // Submits a pre-built PreparedSearchJob (e.g. OpenSSH RSA preimage) to `slot` asynchronously.
    virtual void submit_async_job(int slot, const PreparedSearchJob &job) = 0;

    // Waits for a job submitted via submit_async_job() and returns raw matched offsets.
    virtual std::optional<CollectedJobBatch> collect_job_slot(int slot) = 0;

    virtual bool slot_busy(int slot) const = 0;
};

// ---- Shared runner utilities (used by every backend: cuda, metal, vulkan, cpu) ---

// Hash inputs for one key over one candidate timestamp window, built identically on the host for
// every backend. `payload()` points at the on-device job struct (`c0` + `extra[]` for SHA-1, or
// the padded Sha256SearchJob) and `payload_bytes()` is the exact prefix the driver must copy.
struct PreparedSearchJob {
    bool sha256 = false;
    u32 base_time = 0;
    u32 total_offsets = 0; // effective window: min(time_offset, base_time), never 0
    u32 n_chunk = 0;       // SHA-1 chunks, or padded SHA-256 blocks (1..kMaxSha256Blocks)
    Sha1KeyPrecomp sha1{};        // valid when !sha256 (c0 + extra[0 .. n_chunk-2])
    Sha256SearchJob sha256_job{}; // valid when sha256

    const void *payload() const noexcept {
        return sha256 ? static_cast<const void *>(&sha256_job)
                      : static_cast<const void *>(&sha1.c0);
    }
    size_t payload_bytes() const noexcept {
        if (sha256)
            return sizeof(Sha256SearchJob);
        return sizeof(Sha1Chunk0Precomp) + (n_chunk - 1) * sizeof(Sha1ExtraChunk);
    }
};

// Builds the hash job for `key`: validates time_offset, clamps the window to base_time (UNIX epoch
// underflow guard) and rejects a key whose preimage hash algorithm disagrees with the pattern.
PreparedSearchJob prepare_search_job(const GPGKey &key, const CompiledPattern &pattern,
                                     u32 base_time, u32 time_offset);

// Builds a raw SHA-256 search job from an arbitrary preimage packet (e.g. OpenSSH RSA wire blob).
PreparedSearchJob prepare_raw_sha256_job(const std::vector<uint8_t> &packet,
                                         const CompiledPattern &pattern,
                                         u32 base_time, u32 time_offset);

// Converts a device match ring buffer into matched timestamps: filters offsets outside the
// searched window, subtracts them from base_time, sorts descending (newest first) and dedups.
std::vector<u32> collect_matched_timestamps(const GpuMatchBuffer &mb, u32 base_time,
                                            u32 total_offsets);

// Same conversion for host-side backends (cpu), whose match list is not capped by the 64-entry
// device ring buffer.
std::vector<u32> collect_matched_timestamps(const std::vector<u32> &offsets, u32 base_time,
                                            u32 total_offsets);

// Filters raw matched offsets (< total_offsets), sorts ascending, and deduplicates.
std::vector<u32> collect_matched_offsets(const GpuMatchBuffer &mb, u32 total_offsets);
std::vector<u32> collect_matched_offsets(const std::vector<u32> &offsets, u32 total_offsets);

// ---- Plugin ABI -----------------------------------------------------------------------------
// Every backend module exports `gpg_filter_backend_v1()` (C linkage). The struct is consumed by
// the same C++17 standard library toolchain that built the host, so abi_version guards stale
// plugin binaries rather than promising a stable cross-language ABI.
#define GPG_FILTER_PLUGIN_ABI_VERSION (22u + static_cast<uint32_t>(GPG_PIPELINE_SLOTS))

// Windows plugins must export the entry point explicitly; POSIX modules rely on default
// visibility (CMake does not build with -fvisibility=hidden).
#if defined(_WIN32) && defined(GPG_FILTER_PLUGIN) && GPG_FILTER_PLUGIN
#  define GPG_FILTER_PLUGIN_EXPORT __declspec(dllexport)
#else
#  define GPG_FILTER_PLUGIN_EXPORT
#endif

struct GpuBackendPluginV1 {
    uint32_t abi_version; // must equal GPG_FILTER_PLUGIN_ABI_VERSION
    const char *name;     // "cuda" | "metal" | "vulkan" | "cpu"
    std::vector<GpuDeviceInfo> (*list_devices)();
    std::unique_ptr<GpuDeviceRunner> (*create_runner)(int device_ordinal, u32 time_offset,
                                                      u32 thread_per_block,
                                                      const CompiledPattern &pattern);
};

extern "C" GPG_FILTER_PLUGIN_EXPORT const GpuBackendPluginV1 *gpg_filter_backend_v1();

// Backend implementations (each file defines exactly one). STATIC_BACKENDS=1 registrations go
// through these instead of dlopen(); the plugin entry points return the same struct.
const GpuBackendPluginV1 &gpg_filter_plugin_cuda();
const GpuBackendPluginV1 &gpg_filter_plugin_metal();
const GpuBackendPluginV1 &gpg_filter_plugin_vulkan();
const GpuBackendPluginV1 &gpg_filter_plugin_cpu();

// Per-backend factories: each backend module defines its own pair, the plugin descriptor and the
// STATIC_BACKENDS=1 registry point at them. The test suite also calls the cpu pair directly.
std::vector<GpuDeviceInfo> list_cuda_devices();
std::unique_ptr<GpuDeviceRunner> create_cuda_runner(int device_ordinal, u32 time_offset,
                                                    u32 thread_per_block,
                                                    const CompiledPattern &pattern);
std::vector<GpuDeviceInfo> list_metal_devices();
std::unique_ptr<GpuDeviceRunner> create_metal_runner(int device_ordinal, u32 time_offset,
                                                     u32 thread_per_block,
                                                     const CompiledPattern &pattern);
std::vector<GpuDeviceInfo> list_vulkan_devices();
std::unique_ptr<GpuDeviceRunner> create_vulkan_runner(int device_ordinal, u32 time_offset,
                                                      u32 thread_per_block,
                                                      const CompiledPattern &pattern);
std::vector<GpuDeviceInfo> list_cpu_devices();
std::unique_ptr<GpuDeviceRunner> create_cpu_runner(int device_ordinal, u32 time_offset,
                                                   u32 thread_per_block,
                                                   const CompiledPattern &pattern);

// ---- Runtime registry -----------------------------------------------------------------------
// Native GPU, then the remaining GPU probe order (metal -> cuda -> vulkan on macOS,
// cuda -> metal -> vulkan elsewhere), hot-loaded plugins in that order, and the built-in cpu
// backend last.
std::vector<std::string> available_gpu_backends();

// Resolves "auto" to the first available backend with >= 1 usable device (CPU always wins last).
// An explicit backend must be available and expose >= 1 device, otherwise this throws.
std::string resolve_gpu_backend(const std::string &requested);

// Lists devices of one backend, or of every available backend when backend == "all".
std::vector<GpuDeviceInfo> list_gpu_devices(const std::string &backend = "all");

// Creates the runner for one device ordinal of `backend` (must be a resolved concrete name).
std::unique_ptr<GpuDeviceRunner> create_gpu_runner(const std::string &backend,
                                                   int device_ordinal,
                                                   u32 time_offset,
                                                   u32 thread_per_block,
                                                   const CompiledPattern &pattern);

// Directories scanned for hot-loadable plugins, in probe order:
//   $GPG_FILTER_BACKEND_DIR (if non-empty), <exe_dir>/backends, ./backends.
// Plugin file names are libgpg_backend_<name>.so/.dylib on POSIX and gpg_backend_<name>.dll on
// Windows.
std::vector<std::string> backend_search_dirs();

// One line per plugin that could not be registered (dlopen() error, missing/stale ABI, ...).
// `auto` silently skips such plugins; --device-info and explicit --backend explain them.
std::vector<std::string> backend_load_diagnostics();

// Re-scans the plugin directories (e.g. after GPG_FILTER_BACKEND_DIR changes in a long-lived
// process or in tests). Successful loads are cached per path; failures are retried.
void reload_gpu_backends();

// Kernel dialect used when --backend=auto needs to emit or describe a kernel: Metal on macOS,
// CUDA on Linux/Windows (the historical default; execution still resolves via the registry).
// CPU has no kernel dialect.
inline const char *platform_default_gpu_backend() {
#if defined(__APPLE__)
    return "metal";
#else
    return "cuda";
#endif
}

#endif
