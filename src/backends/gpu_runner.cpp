// Multi-backend registry with runtime plugin hot-loading.
//
// The host binary links only libgcrypt, pthread and the platform loader (libdl on POSIX, nothing
// extra on Windows) and embeds the portable `cpu` backend as the guaranteed fallback. GPU
// backends are independent shared modules (backends/libgpg_backend_<name>.{dylib,so} on POSIX,
// backends/gpg_backend_<name>.dll on Windows) discovered at run time in
// $GPG_FILTER_BACKEND_DIR, <exe_dir>/backends and ./backends, then loaded with a private dynamic
// loader handle and queried for the versioned `gpg_filter_backend_v1()` symbol.
//
// A plugin whose driver is absent (libcuda.so.1, libvulkan.so.1, ...) fails to
// load on that host; the failure is recorded per backend name and the host keeps running with
// the remaining backends. STATIC_BACKENDS=1 instead links the modules into the binary (ENABLE_*).
//
// This file also holds the shared runner utilities (prepare_search_job,
// collect_matched_timestamps). Plugin modules compile it with -DGPG_FILTER_NO_REGISTRY=1 so they
// only get those helpers and never resolve a backend through the host registry.

#include "gpu_runner.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef GPG_FILTER_NO_REGISTRY
#include <set>

#include "platform_compat.hpp"

namespace {

struct BackendEntry {
    std::string name;
    std::vector<GpuDeviceInfo> (*list)();
    std::unique_ptr<GpuDeviceRunner> (*create)(int, u32, u32, const CompiledPattern &);
};

// Probe order per platform: the OS-native GPU first, then the other GPU backends, cpu last.
int backend_rank(const std::string &name) {
    static const std::vector<std::string> order = [] {
#if defined(__APPLE__)
        return std::vector<std::string>{"metal", "cuda", "vulkan"};
#else
        return std::vector<std::string>{"cuda", "metal", "vulkan"};
#endif
    }();
    for (size_t i = 0; i < order.size(); i++)
        if (name == order[i])
            return static_cast<int>(i);
    return name == "cpu" ? static_cast<int>(order.size()) : static_cast<int>(order.size()) + 1;
}

std::vector<BackendEntry> g_entries;
std::vector<std::string> g_diagnostics;
// Dynamic library handles are process-lifetime: releasing a module while a runner created by it is
// still alive would unmap its vtable. They are intentionally never closed (reload_gpu_backends()
// only re-registers; the OS reclaims the mappings at exit).
std::vector<void *> g_module_handles;
bool g_loaded = false;

std::vector<std::string> backend_search_dirs_impl() {
    std::vector<std::string> dirs;
    const char *env = std::getenv("GPG_FILTER_BACKEND_DIR");
    if (env && *env)
        dirs.emplace_back(env);
    try {
        const std::string exe_dir = platform_compat::executable_dir();
        if (!exe_dir.empty())
            dirs.push_back(platform_compat::join_path(exe_dir, "backends"));
    } catch (const std::exception &) {
        // A binary whose own path cannot be resolved still probes $GPG_FILTER_BACKEND_DIR and
        // ./backends; plugin discovery is optional by design.
    }
    dirs.emplace_back("backends");
    // Preserve order and drop duplicates. Paths are canonicalized first so `<exe_dir>/backends`
    // and `./backends` (the usual case when running from the source tree) load each plugin once.
    std::vector<std::string> unique;
    std::set<std::string> seen;
    for (auto &dir : dirs) {
        const std::string canonical = platform_compat::canonical_path(dir);
        if (seen.insert(canonical).second)
            unique.push_back(canonical);
    }
    return unique;
}

// Plugin file name: libgpg_backend_<name>.{so,dylib} on POSIX, gpg_backend_<name>.dll on Windows.
bool parse_plugin_name(const std::string &file, std::string &name) {
    const std::string prefix =
            std::string(platform_compat::dynamic_library_prefix()) + "gpg_backend_";
    const std::string suffix = platform_compat::dynamic_library_suffix();
    if (file.size() <= prefix.size() + suffix.size())
        return false;
    if (file.compare(0, prefix.size(), prefix) != 0)
        return false;
    if (file.compare(file.size() - suffix.size(), suffix.size(), suffix) != 0)
        return false;
    name = file.substr(prefix.size(), file.size() - prefix.size() - suffix.size());
    return !name.empty() && name.find('/') == std::string::npos &&
           name.find('\\') == std::string::npos;
}

std::vector<std::string> list_plugin_files(const std::string &dir) {
    std::vector<std::string> files;
    std::string name;
    for (const std::string &entry : platform_compat::directory_entries(dir)) {
        if (!parse_plugin_name(entry, name))
            continue;
        files.push_back(platform_compat::join_path(dir, entry));
    }
    std::sort(files.begin(), files.end());
    return files;
}

bool already_registered(const std::string &name) {
    for (const auto &entry : g_entries)
        if (entry.name == name)
            return true;
    return false;
}

void register_plugin(const std::string &path) {
    platform_compat::DynamicLibrary library;
    try {
        library.open(path);
    } catch (const std::exception &e) {
        g_diagnostics.push_back("plugin " + path + " not loaded (" + e.what() + ")");
        return;
    }

    void *symbol = nullptr;
    try {
        symbol = library.symbol("gpg_filter_backend_v1");
    } catch (const std::exception &e) {
        g_diagnostics.push_back("plugin " + path + " has no gpg_filter_backend_v1 symbol (" +
                                e.what() + ")");
        return;
    }
    auto *entry_point =
            reinterpret_cast<const GpuBackendPluginV1 *(*)()>(symbol);
    const GpuBackendPluginV1 *abi = entry_point();
    if (!abi) {
        g_diagnostics.push_back("plugin " + path + " returned a null backend descriptor");
        return;
    }
    if (abi->abi_version != GPG_FILTER_PLUGIN_ABI_VERSION) {
        g_diagnostics.push_back("plugin " + path + " has stale ABI version " +
                                std::to_string(abi->abi_version) + " (expected " +
                                std::to_string(GPG_FILTER_PLUGIN_ABI_VERSION) + ")");
        return;
    }
    if (!abi->name || !*abi->name || !abi->list_devices || !abi->create_runner) {
        g_diagnostics.push_back("plugin " + path + " has an incomplete backend descriptor");
        return;
    }
    const std::string name = abi->name;
    if (already_registered(name)) {
        g_diagnostics.push_back("plugin " + path + " duplicates backend '" + name +
                                "' (kept the first registration)");
        return;
    }
    g_module_handles.push_back(library.release());
    g_entries.push_back(BackendEntry{name, abi->list_devices, abi->create_runner});
}

void register_static(const GpuBackendPluginV1 &plugin) {
    g_entries.push_back(BackendEntry{plugin.name, plugin.list_devices, plugin.create_runner});
}

void ensure_loaded() {
    if (g_loaded)
        return;
    g_loaded = true;
    g_entries.clear();
    g_diagnostics.clear();

    // The built-in CPU fallback is registered first so a hot-loaded "cpu" plugin cannot shadow it.
    register_static(gpg_filter_plugin_cpu());

    // STATIC_BACKENDS=1 single-binary builds: the modules are linked in, no dlopen.
#if defined(ENABLE_CUDA) && ENABLE_CUDA
    register_static(gpg_filter_plugin_cuda());
#endif
#if defined(ENABLE_METAL) && ENABLE_METAL
    register_static(gpg_filter_plugin_metal());
#endif
#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
    register_static(gpg_filter_plugin_vulkan());
#endif

    for (const std::string &dir : backend_search_dirs_impl()) {
        // A missing directory is normal (thin installs, source trees, CI).
        for (const std::string &path : list_plugin_files(dir))
            register_plugin(path);
    }

    std::stable_sort(g_entries.begin(), g_entries.end(),
                     [](const BackendEntry &a, const BackendEntry &b) {
                         return backend_rank(a.name) < backend_rank(b.name);
                     });
}

const BackendEntry *find_backend(const std::string &name) {
    for (const auto &entry : g_entries)
        if (name == entry.name)
            return &entry;
    return nullptr;
}

std::string join_names() {
    std::string out;
    for (const auto &entry : g_entries) {
        if (!out.empty())
            out += ", ";
        out += entry.name;
    }
    return out.empty() ? "none" : out;
}

std::string with_diagnostics(const std::string &message) {
    if (g_diagnostics.empty())
        return message;
    std::string out = message + "\n";
    for (const auto &diag : g_diagnostics)
        out += "  backend plugin: " + diag + "\n";
    if (!out.empty() && out.back() == '\n')
        out.pop_back();
    return out;
}

std::runtime_error unavailable_error(const std::string &backend) {
    return std::runtime_error(with_diagnostics("backend '" + backend +
                                               "' is not available (available: " + join_names() +
                                               ")"));
}

const BackendEntry &require_backend(const std::string &backend) {
    ensure_loaded();
    const BackendEntry *entry = find_backend(backend);
    if (!entry)
        throw unavailable_error(backend);
    return *entry;
}

} // namespace

#endif // GPG_FILTER_NO_REGISTRY

// ---- Shared runner utilities ----------------------------------------------------------------

PreparedSearchJob prepare_search_job(const GPGKey &key, const CompiledPattern &pattern,
                                     u32 base_time, u32 time_offset) {
    if (time_offset == 0)
        throw std::runtime_error("time_offset must be >= 1");

    PreparedSearchJob job;
    job.sha256 = pattern.sha256;
    job.base_time = base_time;
    // Prevent timestamp underflow below the UNIX epoch (1970).
    job.total_offsets = std::min(time_offset, base_time);
    if (job.total_offsets == 0)
        job.total_offsets = 1;

    // v4 preimages are 0x99-tagged (SHA-1); v5 (LibrePGP, 0x9A) and v6 (RFC 9580, 0x9B) are
    // SHA-256. Mismatches would silently hash with the wrong algorithm.
    const std::vector<uint8_t> packet = key.load_fpr_hash_packet();
    if (packet.empty())
        throw std::runtime_error("key has no fingerprint hash preimage packet");
    const bool sha256_packet = packet[0] == 0x9A || packet[0] == 0x9B;
    if (sha256_packet != pattern.sha256)
        throw std::runtime_error("key preimage hash algorithm does not match the compiled pattern");

    if (pattern.sha256) {
        job.sha256_job = build_sha256_search_block(packet);
        job.n_chunk = job.sha256_job.n_blocks;
    } else {
        job.sha1 = build_sha1_precomp(packet);
        job.n_chunk = job.sha1.n_chunk;
    }
    return job;
}

PreparedSearchJob prepare_raw_sha256_job(const std::vector<uint8_t> &packet,
                                         const CompiledPattern &pattern,
                                         u32 base_time, u32 time_offset) {
    if (time_offset == 0)
        throw std::runtime_error("time_offset must be >= 1");
    if (!pattern.sha256)
        throw std::runtime_error("prepare_raw_sha256_job requires a SHA-256 pattern");
    if (packet.empty())
        throw std::runtime_error("raw SHA-256 job packet must not be empty");

    PreparedSearchJob job;
    job.sha256 = true;
    job.base_time = base_time;
    if (pattern.ssh_rsa_mode) {
        // e = base_time - 2 * off; keep e >= 3 so 4-byte odd exponent never wraps below 3.
        const u32 max_off = base_time >= 3u ? ((base_time - 1u) / 2u) : 1u;
        job.total_offsets = std::max<u32>(1u, std::min(time_offset, max_off));
    } else {
        job.total_offsets = std::max<u32>(1u, std::min(time_offset, base_time));
    }
    job.sha256_job = build_sha256_search_block(packet, pattern.ssh_rsa_mode);
    job.n_chunk = job.sha256_job.n_blocks;
    return job;
}

std::vector<u32> collect_matched_timestamps(const std::vector<u32> &offsets, u32 base_time,
                                            u32 total_offsets) {
    std::vector<u32> timestamps;
    timestamps.reserve(offsets.size());
    for (u32 off : offsets) {
        if (off < total_offsets)
            timestamps.push_back(base_time - off);
    }
    // Sort descending (newest timestamp first) & deduplicate.
    std::sort(timestamps.begin(), timestamps.end(), std::greater<u32>());
    timestamps.erase(std::unique(timestamps.begin(), timestamps.end()), timestamps.end());
    return timestamps;
}

std::vector<u32> collect_matched_timestamps(const GpuMatchBuffer &mb, u32 base_time,
                                            u32 total_offsets) {
    const u32 n = std::min(mb.count, GPU_MAX_MATCHES);
    return collect_matched_timestamps(std::vector<u32>(mb.offsets, mb.offsets + n), base_time,
                                      total_offsets);
}

std::vector<u32> collect_matched_offsets(const std::vector<u32> &offsets, u32 total_offsets) {
    std::vector<u32> out;
    out.reserve(offsets.size());
    for (u32 off : offsets) {
        if (off < total_offsets)
            out.push_back(off);
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

std::vector<u32> collect_matched_offsets(const GpuMatchBuffer &mb, u32 total_offsets) {
    const u32 n = std::min(mb.count, GPU_MAX_MATCHES);
    return collect_matched_offsets(std::vector<u32>(mb.offsets, mb.offsets + n), total_offsets);
}

#ifndef GPG_FILTER_NO_REGISTRY
// ---- Runtime registry -----------------------------------------------------------------------

std::vector<std::string> available_gpu_backends() {
    ensure_loaded();
    std::vector<std::string> out;
    out.reserve(g_entries.size());
    for (const auto &entry : g_entries)
        out.emplace_back(entry.name);
    return out;
}

std::string resolve_gpu_backend(const std::string &requested) {
    const std::string want = requested.empty() ? "auto" : requested;
    if (want != "auto") {
        const BackendEntry &entry = require_backend(want);
        if (entry.list().empty())
            throw std::runtime_error(with_diagnostics("backend '" + want +
                                                      "' is available but has no usable devices "
                                                      "on this machine"));
        return want;
    }

    // auto: first available backend with >= 1 usable device. CPU is built into every binary and
    // always exposes one virtual device, so this always terminates. A backend whose probe throws
    // (e.g. CUDA present but `cuInit` denied by the driver) is recorded and skipped so it cannot
    // abort the whole fallback chain.
    ensure_loaded();
    for (const auto &entry : g_entries) {
        try {
            if (!entry.list().empty())
                return entry.name;
        } catch (const std::exception &e) {
            g_diagnostics.push_back("backend '" + entry.name + "' probe failed: " + e.what());
        }
    }
    throw std::runtime_error("no usable backend found (available: " + join_names() + ")");
}

std::vector<GpuDeviceInfo> list_gpu_devices(const std::string &backend) {
    if (backend.empty() || backend == "all") {
        ensure_loaded();
        std::vector<GpuDeviceInfo> all;
        for (const auto &entry : g_entries) {
            try {
                std::vector<GpuDeviceInfo> devs = entry.list();
                all.insert(all.end(), devs.begin(), devs.end());
            } catch (const std::exception &e) {
                g_diagnostics.push_back("backend '" + entry.name + "' probe failed: " + e.what());
            }
        }
        return all;
    }
    return require_backend(backend).list();
}

std::unique_ptr<GpuDeviceRunner> create_gpu_runner(const std::string &backend, int device_ordinal,
                                                   u32 time_offset, u32 thread_per_block,
                                                   const CompiledPattern &pattern) {
    const BackendEntry &entry = require_backend(backend);
    return entry.create(device_ordinal, time_offset, thread_per_block, pattern);
}

std::vector<std::string> backend_search_dirs() {
    return backend_search_dirs_impl();
}

std::vector<std::string> backend_load_diagnostics() {
    ensure_loaded();
    return g_diagnostics;
}

void reload_gpu_backends() {
    g_loaded = false;
    ensure_loaded();
}

#endif // GPG_FILTER_NO_REGISTRY
