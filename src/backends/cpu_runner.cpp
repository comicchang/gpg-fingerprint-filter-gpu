// Portable CPU backend: no SDK, no driver, no GPU. It evaluates the same precomputed GF(2)
// SHA-1 schedule (Sha1KeyPrecomp) or padded SHA-256 search blocks (Sha256SearchJob) as the GPU
// kernels, then runs the shared SWAR matcher (CompiledPattern::matches_cpu). Every submission is
// fanned out over a small std::thread stripe pool, so main.cpp's dual-slot pipeline needs no
// CPU-specific code path.

#include "gpu_runner.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "pattern_compiler.hpp"
#include "sha1_precomp.hpp"

namespace {

// ---- Minimal portable SHA-256 (only the per-candidate block compression is needed) --------

inline std::uint32_t rotr32(std::uint32_t x, std::uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

inline std::uint32_t sha256_ch(std::uint32_t x, std::uint32_t y, std::uint32_t z) {
    return z ^ (x & (y ^ z));
}

inline std::uint32_t sha256_maj(std::uint32_t x, std::uint32_t y, std::uint32_t z) {
    return (x & y) | (x & z) | (y & z);
}

inline std::uint32_t big_sigma0(std::uint32_t x) {
    return rotr32(x, 2) ^ rotr32(x, 13) ^ rotr32(x, 22);
}

inline std::uint32_t big_sigma1(std::uint32_t x) {
    return rotr32(x, 6) ^ rotr32(x, 11) ^ rotr32(x, 25);
}

inline std::uint32_t small_sigma0(std::uint32_t x) {
    return rotr32(x, 7) ^ rotr32(x, 18) ^ (x >> 3);
}

inline std::uint32_t small_sigma1(std::uint32_t x) {
    return rotr32(x, 17) ^ rotr32(x, 19) ^ (x >> 10);
}

constexpr std::uint32_t kSha256K[64] = {
    0x428A2F98u, 0x71374491u, 0xB5C0FBCFu, 0xE9B5DBA5u, 0x3956C25Bu, 0x59F111F1u, 0x923F82A4u,
    0xAB1C5ED5u, 0xD807AA98u, 0x12835B01u, 0x243185BEu, 0x550C7DC3u, 0x72BE5D74u, 0x80DEB1FEu,
    0x9BDC06A7u, 0xC19BF174u, 0xE49B69C1u, 0xEFBE4786u, 0x0FC19DC6u, 0x240CA1CCu, 0x2DE92C6Fu,
    0x4A7484AAu, 0x5CB0A9DCu, 0x76F988DAu, 0x983E5152u, 0xA831C66Du, 0xB00327C8u, 0xBF597FC7u,
    0xC6E00BF3u, 0xD5A79147u, 0x06CA6351u, 0x14292967u, 0x27B70A85u, 0x2E1B2138u, 0x4D2C6DFCu,
    0x53380D13u, 0x650A7354u, 0x766A0ABBu, 0x81C2C92Eu, 0x92722C85u, 0xA2BFE8A1u, 0xA81A664Bu,
    0xC24B8B70u, 0xC76C51A3u, 0xD192E819u, 0xD6990624u, 0xF40E3585u, 0x106AA070u, 0x19A4C116u,
    0x1E376C08u, 0x2748774Cu, 0x34B0BCB5u, 0x391C0CB3u, 0x4ED8AA4Au, 0x5B9CCA4Fu, 0x682E6FF3u,
    0x748F82EEu, 0x78A5636Fu, 0x84C87814u, 0x8CC70208u, 0x90BEFFFAu, 0xA4506CEBu, 0xBEF9A3F7u,
    0xC67178F2u,
};

// Same 16-word rolling schedule and feed-forward as the generated kernels.
void sha256_compress(std::uint32_t st[8], std::uint32_t w[16]) {
    std::uint32_t a = st[0], b = st[1], c = st[2], d = st[3];
    std::uint32_t e = st[4], f = st[5], g = st[6], h = st[7];
    for (int i = 0; i < 64; i++) {
        std::uint32_t wi;
        if (i < 16) {
            wi = w[i];
        } else {
            wi = w[(i - 16) & 15] + small_sigma1(w[(i - 2) & 15]) + w[(i - 7) & 15] +
                 small_sigma0(w[(i - 15) & 15]);
            w[i & 15] = wi;
        }
        const std::uint32_t t1 = h + big_sigma1(e) + sha256_ch(e, f, g) + kSha256K[i] + wi;
        const std::uint32_t t2 = big_sigma0(a) + sha256_maj(a, b, c);
        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    st[0] += a;
    st[1] += b;
    st[2] += c;
    st[3] += d;
    st[4] += e;
    st[5] += f;
    st[6] += g;
    st[7] += h;
}

// Final 8 fingerprint words for one candidate timestamp (1 or 2 padded blocks).
void sha256_fingerprint_words(const Sha256SearchJob &job, std::uint32_t ts,
                              std::uint32_t out[8]) {
    std::uint32_t st[8] = {0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
                           0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u};
    std::uint32_t w[16];
    for (int i = 0; i < 16; i++)
        w[i] = job.w[0][i];
    w[1] |= (ts >> 16);
    w[2] |= (ts << 16);
    sha256_compress(st, w);
    if (job.n_blocks > 1u) {
        for (int i = 0; i < 16; i++)
            w[i] = job.w[1][i];
        sha256_compress(st, w);
    }
    for (uint32_t b = 2; b < job.n_blocks; b++) {
        for (int i = 0; i < 16; i++)
            w[i] = job.w[b][i];
        sha256_compress(st, w);
    }
    std::memcpy(out, st, sizeof(st));
}

} // namespace

std::vector<GpuDeviceInfo> list_cpu_devices() {
    GpuDeviceInfo info;
    info.ordinal = 0;
    info.backend = "cpu";
    info.name = "Host CPU";
    info.is_gpu = false;
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    info.detail = std::to_string(hw) + " hardware threads, GF(2)+SWAR, zero driver dependencies";
    return {info};
}

namespace {

class CpuDeviceRunner final : public GpuDeviceRunner {
public:
    CpuDeviceRunner(int device_ordinal, u32 time_offset, u32 thread_per_block,
                    const CompiledPattern &pattern);
    ~CpuDeviceRunner() noexcept override;

    const GpuDeviceInfo &device_info() const override { return info_; }
    void ensure_kernel_compiled(u32 n_chunk) override;
    void submit_async(int slot, GPGKey &&key, u32 base_time) override;
    std::optional<CollectedBatch> collect_slot(int slot) override;
    bool slot_busy(int slot) const override { return slots_[slot].busy; }

private:
    struct Slot {
        std::optional<GPGKey> key;
        u32 base_time = 0;
        u32 total_offsets = 0;
        bool busy = false;
        std::vector<u32> offsets;
        std::mutex mutex;
        std::vector<std::thread> workers;
    };

    GpuDeviceInfo info_;
    u32 time_offset_;
    u32 n_workers_;
    CompiledPattern pattern_;
    Slot slots_[NUM_SLOTS];

    void evaluate_stripe(const PreparedSearchJob &job, u32 first, u32 stride, u32 total,
                         u32 base_time, Slot &slot) const;
};

CpuDeviceRunner::CpuDeviceRunner(int device_ordinal, u32 time_offset, u32 thread_per_block,
                                 const CompiledPattern &pattern)
    : time_offset_(time_offset), n_workers_(1), pattern_(pattern) {
    if (device_ordinal != 0)
        throw std::runtime_error("the CPU backend has exactly one device (ordinal 0)");
    if (time_offset_ == 0)
        throw std::runtime_error("time_offset must be >= 1");

    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    // thread_per_block is the GPU workgroup knob; for the CPU it caps the stripe count.
    n_workers_ = std::max(1u, std::min(thread_per_block, hw));

    info_.ordinal = 0;
    info_.backend = "cpu";
    info_.name = "Host CPU";
    info_.is_gpu = false;
    info_.detail = std::to_string(hw) + " hardware threads, " + std::to_string(n_workers_) +
                   " workers, GF(2)+SWAR";
}

CpuDeviceRunner::~CpuDeviceRunner() noexcept {
    for (auto &slot : slots_) {
        for (auto &t : slot.workers) {
            if (t.joinable())
                t.join();
        }
        slot.workers.clear();
    }
}

void CpuDeviceRunner::ensure_kernel_compiled(u32 n_chunk) {
    if (pattern_.sha256) {
        if (n_chunk < 1 || n_chunk > kMaxSha256Blocks)
            throw std::runtime_error("SHA-256 (v6/v5/PQC) patterns require n_chunk 1..48");
    } else if (n_chunk < 1 || n_chunk > MAX_SHA1_CHUNKS) {
        throw std::runtime_error("invalid SHA-1 chunk count for the CPU backend");
    }
}

void CpuDeviceRunner::submit_async(int slot, GPGKey &&key, u32 base_time) {
    DIE_ON_ERR(slot >= 0 && slot < NUM_SLOTS);
    Slot &s = slots_[slot];
    DIE_ON_ERR(!s.busy);

    // Shared host-side preparation: timestamp-underflow guard, v4/v5/v6 tag validation and the
    // GF(2) SHA-1 / padded SHA-256 job (identical bytes to what the GPU backends upload).
    auto job = std::make_shared<PreparedSearchJob>(
        prepare_search_job(key, pattern_, base_time, time_offset_));
    const u32 effective_offsets = job->total_offsets;
    ensure_kernel_compiled(job->n_chunk);

    s.key.emplace(std::move(key));
    s.base_time = base_time;
    s.total_offsets = effective_offsets;
    s.offsets.clear();
    s.busy = true;

    try {
        s.workers.reserve(n_workers_);
        for (u32 t = 0; t < n_workers_; t++)
            s.workers.emplace_back([this, job, t, effective_offsets, base_time, &s] {
                evaluate_stripe(*job, t, n_workers_, effective_offsets, base_time, s);
            });
    } catch (...) {
        for (auto &t : s.workers) {
            if (t.joinable())
                t.join();
        }
        s.workers.clear();
        s.key.reset();
        s.offsets.clear();
        s.busy = false;
        throw;
    }
}

void CpuDeviceRunner::evaluate_stripe(const PreparedSearchJob &job, u32 first, u32 stride,
                                      u32 total, u32 base_time, Slot &slot) const {
    std::vector<u32> local;
    for (u32 off = first; off < total; off += stride) {
        const u32 ts = base_time - off;
        bool hit = false;
        if (job.sha256) {
            std::uint32_t h[8];
            sha256_fingerprint_words(job.sha256_job, ts, h);
            hit = pattern_.matches_cpu(h);
        } else {
            hit = pattern_.matches_cpu(sha1_eval_precomp_cpu(job.sha1, ts));
        }
        if (hit)
            local.push_back(off);
    }
    if (local.empty())
        return;
    std::lock_guard<std::mutex> lock(slot.mutex);
    slot.offsets.insert(slot.offsets.end(), local.begin(), local.end());
}

std::optional<CpuDeviceRunner::CollectedBatch> CpuDeviceRunner::collect_slot(int slot) {
    DIE_ON_ERR(slot >= 0 && slot < NUM_SLOTS);
    Slot &s = slots_[slot];
    if (!s.busy)
        return std::nullopt;

    for (auto &t : s.workers) {
        if (t.joinable())
            t.join();
    }
    s.workers.clear();

    CollectedBatch batch{std::move(*s.key), {}, s.total_offsets};
    // Same window/sort/dedup semantics as the GPU backends; the cpu match list is not capped by
    // the 64-entry device ring buffer.
    batch.matched_timestamps = collect_matched_timestamps(s.offsets, s.base_time, s.total_offsets);

    s.key.reset();
    s.offsets.clear();
    s.base_time = 0;
    s.total_offsets = 0;
    s.busy = false;
    return batch;
}

} // namespace

std::unique_ptr<GpuDeviceRunner> create_cpu_runner(int device_ordinal, u32 time_offset,
                                                   u32 thread_per_block,
                                                   const CompiledPattern &pattern) {
    return std::make_unique<CpuDeviceRunner>(device_ordinal, time_offset, thread_per_block,
                                             pattern);
}

const GpuBackendPluginV1 &gpg_filter_plugin_cpu() {
    static const GpuBackendPluginV1 plugin{GPG_FILTER_PLUGIN_ABI_VERSION, "cpu", &list_cpu_devices,
                                           &create_cpu_runner};
    return plugin;
}

#if defined(GPG_FILTER_PLUGIN) && GPG_FILTER_PLUGIN
extern "C" GPG_FILTER_PLUGIN_EXPORT const GpuBackendPluginV1 *gpg_filter_backend_v1() {
    return &gpg_filter_plugin_cpu();
}
#endif
