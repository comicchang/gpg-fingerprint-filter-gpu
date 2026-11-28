#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

extern "C" {
#include <fcntl.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
}

#include "gpg_helper.hpp"
#include "gpu_runner.hpp"
#include "pattern_compiler.hpp"
#include "sha1_precomp.hpp"

namespace fs = std::filesystem;

namespace {

struct CliUsageError : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

volatile sig_atomic_t g_stop_signal = 0;

void signal_handler(int sig) {
    g_stop_signal = sig;
}

struct Config {
    std::string pattern;
    std::string pattern_file;
    std::string output;
    std::string algorithm = "rsa";
    std::string primary_key_file;      // x25519-v6: v6 Ed25519 primary to graft matched subkeys onto
    std::string device_spec = "0";
    std::string backend = "auto";      // auto | cuda | metal (kernel inspection; the runner is build-time)
    uint32_t base_time = 0;            // 0 = current time
    uint32_t time_offset = 15552000u;  // 180 days default
    uint32_t thread_per_block = 256u;  // optimal for 2-way ILP on Ampere/Ada/Blackwell & Apple GPUs
    size_t gpg_thread = 0;             // 0 = auto hardware_concurrency
    uint64_t target_count = 1;         // 0 = unlimited
    bool distinct_vars = false;
    bool dry_run = false;
    bool dump_kernel = false;
    bool device_info = false;
};

// Strict non-empty ASCII decimal uint64_t parser (rejects whitespace, signs, trailing junk, overflow).
static uint64_t parse_strict_u64(const std::string &s, const std::string &opt_name) {
    if (s.empty())
        throw CliUsageError("empty integer value for " + opt_name);
    uint64_t val = 0;
    for (char c : s) {
        if (c < '0' || c > '9')
            throw CliUsageError("invalid unsigned integer for " + opt_name + ": '" + s + "'");
        uint64_t digit = static_cast<uint64_t>(c - '0');
        if (val > (std::numeric_limits<uint64_t>::max() - digit) / 10ULL)
            throw CliUsageError("integer overflow for " + opt_name + ": '" + s + "'");
        val = val * 10ULL + digit;
    }
    return val;
}

static uint32_t parse_duration_seconds(const std::string &s) {
    if (s.empty())
        throw CliUsageError("empty duration value for --time-offset");
    char suffix = s.back();
    uint64_t mult = 1;
    std::string num_str = s;
    if (suffix == 's' || suffix == 'S') {
        mult = 1;
        num_str.pop_back();
    } else if (suffix == 'm' || suffix == 'M') {
        mult = 60ULL;
        num_str.pop_back();
    } else if (suffix == 'h' || suffix == 'H') {
        mult = 3600ULL;
        num_str.pop_back();
    } else if (suffix == 'd' || suffix == 'D') {
        mult = 86400ULL;
        num_str.pop_back();
    } else if (suffix == 'y' || suffix == 'Y') {
        mult = 31557600ULL; // 365.25 days
        num_str.pop_back();
    }
    uint64_t val = parse_strict_u64(num_str, "--time-offset");
    if (val == 0 || val > static_cast<uint64_t>(UINT32_MAX) / mult)
        throw CliUsageError("--time-offset out of range (1 .. 4294967295s): '" + s + "'");
    return static_cast<uint32_t>(val * mult);
}

// Pure ISO C++17 Howard Hinnant civil-date-to-days since 1970-01-01 (no non-standard timegm!).
static int64_t days_from_civil(int y, unsigned m, unsigned d) {
    y -= (m <= 2) ? 1 : 0;
    const int era = (y >= 0 ? y : y - 399) / 400;
    const unsigned yoe = static_cast<unsigned>(y - era * 400);
    const unsigned doy = (153u * (m + (m > 2 ? static_cast<unsigned>(-3) : 9u)) + 2u) / 5u + d - 1u;
    const unsigned doe = yoe * 365u + yoe / 4u - yoe / 100u + doy;
    return static_cast<int64_t>(era) * 146097LL + static_cast<int64_t>(doe) - 719468LL;
}

static bool is_valid_calendar_date(int y, int mo, int d) {
    if (y < 1970 || mo < 1 || mo > 12 || d < 1) return false;
    static const int kDaysInMonth[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    int max_d = kDaysInMonth[mo - 1];
    bool leap = ((y % 4 == 0) && (y % 100 != 0)) || (y % 400 == 0);
    if (mo == 2 && leap) max_d = 29;
    return d <= max_d;
}

static uint32_t parse_base_time(const std::string &s) {
    if (s == "0" || s == "now")
        return static_cast<uint32_t>(std::time(nullptr));

    // Support ISO date YYYY-MM-DD (UTC midnight) with strict digit & calendar validation
    if (s.size() == 10 && s[4] == '-' && s[7] == '-') {
        auto all_digits = [&](size_t off, size_t len) {
            for (size_t i = 0; i < len; i++)
                if (s[off + i] < '0' || s[off + i] > '9') return false;
            return true;
        };
        if (!all_digits(0, 4) || !all_digits(5, 2) || !all_digits(8, 2))
            throw CliUsageError("invalid ISO date for --base-time: '" + s + "'");
        int y = std::stoi(s.substr(0, 4));
        int mo = std::stoi(s.substr(5, 2));
        int d = std::stoi(s.substr(8, 2));
        if (!is_valid_calendar_date(y, mo, d))
            throw CliUsageError("invalid calendar date for --base-time: '" + s + "'");
        int64_t epoch = days_from_civil(y, static_cast<unsigned>(mo), static_cast<unsigned>(d)) * 86400LL;
        if (epoch < 1 || epoch > static_cast<int64_t>(UINT32_MAX))
            throw CliUsageError("ISO date out of OpenPGP 32-bit epoch range (1970-01-02 .. 2106-02-07): '" + s + "'");
        return static_cast<uint32_t>(epoch);
    }

    uint64_t val = parse_strict_u64(s, "--base-time");
    if (val > UINT32_MAX)
        throw CliUsageError("--base-time out of 32-bit UNIX epoch range: '" + s + "'");
    return static_cast<uint32_t>(val);
}

static std::vector<int> parse_device_list(const std::string &spec, int num_devices) {
    if (num_devices <= 0)
        throw std::runtime_error("no CUDA devices detected");
    std::vector<int> out;
    if (spec == "all") {
        for (int i = 0; i < num_devices; i++) out.push_back(i);
        return out;
    }
    std::set<int> seen;
    size_t start = 0;
    while (start <= spec.size()) {
        size_t comma = spec.find(',', start);
        std::string tok = (comma == std::string::npos) ? spec.substr(start) : spec.substr(start, comma - start);
        uint64_t id64 = parse_strict_u64(tok, "--device");
        if (id64 >= static_cast<uint64_t>(num_devices))
            throw std::runtime_error("CUDA device id out of range: " + tok +
                                     " (available: 0.." + std::to_string(num_devices - 1) + ")");
        int id = static_cast<int>(id64);
        if (!seen.insert(id).second)
            throw CliUsageError("duplicate CUDA device id in --device: " + tok);
        out.push_back(id);
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return out;
}

static std::string to_lower_ascii(std::string s) {
    for (char &c : s)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

static std::string format_speed(double hps) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    if (hps >= 1e9)
        oss << (hps / 1e9) << " GH/s";
    else if (hps >= 1e6)
        oss << (hps / 1e6) << " MH/s";
    else if (hps >= 1e3)
        oss << (hps / 1e3) << " kH/s";
    else
        oss << hps << " H/s";
    return oss.str();
}

static std::string format_eta(double seconds) {
    if (!std::isfinite(seconds) || seconds < 0) return "N/A";
    if (seconds < 1.0) return "<1s";
    if (seconds < 60.0) {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(1) << seconds << "s";
        return oss.str();
    }
    if (seconds < 3600.0) {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(1) << (seconds / 60.0) << "m";
        return oss.str();
    }
    if (seconds < 86400.0) {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(1) << (seconds / 3600.0) << "h";
        return oss.str();
    }
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(1) << (seconds / 86400.0) << "d";
    return oss.str();
}

static std::string format_fpr_spaced(const std::string &fpr) {
    std::string out;
    out.reserve(fpr.size() + fpr.size() / 4 + 1);
    for (size_t i = 0; i < fpr.size(); i++) {
        if (i > 0 && (i % 4) == 0) out.push_back(' ');
        out.push_back(fpr[i]);
    }
    return out;
}

// Reads a whole binary file (used for the v6 primary transferable secret key).
static constexpr size_t MAX_PRIMARY_KEY_FILE_BYTES = 16 * 1024 * 1024; // 16 MiB cap

static std::vector<uint8_t> read_binary_file(const std::string &path, const std::string &what) {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0)
        throw std::runtime_error("failed to stat " + what + " '" + path + "': " + std::strerror(errno));
    if (!S_ISREG(st.st_mode))
        throw std::runtime_error(what + " '" + path + "' is not a regular file");
    if ((st.st_mode & 0077) != 0) {
        fprintf(stderr, "[WARN] %s '%s' has loose permissions (%04o); recommend chmod 600\n",
                what.c_str(), path.c_str(), static_cast<unsigned>(st.st_mode & 0777));
    }
    if (st.st_size < 0 || static_cast<size_t>(st.st_size) > MAX_PRIMARY_KEY_FILE_BYTES)
        throw std::runtime_error(what + " '" + path + "' exceeds 16 MiB size limit");
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("failed to open " + what + " '" + path + "'");
    std::vector<uint8_t> data(static_cast<size_t>(st.st_size));
    if (st.st_size > 0 && !in.read(reinterpret_cast<char *>(data.data()), st.st_size))
        throw std::runtime_error("failed to read " + what + " '" + path + "'");
    return data;
}

static void write_all_fd(int fd, const void *data, size_t len, const std::string &path) {
    const uint8_t *p = static_cast<const uint8_t *>(data);
    while (len > 0) {
        ssize_t w = ::write(fd, p, len);
        if (w < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("failed while writing key file '" + path + "': " + std::strerror(errno));
        }
        p += static_cast<size_t>(w);
        len -= static_cast<size_t>(w);
    }
}

void print_help() {
    printf("Usage: gpg-fingerprint-filter-gpu [OPTIONS] [<pattern>] <output_dir>\n\n");
    printf("Positional arguments:\n");
    printf("  <pattern>                     Fingerprint pattern (omit if using -f/--pattern-file)\n");
    printf("  <output_dir>                  Directory to save matched keys (<ts>-<full_fpr>.gpg)\n\n");
    printf("Options:\n");
    printf("  -a, --algorithm <ALGO>        PGP algorithm: %s [default: rsa]\n",
           GPGKey::supported_algorithms_help());
    printf("  -b, --base-time <TIME>        Base timestamp: 0/now, UNIX epoch, or YYYY-MM-DD [default: now]\n");
    printf("  -t, --time-offset <DUR>       Max lookback window (seconds or suffix s/m/h/d/y) [default: 15552000 (180d)]\n");
    printf("  -n, --count <N>               Number of keys to generate (0 = unlimited) [default: 1]\n");
    printf("  -m, --batch-mode [Y/N]        Continue after match (shorthand for -n 0) [default: N]\n");
    printf("  -d, --device <IDS|all>        GPU device id(s), e.g. '0', '0,1', 'all' [default: 0]\n");
    printf("  -w, --thread-per-block <N>    Threads per block/threadgroup (multiple of 32, 32..1024) [default: 256]\n");
    printf("      --backend <cuda|metal>    Kernel dialect for --dump-kernel/--dry-run (default: platform)\n");
    printf("      --device-info             List detected %s GPUs and exit\n", platform_default_gpu_backend());
    printf("  -j, --gpg-thread <N>          CPU threads for key generation [default: # of CPUs]\n");
    printf("  -f, --pattern-file <FILE>     Load patterns from file (one per line, '#' comments)\n");
    printf("      --primary-key <FILE>      Bind a matching encryption subkey to a binary, unprotected\n");
    printf("                                primary: cv448 to ed448, or x25519-v6 to ed25519-v6.\n");
    printf("                                Without it, these algorithms save raw secret-subkey packets.\n");
    printf("      --distinct-vars           Require distinct variable letters (e.g. x != y)\n");
    printf("      --dry-run                 Validate pattern, estimate difficulty, and exit (no GPU needed)\n");
    printf("      --dump-kernel             Print the generated fused kernel source and exit\n");
    printf("  -h, --help                    Show this help message\n\n");
    printf("Pattern DSL examples:\n");
    printf("  deadbeef                      Suffix match (equals 'deadbeef$')\n");
    printf("  ^deadbeef                     Prefix match\n");
    printf("  ^dead*beef$                   Both prefix and suffix match\n");
    printf("  *cafebabe*                    Match anywhere inside the fingerprint\n");
    printf("  x{8}|(xy){4}                  Repeating digits/groups (backreferences g-z)\n");
    printf("  [0-9]{8}                      8 trailing decimal digits (also [a-f], [^0-9], . / ?)\n");
    printf("  @asc(8)|@desc(8)|@pal(8)      Ascending run, descending run, or palindrome\n");
}

// `primary` is nullptr for v4/standalone-v6 runs; for x25519-v6 graft runs it is the loaded
// v6 Ed25519 primary whose certificate each matched subkey is bound into.
static bool save_matched_key(const Config &conf,
                             GPGKey &key,
                             uint32_t ts,
                             const CompiledPattern &compiled,
                             uint64_t match_idx,
                             const GPGKey *primary) {
    key.set_creation_time(ts);
    auto fpr_bytes = key.fingerprint_bytes();
    // v4 post-verification hashes 5 SHA-1 words; v6 hashes all 8 SHA-256 words.
    const int fpr_words = compiled.sha256 ? 8 : 5;
    std::array<uint32_t, 8> h{};
    for (int i = 0; i < fpr_words; i++) {
        h[i] = (static_cast<uint32_t>(fpr_bytes[i * 4 + 0]) << 24) |
               (static_cast<uint32_t>(fpr_bytes[i * 4 + 1]) << 16) |
               (static_cast<uint32_t>(fpr_bytes[i * 4 + 2]) << 8) |
               (static_cast<uint32_t>(fpr_bytes[i * 4 + 3]));
    }
    if (!compiled.matches_cpu(h.data())) {
        fprintf(stderr, "\n[WARN] GPU candidate failed CPU post-verification (ts=%u) — skipped!\n", ts);
        return false;
    }

    std::string fpr_hex = key.fingerprint_hex();
    // export_secret_key() reproduces the v4 packet + legacy NONAME UID byte-for-byte and emits
    // a complete v6 certificate; with a primary, the subkey is bound into that certificate.
    std::vector<uint8_t> packet = primary ? key.export_certificate_with_subkey(*primary)
                                          : key.export_secret_key();
    struct PacketScrubber {
        std::vector<uint8_t> &buf;
        ~PacketScrubber() noexcept { secure_zero(buf.data(), buf.size()); }
    } scrub_packet{packet};

    // Open exclusively with strict 0600 permissions + O_NOFOLLOW|O_CLOEXEC so existing keys are never overwritten.
    fs::path out_path;
    int fd = -1;
    for (uint64_t suffix = 0; suffix < 10000; suffix++) {
        std::string fname = std::to_string(ts) + "-" + fpr_hex;
        if (suffix > 0)
            fname += "." + std::to_string(suffix);
        fname += ".gpg";
        out_path = fs::path(conf.output) / fname;
        fd = ::open(out_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (fd >= 0) break;
        if (errno != EEXIST) {
            throw std::runtime_error("failed to create output file '" + out_path.string() +
                                     "': " + std::strerror(errno));
        }
    }
    if (fd < 0)
        throw std::runtime_error("failed to allocate unique filename in " + conf.output);

    try {
        write_all_fd(fd, packet.data(), packet.size(), out_path.string());
        if (::fsync(fd) != 0 && errno != EINVAL && errno != EROFS) {
            throw std::runtime_error("fsync() failed on '" + out_path.string() +
                                     "': " + std::strerror(errno));
        }
        if (::close(fd) != 0) {
            int saved = errno;
            fd = -1;
            throw std::runtime_error("close() failed on '" + out_path.string() +
                                     "': " + std::strerror(saved));
        }
        fd = -1;
    } catch (...) {
        if (fd >= 0) ::close(fd);
        ::unlink(out_path.c_str());
        throw;
    }

    printf("\n[MATCH #%llu] %s  (ts=%u, algo=%s)\n",
           static_cast<unsigned long long>(match_idx),
           format_fpr_spaced(fpr_hex).c_str(),
           ts,
           conf.algorithm.c_str());
    printf("  -> saved: %s\n", out_path.c_str());
    fflush(stdout);
    return true;
}

static int run_search(const Config &conf) {
    struct sigaction sa{};
    sa.sa_handler = signal_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
    umask(0077);

    if (!GPGKey::is_supported_algorithm(conf.algorithm))
        throw CliUsageError("unsupported algorithm: " + conf.algorithm +
                            " (supported: " + GPGKey::supported_algorithms_help() + ")");

    std::string pattern_str = conf.pattern;
    if (!conf.pattern_file.empty()) {
        std::string from_file = load_pattern_file(conf.pattern_file);
        if (!pattern_str.empty())
            pattern_str += "|" + from_file;
        else
            pattern_str = from_file;
    }

    PatternCompileOptions popts;
    popts.distinct_vars = conf.distinct_vars;
    popts.sha256 = GPGKey::is_sha256_algorithm(conf.algorithm);
    CompiledPattern compiled = compile_pattern_spec(pattern_str, popts);

    const GpuBackendKind backend_kind = gpu_backend_from_name(
        conf.backend == "auto" ? platform_default_gpu_backend() : conf.backend);

    const std::string canonical_algo = GPGKey::normalize_algorithm(conf.algorithm);
    uint32_t est_chunks = GPGKey::expected_hash_chunks(conf.algorithm);
    if (conf.dump_kernel) {
        std::cout << generate_fused_kernel(backend_kind, est_chunks, compiled);
        return 0;
    }

    const bool cv448 = canonical_algo == "cv448";
    const bool x25519_v6 = canonical_algo == "x25519-v6";
    if (!conf.primary_key_file.empty() && !cv448 && !x25519_v6)
        throw CliUsageError("--primary-key is only supported with -a cv448 or -a x25519-v6 (got '" +
                            canonical_algo + "')");

    printf("Algorithm : %s (%u SHA-%s chunk%s)\n",
           canonical_algo.c_str(), est_chunks, popts.sha256 ? "256" : "1",
           est_chunks > 1 ? "s" : "");
    printf("Pattern   : %zu clause%s | Round-75 Early-Exit: %s | Distinct vars: %s\n",
           compiled.clauses.size(),
           compiled.clauses.size() > 1 ? "s" : "",
           compiled.can_early_exit_r75 ? "ON" : "OFF",
           conf.distinct_vars ? "ON" : "OFF");
    if (compiled.estimated_hit_probability > 0.0) {
        double expected_hashes = 1.0 / compiled.estimated_hit_probability;
        printf("Difficulty: %.2f bits (~%.3g hashes per match)\n",
               compiled.estimated_difficulty_bits, expected_hashes);
    }

    const uint32_t base_time = conf.base_time ? conf.base_time : static_cast<uint32_t>(std::time(nullptr));

    std::unique_ptr<GPGKey> primary;
    if (!conf.primary_key_file.empty()) {
        const std::vector<uint8_t> blob = read_binary_file(conf.primary_key_file, "primary key file");
        primary = std::make_unique<GPGKey>(cv448 ? GPGKey::load_v5_ed448_primary(blob)
                                                 : GPGKey::load_v6_ed25519_primary(blob));
        // Candidates are base_time - [0, effective_window); every one must be at or after the
        // primary, otherwise a matched subkey could never be bound into a valid certificate.
        const uint32_t effective_window = std::max<uint32_t>(1u, std::min(conf.time_offset, base_time));
        const uint32_t earliest_ts = base_time - (effective_window - 1u);
        if (!conf.dry_run && primary->get_creation_time() > earliest_ts)
            throw CliUsageError("primary key was created at " + std::to_string(primary->get_creation_time()) +
                                ", after the earliest searched subkey timestamp " +
                                std::to_string(earliest_ts) +
                                "; use a later --base-time or a smaller --time-offset");
        printf("Primary   : %s (created %u)\n",
               format_fpr_spaced(primary->fingerprint_hex()).c_str(),
               primary->get_creation_time());
    } else if (cv448 || x25519_v6) {
        printf("Primary   : none (saving raw secret-subkey packets; pass --primary-key\n"
               "            to emit a complete certificate instead)\n");
    }

    if (conf.dry_run) {
        printf("\n[Dry-run] Generated SWAR match predicates (%s dialect):\n%s",
               gpu_backend_name(backend_kind),
               generate_match_functions(backend_kind, compiled).c_str());
        return 0;
    }

    if (std::string(compiled_gpu_backend()) != gpu_backend_name(backend_kind))
        throw CliUsageError(std::string("this binary was built with the ") + compiled_gpu_backend() +
                            " backend; --backend " + gpu_backend_name(backend_kind) +
                            " is only usable with --dump-kernel/--dry-run");

    if (conf.output.empty())
        throw CliUsageError("missing <output_dir> argument");

    std::error_code ec;
    fs::create_directories(conf.output, ec);
    if (ec || !fs::is_directory(conf.output)) {
        throw std::runtime_error("failed to create output directory '" + conf.output +
                                 "': " + (ec ? ec.message() : "path exists and is not a directory"));
    }
    {
        struct stat dir_st{};
        if (::stat(conf.output.c_str(), &dir_st) == 0 && (dir_st.st_mode & 0077) != 0) {
            fprintf(stderr, "[WARN] output directory '%s' has loose permissions (%04o); recommend chmod 700\n",
                    conf.output.c_str(), static_cast<unsigned>(dir_st.st_mode & 0777));
        }
    }

    auto all_devs = list_gpu_devices();
    auto selected_ids = parse_device_list(conf.device_spec, static_cast<int>(all_devs.size()));

    const size_t n_cpu = conf.gpg_thread > 0
                             ? conf.gpg_thread
                             : std::max<size_t>(1, std::thread::hardware_concurrency());

    printf("Base time : %u | Window: %u s | Target matches: %s | CPU threads: %zu\n",
           base_time,
           conf.time_offset,
           conf.target_count == 0 ? "unlimited" : std::to_string(conf.target_count).c_str(),
           n_cpu);

    // Initialize GPU runners and JIT-compile fused kernels before starting search
    std::vector<std::unique_ptr<GpuDeviceRunner>> runners;
    runners.reserve(selected_ids.size());
    for (int id : selected_ids) {
        auto runner = create_gpu_runner(id, conf.time_offset, conf.thread_per_block, compiled);
        runner->ensure_kernel_compiled(est_chunks);
        const auto &di = runner->device_info();
        printf("GPU #%d    : %s [%s] (%s, block=%u)\n",
               di.ordinal, di.name.c_str(), di.backend.c_str(), di.detail.c_str(),
               conf.thread_per_block);
        runners.push_back(std::move(runner));
    }
    fflush(stdout);

    GPGWorker key_worker(n_cpu, conf.algorithm);

    std::atomic<uint64_t> total_hashes{0};
    std::atomic<uint64_t> total_matches{0};
    std::atomic<bool> stop_all{false};
    std::mutex io_mutex;
    std::mutex err_mutex;
    std::exception_ptr worker_exception = nullptr;

    auto t0 = std::chrono::steady_clock::now();

    auto gpu_loop = [&](GpuDeviceRunner *runner) {
        try {
            auto handle_batch = [&](std::optional<GpuDeviceRunner::CollectedBatch> &batch_opt) {
                if (!batch_opt.has_value()) return;
                auto &batch = *batch_opt;
                total_hashes.fetch_add(batch.tested_count, std::memory_order_relaxed);
                for (uint32_t ts : batch.matched_timestamps) {
                    if (stop_all.load(std::memory_order_relaxed)) break;
                    std::lock_guard<std::mutex> lk(io_mutex);
                    if (stop_all.load(std::memory_order_relaxed)) break;
                    uint64_t cur_m = total_matches.load(std::memory_order_relaxed);
                    if (conf.target_count > 0 && cur_m >= conf.target_count) {
                        stop_all.store(true, std::memory_order_relaxed);
                        break;
                    }
                    if (save_matched_key(conf, batch.key, ts, compiled, cur_m + 1, primary.get())) {
                        uint64_t now_m = total_matches.fetch_add(1, std::memory_order_relaxed) + 1;
                        if (conf.target_count > 0 && now_m >= conf.target_count) {
                            stop_all.store(true, std::memory_order_relaxed);
                            break;
                        }
                    }
                }
            };

            // Prime dual-stream pipeline (2 slots in flight)
            for (int slot = 0; slot < GpuDeviceRunner::NUM_SLOTS; slot++) {
                if (g_stop_signal || stop_all.load(std::memory_order_relaxed)) break;
                auto key_opt = key_worker.recv_key();
                if (!key_opt.has_value()) break;
                runner->submit_async(slot, std::move(*key_opt), base_time);
            }

            int cur_slot = 0;
            while (!g_stop_signal && !stop_all.load(std::memory_order_relaxed)) {
                auto batch = runner->collect_slot(cur_slot);
                handle_batch(batch);
                if (g_stop_signal || stop_all.load(std::memory_order_relaxed)) break;

                auto key_opt = key_worker.recv_key();
                if (!key_opt.has_value()) break;
                runner->submit_async(cur_slot, std::move(*key_opt), base_time);
                cur_slot ^= 1;
            }

            // Drain remaining in-flight slot(s)
            for (int slot = 0; slot < GpuDeviceRunner::NUM_SLOTS; slot++) {
                if (runner->slot_busy(slot)) {
                    auto batch = runner->collect_slot(slot);
                    handle_batch(batch);
                }
            }
        } catch (...) {
            stop_all.store(true, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lk(err_mutex);
            if (!worker_exception)
                worker_exception = std::current_exception();
        }
    };

    std::vector<std::thread> gpu_threads;
    gpu_threads.reserve(runners.size());

    // RAII guard ensures all spawned GPU threads & GPGWorker always join cleanly even on exception.
    struct ThreadJoinGuard {
        std::atomic<bool> &stop;
        GPGWorker &worker;
        std::vector<std::thread> &threads;
        ~ThreadJoinGuard() noexcept {
            stop.store(true, std::memory_order_relaxed);
            worker.shutdown();
            for (auto &t : threads) {
                if (t.joinable()) t.join();
            }
        }
    } join_guard{stop_all, key_worker, gpu_threads};

    for (auto &r : runners)
        gpu_threads.emplace_back(gpu_loop, r.get());

    // Progress reporter loop (refreshes every 250ms, cleanly separated from GPU hot loop)
    while (!g_stop_signal && !stop_all.load(std::memory_order_relaxed)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
        uint64_t h = total_hashes.load(std::memory_order_relaxed);
        uint64_t m = total_matches.load(std::memory_order_relaxed);
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (elapsed > 0.0 && h > 0) {
            double hps = static_cast<double>(h) / elapsed;
            double eta_sec = (compiled.estimated_hit_probability > 0.0 && hps > 0.0)
                                 ? (1.0 / (compiled.estimated_hit_probability * hps))
                                 : -1.0;
            std::lock_guard<std::mutex> lk(io_mutex);
            if (!stop_all.load(std::memory_order_relaxed)) {
                printf("\rSpeed: %s | Tested: %.2fM | Matches: %llu%s | Avg/match: %s   ",
                       format_speed(hps).c_str(),
                       static_cast<double>(h) / 1e6,
                       static_cast<unsigned long long>(m),
                       conf.target_count > 0 ? ("/" + std::to_string(conf.target_count)).c_str() : "",
                       format_eta(eta_sec).c_str());
                fflush(stdout);
            }
        }
    }

    const int caught_sig = static_cast<int>(g_stop_signal);
    if (caught_sig) {
        stop_all.store(true, std::memory_order_relaxed);
        fprintf(stderr, "\nSignal %d caught! Shutting down cleanly...\n", caught_sig);
    }

    key_worker.shutdown();
    for (auto &t : gpu_threads) {
        if (t.joinable()) t.join();
    }

    if (worker_exception)
        std::rethrow_exception(worker_exception);

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    uint64_t h = total_hashes.load(std::memory_order_relaxed);
    uint64_t m = total_matches.load(std::memory_order_relaxed);
    printf("\nDone: %llu match(es) in %.2fs (avg %s)\n",
           static_cast<unsigned long long>(m),
           elapsed,
           elapsed > 0.0 ? format_speed(static_cast<double>(h) / elapsed).c_str() : "N/A");

    if (caught_sig && conf.target_count > 0 && m < conf.target_count)
        return 128 + caught_sig;
    return 0;
}

} // namespace

int main(int argc, char *argv[]) {
    Config conf;
    std::vector<std::string> positional;

    auto require_value = [&](int &i, const std::string &opt) -> std::string {
        if (i + 1 >= argc)
            throw CliUsageError("option '" + opt + "' requires a value");
        return argv[++i];
    };

    try {
        for (int i = 1; i < argc; i++) {
            std::string arg = argv[i];
            if (arg == "-h" || arg == "--help") {
                print_help();
                return 0;
            } else if (arg == "-a" || arg == "--algorithm") {
                conf.algorithm = require_value(i, arg);
            } else if (arg == "-b" || arg == "--base-time") {
                conf.base_time = parse_base_time(require_value(i, arg));
            } else if (arg == "-t" || arg == "--time-offset") {
                conf.time_offset = parse_duration_seconds(require_value(i, arg));
            } else if (arg == "-w" || arg == "--thread-per-block") {
                uint64_t tpb = parse_strict_u64(require_value(i, arg), arg);
                if (tpb < 32 || tpb > 1024 || (tpb % 32) != 0)
                    throw CliUsageError("--thread-per-block must be a multiple of 32 in [32, 1024]");
                conf.thread_per_block = static_cast<uint32_t>(tpb);
            } else if (arg == "-j" || arg == "--gpg-thread") {
                uint64_t j = parse_strict_u64(require_value(i, arg), arg);
                if (j == 0 || j > 1024)
                    throw CliUsageError("--gpg-thread must be in [1, 1024]");
                conf.gpg_thread = static_cast<size_t>(j);
            } else if (arg == "-n" || arg == "--count") {
                conf.target_count = parse_strict_u64(require_value(i, arg), arg);
            } else if (arg == "-d" || arg == "--device") {
                conf.device_spec = require_value(i, arg);
            } else if (arg == "-f" || arg == "--pattern-file") {
                conf.pattern_file = require_value(i, arg);
            } else if (arg == "--primary-key") {
                conf.primary_key_file = require_value(i, arg);
            } else if (arg == "-m" || arg == "--batch-mode") {
                // Backward-compatible: accept case-insensitive Y/N/YES/NO/TRUE/FALSE OR bare -m flag.
                // Intentionally does NOT swallow '0'/'1' so patterns like `-m 0 ./out` remain unambiguous.
                if (i + 1 < argc) {
                    std::string next_lo = to_lower_ascii(argv[i + 1]);
                    if (next_lo == "y" || next_lo == "yes" || next_lo == "true") {
                        conf.target_count = 0;
                        i++;
                        continue;
                    } else if (next_lo == "n" || next_lo == "no" || next_lo == "false") {
                        if (conf.target_count == 0) conf.target_count = 1;
                        i++;
                        continue;
                    }
                }
                conf.target_count = 0;
            } else if (arg == "--distinct-vars") {
                conf.distinct_vars = true;
            } else if (arg == "--dry-run") {
                conf.dry_run = true;
            } else if (arg == "--dump-kernel") {
                conf.dump_kernel = true;
            } else if (arg == "--backend") {
                conf.backend = to_lower_ascii(require_value(i, arg));
                if (conf.backend != "auto" && conf.backend != "cuda" && conf.backend != "metal")
                    throw CliUsageError("--backend must be 'cuda', 'metal', or 'auto' (got '" +
                                        conf.backend + "')");
            } else if (arg == "--device-info") {
                conf.device_info = true;
            } else if (arg == "--") {
                for (int j = i + 1; j < argc; j++)
                    positional.emplace_back(argv[j]);
                break;
            } else if (!arg.empty() && arg[0] == '-') {
                throw CliUsageError("unknown option: " + arg);
            } else {
                positional.push_back(arg);
            }
        }

        if (conf.device_info) {
            const std::string want =
                conf.backend == "auto" ? platform_default_gpu_backend() : conf.backend;
            if (want != compiled_gpu_backend())
                throw CliUsageError(std::string("this binary was built with the ") +
                                    compiled_gpu_backend() + " backend (requested " + want + ")");
            for (const auto &di : list_gpu_devices())
                printf("GPU #%d    : %s [%s] (%s)\n", di.ordinal, di.name.c_str(),
                       di.backend.c_str(), di.detail.c_str());
            return 0;
        }

        if (conf.pattern_file.empty()) {
            if (conf.dry_run || conf.dump_kernel) {
                if (positional.empty())
                    throw CliUsageError("missing <pattern> (or -f <pattern_file>)");
                if (positional.size() > 2)
                    throw CliUsageError("unexpected extra argument: " + positional[2]);
                conf.pattern = positional[0];
                if (positional.size() == 2) conf.output = positional[1];
            } else {
                if (positional.size() < 2)
                    throw CliUsageError("missing <pattern> and/or <output_dir>");
                if (positional.size() > 2)
                    throw CliUsageError("unexpected extra argument: " + positional[2]);
                conf.pattern = positional[0];
                conf.output = positional[1];
            }
        } else {
            if (positional.size() > 2)
                throw CliUsageError("unexpected extra argument: " + positional[2]);
            if (conf.dry_run || conf.dump_kernel) {
                if (positional.size() == 1) {
                    conf.pattern = positional[0];
                } else if (positional.size() == 2) {
                    conf.pattern = positional[0];
                    conf.output = positional[1];
                }
            } else {
                if (positional.size() == 1) {
                    conf.output = positional[0];
                } else if (positional.size() == 2) {
                    conf.pattern = positional[0];
                    conf.output = positional[1];
                } else {
                    throw CliUsageError("expected <output_dir> (or <pattern> <output_dir>)");
                }
            }
        }

        // Prevent secret keys from ever being written to core dumps.
        {
            struct rlimit rl{0, 0};
            (void)::setrlimit(RLIMIT_CORE, &rl);
        }
        return run_search(conf);
    } catch (const CliUsageError &e) {
        std::cerr << "Error: " << e.what() << "\n\n";
        print_help();
        return EXIT_FAILURE;
    } catch (const std::exception &e) {
        std::cerr << "Error: " << e.what() << "\n";
        return EXIT_FAILURE;
    }
}
