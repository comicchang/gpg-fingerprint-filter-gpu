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
#include <cstdlib>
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

#include "gpg_helper.hpp"
#include "gpu_runner.hpp"
#include "pattern_compiler.hpp"
#include "platform_compat.hpp"
#include "sha1_precomp.hpp"
#include "ssh_vanity.hpp"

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
    std::string backend = "auto";      // auto | cuda | metal | vulkan | cpu (runtime selection)
    uint32_t base_time = 0;            // 0 = current time
    uint32_t time_offset = 15552000u;  // 180 days default
    uint32_t thread_per_block = 256u;  // optimal for 2-way ILP on Ampere/Ada/Blackwell & Apple GPUs
    size_t gpg_thread = 0;             // 0 = auto hardware_concurrency
    uint64_t target_count = 1;         // 0 = unlimited
    bool distinct_vars = false;
    bool dry_run = false;
    bool dump_kernel = false;
    bool device_info = false;
    bool list_algorithms = false;
    // SSH SHA256:<Base64> vanity options (-a ssh-ed25519 | ssh-rsa | ssh-cert)
    std::string ssh_ca_file;
    std::string ssh_pubkey_file;
    std::string ssh_principals = "user";
    std::string ssh_key_id = "vanity-cert";
    bool ssh_host_cert = false;
    bool ssh_ignore_case = false;
    uint64_t ssh_valid_after = 0;                     // 0 => default (now - 60s)
    uint64_t ssh_valid_before = 0xFFFFFFFFFFFFFFFFULL; // default forever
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

static std::vector<int> parse_device_list(const std::string &spec, int num_devices,
                                          const std::string &backend) {
    if (num_devices <= 0)
        throw std::runtime_error("no devices detected for the '" + backend + "' backend");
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
            throw std::runtime_error("GPU device id out of range: " + tok + " (backend '" + backend +
                                     "', available: 0.." + std::to_string(num_devices - 1) + ")");
        int id = static_cast<int>(id64);
        if (!seen.insert(id).second)
            throw CliUsageError("duplicate GPU device id in --device: " + tok);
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
    const platform_compat::PathStatus st = platform_compat::path_status(path);
    if (!st.exists)
        throw std::runtime_error("failed to stat " + what + " '" + path + "': " + st.error);
    if (!st.is_regular)
        throw std::runtime_error(what + " '" + path + "' is not a regular file");
    if (st.permission_bits_known) {
        if ((st.permission_bits & 0077) != 0) {
            fprintf(stderr, "[WARN] %s '%s' has loose permissions (%04o); recommend chmod 600\n",
                    what.c_str(), path.c_str(), st.permission_bits);
        }
    } else if (!platform_compat::is_file_private(path)) {
        fprintf(stderr,
                "[WARN] %s '%s' is not restricted to the current user; restrict its DACL "
                "to your account\n",
                what.c_str(), path.c_str());
    }
    if (st.size > MAX_PRIMARY_KEY_FILE_BYTES)
        throw std::runtime_error(what + " '" + path + "' exceeds 16 MiB size limit");
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("failed to open " + what + " '" + path + "'");
    std::vector<uint8_t> data(static_cast<size_t>(st.size));
    if (st.size > 0 && !in.read(reinterpret_cast<char *>(data.data()), st.size))
        throw std::runtime_error("failed to read " + what + " '" + path + "'");
    return data;
}

void print_help() {
    printf("Usage: gpg-fingerprint-filter-gpu [OPTIONS] [<pattern>] <output_dir>\n\n");
    printf("Positional arguments:\n");
    printf("  <pattern>                     Fingerprint pattern (omit if using -f/--pattern-file)\n");
    printf("  <output_dir>                  Directory to save matched keys (<ts>-<full_fpr>.gpg)\n\n");
    printf("Available backends: ");
    bool first_backend = true;
    for (const auto &name : available_gpu_backends()) {
        printf("%s%s", first_backend ? "" : ", ", name.c_str());
        first_backend = false;
    }
    printf("  (default kernel dialect: %s)\n\n", platform_default_gpu_backend());
    printf("Options:\n");
    printf("  -a, --algorithm <ALGO>        PGP algorithm: %s [default: rsa]\n",
           GPGKey::supported_algorithms_help());
    printf("                                ('-a list' prints the full table)\n");
    printf("  -b, --base-time <TIME>        Base timestamp: 0/now, UNIX epoch, or YYYY-MM-DD [default: now]\n");
    printf("  -t, --time-offset <DUR>       Max lookback window (seconds or suffix s/m/h/d/y) [default: 15552000 (180d)]\n");
    printf("  -n, --count <N>               Number of keys to generate (0 = unlimited) [default: 1]\n");
    printf("  -m, --batch-mode [Y/N]        Continue after match (shorthand for -n 0) [default: N]\n");
    printf("  -d, --device <IDS|all>        Device id(s) of the selected backend, e.g. '0', '0,1', 'all' [default: 0]\n");
    printf("  -w, --thread-per-block <N>    Threads per block/threadgroup (multiple of 32, 32..1024) [default: 256]\n");
    printf("      GPG_CUDA_GRID_MULT=<N>    CUDA blocks per SM, 1..64 [default: 16; environment only]\n");
    printf("      GPG_CUDA_MAXRREGCOUNT=<N> CUDA register cap, 16..255 [default: compiler; environment only]\n");
    printf("      --backend <auto|cuda|metal|vulkan|slang|cpu>\n");
    printf("                                Runtime backend; 'vulkan'/'vk' selects Vulkan compute,\n");
    printf("                                'slang' emits Slang shader dialect (--dump-kernel/--dry-run),\n");
    printf("                                'auto' probes built-in and hot-loaded backends\n");
    printf("                                [default: auto]\n");
    printf("      --device-info             List devices of every available backend (or --backend X) and exit\n");
    printf("                                (unloadable plugins and their driver errors are reported too)\n");
    printf("      --list-algorithms         Print the supported algorithm table and exit\n");
    printf("  -j, --gpg-thread <N>          CPU threads for key generation [default: # of CPUs]\n");
    printf("  -f, --pattern-file <FILE>     Load patterns from file (one per line, '#' comments)\n");
    printf("      --primary-key <FILE>      Bind a matching encryption subkey to a binary, unprotected\n");
    printf("                                primary: cv448 to ed448, or x25519-v6 to ed25519-v6.\n");
    printf("                                Without it, these algorithms save raw secret-subkey packets.\n");
    printf("      --distinct-vars           Require distinct variable letters (e.g. x != y)\n");
    printf("      --ssh-ignore-case         Case-insensitive matching for SSH Base64 modes\n");
    printf("      --ssh-ca <FILE>           Unencrypted ECDSA P-256 or Ed25519 CA key for -a *-cert\n");
    printf("      --ssh-pubkey <FILE>       Existing OpenSSH .pub key to certify for -a *-cert\n");
    printf("      --ssh-principals <CSV>    Certificate principals for -a *-cert [default: user]\n");
    printf("      --ssh-key-id <ID>         Key comment / certificate identity [default: vanity-cert]\n");
    printf("      --ssh-host-cert           Emit host certificate (type 2) instead of user certificate\n");
    printf("      --ssh-valid-after <TIME>  Certificate valid_after (UNIX epoch or 'now') [default: now-60s]\n");
    printf("      --ssh-valid-before <TIME> Certificate valid_before (UNIX epoch or 'forever') [default: forever]\n");
    printf("      --dry-run                 Validate pattern, estimate difficulty, and exit (no GPU needed)\n");
    printf("      --dump-kernel             Print the generated fused kernel source and exit\n");
    printf("  -h, --help                    Show this help message\n");
    printf("                                Value options also accept --opt=value (e.g. --backend=cpu)\n\n");
    printf("Pattern DSL examples:\n");
    printf("  deadbeef                      Suffix match (equals 'deadbeef$')\n");
    printf("  ^deadbeef                     Prefix match\n");
    printf("  ^dead*beef$                   Both prefix and suffix match\n");
    printf("  *cafebabe*                    Match anywhere inside the fingerprint\n");
    printf("  x{8}|(xy){4}                  Repeating digits/groups (backreferences g-z)\n");
    printf("  [0-9]{8}                      8 trailing decimal digits (also [a-f], [^0-9], . / ?)\n");
    printf("  @asc(8)|@desc(8)|@pal(8)      Ascending run, descending run, or palindrome\n");
}

// Categorized algorithm table (-a list / --list-algorithms). Rows come from the parser's own
// alias table via GPGKey::algorithm_catalog(), so names and chunk counts cannot drift.
static void print_algorithm_table() {
    const std::vector<GPGKey::AlgorithmInfo> catalog = GPGKey::algorithm_catalog();
    printf("Supported algorithms (%zu total)\n", catalog.size());
    const struct {
        uint8_t version;
        const char *title;
        const char *hash;
        const char *count_label;
    } groups[] = {
        {4, "SHA-1 · 40-hex fingerprint · 1-9 SHA-1 chunks", "SHA-1", "CHUNKS"},
        {5, "LibrePGP SHA-256 · 64-hex fingerprint · 2 SHA-256 blocks", "SHA-256", "BLOCKS"},
        {6, "RFC 9580 SHA-256 · 64-hex fingerprint · 1 SHA-256 block", "SHA-256", "BLOCKS"},
    };
    for (const auto &group : groups) {
        printf("\n[V%u] %s\n", static_cast<unsigned>(group.version), group.title);
        printf("  %-20s %-6s %-7s %s\n", "ALGORITHM", group.count_label, "HASH", "NOTES");
        for (const auto &info : catalog) {
            if (info.key_version != group.version)
                continue;
            std::string notes = info.encryption ? "encryption subkey" : "signing/primary";
            if (!info.aliases.empty())
                notes += " · aliases: " + info.aliases;
            printf("  %-20s %-6u %-7s %s\n", info.canonical.c_str(), info.hash_chunks, group.hash,
                   notes.c_str());
        }
    }
    printf("\n[SSH] OpenSSH SHA256:<43-char Base64> fingerprint · 6-bit Base64 SWAR\n");
    printf("  %-20s %-6s %-7s %s\n", "ALGORITHM", "BLOCKS", "HASH", "NOTES");
    printf("  %-20s %-6u %-7s %s\n", "ssh-ed25519", 1u, "SHA-256", "OpenSSH Ed25519 keypair (seed search)");
    printf("  %-20s %-6u %-7s %s\n", "ssh-nistp256", 2u, "SHA-256", "OpenSSH ECDSA P-256 (Montgomery batch stepping)");
    printf("  %-20s %-6u %-7s %s\n", "ssh-nistp384", 3u, "SHA-256", "OpenSSH ECDSA P-384 (Montgomery batch stepping)");
    printf("  %-20s %-6u %-7s %s\n", "ssh-nistp521", 3u, "SHA-256", "OpenSSH ECDSA P-521 (Montgomery batch stepping)");
    printf("  %-20s %-6u %-7s %s\n", "ssh-rsa2048", 5u, "SHA-256", "OpenSSH RSA-2048 (exponent stepping · alias: ssh-rsa)");
    printf("  %-20s %-6u %-7s %s\n", "ssh-rsa3072", 7u, "SHA-256", "OpenSSH RSA-3072 (exponent stepping)");
    printf("  %-20s %-6u %-7s %s\n", "ssh-rsa4096", 9u, "SHA-256", "OpenSSH RSA-4096 (exponent stepping)");
    printf("  %-20s %-6s %-7s %s\n", "ssh-cert", "6-12", "SHA-256", "OpenSSH Ed25519/FIDO2 cert (ECDSA P-256 or Ed25519 CA)");
    printf("  %-20s %-6s %-7s %s\n", "ssh-nistp256-cert", "6-12", "SHA-256", "OpenSSH ECDSA P-256 cert (Montgomery + CA)");
    printf("  %-20s %-6s %-7s %s\n", "ssh-nistp384-cert", "6-12", "SHA-256", "OpenSSH ECDSA P-384 cert (Montgomery + CA)");
    printf("  %-20s %-6s %-7s %s\n", "ssh-nistp521-cert", "6-12", "SHA-256", "OpenSSH ECDSA P-521 cert (Montgomery + CA)");
    printf("  %-20s %-6s %-7s %s\n", "ssh-rsa-cert", "6-12", "SHA-256", "OpenSSH RSA-2048 cert (multi-GPU exponent stepping)");
}

// --device-info: every compiled backend by default, or just the requested one.
static void print_device_info(const std::string &backend) {
    std::vector<std::string> targets;
    if (backend == "auto")
        targets = available_gpu_backends();
    else
        targets.push_back(backend);

    printf("Backends: ");
    bool first = true;
    for (const auto &name : available_gpu_backends()) {
        printf("%s%s", first ? "" : ", ", name.c_str());
        first = false;
    }
    printf("\n");
    for (const auto &name : targets) {
        std::vector<GpuDeviceInfo> devs;
        try {
            devs = list_gpu_devices(name);
        } catch (const std::exception &e) {
            printf("  %-6s: probe failed: %s\n", name.c_str(), e.what());
            continue;
        }
        if (devs.empty()) {
            printf("  %-6s: (no devices)\n", name.c_str());
            continue;
        }
        for (const auto &di : devs) {
            printf("  %-6s device #%d: %s (%s)\n", name.c_str(), di.ordinal, di.name.c_str(),
                   di.detail.c_str());
        }
        fflush(stdout);
    }
    // Unloadable plugins are skipped by `auto`, but --device-info explains why they are missing
    // (e.g. a CUDA plugin on a host without libcuda.so.1, or a stale-ABI plugin binary).
    for (const auto &diag : backend_load_diagnostics())
        printf("  warning: %s\n", diag.c_str());
    if (!backend_search_dirs().empty()) {
        printf("Plugin dirs:");
        for (const auto &dir : backend_search_dirs())
            printf(" %s", dir.c_str());
        printf("\n");
    }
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

    // Open exclusively (CREATE_NEW on Windows, O_CREAT|O_EXCL|O_CLOEXEC 0600 on POSIX) so an
    // existing key file is never overwritten and the new one is owner-only from creation.
    std::string out_path;
    int fd = -1;
    for (uint64_t suffix = 0; suffix < 10000; suffix++) {
        std::string fname = std::to_string(ts) + "-" + fpr_hex;
        if (suffix > 0)
            fname += "." + std::to_string(suffix);
        fname += ".gpg";
        out_path = (fs::path(conf.output) / fname).string();
        bool already_exists = false;
        fd = platform_compat::try_create_exclusive_0600(out_path, already_exists);
        if (fd >= 0) break;
        // already_exists == true: try the next numeric suffix.
    }
    if (fd < 0)
        throw std::runtime_error("failed to allocate unique filename in " + conf.output);

    try {
        try {
            platform_compat::write_fd(fd, packet.data(), packet.size());
        } catch (const std::exception &e) {
            throw std::runtime_error("failed while writing key file '" + out_path +
                                     "': " + e.what());
        }
        if (!platform_compat::sync_fd(fd)) {
            const int saved = errno;
            throw std::runtime_error("fsync() failed on '" + out_path +
                                     "': " + std::strerror(saved));
        }
        if (platform_compat::close_fd(fd) != 0) {
            const int saved = errno;
            fd = -1;
            throw std::runtime_error("close() failed on '" + out_path +
                                     "': " + std::strerror(saved));
        }
        fd = -1;
    } catch (...) {
        if (fd >= 0)
            platform_compat::close_fd(fd);
        platform_compat::unlink_file(out_path);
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
    if (!platform_compat::install_signal_handlers(signal_handler))
        fprintf(stderr, "[WARN] failed to install SIGINT/SIGTERM handlers\n");
    platform_compat::umask_0077();

    if (ssh_vanity::is_ssh_algorithm(conf.algorithm)) {
        std::string pattern_str = conf.pattern;
        if (!conf.pattern_file.empty()) {
            std::string from_file = load_pattern_file(conf.pattern_file);
            pattern_str = pattern_str.empty() ? from_file : (pattern_str + "|" + from_file);
        }
        ssh_vanity::SshCliConfig sconf;
        sconf.algorithm = conf.algorithm;
        sconf.pattern = pattern_str;
        sconf.output_dir = conf.output;
        sconf.backend = conf.backend;
        sconf.device_spec = conf.device_spec;
        sconf.thread_per_block = conf.thread_per_block;
        sconf.ssh_ca_file = conf.ssh_ca_file;
        sconf.ssh_pubkey_file = conf.ssh_pubkey_file;
        sconf.principals = conf.ssh_principals;
        sconf.key_id = conf.ssh_key_id;
        if (conf.ssh_valid_after != 0 && conf.ssh_valid_after > conf.ssh_valid_before)
            throw CliUsageError("--ssh-valid-after must be <= --ssh-valid-before");
        sconf.host_cert = conf.ssh_host_cert;
        sconf.ignore_case = conf.ssh_ignore_case;
        sconf.valid_after = conf.ssh_valid_after;
        sconf.valid_before = conf.ssh_valid_before;
        sconf.dry_run = conf.dry_run;
        sconf.dump_kernel = conf.dump_kernel;
        sconf.threads = conf.gpg_thread;
        sconf.target_count = conf.target_count;
        volatile int *sig_ptr = reinterpret_cast<volatile int *>(const_cast<sig_atomic_t *>(&g_stop_signal));
        return ssh_vanity::run_ssh_vanity_cli(sconf, sig_ptr);
    }

    if (!GPGKey::is_supported_algorithm(conf.algorithm))
        throw CliUsageError("unsupported algorithm: " + conf.algorithm +
                            " (supported: " + GPGKey::supported_algorithms_help() +
                            "; SSH: ssh-ed25519|ssh-nistp256|ssh-nistp384|ssh-nistp521|"
                            "ssh-rsa|ssh-rsa3072|ssh-rsa4096|ssh-cert|ssh-rsa-cert|"
                            "ssh-nistp256-cert|ssh-nistp384-cert|ssh-nistp521-cert)");

    std::string pattern_str = conf.pattern;
    if (!conf.pattern_file.empty()) {
        std::string from_file = load_pattern_file(conf.pattern_file);
        if (!pattern_str.empty())
            pattern_str += "|" + from_file;
        else
            pattern_str = from_file;
    }

    const std::string canonical_algo = GPGKey::normalize_algorithm(conf.algorithm);
    PatternCompileOptions popts;
    popts.distinct_vars = conf.distinct_vars;
    popts.sha256 = GPGKey::is_sha256_algorithm(conf.algorithm);
    popts.early_exit_r75 = (canonical_algo != "cv25519");
    CompiledPattern compiled = compile_pattern_spec(pattern_str, popts);

    // Kernel dialect used by --dump-kernel/--dry-run. The CPU backend has no kernel dialect at
    // all (it evaluates with the shared reference matcher), so it is treated separately.
    const std::string requested_backend = conf.backend;
    if (requested_backend == "slang" && !conf.dump_kernel && !conf.dry_run)
        throw CliUsageError("--backend slang is a shader codegen dialect for --dump-kernel/--dry-run; "
                            "runtime execution uses --backend auto|cuda|metal|vulkan|cpu");
    const bool cpu_dialect = requested_backend == "cpu";
    const GpuBackendKind backend_kind =
        cpu_dialect ? GpuBackendKind::Cuda
                    : gpu_backend_from_name(requested_backend == "auto"
                                                ? platform_default_gpu_backend()
                                                : requested_backend);

    uint32_t est_chunks = GPGKey::expected_hash_chunks(conf.algorithm);
    if (conf.dump_kernel) {
        if (cpu_dialect)
            throw CliUsageError("--dump-kernel requires a GPU backend (cuda|metal|vulkan); "
                                "the cpu backend has no kernel source");
        const char *sg = std::getenv("GPG_VULKAN_SUBGROUP");
        const bool dump_vk_subgroup = backend_kind == GpuBackendKind::Vulkan && sg && std::atoi(sg) != 0;
        std::cout << generate_fused_kernel(backend_kind, est_chunks, compiled, dump_vk_subgroup);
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
    const bool has_early_exit =
        popts.sha256 ? compiled.can_early_exit_r60 : compiled.can_early_exit_r75;
    const char *early_exit = !has_early_exit
                                 ? "OFF"
                                 : backend_kind == GpuBackendKind::Vulkan
                                       ? (std::getenv("GPG_VULKAN_SUBGROUP") &&
                                                  std::atoi(std::getenv("GPG_VULKAN_SUBGROUP")) != 0
                                              ? "ON (subgroup opt-in)"
                                              : "OFF (subgroup opt-in)")
                                       : "ON";
    printf("Pattern   : %zu clause%s | Round-%d Early-Exit: %s | Distinct vars: %s\n",
           compiled.clauses.size(),
           compiled.clauses.size() > 1 ? "s" : "",
           popts.sha256 ? 60 : 75,
           early_exit,
           conf.distinct_vars ? "ON" : "OFF");
    if (compiled.estimated_hit_probability > 0.0) {
        double expected_hashes = 1.0 / compiled.estimated_hit_probability;
        double diff_bits = std::max(0.0, compiled.estimated_difficulty_bits);
        printf("Difficulty: %.2f bits (~%.3g hashes per match)\n", diff_bits, expected_hashes);
        if (conf.dry_run && diff_bits > 64.0) {
            printf("Note      : at 10 GH/s this expects >50 years — consider a shorter pattern "
                   "or passing the GPU to your grandchildren.\n");
        }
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
        if (cpu_dialect) {
            printf("\n[Dry-run] CPU backend: no kernel dialect; candidates are evaluated by the "
                   "shared reference matcher (CompiledPattern::matches_cpu).\n");
        } else {
            printf("\n[Dry-run] Generated SWAR match predicates (%s dialect):\n%s",
                   gpu_backend_name(backend_kind),
                   generate_match_functions(backend_kind, compiled).c_str());
        }
        return 0;
    }

    if (conf.output.empty())
        throw CliUsageError("missing <output_dir> argument");

    std::error_code ec;
    fs::create_directories(conf.output, ec);
    if (ec || !fs::is_directory(conf.output)) {
        throw std::runtime_error("failed to create output directory '" + conf.output +
                                 "': " + (ec ? ec.message() : "path exists and is not a directory"));
    }
    {
        const platform_compat::PathStatus dir_st = platform_compat::path_status(conf.output);
        if (!platform_compat::is_directory_private(conf.output)) {
            if (dir_st.permission_bits_known) {
                fprintf(stderr,
                        "[WARN] output directory '%s' has loose permissions (%04o); recommend "
                        "chmod 700\n",
                        conf.output.c_str(), dir_st.permission_bits);
            } else {
                fprintf(stderr,
                        "[WARN] output directory '%s' is not restricted to the current user; "
                        "restrict its DACL to your account\n",
                        conf.output.c_str());
            }
        }
    }

    // Resolve the runtime backend once; "auto" probes every compiled backend (CPU last).
    const std::string backend = resolve_gpu_backend(requested_backend);
    {
        std::string compiled_list;
        for (const auto &name : available_gpu_backends()) {
            if (!compiled_list.empty()) compiled_list += ", ";
            compiled_list += name;
        }
        printf("Backend   : %s%s | available: %s\n", backend.c_str(),
               requested_backend == "auto" ? " (auto)" : "", compiled_list.c_str());
    }

    auto all_devs = list_gpu_devices(backend);
    auto selected_ids = parse_device_list(conf.device_spec, static_cast<int>(all_devs.size()), backend);

    const size_t n_cpu = conf.gpg_thread > 0
                             ? conf.gpg_thread
                             : std::max<size_t>(1, std::thread::hardware_concurrency());

    printf("Base time : %u | Window: %u s | Target matches: %s | CPU threads: %zu\n",
           base_time,
           conf.time_offset,
           conf.target_count == 0 ? "unlimited" : std::to_string(conf.target_count).c_str(),
           n_cpu);

    // Initialize device runners and JIT-compile fused kernels before starting the search.
    std::vector<std::unique_ptr<GpuDeviceRunner>> runners;
    runners.reserve(selected_ids.size());
    for (int id : selected_ids) {
        auto runner =
            create_gpu_runner(backend, id, conf.time_offset, conf.thread_per_block, compiled);
        runner->ensure_kernel_compiled(est_chunks);
        const auto &di = runner->device_info();
        printf("Device    : %s #%d [%s] %s (%s, block=%u)\n", di.is_gpu ? "GPU" : "CPU", di.ordinal,
               di.backend.c_str(), di.name.c_str(), di.detail.c_str(), conf.thread_per_block);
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

            constexpr int kPipelineSlots = GpuDeviceRunner::NUM_SLOTS;
            for (int slot = 0; slot < kPipelineSlots; slot++) {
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
                cur_slot = (cur_slot + 1) % kPipelineSlots;
            }

            // Drain remaining in-flight slot(s)
            for (int slot = 0; slot < kPipelineSlots; slot++) {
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

    // Progress reporter loop (250 ms cadence, cleanly separated from the device hot loop).
    // Interactive terminals get an in-place \r refresh; pipes/redirection get a plain periodic
    // line every 5 s (and the final summary), so logs stay readable.
    const bool tty_progress = platform_compat::isatty_stdout();
    auto last_periodic = std::chrono::steady_clock::now();
    while (!g_stop_signal && !stop_all.load(std::memory_order_relaxed)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
        uint64_t h = total_hashes.load(std::memory_order_relaxed);
        uint64_t m = total_matches.load(std::memory_order_relaxed);
        const auto now = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(now - t0).count();
        if (elapsed > 0.0 && h > 0) {
            double hps = static_cast<double>(h) / elapsed;
            double eta_sec = (compiled.estimated_hit_probability > 0.0 && hps > 0.0)
                                 ? (1.0 / (compiled.estimated_hit_probability * hps))
                                 : -1.0;
            char line[320];
            std::snprintf(line, sizeof(line),
                          "Speed: %s | Tested: %.2fM | Matches: %llu%s | Avg/match: %s",
                          format_speed(hps).c_str(), static_cast<double>(h) / 1e6,
                          static_cast<unsigned long long>(m),
                          conf.target_count > 0
                              ? ("/" + std::to_string(conf.target_count)).c_str()
                              : "",
                          format_eta(eta_sec).c_str());
            std::lock_guard<std::mutex> lk(io_mutex);
            if (stop_all.load(std::memory_order_relaxed))
                break;
            if (tty_progress) {
                printf("\r%-96s", line);
                fflush(stdout);
            } else if (now - last_periodic >= std::chrono::seconds(5)) {
                printf("%s\n", line);
                fflush(stdout);
                last_periodic = now;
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
            std::string inline_value;
            bool has_inline_value = false;
            // Long options accept both `--opt value` and `--opt=value`.
            if (arg.size() > 2 && arg[0] == '-' && arg[1] == '-') {
                const size_t eq = arg.find('=');
                if (eq != std::string::npos) {
                    inline_value = arg.substr(eq + 1);
                    arg.resize(eq);
                    has_inline_value = true;
                }
            }
            auto value = [&](const std::string &opt) -> std::string {
                if (has_inline_value) {
                    has_inline_value = false;
                    return inline_value;
                }
                return require_value(i, opt);
            };
            auto reject_inline = [&]() {
                if (has_inline_value)
                    throw CliUsageError("option '" + arg + "' does not take a value");
            };

            if (arg == "-h" || arg == "--help") {
                reject_inline();
                print_help();
                return 0;
            } else if (arg == "-a" || arg == "--algorithm") {
                conf.algorithm = value(arg);
                if (to_lower_ascii(conf.algorithm) == "list")
                    conf.list_algorithms = true;
            } else if (arg == "-b" || arg == "--base-time") {
                conf.base_time = parse_base_time(value(arg));
            } else if (arg == "-t" || arg == "--time-offset") {
                conf.time_offset = parse_duration_seconds(value(arg));
            } else if (arg == "-w" || arg == "--thread-per-block") {
                uint64_t tpb = parse_strict_u64(value(arg), arg);
                if (tpb < 32 || tpb > 1024 || (tpb % 32) != 0)
                    throw CliUsageError("--thread-per-block must be a multiple of 32 in [32, 1024]");
                conf.thread_per_block = static_cast<uint32_t>(tpb);
            } else if (arg == "-j" || arg == "--gpg-thread") {
                uint64_t j = parse_strict_u64(value(arg), arg);
                if (j == 0 || j > 1024)
                    throw CliUsageError("--gpg-thread must be in [1, 1024]");
                conf.gpg_thread = static_cast<size_t>(j);
            } else if (arg == "-n" || arg == "--count") {
                conf.target_count = parse_strict_u64(value(arg), arg);
            } else if (arg == "-d" || arg == "--device") {
                conf.device_spec = value(arg);
            } else if (arg == "-f" || arg == "--pattern-file") {
                conf.pattern_file = value(arg);
            } else if (arg == "--primary-key") {
                conf.primary_key_file = value(arg);
            } else if (arg == "-m" || arg == "--batch-mode") {
                // Backward-compatible: accept case-insensitive Y/N/YES/NO/TRUE/FALSE OR bare -m flag.
                // Intentionally does NOT swallow '0'/'1' so patterns like `-m 0 ./out` remain unambiguous.
                std::string mode;
                if (has_inline_value) {
                    mode = to_lower_ascii(inline_value);
                    has_inline_value = false;
                } else if (i + 1 < argc) {
                    std::string next_lo = to_lower_ascii(argv[i + 1]);
                    if (next_lo == "y" || next_lo == "yes" || next_lo == "true" ||
                        next_lo == "n" || next_lo == "no" || next_lo == "false") {
                        mode = next_lo;
                        i++;
                    }
                }
                if (mode == "y" || mode == "yes" || mode == "true") {
                    conf.target_count = 0;
                } else if (mode == "n" || mode == "no" || mode == "false") {
                    if (conf.target_count == 0) conf.target_count = 1;
                } else if (!mode.empty()) {
                    throw CliUsageError("--batch-mode expects Y or N (got '" + mode + "')");
                } else {
                    conf.target_count = 0;
                }
            } else if (arg == "--distinct-vars") {
                reject_inline();
                conf.distinct_vars = true;
            } else if (arg == "--dry-run") {
                reject_inline();
                conf.dry_run = true;
            } else if (arg == "--dump-kernel") {
                reject_inline();
                conf.dump_kernel = true;
            } else if (arg == "--backend") {
                conf.backend = to_lower_ascii(value(arg));
                if (conf.backend == "vk")
                    conf.backend = "vulkan"; // short alias
                if (conf.backend != "auto" && conf.backend != "cuda" && conf.backend != "metal" &&
                    conf.backend != "vulkan" && conf.backend != "slang" && conf.backend != "cpu")
                    throw CliUsageError(
                        "--backend must be auto, cuda, metal, vulkan (vk), slang, or cpu (got '" +
                        conf.backend + "')");
            } else if (arg == "--list-algorithms") {
                reject_inline();
                conf.list_algorithms = true;
            } else if (arg == "--device-info") {
                reject_inline();
                conf.device_info = true;
            } else if (arg == "--ssh-ca") {
                conf.ssh_ca_file = value(arg);
            } else if (arg == "--ssh-pubkey") {
                conf.ssh_pubkey_file = value(arg);
            } else if (arg == "--ssh-principals") {
                conf.ssh_principals = value(arg);
            } else if (arg == "--ssh-key-id") {
                conf.ssh_key_id = value(arg);
            } else if (arg == "--ssh-host-cert") {
                reject_inline();
                conf.ssh_host_cert = true;
            } else if (arg == "--ssh-ignore-case") {
                reject_inline();
                conf.ssh_ignore_case = true;
            } else if (arg == "--ssh-valid-after") {
                const std::string raw = to_lower_ascii(value(arg));
                conf.ssh_valid_after =
                    (raw == "now") ? static_cast<uint64_t>(std::time(nullptr))
                                   : parse_strict_u64(raw, "--ssh-valid-after");
            } else if (arg == "--ssh-valid-before") {
                const std::string raw = to_lower_ascii(value(arg));
                conf.ssh_valid_before =
                    (raw == "forever") ? 0xFFFFFFFFFFFFFFFFULL
                                       : parse_strict_u64(raw, "--ssh-valid-before");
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

        if (conf.list_algorithms) {
            print_algorithm_table();
            return 0;
        }

        if (conf.device_info) {
            print_device_info(conf.backend);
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
        platform_compat::disable_core_dumps();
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
