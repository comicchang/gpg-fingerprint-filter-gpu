#ifndef GPG_FILTER_SSH_VANITY_HPP_
#define GPG_FILTER_SSH_VANITY_HPP_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "pattern_compiler.hpp"

namespace ssh_vanity {

// Compiles a Base64 pattern targeting OpenSSH `SHA256:<43-char Base64>` fingerprints via the
// shared `pattern_compiler` (`opts.base64 = true`, `opts.sha256 = true`).
CompiledPattern compile_ssh_pattern_spec(const std::string &input,
                                         bool ignore_case = false,
                                         bool early_exit_r60 = true);

// Builds the `ssh-rsa` public key wire blob (`string "ssh-rsa" || mpint e || mpint n`) for `e`.
std::vector<uint8_t> build_ssh_rsa_pub_blob(uint32_t e, const std::vector<uint8_t> &n_be);

// Formats SHA-256 of an SSH wire blob as unpadded 43-char Base64 (without `"SHA256:"` prefix)
// or full `"SHA256:<43-char Base64>"`.
std::string sha256_base64_unpadded(const uint8_t *data, size_t len);
std::string format_ssh_fingerprint(const uint8_t *data, size_t len);

// Returns true when `algorithm` is one of the supported SSH vanity modes:
//   Keys : ssh-ed25519, ssh-nistp256, ssh-nistp384, ssh-nistp521,
//          ssh-rsa2048 (ssh-rsa/rsa-sha2-256/rsa-sha2-512), ssh-rsa3072, ssh-rsa4096
//   Certs: ssh-cert (ssh-ed25519-cert), ssh-rsa-cert,
//          ssh-nistp256-cert, ssh-nistp384-cert, ssh-nistp521-cert
bool is_ssh_algorithm(const std::string &algorithm);
std::string normalize_ssh_algorithm(const std::string &algorithm);

struct SshCliConfig {
    std::string algorithm;          // normalized SSH algorithm name
    std::string pattern;
    std::string output_dir;
    std::string backend = "auto";   // auto | cuda | metal | vulkan | slang | cpu
    std::string device_spec = "0";  // device ordinal list or "all"
    uint32_t thread_per_block = 256u;
    std::string ssh_ca_file;        // Optional existing OpenSSH ECDSA P-256 or Ed25519 CA private key
    std::string ssh_pubkey_file;    // Optional existing user/host `.pub` file to certify
    std::string principals = "user"; // Comma-separated certificate principals for *-cert
    std::string key_id = "vanity-cert";
    bool host_cert = false;         // true => SSH_CERT_TYPE_HOST (2), false => SSH_CERT_TYPE_USER (1)
    bool ignore_case = false;
    bool dry_run = false;
    bool dump_kernel = false;
    size_t threads = 0;
    uint64_t target_count = 1;
    uint64_t valid_after = 0;       // 0 => default (now - 60s)
    uint64_t valid_before = 0xFFFFFFFFFFFFFFFFULL; // default forever
};

// Executes `--dry-run`, `--dump-kernel`, or multi-threaded / multi-GPU SSH vanity generation.
int run_ssh_vanity_cli(const SshCliConfig &conf, volatile int *stop_signal_ptr = nullptr);

// Low-level programmatic entry points (also used directly by tests/test_all.cpp):
struct GeneratedSshMaterial {
    std::string fingerprint;        // "SHA256:<43 chars>" matched by the vanity search
    std::string openssh_key_fpr;    // "SHA256:<43 chars>" reported by `ssh-keygen -lf` (underlying key)
    std::string cert_blob_fpr;      // "SHA256:<43 chars>" over the full `*-cert-v01@openssh.com` wire blob
    std::string private_key_pem;    // Standard `-----BEGIN OPENSSH PRIVATE KEY-----` (empty if external pubkey certified)
    std::string public_key_line;    // `<type> <base64> <comment>\n`
    std::string cert_line;          // `<type>-cert-v01@openssh.com <base64> <comment>\n` (for *-cert)
    std::string ca_private_key_pem; // Populated when *-cert auto-generates an ECDSA P-256 CA key
    std::string ca_public_key_line;
    uint64_t attempts = 0;
};

GeneratedSshMaterial search_ssh_ed25519_vanity(const CompiledPattern &pattern,
                                               size_t n_threads = 0,
                                               const std::string &comment = "vanity",
                                               volatile int *stop_signal = nullptr);

// Supports curve_bits = 256 (nistp256), 384 (nistp384), 521 (nistp521).
GeneratedSshMaterial search_ssh_ecdsa_vanity(const CompiledPattern &pattern,
                                             unsigned int curve_bits = 256,
                                             size_t n_threads = 0,
                                             const std::string &comment = "vanity",
                                             volatile int *stop_signal = nullptr);

GeneratedSshMaterial search_ssh_rsa_vanity(const CompiledPattern &pattern,
                                           unsigned int rsa_bits = 2048,
                                           size_t n_threads = 0,
                                           const std::string &comment = "vanity",
                                           volatile int *stop_signal = nullptr,
                                           const std::string &backend = "cpu",
                                           const std::string &device_spec = "0",
                                           uint32_t thread_per_block = 256u);

GeneratedSshMaterial search_ssh_cert_vanity(const CompiledPattern &pattern,
                                            size_t n_threads = 0,
                                            const std::string &principals_csv = "user",
                                            const std::string &key_id = "vanity-cert",
                                            bool host_cert = false,
                                            const std::string &existing_user_pub_line = "",
                                            const std::string &existing_ca_priv_pem = "",
                                            uint64_t valid_after = 0,
                                            uint64_t valid_before = 0xFFFFFFFFFFFFFFFFULL,
                                            const std::string &key_algo = "ssh-ed25519",
                                            volatile int *stop_signal = nullptr,
                                            const std::string &backend = "cpu",
                                            const std::string &device_spec = "0",
                                            uint32_t thread_per_block = 256u);

} // namespace ssh_vanity

#endif
