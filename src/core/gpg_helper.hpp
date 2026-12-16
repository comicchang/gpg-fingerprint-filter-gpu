#ifndef GPG_FILTER_GPG_HELPER_HPP_
#define GPG_FILTER_GPG_HELPER_HPP_

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <gcrypt.h>

#include "error_check.hpp"
#include "safe_stack.hpp"

#define GCRY_CALL(func, ...) \
    error_wrapper<gcry_error_t>(#func, (func)(__VA_ARGS__), GPG_ERR_NO_ERROR, gcry_strerror)

inline void secure_zero(void *ptr, size_t len) noexcept {
    if (!ptr || len == 0) return;
    volatile unsigned char *p = static_cast<volatile unsigned char *>(ptr);
    while (len--) {
        *p++ = 0;
    }
}

class GPGKey {
public:
    // Target-primary metadata for v6 x25519 graft runs. Never serialized into the key packet,
    // so the subkey's creation time and fingerprint are unaffected.
    struct V6PrimaryMetadata {
        uint32_t creation_time = 0;
        std::array<uint8_t, 32> fingerprint{};
        bool valid = false;
    };

private:
    enum openpgp_pk_algos : uint8_t {
        PK_RSA = 1,
        PK_ECDH = 18,
        PK_ECDSA = 19,
        PK_EDDSA = 22,
        PK_X25519 = 25,
        PK_ED25519 = 27,
    };

    openpgp_pk_algos pk_algo;
    uint8_t key_version = 4;
    uint32_t creation_time = 0;
    std::vector<std::vector<uint8_t>> private_params;
    std::vector<std::vector<uint8_t>> public_params;
    V6PrimaryMetadata primary_metadata_;
    // Original transferable secret key bytes when reconstructed by load_v6_ed25519_primary.
    std::vector<uint8_t> source_blob_;

    // Reconstructs an existing unprotected v6 Ed25519 key (load_v6_ed25519_primary).
    GPGKey(uint32_t timestamp, std::vector<uint8_t> public_key, std::vector<uint8_t> private_key);
    GPGKey(openpgp_pk_algos algorithm, uint8_t version, uint32_t timestamp,
           std::vector<std::vector<uint8_t>> public_key,
           std::vector<std::vector<uint8_t>> private_key);

public:
    explicit GPGKey(const std::string &algorithm);

    GPGKey(const GPGKey &) = delete;
    GPGKey &operator=(const GPGKey &) = delete;
    GPGKey(GPGKey &&) = default;
    GPGKey &operator=(GPGKey &&) = default;
    ~GPGKey() noexcept {
        for (auto &param : private_params) {
            secure_zero(param.data(), param.size());
        }
        secure_zero(source_blob_.data(), source_blob_.size());
    }

    std::vector<uint8_t> load_fpr_hash_packet() const;
    std::vector<uint8_t> load_seckey_packet() const;
    void set_creation_time(uint32_t timestamp);
    uint32_t get_creation_time() const { return creation_time; }
    bool is_v5() const { return key_version == 5; }
    bool is_v6() const { return key_version == 6; }
    bool is_sha256() const { return key_version == 5 || key_version == 6; }
    // True when this key is emitted as a Secret-Subkey packet for grafting.
    bool is_subkey() const { return (is_v6() && pk_algo == PK_X25519) ||
                                    (is_v5() && pk_algo == PK_ECDH); }

    // OpenPGP fingerprint: v4 = SHA-1; LibrePGP v5 and RFC 9580 v6 = SHA-256.
    std::array<uint8_t, 32> fingerprint_bytes() const;
    // Uppercase hex; 40 characters for v4 keys, 64 characters for v5/v6 keys.
    std::string fingerprint_hex() const;

    // Complete key file.
    //   v4: secret-key packet + legacy NONAME User ID.
    //   ed448: LibrePGP v5 primary, UID, and Ed448 self-certification.
    //   ed25519-v6: RFC 9580 transferable secret key and self-signatures.
    //   cv448/x25519-v6: standalone secret-subkey packet for later grafting.
    std::vector<uint8_t> export_secret_key() const;

    // Binds a v5 Cv448 or v6 X25519 subkey to its matching Ed448/Ed25519 primary.
    std::vector<uint8_t> export_certificate_with_subkey(const GPGKey &primary) const;

    // Parses the first unprotected v6 Ed25519 secret-key packet of a transferable secret key.
    static GPGKey load_v6_ed25519_primary(const std::vector<uint8_t> &transferable_secret_key);
    // Parses the first unprotected LibrePGP v5 Ed448 secret-key packet.
    static GPGKey load_v5_ed448_primary(const std::vector<uint8_t> &transferable_secret_key);

    // Reads the v6 Ed25519 primary key packet (public tag 6 or secret tag 5) of a certificate.
    static V6PrimaryMetadata read_v6_primary_metadata(const std::vector<uint8_t> &certificate);

    // The serialized key packet and fingerprint are never modified.
    bool set_primary_metadata(const V6PrimaryMetadata &metadata);
    const V6PrimaryMetadata &primary_metadata() const { return primary_metadata_; }

    // One row of the algorithm catalog shown by --list-algorithms. Derived from the same
    // alias table that normalizes user input, so the listing cannot drift from the parser.
    struct AlgorithmInfo {
        std::string canonical;
        std::string aliases;   // comma-separated alternative spellings (may be empty)
        uint8_t key_version = 4;
        uint32_t hash_chunks = 0; // SHA-1 chunks (v4) or SHA-256 blocks (v5/v6)
        bool encryption = false;  // ECDH/X25519/X448 encryption subkey
    };
    static std::vector<AlgorithmInfo> algorithm_catalog();

    // Algorithm metadata helpers (case-insensitive, ignores '-' and '_').
    static std::string normalize_algorithm(const std::string &algorithm);
    static bool is_supported_algorithm(const std::string &algorithm);
    static bool is_v5_algorithm(const std::string &algorithm);
    static bool is_v6_algorithm(const std::string &algorithm);
    static bool is_sha256_algorithm(const std::string &algorithm);
    // Fingerprint hash blocks the GPU must hash: SHA-256 blocks for v5/v6, SHA-1 chunks for v4.
    static uint32_t expected_hash_chunks(const std::string &algorithm);
    static const char *supported_algorithms_help();
};

class GPGWorker {
private:
    std::atomic<bool> shutdown_flag_{false};
    std::string algorithm_;
    SafeStack<GPGKey> key_stack_;
    std::mutex err_mutex_;
    std::exception_ptr worker_error_ = nullptr;
    std::mutex shutdown_mutex_;
    // Declared LAST so threads_ is always destroyed before key_stack_ and synchronization primitives.
    std::deque<std::thread> threads_;

    void worker();

public:
    explicit GPGWorker(size_t n_thread, const std::string &algo);

    GPGWorker(const GPGWorker &) = delete;
    GPGWorker &operator=(const GPGWorker &) = delete;

    ~GPGWorker() noexcept;

    // Returns std::nullopt if shutdown() was called; rethrows any captured worker exception.
    std::optional<GPGKey> recv_key();
    void shutdown() noexcept;
};

#endif
