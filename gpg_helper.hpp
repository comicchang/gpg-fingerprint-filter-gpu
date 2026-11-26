#ifndef _GPG_HELPER_HPP_
#define _GPG_HELPER_HPP_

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

class GPGKey {
private:
    enum openpgp_pk_algos : uint8_t {
        PK_RSA = 1,
        PK_ECDH = 18,
        PK_ECDSA = 19,
        PK_EDDSA = 22,
    };

    openpgp_pk_algos pk_algo;
    uint32_t creation_time = 0;
    std::vector<std::vector<uint8_t>> private_params;
    std::vector<std::vector<uint8_t>> public_params;

public:
    explicit GPGKey(const std::string &algorithm);

    GPGKey(const GPGKey &) = delete;
    GPGKey &operator=(const GPGKey &) = delete;
    GPGKey(GPGKey &&) = default;
    GPGKey &operator=(GPGKey &&) = default;

    std::vector<uint8_t> load_fpr_hash_packet() const;
    std::vector<uint8_t> load_seckey_packet() const;
    void set_creation_time(uint32_t timestamp);
    uint32_t get_creation_time() const { return creation_time; }

    // Computes the exact 40-character uppercase hex OpenPGP v4 SHA-1 fingerprint.
    std::string fingerprint_hex() const;
    std::array<uint8_t, 20> fingerprint_bytes() const;

    // Algorithm metadata helpers (case-insensitive, ignores '-' and '_').
    static std::string normalize_algorithm(const std::string &algorithm);
    static bool is_supported_algorithm(const std::string &algorithm);
    static uint32_t expected_sha1_chunks(const std::string &algorithm);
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
