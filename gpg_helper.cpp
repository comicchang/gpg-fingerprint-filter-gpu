#include "gpg_helper.hpp"
#include "fast_25519.hpp"

#include <csignal>
#include <cstdio>
#include <cstring>
#include <memory>

extern "C" {
#include <pthread.h>
#include <signal.h>
}

using sexp_ptr = std::unique_ptr<gcry_sexp, decltype(&gcry_sexp_release)>;
using mpi_ptr = std::unique_ptr<gcry_mpi, decltype(&gcry_mpi_release)>;
using gcry_buf_ptr = std::unique_ptr<uint8_t, decltype(&gcry_free)>;

namespace {

// RFC 6637 §8 ECDH KDF parameters for Curve25519 (matches GnuPG default):
//   0x03 = length of following KDF fields (3 bytes)
//   0x01 = reserved version byte
//   0x08 = KDF hash algorithm: SHA-256
//   0x07 = KDF symmetric key-wrap algorithm: AES-128
static const std::vector<uint8_t> kCv25519KdfParams = {0x03, 0x01, 0x08, 0x07};

// Encodes a big-endian byte buffer as an OpenPGP MPI (2-byte big-endian bit length + trimmed bytes).
static std::vector<uint8_t> encode_pgp_mpi(const uint8_t *data, size_t len) {
    size_t off = 0;
    while (off < len && data[off] == 0)
        off++;
    if (off == len)
        return {0x00, 0x00};

    uint8_t first = data[off];
    unsigned int lead_bits = 0;
    while (lead_bits < 8 && ((first & (0x80u >> lead_bits)) == 0))
        lead_bits++;
    size_t nbits = (len - off) * 8 - lead_bits;

    std::vector<uint8_t> out;
    out.reserve(2 + (len - off));
    out.push_back(static_cast<uint8_t>((nbits >> 8) & 0xFF));
    out.push_back(static_cast<uint8_t>(nbits & 0xFF));
    out.insert(out.end(), data + off, data + len);
    return out;
}

static std::vector<uint8_t> load_key_param(const sexp_ptr &key, char name) {
    char tmp[2] = {name, 0};
    sexp_ptr n_sexp(gcry_sexp_find_token(key.get(), tmp, 0), gcry_sexp_release);
    if (n_sexp == nullptr)
        throw std::runtime_error(std::string("bad key parameter: ") + name);

    mpi_ptr mp(gcry_sexp_nth_mpi(n_sexp.get(), 1, GCRYMPI_FMT_USG), gcry_mpi_release);
    if (mp == nullptr)
        throw std::runtime_error(std::string("bad key parameter: ") + name);

    uint8_t *raw_buf = nullptr;
    size_t nbytes = 0;
    GCRY_CALL(gcry_mpi_aprint, GCRYMPI_FMT_PGP, &raw_buf, &nbytes, mp.get());
    gcry_buf_ptr buf(raw_buf, gcry_free);
    return std::vector<uint8_t>(buf.get(), buf.get() + nbytes);
}

static void init_gcrypt_once() {
    static bool initialized = []() {
        if (!gcry_control(GCRYCTL_INITIALIZATION_FINISHED_P)) {
            NULLABLE_CALL(gcry_check_version, GCRYPT_VERSION);
            GCRY_CALL(gcry_control, GCRYCTL_DISABLE_SECMEM, 0);
            GCRY_CALL(gcry_control, GCRYCTL_INITIALIZATION_FINISHED, 0);
        }
        return true;
    }();
    (void)initialized;
}

} // namespace

bool GPGKey::is_supported_algorithm(const std::string &algorithm) {
    return algorithm == "rsa" || algorithm == "rsa2048" || algorithm == "rsa3072" ||
           algorithm == "rsa4096" || algorithm == "nistp256" || algorithm == "nistp384" ||
           algorithm == "nistp521" || algorithm == "ed25519" || algorithm == "cv25519";
}

const char *GPGKey::supported_algorithms_help() {
    return "rsa|rsa2048|rsa3072|rsa4096|nistp256|nistp384|nistp521|ed25519|cv25519";
}

GPGKey::GPGKey(const std::string &algorithm) {
    init_gcrypt_once();

    // Fast lock-free path for Ed25519 & Cv25519 (~1000x higher multi-thread throughput than libgcrypt)
    if (algorithm == "ed25519") {
        pk_algo = PK_EDDSA;
        std::vector<uint8_t> curve_oid = {9, 0x2B, 0x06, 0x01, 0x04, 0x01, 0xDA, 0x47, 0x0F, 0x01};
        uint8_t seed[32], pub[32];
        fast25519::generate_ed25519_keypair(seed, pub);

        uint8_t q_raw[33];
        q_raw[0] = 0x40;
        std::memcpy(q_raw + 1, pub, 32);

        public_params.push_back(std::move(curve_oid));
        public_params.push_back(encode_pgp_mpi(q_raw, sizeof(q_raw)));
        private_params.push_back(encode_pgp_mpi(seed, sizeof(seed)));
        creation_time = 0;
        return;
    }

    if (algorithm == "cv25519") {
        pk_algo = PK_ECDH;
        std::vector<uint8_t> curve_oid = {0x0a, 0x2b, 0x06, 0x01, 0x04, 0x01, 0x97, 0x55, 0x01, 0x05, 0x01};
        uint8_t d_be[32], pub_le[32];
        fast25519::generate_cv25519_keypair(d_be, pub_le);

        uint8_t q_raw[33];
        q_raw[0] = 0x40;
        std::memcpy(q_raw + 1, pub_le, 32);

        public_params.push_back(std::move(curve_oid));
        public_params.push_back(encode_pgp_mpi(q_raw, sizeof(q_raw)));
        public_params.push_back(kCv25519KdfParams);
        private_params.push_back(encode_pgp_mpi(d_be, sizeof(d_be)));
        creation_time = 0;
        return;
    }

    std::string s_expr;
    std::vector<uint8_t> curve_oid;

    if (algorithm == "rsa" || algorithm == "rsa2048") {
        s_expr = "(genkey(rsa(nbits 4:2048)))";
        pk_algo = PK_RSA;
    } else if (algorithm == "rsa3072") {
        s_expr = "(genkey(rsa(nbits 4:3072)))";
        pk_algo = PK_RSA;
    } else if (algorithm == "rsa4096") {
        s_expr = "(genkey(rsa(nbits 4:4096)))";
        pk_algo = PK_RSA;
    } else if (algorithm == "nistp256") {
        s_expr = "(genkey(ecc(curve nistp256)(flags nocomp)))";
        curve_oid = {8, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x03, 0x01, 0x07};
        pk_algo = PK_ECDSA;
    } else if (algorithm == "nistp384") {
        s_expr = "(genkey(ecc(curve nistp384)(flags nocomp)))";
        curve_oid = {5, 0x2B, 0x81, 0x04, 0x00, 0x22};
        pk_algo = PK_ECDSA;
    } else if (algorithm == "nistp521") {
        s_expr = "(genkey(ecc(curve nistp521)(flags nocomp)))";
        curve_oid = {5, 0x2B, 0x81, 0x04, 0x00, 0x23};
        pk_algo = PK_ECDSA;
    } else {
        throw std::runtime_error("unsupported algorithm: " + algorithm);
    }

    gcry_sexp_t tmp = nullptr;
    GCRY_CALL(gcry_sexp_build, &tmp, nullptr, s_expr.c_str());
    sexp_ptr genkey_param(tmp, gcry_sexp_release);

    GCRY_CALL(gcry_pk_genkey, &tmp, genkey_param.get());
    sexp_ptr keypair(tmp, gcry_sexp_release);

    sexp_ptr public_key(gcry_sexp_find_token(keypair.get(), "public-key", 0), gcry_sexp_release);
    sexp_ptr private_key(gcry_sexp_find_token(keypair.get(), "private-key", 0), gcry_sexp_release);

    std::string private_param_names;
    std::string public_param_names;

    if (pk_algo == PK_RSA) {
        public_param_names = "ne";
        private_param_names = "dpqu";
    } else if (pk_algo == PK_ECDSA) {
        public_params.push_back(std::move(curve_oid));
        public_param_names = "q";
        private_param_names = "d";
    }

    for (char k : public_param_names)
        public_params.emplace_back(load_key_param(public_key, k));
    for (char k : private_param_names)
        private_params.emplace_back(load_key_param(private_key, k));

    creation_time = 0;
}

std::vector<uint8_t> GPGKey::load_fpr_hash_packet() const {
    std::vector<uint8_t> buf;
    uint16_t octet_count = 6;
    for (const auto &item : public_params)
        octet_count += static_cast<uint16_t>(item.size());

    buf.reserve(octet_count + 3);
    buf.push_back(0x99);
    buf.push_back(static_cast<uint8_t>(octet_count >> 8));
    buf.push_back(static_cast<uint8_t>(octet_count & 0xFF));

    // version 4
    buf.push_back(0x04);

    // key creation time (big-endian)
    buf.push_back(static_cast<uint8_t>((creation_time >> 24) & 0xFF));
    buf.push_back(static_cast<uint8_t>((creation_time >> 16) & 0xFF));
    buf.push_back(static_cast<uint8_t>((creation_time >> 8) & 0xFF));
    buf.push_back(static_cast<uint8_t>(creation_time & 0xFF));

    // algorithm
    buf.push_back(pk_algo);

    for (const auto &item : public_params)
        buf.insert(buf.end(), item.begin(), item.end());

    return buf;
}

std::vector<uint8_t> GPGKey::load_seckey_packet() const {
    std::vector<uint8_t> buf;
    uint32_t octet_count = 9;
    for (const auto &item : public_params)
        octet_count += static_cast<uint32_t>(item.size());
    for (const auto &item : private_params)
        octet_count += static_cast<uint32_t>(item.size());

    // RFC 4880 §4.2.1 Old-Format Tag 5 (Secret-Key) header & length:
    //   0x94 = 1-octet length (< 256)
    //   0x95 = 2-octet big-endian length (< 65536)
    //   0x96 = 4-octet big-endian length
    if (octet_count < 256) {
        buf.reserve(octet_count + 2);
        buf.push_back(0x94);
        buf.push_back(static_cast<uint8_t>(octet_count & 0xFF));
    } else if (octet_count < 65536) {
        buf.reserve(octet_count + 3);
        buf.push_back(0x95);
        buf.push_back(static_cast<uint8_t>((octet_count >> 8) & 0xFF));
        buf.push_back(static_cast<uint8_t>(octet_count & 0xFF));
    } else {
        buf.reserve(octet_count + 5);
        buf.push_back(0x96);
        buf.push_back(static_cast<uint8_t>((octet_count >> 24) & 0xFF));
        buf.push_back(static_cast<uint8_t>((octet_count >> 16) & 0xFF));
        buf.push_back(static_cast<uint8_t>((octet_count >> 8) & 0xFF));
        buf.push_back(static_cast<uint8_t>(octet_count & 0xFF));
    }

    // version 4
    buf.push_back(0x04);

    // key creation time
    buf.push_back(static_cast<uint8_t>((creation_time >> 24) & 0xFF));
    buf.push_back(static_cast<uint8_t>((creation_time >> 16) & 0xFF));
    buf.push_back(static_cast<uint8_t>((creation_time >> 8) & 0xFF));
    buf.push_back(static_cast<uint8_t>(creation_time & 0xFF));

    // algorithm
    buf.push_back(pk_algo);

    for (const auto &item : public_params)
        buf.insert(buf.end(), item.begin(), item.end());

    // string-to-key usage: 0 (unencrypted)
    buf.push_back(0);

    // private params + 16-bit checksum
    uint16_t csum = 0;
    for (const auto &item : private_params) {
        for (uint8_t n : item) {
            csum = static_cast<uint16_t>(csum + n);
            buf.push_back(n);
        }
    }

    buf.push_back(static_cast<uint8_t>((csum >> 8) & 0xFF));
    buf.push_back(static_cast<uint8_t>(csum & 0xFF));

    return buf;
}

void GPGKey::set_creation_time(uint32_t timestamp) {
    creation_time = timestamp;
}

std::array<uint8_t, 20> GPGKey::fingerprint_bytes() const {
    auto pkt = load_fpr_hash_packet();
    std::array<uint8_t, 20> digest{};
    gcry_md_hash_buffer(GCRY_MD_SHA1, digest.data(), pkt.data(), pkt.size());
    return digest;
}

std::string GPGKey::fingerprint_hex() const {
    static constexpr char kHex[] = "0123456789ABCDEF";
    auto digest = fingerprint_bytes();
    std::string out;
    out.reserve(40);
    for (uint8_t b : digest) {
        out.push_back(kHex[b >> 4]);
        out.push_back(kHex[b & 0x0F]);
    }
    return out;
}

GPGWorker::GPGWorker(size_t n_thread, const std::string &algo)
    : algorithm_(algo), key_stack_(n_thread > 0 ? n_thread * 4 : 1) {
    init_gcrypt_once();
    if (n_thread == 0)
        throw std::runtime_error("GPGWorker requires n_thread >= 1");
    if (!GPGKey::is_supported_algorithm(algo))
        throw std::runtime_error("unsupported algorithm: " + algo);

    // Block SIGINT/SIGTERM in the spawning thread so worker threads inherit the blocked mask
    // atomically without any startup race, then restore via RAII guard.
    sigset_t block_mask, old_mask;
    sigemptyset(&block_mask);
    sigaddset(&block_mask, SIGINT);
    sigaddset(&block_mask, SIGTERM);
    int sig_rc = pthread_sigmask(SIG_BLOCK, &block_mask, &old_mask);
    if (sig_rc != 0)
        throw std::runtime_error(std::string("pthread_sigmask(SIG_BLOCK) failed: ") + std::strerror(sig_rc));

    struct SigMaskGuard {
        sigset_t old;
        ~SigMaskGuard() { pthread_sigmask(SIG_SETMASK, &old, nullptr); }
    } sig_guard{old_mask};

    try {
        for (size_t i = 0; i < n_thread; i++) {
            threads_.emplace_back([this]() { worker(); });
        }
    } catch (...) {
        shutdown();
        throw;
    }
}

GPGWorker::~GPGWorker() noexcept {
    shutdown();
}

void GPGWorker::worker() {
    try {
        while (!shutdown_flag_.load(std::memory_order_relaxed)) {
            if (!key_stack_.emplace(algorithm_))
                break;
        }
    } catch (...) {
        {
            std::lock_guard<std::mutex> lk(err_mutex_);
            if (!worker_error_)
                worker_error_ = std::current_exception();
        }
        shutdown_flag_.store(true, std::memory_order_relaxed);
        key_stack_.close();
    }
}

std::optional<GPGKey> GPGWorker::recv_key() {
    auto res = key_stack_.pop();
    if (!res.has_value()) {
        std::lock_guard<std::mutex> lk(err_mutex_);
        if (worker_error_)
            std::rethrow_exception(worker_error_);
    }
    return res;
}

void GPGWorker::shutdown() noexcept {
    std::lock_guard<std::mutex> lk(shutdown_mutex_);
    shutdown_flag_.store(true, std::memory_order_relaxed);
    key_stack_.close();

    for (auto &t : threads_) {
        if (t.joinable())
            t.join();
    }
    threads_.clear();
}
