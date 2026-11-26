#include "gpg_helper.hpp"
#include "fast_25519.hpp"

#include <cctype>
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

// RFC 6637 §8 / GnuPG default ECDH KDF parameters: {0x03 (len), 0x01 (ver), hash_id, kek_cipher_id}
//   256-bit curves (cv25519, nistp256, brainpoolP256r1): SHA-256 (0x08) + AES-128 (0x07)
//   384-bit curves (nistp384, brainpoolP384r1):          SHA-384 (0x09) + AES-256 (0x09)
//   512/521-bit curves (nistp521, brainpoolP512r1):      SHA-512 (0x0A) + AES-256 (0x09)
static const std::vector<uint8_t> kKdf256 = {0x03, 0x01, 0x08, 0x07};
static const std::vector<uint8_t> kKdf384 = {0x03, 0x01, 0x09, 0x09};
static const std::vector<uint8_t> kKdf512 = {0x03, 0x01, 0x0A, 0x09};

struct AlgoSpec {
    const char *canonical;
    uint8_t pk_algo;       // 1=RSA, 18=ECDH, 19=ECDSA, 22=EDDSA
    uint32_t est_chunks;   // Expected SHA-1 64-byte chunk count
    const char *s_expr;    // libgcrypt genkey s-expr (nullptr for fast25519)
    std::vector<uint8_t> curve_oid;
    std::vector<uint8_t> kdf_params;
};

static std::string strip_and_lower(const std::string &s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c != '-' && c != '_')
            out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return out;
}

static const AlgoSpec *lookup_algo_spec(const std::string &algorithm) {
    static const std::vector<uint8_t> kOidNistP256      = {8, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x03, 0x01, 0x07};
    static const std::vector<uint8_t> kOidNistP384      = {5, 0x2B, 0x81, 0x04, 0x00, 0x22};
    static const std::vector<uint8_t> kOidNistP521      = {5, 0x2B, 0x81, 0x04, 0x00, 0x23};
    static const std::vector<uint8_t> kOidEd25519       = {9, 0x2B, 0x06, 0x01, 0x04, 0x01, 0xDA, 0x47, 0x0F, 0x01};
    static const std::vector<uint8_t> kOidCv25519       = {0x0a, 0x2b, 0x06, 0x01, 0x04, 0x01, 0x97, 0x55, 0x01, 0x05, 0x01};
    static const std::vector<uint8_t> kOidBrainpoolP256 = {9, 0x2B, 0x24, 0x03, 0x03, 0x02, 0x08, 0x01, 0x01, 0x07};
    static const std::vector<uint8_t> kOidBrainpoolP384 = {9, 0x2B, 0x24, 0x03, 0x03, 0x02, 0x08, 0x01, 0x01, 0x0B};
    static const std::vector<uint8_t> kOidBrainpoolP512 = {9, 0x2B, 0x24, 0x03, 0x03, 0x02, 0x08, 0x01, 0x01, 0x0D};
    static const std::vector<uint8_t> kOidSecp256k1     = {5, 0x2B, 0x81, 0x04, 0x00, 0x0A};

    static const AlgoSpec kRsa2048        = {"rsa2048",          1,  5, "(genkey(rsa(nbits 4:2048)))", {}, {}};
    static const AlgoSpec kRsa3072        = {"rsa3072",          1,  7, "(genkey(rsa(nbits 4:3072)))", {}, {}};
    static const AlgoSpec kRsa4096        = {"rsa4096",          1,  9, "(genkey(rsa(nbits 4:4096)))", {}, {}};
    static const AlgoSpec kNistP256       = {"nistp256",         19, 2, "(genkey(ecc(curve nistp256)(flags nocomp)))", kOidNistP256, {}};
    static const AlgoSpec kNistP384       = {"nistp384",         19, 2, "(genkey(ecc(curve nistp384)(flags nocomp)))", kOidNistP384, {}};
    static const AlgoSpec kNistP521       = {"nistp521",         19, 3, "(genkey(ecc(curve nistp521)(flags nocomp)))", kOidNistP521, {}};
    static const AlgoSpec kNistP256Ecdh   = {"nistp256ecdh",     18, 2, "(genkey(ecc(curve nistp256)(flags nocomp)))", kOidNistP256, kKdf256};
    static const AlgoSpec kNistP384Ecdh   = {"nistp384ecdh",     18, 2, "(genkey(ecc(curve nistp384)(flags nocomp)))", kOidNistP384, kKdf384};
    static const AlgoSpec kNistP521Ecdh   = {"nistp521ecdh",     18, 3, "(genkey(ecc(curve nistp521)(flags nocomp)))", kOidNistP521, kKdf512};
    static const AlgoSpec kEd25519        = {"ed25519",          22, 1, nullptr, kOidEd25519, {}};
    static const AlgoSpec kCv25519        = {"cv25519",          18, 2, nullptr, kOidCv25519, kKdf256};
    static const AlgoSpec kBrainpool256   = {"brainpoolp256r1",  19, 2, "(genkey(ecc(curve brainpoolP256r1)(flags nocomp)))", kOidBrainpoolP256, {}};
    static const AlgoSpec kBrainpool384   = {"brainpoolp384r1",  19, 2, "(genkey(ecc(curve brainpoolP384r1)(flags nocomp)))", kOidBrainpoolP384, {}};
    static const AlgoSpec kBrainpool512   = {"brainpoolp512r1",  19, 3, "(genkey(ecc(curve brainpoolP512r1)(flags nocomp)))", kOidBrainpoolP512, {}};
    static const AlgoSpec kBrainpool256Dh = {"brainpoolp256r1ecdh", 18, 2, "(genkey(ecc(curve brainpoolP256r1)(flags nocomp)))", kOidBrainpoolP256, kKdf256};
    static const AlgoSpec kBrainpool384Dh = {"brainpoolp384r1ecdh", 18, 3, "(genkey(ecc(curve brainpoolP384r1)(flags nocomp)))", kOidBrainpoolP384, kKdf384};
    static const AlgoSpec kBrainpool512Dh = {"brainpoolp512r1ecdh", 18, 3, "(genkey(ecc(curve brainpoolP512r1)(flags nocomp)))", kOidBrainpoolP512, kKdf512};
    static const AlgoSpec kSecp256k1     = {"secp256k1",       19, 2, "(genkey(ecc(curve secp256k1)(flags nocomp)))", kOidSecp256k1, {}};

    std::string a = strip_and_lower(algorithm);
    if (a == "rsa" || a == "rsa2048") return &kRsa2048;
    if (a == "rsa3072") return &kRsa3072;
    if (a == "rsa4096") return &kRsa4096;
    if (a == "nistp256") return &kNistP256;
    if (a == "nistp384") return &kNistP384;
    if (a == "nistp521") return &kNistP521;
    if (a == "nistp256ecdh") return &kNistP256Ecdh;
    if (a == "nistp384ecdh") return &kNistP384Ecdh;
    if (a == "nistp521ecdh") return &kNistP521Ecdh;
    if (a == "ed25519") return &kEd25519;
    if (a == "cv25519" || a == "x25519") return &kCv25519;
    if (a == "brainpool256" || a == "brainpoolp256" || a == "brainpoolp256r1") return &kBrainpool256;
    if (a == "brainpool384" || a == "brainpoolp384" || a == "brainpoolp384r1") return &kBrainpool384;
    if (a == "brainpool512" || a == "brainpoolp512" || a == "brainpoolp512r1" || a == "p512") return &kBrainpool512;
    if (a == "brainpool256ecdh" || a == "brainpoolp256ecdh" || a == "brainpoolp256r1ecdh") return &kBrainpool256Dh;
    if (a == "brainpool384ecdh" || a == "brainpoolp384ecdh" || a == "brainpoolp384r1ecdh") return &kBrainpool384Dh;
    if (a == "brainpool512ecdh" || a == "brainpoolp512ecdh" || a == "brainpoolp512r1ecdh" || a == "p512ecdh") return &kBrainpool512Dh;
    if (a == "secp256k1") return &kSecp256k1;
    return nullptr;
}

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

std::string GPGKey::normalize_algorithm(const std::string &algorithm) {
    const AlgoSpec *spec = lookup_algo_spec(algorithm);
    return spec ? std::string(spec->canonical) : std::string();
}

bool GPGKey::is_supported_algorithm(const std::string &algorithm) {
    return lookup_algo_spec(algorithm) != nullptr;
}

uint32_t GPGKey::expected_sha1_chunks(const std::string &algorithm) {
    const AlgoSpec *spec = lookup_algo_spec(algorithm);
    if (!spec)
        throw std::runtime_error("unsupported algorithm: " + algorithm);
    return spec->est_chunks;
}

const char *GPGKey::supported_algorithms_help() {
    return "rsa|rsa2048|rsa3072|rsa4096|ed25519|cv25519(x25519)|"
           "nistp256|nistp384|nistp521|brainpool256|brainpool384|brainpool512(p512)|secp256k1 "
           "(append 'ecdh' for NIST/Brainpool encryption subkeys)";
}

GPGKey::GPGKey(const std::string &algorithm) {
    init_gcrypt_once();

    const AlgoSpec *spec = lookup_algo_spec(algorithm);
    if (!spec)
        throw std::runtime_error("unsupported algorithm: " + algorithm);

    pk_algo = static_cast<openpgp_pk_algos>(spec->pk_algo);

    // Fast lock-free path for Ed25519 & Cv25519 (~380x/core faster than libgcrypt)
    if (spec->s_expr == nullptr && pk_algo == PK_EDDSA) {
        uint8_t seed[32], pub[32];
        fast25519::generate_ed25519_keypair(seed, pub);

        uint8_t q_raw[33];
        q_raw[0] = 0x40;
        std::memcpy(q_raw + 1, pub, 32);

        public_params.push_back(spec->curve_oid);
        public_params.push_back(encode_pgp_mpi(q_raw, sizeof(q_raw)));
        private_params.push_back(encode_pgp_mpi(seed, sizeof(seed)));
        creation_time = 0;
        return;
    }

    if (spec->s_expr == nullptr && pk_algo == PK_ECDH) {
        uint8_t d_be[32], pub_le[32];
        fast25519::generate_cv25519_keypair(d_be, pub_le);

        uint8_t q_raw[33];
        q_raw[0] = 0x40;
        std::memcpy(q_raw + 1, pub_le, 32);

        public_params.push_back(spec->curve_oid);
        public_params.push_back(encode_pgp_mpi(q_raw, sizeof(q_raw)));
        public_params.push_back(spec->kdf_params);
        private_params.push_back(encode_pgp_mpi(d_be, sizeof(d_be)));
        creation_time = 0;
        return;
    }

    gcry_sexp_t tmp = nullptr;
    GCRY_CALL(gcry_sexp_build, &tmp, nullptr, spec->s_expr);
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
    } else if (pk_algo == PK_ECDSA || pk_algo == PK_ECDH) {
        public_params.push_back(spec->curve_oid);
        public_param_names = "q";
        private_param_names = "d";
    }

    for (char k : public_param_names)
        public_params.emplace_back(load_key_param(public_key, k));

    if (pk_algo == PK_ECDH)
        public_params.push_back(spec->kdf_params);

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
