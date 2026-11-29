#include "gpg_helper.hpp"
#include "fast_25519.hpp"

#include <cctype>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <memory>

#ifndef _WIN32
extern "C" {
#include <pthread.h>
#include <signal.h>
}
#endif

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
    uint8_t pk_algo;       // 1=RSA, 18=ECDH, 19=ECDSA, 22=EDDSA, 25=X25519(v6), 27=Ed25519(v6)
    uint32_t est_chunks;   // Expected fingerprint hash block count
    const char *s_expr;    // libgcrypt genkey s-expr (nullptr for fast25519)
    std::vector<uint8_t> curve_oid;
    std::vector<uint8_t> kdf_params;
    uint8_t key_version = 4;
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
    static const std::vector<uint8_t> kOidX448          = {3, 0x2B, 0x65, 0x6F};
    static const std::vector<uint8_t> kOidEd448         = {3, 0x2B, 0x65, 0x71};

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
    static const AlgoSpec kSecp256k1      = {"secp256k1",        19, 2, "(genkey(ecc(curve secp256k1)(flags nocomp)))", kOidSecp256k1, {}};
    static const AlgoSpec kEd448          = {"ed448",            22, 2, "(genkey(ecc(curve Ed448)(flags comp)))", kOidEd448, {}, 5};
    static const AlgoSpec kCv448          = {"cv448",            18, 2, "(genkey(ecc(curve X448)(flags comp)))", kOidX448, kKdf512, 5};
    static const AlgoSpec kEd25519V6      = {"ed25519-v6",       27, 1, nullptr, {}, {}, 6};
    static const AlgoSpec kX25519V6       = {"x25519-v6",        25, 1, nullptr, {}, {}, 6};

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
    if (a == "ed448") return &kEd448;
    if (a == "cv448" || a == "x448") return &kCv448;
    if (a == "ed25519v6") return &kEd25519V6;
    if (a == "x25519v6") return &kX25519V6;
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

static const uint8_t kV6Uid[] = {'N', 'O', 'N', 'A', 'M', 'E'};

static void append_be16(std::vector<uint8_t> &out, uint16_t v) {
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    out.push_back(static_cast<uint8_t>(v & 0xFF));
}

static void append_be32(std::vector<uint8_t> &out, uint32_t v) {
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    out.push_back(static_cast<uint8_t>(v & 0xFF));
}

static void append_be64(std::vector<uint8_t> &out, uint64_t v) {
    for (int i = 7; i >= 0; --i)
        out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
}

// ---------------------------------------------------------------------------
// RFC 9580 version 6 & LibrePGP version 5 keys and signatures
// ---------------------------------------------------------------------------

static uint32_t read_be32(const uint8_t *p) {
    return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
}

// RFC 9580 §5.5.2.3: version, creation time, algorithm, 4-octet material count, material.
static std::vector<uint8_t> v6_key_body(uint8_t algo, uint32_t timestamp, const std::vector<uint8_t> &public_key) {
    std::vector<uint8_t> body;
    body.reserve(10 + public_key.size());
    body.push_back(0x06);
    append_be32(body, timestamp);
    body.push_back(algo);
    append_be32(body, static_cast<uint32_t>(public_key.size()));
    body.insert(body.end(), public_key.begin(), public_key.end());
    return body;
}

// RFC 9580 §5.5.4.3: 0x9B, 4-octet packet length, entire public key packet body.
static std::vector<uint8_t> v6_key_prefix(const std::vector<uint8_t> &body) {
    std::vector<uint8_t> out;
    out.reserve(body.size() + 5);
    out.push_back(0x9B);
    append_be32(out, static_cast<uint32_t>(body.size()));
    out.insert(out.end(), body.begin(), body.end());
    return out;
}

static std::array<uint8_t, 32> v6_fingerprint(const std::vector<uint8_t> &body) {
    auto prefix = v6_key_prefix(body);
    std::array<uint8_t, 32> digest{};
    gcry_md_hash_buffer(GCRY_MD_SHA256, digest.data(), prefix.data(), prefix.size());
    return digest;
}

// New-format packet header (tag 2, 5, 7 or 13) with 1/2/5-octet definite length.
static std::vector<uint8_t> make_v6_packet(uint8_t tag, const std::vector<uint8_t> &body) {
    std::vector<uint8_t> out;
    out.reserve(body.size() + 6);
    out.push_back(static_cast<uint8_t>(0xC0 | tag));
    size_t n = body.size();
    if (n < 192) {
        out.push_back(static_cast<uint8_t>(n));
    } else if (n < 8384) {
        out.push_back(static_cast<uint8_t>(((n - 192) >> 8) + 192));
        out.push_back(static_cast<uint8_t>((n - 192) & 0xFF));
    } else {
        out.push_back(0xFF);
        append_be32(out, static_cast<uint32_t>(n));
    }
    out.insert(out.end(), body.begin(), body.end());
    return out;
}

static void append_v6_subpacket(std::vector<uint8_t> &out, uint8_t type, const std::vector<uint8_t> &body) {
    size_t len = body.size() + 1; // encoded type octet + body
    if (len >= 192)
        throw std::runtime_error("v6 signature subpacket too large");
    out.push_back(static_cast<uint8_t>(len));
    out.push_back(type);
    out.insert(out.end(), body.begin(), body.end());
}

// Self-signature attributes: SEIPDv1+SEIPDv2 support, AES256/AES128, SHA-512/SHA-256, no compression.
static std::vector<uint8_t> v6_primary_sig_extras() {
    std::vector<uint8_t> extras;
    append_v6_subpacket(extras, 0x1E, {0x09});   // Features
    append_v6_subpacket(extras, 0x0B, {9, 7});   // Preferred symmetric algorithms
    append_v6_subpacket(extras, 0x15, {10, 8});  // Preferred hash algorithms
    append_v6_subpacket(extras, 0x16, {0x00});   // Preferred compression algorithms
    return extras;
}

static std::vector<uint8_t> v6_features_extra() {
    std::vector<uint8_t> extras;
    append_v6_subpacket(extras, 0x1E, {0x09});
    return extras;
}

// Appends one 32-byte Ed25519 signature component (r or s), left-padded as required by RFC 9580.
static void append_eddsa_component(std::vector<uint8_t> &out, const sexp_ptr &sig, const char *name) {
    sexp_ptr token(gcry_sexp_find_token(sig.get(), name, 0), gcry_sexp_release);
    if (token == nullptr)
        throw std::runtime_error(std::string("missing Ed25519 signature component: ") + name);

    size_t len = 0;
    void *raw = gcry_sexp_nth_buffer(token.get(), 1, &len);
    if (raw == nullptr)
        throw std::runtime_error(std::string("bad Ed25519 signature component: ") + name);
    gcry_buf_ptr buf(static_cast<uint8_t *>(raw), gcry_free);

    size_t start = 0;
    while (start < len && buf.get()[start] == 0)
        start++;
    size_t n = len - start;
    if (n > 32)
        throw std::runtime_error(std::string("oversized Ed25519 signature component: ") + name);
    out.insert(out.end(), 32 - n, 0);
    out.insert(out.end(), buf.get() + start, buf.get() + len);
}

// Pure Ed25519 over the OpenPGP digest, matching GnuPG's gcry_pk_sign invocation.
static std::vector<uint8_t> ed25519_sign_digest(const std::vector<uint8_t> &seed,
                                                const std::vector<uint8_t> &public_key,
                                                const uint8_t digest[32]) {
    init_gcrypt_once();

    gcry_sexp_t tmp = nullptr;
    GCRY_CALL(gcry_sexp_build, &tmp, nullptr,
              "(private-key(ecc(curve Ed25519)(flags eddsa)(q %b)(d %b)))",
              static_cast<int>(public_key.size()), public_key.data(),
              static_cast<int>(seed.size()), seed.data());
    sexp_ptr key(tmp, gcry_sexp_release);

    GCRY_CALL(gcry_sexp_build, &tmp, nullptr,
              "(data(flags eddsa)(hash-algo sha512)(value %b))", 32, digest);
    sexp_ptr data(tmp, gcry_sexp_release);

    GCRY_CALL(gcry_pk_sign, &tmp, data.get(), key.get());
    sexp_ptr sig(tmp, gcry_sexp_release);

    std::vector<uint8_t> out;
    out.reserve(64);
    append_eddsa_component(out, sig, "r");
    append_eddsa_component(out, sig, "s");
    return out;
}

// Builds a version 6 Ed25519 signature packet (RFC 9580 §5.2.3/§5.2.4) over hash_prefix.
// hash_prefix must already contain the key packet(s) [and User ID for 0x13], without salt.
static std::vector<uint8_t> make_v6_signature(uint8_t sig_type, uint8_t key_flags, uint32_t sig_time,
                                              const std::vector<uint8_t> &hash_prefix,
                                              const std::vector<uint8_t> &extra_hashed,
                                              const std::vector<uint8_t> &seed,
                                              const std::vector<uint8_t> &public_key,
                                              const std::array<uint8_t, 32> &issuer_fpr) {
    std::vector<uint8_t> hashed;
    {
        std::vector<uint8_t> body;
        append_be32(body, sig_time);
        append_v6_subpacket(hashed, 0x02, body); // Signature Creation Time
    }
    {
        std::vector<uint8_t> body;
        body.push_back(0x06);
        body.insert(body.end(), issuer_fpr.begin(), issuer_fpr.end());
        append_v6_subpacket(hashed, 0x21, body); // Issuer Fingerprint (v6)
    }
    append_v6_subpacket(hashed, 0x1B, {key_flags}); // Key Flags
    hashed.insert(hashed.end(), extra_hashed.begin(), extra_hashed.end());

    std::vector<uint8_t> sigdata;
    sigdata.reserve(hashed.size() + 8);
    sigdata.push_back(0x06); // version
    sigdata.push_back(sig_type);
    sigdata.push_back(0x1B); // Ed25519
    sigdata.push_back(0x08); // SHA-256
    append_be32(sigdata, static_cast<uint32_t>(hashed.size()));
    sigdata.insert(sigdata.end(), hashed.begin(), hashed.end());

    uint8_t salt[16];
    fast25519::fill_random_bytes(salt, sizeof(salt));

    std::vector<uint8_t> hashbuf;
    hashbuf.reserve(sizeof(salt) + hash_prefix.size() + sigdata.size() + 6);
    hashbuf.insert(hashbuf.end(), salt, salt + sizeof(salt));
    hashbuf.insert(hashbuf.end(), hash_prefix.begin(), hash_prefix.end());
    hashbuf.insert(hashbuf.end(), sigdata.begin(), sigdata.end());
    hashbuf.push_back(0x06);
    hashbuf.push_back(0xFF);
    append_be32(hashbuf, static_cast<uint32_t>(sigdata.size()));

    uint8_t digest[32];
    gcry_md_hash_buffer(GCRY_MD_SHA256, digest, hashbuf.data(), hashbuf.size());

    std::vector<uint8_t> body = sigdata;
    append_be32(body, 0); // unhashed subpacket count
    body.push_back(digest[0]);
    body.push_back(digest[1]);
    body.push_back(static_cast<uint8_t>(sizeof(salt)));
    body.insert(body.end(), salt, salt + sizeof(salt));
    auto sig = ed25519_sign_digest(seed, public_key, digest);
    body.insert(body.end(), sig.begin(), sig.end());
    return make_v6_packet(2, body);
}

// Iterates over OpenPGP packets, filling tag and body range. Returns false at end of data.
static bool next_packet(const std::vector<uint8_t> &data, size_t &off,
                        uint8_t &tag, size_t &body_off, size_t &body_len) {
    if (off >= data.size())
        return false;
    uint8_t ctb = data[off++];
    if (!(ctb & 0x80))
        throw std::runtime_error("invalid OpenPGP packet header");

    if (ctb & 0x40) {
        tag = static_cast<uint8_t>(ctb & 0x3F);
        if (off >= data.size())
            throw std::runtime_error("truncated OpenPGP packet length");
        uint8_t l0 = data[off++];
        if (l0 < 192) {
            body_len = l0;
        } else if (l0 < 224) {
            if (off >= data.size())
                throw std::runtime_error("truncated OpenPGP packet length");
            body_len = (static_cast<size_t>(l0 - 192) << 8) + data[off++] + 192;
        } else if (l0 == 0xFF) {
            if (off + 4 > data.size())
                throw std::runtime_error("truncated OpenPGP packet length");
            body_len = read_be32(data.data() + off);
            off += 4;
        } else {
            throw std::runtime_error("partial OpenPGP packet lengths are not supported");
        }
    } else {
        tag = static_cast<uint8_t>((ctb >> 2) & 0x0F);
        switch (ctb & 0x03) {
        case 0:
            if (off >= data.size())
                throw std::runtime_error("truncated OpenPGP packet length");
            body_len = data[off++];
            break;
        case 1:
            if (off + 2 > data.size())
                throw std::runtime_error("truncated OpenPGP packet length");
            body_len = (static_cast<size_t>(data[off]) << 8) | data[off + 1];
            off += 2;
            break;
        case 2:
            if (off + 4 > data.size())
                throw std::runtime_error("truncated OpenPGP packet length");
            body_len = read_be32(data.data() + off);
            off += 4;
            break;
        default:
            body_len = data.size() - off; // indeterminate length: rest of the data
            break;
        }
    }

    if (body_len > data.size() - off)
        throw std::runtime_error("truncated OpenPGP packet body");
    body_off = off;
    off += body_len;
    return true;
}


// ---------------------------------------------------------------------------
// LibrePGP version 5 keys and signatures (Ed448 / Cv448)
// ---------------------------------------------------------------------------

static std::vector<uint8_t> v5_key_body(uint8_t algo,
                                        uint32_t timestamp,
                                        const std::vector<std::vector<uint8_t>> &pub_params) {
    uint32_t pkbytes = 0;
    for (const auto &p : pub_params)
        pkbytes += static_cast<uint32_t>(p.size());
    std::vector<uint8_t> body;
    body.reserve(10 + pkbytes);
    body.push_back(0x05);
    append_be32(body, timestamp);
    body.push_back(algo);
    append_be32(body, pkbytes);
    for (const auto &p : pub_params)
        body.insert(body.end(), p.begin(), p.end());
    return body;
}

// LibrePGP v5 fingerprint preimage: 0x9A || 4-octet BE packet length || public key packet body.
static std::vector<uint8_t> v5_key_prefix(const std::vector<uint8_t> &body) {
    std::vector<uint8_t> out;
    out.reserve(body.size() + 5);
    out.push_back(0x9A);
    append_be32(out, static_cast<uint32_t>(body.size()));
    out.insert(out.end(), body.begin(), body.end());
    return out;
}

static std::array<uint8_t, 32> v5_fingerprint(const std::vector<uint8_t> &body) {
    auto prefix = v5_key_prefix(body);
    std::array<uint8_t, 32> digest{};
    gcry_md_hash_buffer(GCRY_MD_SHA256, digest.data(), prefix.data(), prefix.size());
    return digest;
}

// Decodes a canonical OpenPGP MPI from buf[off..end) and returns a fixed-width big-endian
// (or raw curve) byte vector left-padded with zeros to `width` bytes.
static std::vector<uint8_t> decode_pgp_mpi_fixed(const uint8_t *buf,
                                                 size_t end,
                                                 size_t &off,
                                                 size_t width,
                                                 const char *label) {
    if (end - off < 2)
        throw std::runtime_error(std::string("truncated MPI header for ") + label);
    uint16_t nbits = static_cast<uint16_t>((static_cast<uint16_t>(buf[off]) << 8) | buf[off + 1]);
    off += 2;
    if (nbits == 0 || nbits > width * 8)
        throw std::runtime_error(std::string("invalid MPI bit length for ") + label);
    size_t nbytes = (static_cast<size_t>(nbits) + 7) / 8;
    if (end - off < nbytes)
        throw std::runtime_error(std::string("truncated MPI body for ") + label);
    std::vector<uint8_t> out(width, 0);
    std::memcpy(out.data() + (width - nbytes), buf + off, nbytes);
    off += nbytes;
    return out;
}

// Pure Ed448 signature over the 64-byte SHA-512 OpenPGP digest, matching GnuPG 2.5.24.
// Returns MPI(r) || MPI(s).
static std::vector<uint8_t> ed448_sign_v5_digest(const std::vector<uint8_t> &q_raw,
                                                 const std::vector<uint8_t> &d_raw,
                                                 const uint8_t digest[64]) {
    init_gcrypt_once();

    gcry_sexp_t tmp = nullptr;
    GCRY_CALL(gcry_sexp_build, &tmp, nullptr,
              "(private-key(ecc(curve Ed448)(flags eddsa)(q %b)(d %b)))",
              static_cast<int>(q_raw.size()), q_raw.data(),
              static_cast<int>(d_raw.size()), d_raw.data());
    sexp_ptr key(tmp, gcry_sexp_release);

    GCRY_CALL(gcry_sexp_build, &tmp, nullptr, "(data(value %b))", 64, digest);
    sexp_ptr data(tmp, gcry_sexp_release);

    GCRY_CALL(gcry_pk_sign, &tmp, data.get(), key.get());
    sexp_ptr sig(tmp, gcry_sexp_release);

    auto extract_mpi = [&](const char *name) {
        sexp_ptr tok(gcry_sexp_find_token(sig.get(), name, 0), gcry_sexp_release);
        if (tok == nullptr)
            throw std::runtime_error(std::string("missing Ed448 signature component: ") + name);
        size_t len = 0;
        const auto *ptr = reinterpret_cast<const uint8_t *>(gcry_sexp_nth_data(tok.get(), 1, &len));
        if (ptr == nullptr || len == 0 || len > 57)
            throw std::runtime_error(std::string("bad Ed448 signature component: ") + name);
        return encode_pgp_mpi(ptr, len);
    };

    std::vector<uint8_t> r_mpi = extract_mpi("r");
    std::vector<uint8_t> s_mpi = extract_mpi("s");
    r_mpi.insert(r_mpi.end(), s_mpi.begin(), s_mpi.end());
    return r_mpi;
}

// LibrePGP v5 signature packet (Tag 2, SHA-512, Ed448):
//   Trailer is `0x05 || 0xFF || 8-octet BE length(sig_head)` (matches GnuPG 2.5.24).
static std::vector<uint8_t> make_v5_signature(uint8_t sig_type,
                                              uint8_t key_flags,
                                              uint32_t sig_time,
                                              bool include_primary_prefs,
                                              const std::vector<uint8_t> &hash_prefix,
                                              const std::vector<uint8_t> &q_raw,
                                              const std::vector<uint8_t> &d_raw,
                                              const std::array<uint8_t, 32> &issuer_fpr) {
    std::vector<uint8_t> hashed;
    // Issuer Fingerprint (type 33): version 5 + 32-byte SHA-256 fingerprint
    std::vector<uint8_t> issuer;
    issuer.reserve(33);
    issuer.push_back(0x05);
    issuer.insert(issuer.end(), issuer_fpr.begin(), issuer_fpr.end());
    append_v6_subpacket(hashed, 0x21, issuer);

    // Signature Creation Time (type 2)
    std::vector<uint8_t> time_buf;
    append_be32(time_buf, sig_time);
    append_v6_subpacket(hashed, 0x02, time_buf);

    // Key Flags (type 27)
    append_v6_subpacket(hashed, 0x1B, {key_flags});

    if (include_primary_prefs) {
        append_v6_subpacket(hashed, 0x0B, {9, 8, 7});       // Preferred symmetric: AES256/192/128
        append_v6_subpacket(hashed, 0x15, {10, 9, 8});      // Preferred hash: SHA512/384/256
        append_v6_subpacket(hashed, 0x16, {2, 3, 1});       // Preferred compression: ZLIB/BZIP2/ZIP
        append_v6_subpacket(hashed, 0x1E, {0x01});          // Features: MDC
    }

    std::vector<uint8_t> sig_head;
    sig_head.reserve(6 + hashed.size());
    sig_head.push_back(0x05); // signature version 5
    sig_head.push_back(sig_type);
    sig_head.push_back(22);   // PK_EDDSA
    sig_head.push_back(10);   // SHA-512
    append_be16(sig_head, static_cast<uint16_t>(hashed.size()));
    sig_head.insert(sig_head.end(), hashed.begin(), hashed.end());

    std::vector<uint8_t> hash_in = hash_prefix;
    hash_in.insert(hash_in.end(), sig_head.begin(), sig_head.end());
    hash_in.push_back(0x05);
    hash_in.push_back(0xFF);
    append_be64(hash_in, static_cast<uint64_t>(sig_head.size()));

    uint8_t digest[64];
    gcry_md_hash_buffer(GCRY_MD_SHA512, digest, hash_in.data(), hash_in.size());

    std::vector<uint8_t> sig_mpis = ed448_sign_v5_digest(q_raw, d_raw, digest);

    std::vector<uint8_t> body = std::move(sig_head);
    append_be16(body, 0); // unhashed subpackets length = 0
    body.push_back(digest[0]);
    body.push_back(digest[1]);
    body.insert(body.end(), sig_mpis.begin(), sig_mpis.end());
    return make_v6_packet(2, body);
}

} // namespace

std::string GPGKey::normalize_algorithm(const std::string &algorithm) {
    const AlgoSpec *spec = lookup_algo_spec(algorithm);
    return spec ? std::string(spec->canonical) : std::string();
}

std::vector<GPGKey::AlgorithmInfo> GPGKey::algorithm_catalog() {
    // Every accepted spelling, grouped by canonical name. lookup_algo_spec() is the single
    // source of truth, so the catalog mirrors the parser exactly.
    static const char *const kAliases[] = {
        "rsa",              "rsa2048",          "rsa3072",           "rsa4096",
        "nistp256",         "nistp384",         "nistp521",
        "nistp256ecdh",     "nistp384ecdh",     "nistp521ecdh",
        "ed25519",          "cv25519",          "x25519",
        "brainpool256",     "brainpoolp256",    "brainpoolp256r1",
        "brainpool384",     "brainpoolp384",    "brainpoolp384r1",
        "brainpool512",     "brainpoolp512",    "brainpoolp512r1",   "p512",
        "brainpool256ecdh", "brainpoolp256ecdh","brainpoolp256r1ecdh",
        "brainpool384ecdh", "brainpoolp384ecdh","brainpoolp384r1ecdh",
        "brainpool512ecdh", "brainpoolp512ecdh","brainpoolp512r1ecdh", "p512ecdh",
        "secp256k1",        "ed448",            "cv448",             "x448",
        "ed25519-v6",       "x25519-v6",
    };
    std::vector<AlgorithmInfo> out;
    for (const char *alias : kAliases) {
        const AlgoSpec *spec = lookup_algo_spec(alias);
        if (!spec)
            continue;
        size_t idx = 0;
        while (idx < out.size() && out[idx].canonical != spec->canonical)
            idx++;
        if (idx == out.size()) {
            AlgorithmInfo info;
            info.canonical = spec->canonical;
            info.key_version = spec->key_version;
            info.hash_chunks = spec->est_chunks;
            info.encryption = spec->pk_algo == 18 || spec->pk_algo == 25; // ECDH / RFC 9580 X25519
            out.push_back(std::move(info));
        }
        if (std::string(alias) != out[idx].canonical) {
            if (!out[idx].aliases.empty())
                out[idx].aliases += ", ";
            out[idx].aliases += alias;
        }
    }
    return out;
}

bool GPGKey::is_supported_algorithm(const std::string &algorithm) {
    return lookup_algo_spec(algorithm) != nullptr;
}

uint32_t GPGKey::expected_hash_chunks(const std::string &algorithm) {
    const AlgoSpec *spec = lookup_algo_spec(algorithm);
    if (!spec)
        throw std::runtime_error("unsupported algorithm: " + algorithm);
    return spec->est_chunks;
}

bool GPGKey::is_v5_algorithm(const std::string &algorithm) {
    const AlgoSpec *spec = lookup_algo_spec(algorithm);
    return spec && spec->key_version == 5;
}

bool GPGKey::is_v6_algorithm(const std::string &algorithm) {
    const AlgoSpec *spec = lookup_algo_spec(algorithm);
    return spec && spec->key_version == 6;
}

bool GPGKey::is_sha256_algorithm(const std::string &algorithm) {
    const AlgoSpec *spec = lookup_algo_spec(algorithm);
    return spec && (spec->key_version == 5 || spec->key_version == 6);
}

const char *GPGKey::supported_algorithms_help() {
    return "rsa|rsa2048|rsa3072|rsa4096|ed25519|cv25519(x25519)|"
           "nistp256|nistp384|nistp521|brainpool256|brainpool384|brainpool512(p512)|secp256k1 "
           "(append 'ecdh' for NIST/Brainpool encryption subkeys); "
           "LibrePGP v5: ed448|cv448(x448); RFC 9580 v6: ed25519-v6|x25519-v6";
}

GPGKey::GPGKey(const std::string &algorithm) {
    init_gcrypt_once();

    const AlgoSpec *spec = lookup_algo_spec(algorithm);
    if (!spec)
        throw std::runtime_error("unsupported algorithm: " + algorithm);

    pk_algo = static_cast<openpgp_pk_algos>(spec->pk_algo);
    key_version = spec->key_version;

    // LibrePGP version 5: Ed448 (primary, algo 22) and Cv448/X448 (encryption subkey, algo 18).
    if (key_version == 5) {
        const size_t expected_len = (pk_algo == PK_EDDSA) ? 57u : 56u;
        gcry_sexp_t tmp = nullptr;
        GCRY_CALL(gcry_sexp_build, &tmp, nullptr, spec->s_expr);
        sexp_ptr genkey_param(tmp, gcry_sexp_release);

        std::vector<uint8_t> q_raw, d_raw;
        for (;;) {
            GCRY_CALL(gcry_pk_genkey, &tmp, genkey_param.get());
            sexp_ptr keypair(tmp, gcry_sexp_release);
            sexp_ptr pub_s(gcry_sexp_find_token(keypair.get(), "public-key", 0), gcry_sexp_release);
            sexp_ptr priv_s(gcry_sexp_find_token(keypair.get(), "private-key", 0), gcry_sexp_release);
            sexp_ptr q_tok(gcry_sexp_find_token(pub_s.get(), "q", 0), gcry_sexp_release);
            sexp_ptr d_tok(gcry_sexp_find_token(priv_s.get(), "d", 0), gcry_sexp_release);
            size_t q_len = 0, d_len = 0;
            const auto *q_ptr = reinterpret_cast<const uint8_t *>(gcry_sexp_nth_data(q_tok.get(), 1, &q_len));
            const auto *d_ptr = reinterpret_cast<const uint8_t *>(gcry_sexp_nth_data(d_tok.get(), 1, &d_len));
            if (q_ptr == nullptr || d_ptr == nullptr || q_len != expected_len || d_len != expected_len)
                throw std::runtime_error("unexpected libgcrypt Curve448 key length");
            // Reject rare leading-zero keys (~0.78%) so MPI encoding stays fixed full width.
            if (q_ptr[0] == 0 || d_ptr[0] == 0)
                continue;
            q_raw.assign(q_ptr, q_ptr + q_len);
            d_raw.assign(d_ptr, d_ptr + d_len);
            break;
        }

        public_params.push_back(spec->curve_oid);
        public_params.push_back(encode_pgp_mpi(q_raw.data(), q_raw.size()));
        if (!spec->kdf_params.empty())
            public_params.push_back(spec->kdf_params);
        private_params.push_back(encode_pgp_mpi(d_raw.data(), d_raw.size()));
        creation_time = 0;
        return;
    }

    // RFC 9580 version 6: original random 32-octet secrets, raw public material.
    if (key_version == 6) {
        std::vector<uint8_t> pub(32), secret(32);
        if (pk_algo == PK_ED25519) {
            fast25519::generate_ed25519_keypair(secret.data(), pub.data());
        } else if (pk_algo == PK_X25519) {
            // libgcrypt/GnuPG treats a Curve25519 public value whose first octet is 0x02 or
            // 0x03 as a compressed point and then fails to compute its keygrip (curve ietf25
            // has no eddsa/djb-tweak flag). Resample so every generated subkey stays importable.
            do {
                fast25519::fill_random_bytes(secret.data(), secret.size());
                fast25519::x25519_pubkey_from_scalar_le(secret.data(), pub.data());
            } while (pub[0] == 0x02 || pub[0] == 0x03);
        } else {
            throw std::runtime_error("unsupported v6 algorithm: " + algorithm);
        }
        public_params.push_back(std::move(pub));
        private_params.push_back(std::move(secret));
        creation_time = 0;
        return;
    }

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
    if (is_v6())
        return v6_key_prefix(v6_key_body(static_cast<uint8_t>(pk_algo), creation_time, public_params[0]));
    if (is_v5())
        return v5_key_prefix(v5_key_body(static_cast<uint8_t>(pk_algo), creation_time, public_params));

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
    if (is_v6()) {
        std::vector<uint8_t> body = v6_key_body(static_cast<uint8_t>(pk_algo), creation_time, public_params[0]);
        body.push_back(0x00); // S2K usage: unencrypted (v6 has no trailing checksum)
        body.insert(body.end(), private_params[0].begin(), private_params[0].end());
        // Tag 7 marks the X25519 key as a Secret-Subkey packet for grafting; tag 5 for the primary.
        return make_v6_packet(pk_algo == PK_X25519 ? 7 : 5, body);
    }
    if (is_v5()) {
        std::vector<uint8_t> body = v5_key_body(static_cast<uint8_t>(pk_algo), creation_time, public_params);
        body.push_back(0x00); // S2K usage: unencrypted
        body.push_back(0x00); // protbytes = 0 (LibrePGP v5)
        uint32_t skbytes = 0;
        for (const auto &item : private_params)
            skbytes += static_cast<uint32_t>(item.size());
        append_be32(body, skbytes);
        uint16_t csum = 0;
        for (const auto &item : private_params) {
            for (uint8_t b : item) {
                csum = static_cast<uint16_t>(csum + b);
                body.push_back(b);
            }
        }
        append_be16(body, csum);
        return make_v6_packet(pk_algo == PK_ECDH ? 7 : 5, body);
    }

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

std::array<uint8_t, 32> GPGKey::fingerprint_bytes() const {
    auto pkt = load_fpr_hash_packet();
    std::array<uint8_t, 32> digest{};
    if (is_sha256())
        gcry_md_hash_buffer(GCRY_MD_SHA256, digest.data(), pkt.data(), pkt.size());
    else
        gcry_md_hash_buffer(GCRY_MD_SHA1, digest.data(), pkt.data(), pkt.size());
    return digest;
}

std::string GPGKey::fingerprint_hex() const {
    static constexpr char kHex[] = "0123456789ABCDEF";
    auto digest = fingerprint_bytes();
    const size_t n = is_sha256() ? 32 : 20;
    std::string out;
    out.reserve(n * 2);
    for (size_t i = 0; i < n; i++) {
        uint8_t b = digest[i];
        out.push_back(kHex[b >> 4]);
        out.push_back(kHex[b & 0x0F]);
    }
    return out;
}

GPGKey::GPGKey(uint32_t timestamp, std::vector<uint8_t> public_key, std::vector<uint8_t> private_key)
    : pk_algo(PK_ED25519), key_version(6), creation_time(timestamp) {
    public_params.push_back(std::move(public_key));
    private_params.push_back(std::move(private_key));
}

GPGKey::GPGKey(openpgp_pk_algos algo,
               uint8_t version,
               uint32_t timestamp,
               std::vector<std::vector<uint8_t>> pub_params,
               std::vector<std::vector<uint8_t>> priv_params)
    : pk_algo(algo),
      key_version(version),
      creation_time(timestamp),
      private_params(std::move(priv_params)),
      public_params(std::move(pub_params)) {}

std::vector<uint8_t> GPGKey::export_secret_key() const {
    if (is_v5()) {
        // cv448: raw Secret-Subkey packet (tag 7) when exported without a primary.
        if (pk_algo == PK_ECDH)
            return load_seckey_packet();

        std::vector<uint8_t> body = v5_key_body(static_cast<uint8_t>(pk_algo), creation_time, public_params);
        const auto fpr = v5_fingerprint(body);
        const std::vector<uint8_t> prefix = v5_key_prefix(body);

        size_t q_off = 0, d_off = 0;
        auto q_raw = decode_pgp_mpi_fixed(public_params[1].data(), public_params[1].size(), q_off, 57, "Ed448 q");
        auto d_raw = decode_pgp_mpi_fixed(private_params[0].data(), private_params[0].size(), d_off, 57, "Ed448 d");

        std::vector<uint8_t> out = load_seckey_packet();
        auto uid_packet = make_v6_packet(13, std::vector<uint8_t>(kV6Uid, kV6Uid + sizeof(kV6Uid)));
        out.insert(out.end(), uid_packet.begin(), uid_packet.end());

        std::vector<uint8_t> uid_prefix = prefix;
        uid_prefix.push_back(0xB4);
        append_be32(uid_prefix, static_cast<uint32_t>(sizeof(kV6Uid)));
        uid_prefix.insert(uid_prefix.end(), kV6Uid, kV6Uid + sizeof(kV6Uid));
        auto selfcert = make_v5_signature(0x13, 0x03, creation_time, true, uid_prefix, q_raw, d_raw, fpr);
        out.insert(out.end(), selfcert.begin(), selfcert.end());
        return out;
    }

    if (!is_v6()) {
        std::vector<uint8_t> out = load_seckey_packet();
        static const uint8_t kLegacyUid[] = {0xB4, 0x06, 'N', 'O', 'N', 'A', 'M', 'E'};
        out.insert(out.end(), kLegacyUid, kLegacyUid + sizeof(kLegacyUid));
        return out;
    }

    // x25519-v6: raw Secret-Subkey packet (tag 7) for keygrip grafting.
    if (pk_algo == PK_X25519)
        return load_seckey_packet();

    const std::vector<uint8_t> &seed = private_params[0];
    const std::vector<uint8_t> &pub = public_params[0];
    std::vector<uint8_t> body = v6_key_body(static_cast<uint8_t>(pk_algo), creation_time, pub);
    const auto fpr = v6_fingerprint(body);
    const std::vector<uint8_t> prefix = v6_key_prefix(body);

    // Primary secret key, Direct Key self-signature, placeholder UID, UID self-certification.
    std::vector<uint8_t> out = load_seckey_packet();
    auto direct = make_v6_signature(0x1F, 0x03, creation_time, prefix, v6_primary_sig_extras(), seed, pub, fpr);
    out.insert(out.end(), direct.begin(), direct.end());

    auto uid_packet = make_v6_packet(13, std::vector<uint8_t>(kV6Uid, kV6Uid + sizeof(kV6Uid)));
    out.insert(out.end(), uid_packet.begin(), uid_packet.end());

    std::vector<uint8_t> uid_prefix = prefix;
    uid_prefix.push_back(0xB4);
    append_be32(uid_prefix, static_cast<uint32_t>(sizeof(kV6Uid)));
    uid_prefix.insert(uid_prefix.end(), kV6Uid, kV6Uid + sizeof(kV6Uid));
    auto selfcert = make_v6_signature(0x13, 0x03, creation_time, uid_prefix, v6_features_extra(), seed, pub, fpr);
    out.insert(out.end(), selfcert.begin(), selfcert.end());
    return out;
}

std::vector<uint8_t> GPGKey::export_certificate_with_subkey(const GPGKey &primary) const {
    if (is_v5() && pk_algo == PK_ECDH) {
        if (!primary.is_v5() || primary.pk_algo != PK_EDDSA)
            throw std::runtime_error("v5 Cv448 keys can only be bound to a v5 Ed448 primary key");
        if (primary.creation_time > creation_time)
            throw std::runtime_error("v5 subkey was created before its primary key");

        std::vector<uint8_t> primary_body =
            v5_key_body(static_cast<uint8_t>(primary.pk_algo), primary.creation_time, primary.public_params);
        std::vector<uint8_t> sub_body =
            v5_key_body(static_cast<uint8_t>(pk_algo), creation_time, public_params);
        const auto primary_fpr = v5_fingerprint(primary_body);

        std::vector<uint8_t> prefix = v5_key_prefix(primary_body);
        auto sub_prefix = v5_key_prefix(sub_body);
        prefix.insert(prefix.end(), sub_prefix.begin(), sub_prefix.end());

        size_t q_off = 0, d_off = 0;
        auto q_raw = decode_pgp_mpi_fixed(primary.public_params[1].data(), primary.public_params[1].size(),
                                          q_off, 57, "Ed448 primary q");
        auto d_raw = decode_pgp_mpi_fixed(primary.private_params[0].data(), primary.private_params[0].size(),
                                          d_off, 57, "Ed448 primary d");

        std::vector<uint8_t> out = primary.source_blob_.empty() ? primary.export_secret_key() : primary.source_blob_;
        auto subkey = load_seckey_packet();
        out.insert(out.end(), subkey.begin(), subkey.end());
        auto binding = make_v5_signature(0x18, 0x0C, creation_time, false, prefix, q_raw, d_raw, primary_fpr);
        out.insert(out.end(), binding.begin(), binding.end());
        return out;
    }

    if (!is_v6() || pk_algo != PK_X25519)
        throw std::runtime_error("export_certificate_with_subkey requires a v5 Cv448 or v6 X25519 key");
    if (!primary.is_v6() || primary.pk_algo != PK_ED25519)
        throw std::runtime_error("v6 X25519 keys can only be bound to a v6 Ed25519 primary key");
    if (primary.creation_time > creation_time)
        throw std::runtime_error("v6 subkey was created before its primary key");

    std::vector<uint8_t> sub_body = v6_key_body(static_cast<uint8_t>(pk_algo), creation_time, public_params[0]);
    std::vector<uint8_t> primary_body =
        v6_key_body(static_cast<uint8_t>(primary.pk_algo), primary.creation_time, primary.public_params[0]);
    const auto primary_fpr = v6_fingerprint(primary_body);

    std::vector<uint8_t> prefix = v6_key_prefix(primary_body);
    auto sub_prefix = v6_key_prefix(sub_body);
    prefix.insert(prefix.end(), sub_prefix.begin(), sub_prefix.end());

    std::vector<uint8_t> out = primary.source_blob_.empty() ? primary.export_secret_key() : primary.source_blob_;
    auto subkey = load_seckey_packet();
    out.insert(out.end(), subkey.begin(), subkey.end());
    auto binding = make_v6_signature(0x18, 0x0C, creation_time, prefix, {},
                                     primary.private_params[0], primary.public_params[0], primary_fpr);
    out.insert(out.end(), binding.begin(), binding.end());
    return out;
}

GPGKey GPGKey::load_v5_ed448_primary(const std::vector<uint8_t> &transferable_secret_key) {
    static const uint8_t kExpectedOid[] = {0x03, 0x2B, 0x65, 0x71};
    init_gcrypt_once();

    size_t off = 0;
    uint8_t tag = 0;
    size_t body_off = 0, body_len = 0;
    while (next_packet(transferable_secret_key, off, tag, body_off, body_len)) {
        if (tag != 5)
            continue;
        const uint8_t *b = transferable_secret_key.data() + body_off;
        if (body_len < 10 || b[0] != 0x05)
            continue;
        if (b[5] != PK_EDDSA)
            throw std::runtime_error("v5 primary key is not EdDSA");
        uint32_t pkbytes = read_be32(b + 6);
        if (pkbytes < sizeof(kExpectedOid) + 3 || body_len < 10u + pkbytes + 6u)
            throw std::runtime_error("truncated v5 Ed448 secret key packet");
        if (std::memcmp(b + 10, kExpectedOid, sizeof(kExpectedOid)) != 0)
            throw std::runtime_error("v5 EdDSA primary key is not Ed448");

        size_t q_off = 10 + sizeof(kExpectedOid);
        const size_t pk_end = 10u + pkbytes;
        auto q_raw = decode_pgp_mpi_fixed(b, pk_end, q_off, 57, "v5 Ed448 public key");
        if (q_off != pk_end)
            throw std::runtime_error("trailing bytes in v5 Ed448 public key material");
        std::vector<uint8_t> q_mpi(b + 10 + sizeof(kExpectedOid), b + pk_end);

        size_t s_off = pk_end;
        if (b[s_off] != 0x00)
            throw std::runtime_error("v5 primary key is passphrase-protected");
        s_off += 1;
        if (b[s_off] != 0x00)
            throw std::runtime_error("unsupported v5 protection parameters");
        s_off += 1;
        uint32_t skbytes = read_be32(b + s_off);
        s_off += 4;
        if (skbytes < 3 || body_len < s_off + skbytes + 2u)
            throw std::runtime_error("truncated v5 Ed448 secret material");

        uint16_t computed_csum = 0;
        for (uint32_t i = 0; i < skbytes; i++)
            computed_csum = static_cast<uint16_t>(computed_csum + b[s_off + i]);
        uint16_t stored_csum = static_cast<uint16_t>((static_cast<uint16_t>(b[s_off + skbytes]) << 8) |
                                                     b[s_off + skbytes + 1]);
        if (computed_csum != stored_csum)
            throw std::runtime_error("v5 Ed448 secret key checksum mismatch");

        size_t d_off = s_off;
        const size_t sk_end = s_off + skbytes;
        auto d_raw = decode_pgp_mpi_fixed(b, sk_end, d_off, 57, "v5 Ed448 secret key");
        if (d_off != sk_end)
            throw std::runtime_error("trailing bytes in v5 Ed448 secret material");
        std::vector<uint8_t> d_mpi(b + s_off, b + sk_end);

        // Self-check that the Ed448 private key matches the public key via libgcrypt sign+verify.
        uint8_t probe_digest[64] = {};
        std::vector<uint8_t> probe_sig_mpis = ed448_sign_v5_digest(q_raw, d_raw, probe_digest);
        size_t sig_off = 0;
        auto r_raw = decode_pgp_mpi_fixed(probe_sig_mpis.data(), probe_sig_mpis.size(), sig_off, 57, "Ed448 r");
        auto s_raw = decode_pgp_mpi_fixed(probe_sig_mpis.data(), probe_sig_mpis.size(), sig_off, 57, "Ed448 s");
        gcry_sexp_t tmp = nullptr;
        GCRY_CALL(gcry_sexp_build, &tmp, nullptr,
                  "(public-key(ecc(curve Ed448)(flags eddsa)(q %b)))",
                  static_cast<int>(q_raw.size()), q_raw.data());
        sexp_ptr pub_sexp(tmp, gcry_sexp_release);
        GCRY_CALL(gcry_sexp_build, &tmp, nullptr,
                  "(sig-val(eddsa(r %b)(s %b)))",
                  static_cast<int>(r_raw.size()), r_raw.data(),
                  static_cast<int>(s_raw.size()), s_raw.data());
        sexp_ptr sig_sexp(tmp, gcry_sexp_release);
        GCRY_CALL(gcry_sexp_build, &tmp, nullptr, "(data(value %b))", 64, probe_digest);
        sexp_ptr data_sexp(tmp, gcry_sexp_release);
        if (gcry_pk_verify(sig_sexp.get(), data_sexp.get(), pub_sexp.get()) != 0)
            throw std::runtime_error("v5 primary secret key does not match its public key");

        std::vector<uint8_t> oid(kExpectedOid, kExpectedOid + sizeof(kExpectedOid));
        GPGKey key(PK_EDDSA, 5, read_be32(b + 1), {std::move(oid), std::move(q_mpi)}, {std::move(d_mpi)});
        key.source_blob_ = transferable_secret_key;
        return key;
    }
    throw std::runtime_error("no v5 Ed448 secret key packet found");
}

GPGKey GPGKey::load_v6_ed25519_primary(const std::vector<uint8_t> &transferable_secret_key) {
    size_t off = 0;
    uint8_t tag = 0;
    size_t body_off = 0, body_len = 0;
    while (next_packet(transferable_secret_key, off, tag, body_off, body_len)) {
        if (tag != 5)
            continue;
        const uint8_t *b = transferable_secret_key.data() + body_off;
        if (body_len < 10 || b[0] != 0x06)
            continue;
        if (b[5] != 0x1B)
            throw std::runtime_error("v6 primary key is not Ed25519");
        uint32_t material_len = read_be32(b + 6);
        if (material_len != 32)
            throw std::runtime_error("unsupported v6 Ed25519 key material");
        if (body_len < 10 + material_len + 1 + 32)
            throw std::runtime_error("truncated v6 Ed25519 secret key packet");
        if (b[10 + material_len] != 0x00)
            throw std::runtime_error("v6 primary key is passphrase-protected");

        std::vector<uint8_t> pub(b + 10, b + 10 + material_len);
        std::vector<uint8_t> secret(b + 11 + material_len, b + 11 + material_len + 32);
        uint8_t derived[32];
        fast25519::ed25519_pubkey_from_seed(secret.data(), derived);
        if (std::memcmp(derived, pub.data(), pub.size()) != 0)
            throw std::runtime_error("v6 primary secret key does not match its public key");
        GPGKey key(read_be32(b + 1), std::move(pub), std::move(secret));
        // Keep the caller's exact certificate so grafting appends to it byte-for-byte.
        key.source_blob_ = transferable_secret_key;
        return key;
    }
    throw std::runtime_error("no v6 Ed25519 secret key packet found");
}

GPGKey::V6PrimaryMetadata GPGKey::read_v6_primary_metadata(const std::vector<uint8_t> &certificate) {
    V6PrimaryMetadata info;
    size_t off = 0;
    uint8_t tag = 0;
    size_t body_off = 0, body_len = 0;
    while (next_packet(certificate, off, tag, body_off, body_len)) {
        if (tag != 5 && tag != 6)
            continue;
        const uint8_t *b = certificate.data() + body_off;
        if (body_len < 10 || b[0] != 0x06 || b[5] != 0x1B)
            continue;
        uint32_t material_len = read_be32(b + 6);
        if (material_len != 32 || body_len < 10 + material_len)
            continue;
        std::vector<uint8_t> body(b, b + 10 + material_len);
        info.creation_time = read_be32(b + 1);
        info.fingerprint = v6_fingerprint(body);
        info.valid = true;
        return info;
    }
    return info;
}

bool GPGKey::set_primary_metadata(const V6PrimaryMetadata &metadata) {
    if (!metadata.valid || !is_v6() || pk_algo != PK_X25519)
        return false;
    if (metadata.creation_time > creation_time)
        return false;
    primary_metadata_ = metadata;
    return true;
}

GPGWorker::GPGWorker(size_t n_thread, const std::string &algo)
    : algorithm_(algo), key_stack_(n_thread > 0 ? n_thread * 4 : 1) {
    init_gcrypt_once();
    if (n_thread == 0)
        throw std::runtime_error("GPGWorker requires n_thread >= 1");
    if (!GPGKey::is_supported_algorithm(algo))
        throw std::runtime_error("unsupported algorithm: " + algo);

#ifndef _WIN32
    // Block SIGINT/SIGTERM in the spawning thread so worker threads inherit the blocked mask
    // atomically without any startup race, then restore via RAII guard. Windows has no POSIX
    // signal masks; the standard std::thread workers below are used there as-is.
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
#endif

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
