#include "fast_25519.hpp"

#include <cerrno>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <gcrypt.h>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  include <bcrypt.h>
#else
#include <fcntl.h>
#include <unistd.h>
#  if defined(__linux__)
#    include <sys/random.h>
#  elif defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__)
#    include <stdlib.h>
#  endif
#endif

namespace fast25519 {

namespace {

// Field element mod p = 2^255 - 19 in 5 x 51-bit radix representation.
struct Fe {
    uint64_t v[5];
};

static constexpr uint64_t MASK51 = (1ULL << 51) - 1ULL;

static inline Fe fe_zero() { return {{0, 0, 0, 0, 0}}; }
static inline Fe fe_one() { return {{1, 0, 0, 0, 0}}; }

static inline Fe fe_add(const Fe &a, const Fe &b) {
    return {{a.v[0] + b.v[0], a.v[1] + b.v[1], a.v[2] + b.v[2], a.v[3] + b.v[3], a.v[4] + b.v[4]}};
}

// Computes a - b + 4p to keep all limbs strictly non-negative for any b with limbs < 4p (up to ~2^53 - 76),
// safely handling doubled/summed field elements such as 2*Z^2 in ge_p3_dbl without unsigned underflow.
static inline Fe fe_sub(const Fe &a, const Fe &b) {
    constexpr uint64_t P0 = 0x1FFFFFFFFFFFB4ULL; // 4 * (2^51 - 19)
    constexpr uint64_t P1 = 0x1FFFFFFFFFFFFCULL; // 4 * (2^51 - 1)
    Fe r;
    r.v[0] = a.v[0] + P0 - b.v[0];
    r.v[1] = a.v[1] + P1 - b.v[1];
    r.v[2] = a.v[2] + P1 - b.v[2];
    r.v[3] = a.v[3] + P1 - b.v[3];
    r.v[4] = a.v[4] + P1 - b.v[4];
    // Carry propagate once so outputs stay tightly bounded < 2^52
    uint64_t c;
    c = r.v[0] >> 51; r.v[0] &= MASK51; r.v[1] += c;
    c = r.v[1] >> 51; r.v[1] &= MASK51; r.v[2] += c;
    c = r.v[2] >> 51; r.v[2] &= MASK51; r.v[3] += c;
    c = r.v[3] >> 51; r.v[3] &= MASK51; r.v[4] += c;
    c = r.v[4] >> 51; r.v[4] &= MASK51; r.v[0] += c * 19ULL;
    c = r.v[0] >> 51; r.v[0] &= MASK51; r.v[1] += c;
    return r;
}

static inline Fe fe_mul(const Fe &a, const Fe &b) {
    using u128 = unsigned __int128;
    const uint64_t a0 = a.v[0], a1 = a.v[1], a2 = a.v[2], a3 = a.v[3], a4 = a.v[4];
    const uint64_t b0 = b.v[0], b1 = b.v[1], b2 = b.v[2], b3 = b.v[3], b4 = b.v[4];
    const uint64_t b1_19 = b1 * 19ULL;
    const uint64_t b2_19 = b2 * 19ULL;
    const uint64_t b3_19 = b3 * 19ULL;
    const uint64_t b4_19 = b4 * 19ULL;

    u128 t0 = (u128)a0 * b0 + (u128)a1 * b4_19 + (u128)a2 * b3_19 + (u128)a3 * b2_19 + (u128)a4 * b1_19;
    u128 t1 = (u128)a0 * b1 + (u128)a1 * b0    + (u128)a2 * b4_19 + (u128)a3 * b3_19 + (u128)a4 * b2_19;
    u128 t2 = (u128)a0 * b2 + (u128)a1 * b1    + (u128)a2 * b0    + (u128)a3 * b4_19 + (u128)a4 * b3_19;
    u128 t3 = (u128)a0 * b3 + (u128)a1 * b2    + (u128)a2 * b1    + (u128)a3 * b0    + (u128)a4 * b4_19;
    u128 t4 = (u128)a0 * b4 + (u128)a1 * b3    + (u128)a2 * b2    + (u128)a3 * b1    + (u128)a4 * b0;

    Fe r;
    uint64_t c;
    r.v[0] = (uint64_t)t0 & MASK51; t1 += (u128)(t0 >> 51);
    r.v[1] = (uint64_t)t1 & MASK51; t2 += (u128)(t1 >> 51);
    r.v[2] = (uint64_t)t2 & MASK51; t3 += (u128)(t2 >> 51);
    r.v[3] = (uint64_t)t3 & MASK51; t4 += (u128)(t3 >> 51);
    r.v[4] = (uint64_t)t4 & MASK51;
    c = (uint64_t)(t4 >> 51);
    r.v[0] += c * 19ULL;
    c = r.v[0] >> 51; r.v[0] &= MASK51;
    r.v[1] += c;
    return r;
}

static inline Fe fe_sq(const Fe &a) {
    return fe_mul(a, a);
}

static inline Fe fe_sq_n(Fe a, int n) {
    for (int i = 0; i < n; i++)
        a = fe_sq(a);
    return a;
}

// Computes z^(p-2) = z^(2^255 - 21) mod p
static Fe fe_invert(const Fe &z) {
    Fe z2 = fe_sq(z);
    Fe z9 = fe_mul(fe_sq_n(z2, 2), z);
    Fe z11 = fe_mul(z9, z2);
    Fe z2_5_0 = fe_mul(fe_sq(z11), z9);
    Fe z2_10_0 = fe_mul(fe_sq_n(z2_5_0, 5), z2_5_0);
    Fe z2_20_0 = fe_mul(fe_sq_n(z2_10_0, 10), z2_10_0);
    Fe z2_40_0 = fe_mul(fe_sq_n(z2_20_0, 20), z2_20_0);
    Fe z2_50_0 = fe_mul(fe_sq_n(z2_40_0, 10), z2_10_0);
    Fe z2_100_0 = fe_mul(fe_sq_n(z2_50_0, 50), z2_50_0);
    Fe z2_200_0 = fe_mul(fe_sq_n(z2_100_0, 100), z2_100_0);
    Fe z2_250_0 = fe_mul(fe_sq_n(z2_200_0, 50), z2_50_0);
    return fe_mul(fe_sq_n(z2_250_0, 5), z11);
}

static Fe fe_from_bytes(const uint8_t s[32]) {
    auto load64 = [](const uint8_t *p) -> uint64_t {
        uint64_t v = 0;
        for (int i = 0; i < 8; i++) v |= uint64_t(p[i]) << (8 * i);
        return v;
    };
    Fe r;
    r.v[0] =  load64(s +  0) & MASK51;
    r.v[1] = (load64(s +  6) >> 3) & MASK51;
    r.v[2] = (load64(s + 12) >> 6) & MASK51;
    r.v[3] = (load64(s + 19) >> 1) & MASK51;
    r.v[4] = (load64(s + 24) >> 12) & MASK51;
    return r;
}

static void fe_to_bytes(uint8_t out[32], Fe h) {
    // Full carry propagation
    uint64_t c;
    c = h.v[0] >> 51; h.v[0] &= MASK51; h.v[1] += c;
    c = h.v[1] >> 51; h.v[1] &= MASK51; h.v[2] += c;
    c = h.v[2] >> 51; h.v[2] &= MASK51; h.v[3] += c;
    c = h.v[3] >> 51; h.v[3] &= MASK51; h.v[4] += c;
    c = h.v[4] >> 51; h.v[4] &= MASK51; h.v[0] += c * 19ULL;
    c = h.v[0] >> 51; h.v[0] &= MASK51; h.v[1] += c;
    c = h.v[1] >> 51; h.v[1] &= MASK51; h.v[2] += c;
    c = h.v[2] >> 51; h.v[2] &= MASK51; h.v[3] += c;
    c = h.v[3] >> 51; h.v[3] &= MASK51; h.v[4] += c;
    c = h.v[4] >> 51; h.v[4] &= MASK51; h.v[0] += c * 19ULL;

    // Canonical reduction mod p = 2^255 - 19
    uint64_t q = (h.v[0] + 19ULL) >> 51;
    q = (h.v[1] + q) >> 51;
    q = (h.v[2] + q) >> 51;
    q = (h.v[3] + q) >> 51;
    q = (h.v[4] + q) >> 51;

    h.v[0] += 19ULL * q;
    c = h.v[0] >> 51; h.v[0] &= MASK51; h.v[1] += c;
    c = h.v[1] >> 51; h.v[1] &= MASK51; h.v[2] += c;
    c = h.v[2] >> 51; h.v[2] &= MASK51; h.v[3] += c;
    c = h.v[3] >> 51; h.v[3] &= MASK51; h.v[4] += c;
    h.v[4] &= MASK51;

    // Pack 5 x 51-bit limbs into 32 little-endian bytes
    auto store_bits = [&](int bit_off, uint64_t val, int nbits) {
        for (int b = 0; b < nbits; b++) {
            int pos = bit_off + b;
            if ((val >> b) & 1ULL)
                out[pos >> 3] |= static_cast<uint8_t>(1u << (pos & 7));
        }
    };
    std::memset(out, 0, 32);
    for (int i = 0; i < 5; i++)
        store_bits(i * 51, h.v[i], 51);
}

// Extended twisted Edwards coordinates (X:Y:Z:T), x=X/Z, y=Y/Z, x*y=T/Z
struct GeP3 {
    Fe X, Y, Z, T;
};

// Precomputed affine point (y+x, y-x, 2*d*x*y) for fast mixed addition
struct GePrecomp {
    Fe ypx;
    Fe ymx;
    Fe xy2d;
};

static Fe fe_const_d2() {
    // 2*d = -2*121665/121666 mod p
    Fe num = fe_sub(fe_zero(), Fe{{243330ULL, 0, 0, 0, 0}});
    Fe den = Fe{{121666ULL, 0, 0, 0, 0}};
    return fe_mul(num, fe_invert(den));
}

static GeP3 ge_p3_identity() {
    return {fe_zero(), fe_one(), fe_one(), fe_zero()};
}

static GeP3 ge_p3_add(const GeP3 &p, const GeP3 &q, const Fe &d2) {
    Fe A = fe_mul(fe_sub(p.Y, p.X), fe_sub(q.Y, q.X));
    Fe B = fe_mul(fe_add(p.Y, p.X), fe_add(q.Y, q.X));
    Fe C = fe_mul(fe_mul(p.T, d2), q.T);
    Fe D = fe_add(fe_mul(p.Z, q.Z), fe_mul(p.Z, q.Z));
    Fe E = fe_sub(B, A);
    Fe F = fe_sub(D, C);
    Fe G = fe_add(D, C);
    Fe H = fe_add(B, A);
    return {fe_mul(E, F), fe_mul(G, H), fe_mul(F, G), fe_mul(E, H)};
}

// Mixed addition: p (extended) + q (precomputed affine) -> extended
static inline GeP3 ge_madd(const GeP3 &p, const GePrecomp &q) {
    Fe A = fe_mul(fe_sub(p.Y, p.X), q.ymx);
    Fe B = fe_mul(fe_add(p.Y, p.X), q.ypx);
    Fe C = fe_mul(p.T, q.xy2d);
    Fe D = fe_add(p.Z, p.Z);
    Fe E = fe_sub(B, A);
    Fe F = fe_sub(D, C);
    Fe G = fe_add(D, C);
    Fe H = fe_add(B, A);
    return {fe_mul(E, F), fe_mul(G, H), fe_mul(F, G), fe_mul(E, H)};
}

static GeP3 ge_p3_dbl(const GeP3 &p) {
    Fe A = fe_sq(p.X);
    Fe B = fe_sq(p.Y);
    Fe C = fe_sq(p.Z); C = fe_add(C, C);
    Fe D = fe_sub(fe_zero(), A);
    Fe E = fe_sub(fe_sub(fe_sq(fe_add(p.X, p.Y)), A), B);
    Fe G = fe_add(D, B);
    Fe F = fe_sub(G, C);
    Fe H = fe_sub(D, B);
    return {fe_mul(E, F), fe_mul(G, H), fe_mul(F, G), fe_mul(E, H)};
}

// Precomputed table: base_table[i][j] = j * 16^i * B for i in [0..63], j in [0..15]
struct BaseTable {
    GePrecomp tbl[64][16];

    BaseTable() {
        // RFC 8032 §5.1 basepoint B (little-endian bytes)
        static const uint8_t BX_LE[32] = {
            0x1a, 0xd5, 0x25, 0x8f, 0x60, 0x2d, 0x56, 0xc9,
            0xb2, 0xa7, 0x25, 0x95, 0x60, 0xc7, 0x2c, 0x69,
            0x5c, 0xdc, 0xd6, 0xfd, 0x31, 0xe2, 0xa4, 0xc0,
            0xfe, 0x53, 0x6e, 0xcd, 0xd3, 0x36, 0x69, 0x21
        };
        static const uint8_t BY_LE[32] = {
            0x58, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
            0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
            0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
            0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66
        };
        Fe d2 = fe_const_d2();
        Fe bx = fe_from_bytes(BX_LE);
        Fe by = fe_from_bytes(BY_LE);
        GeP3 base = {bx, by, fe_one(), fe_mul(bx, by)};

        GePrecomp id_pre = {fe_one(), fe_one(), fe_zero()};
        GeP3 cur_base = base;
        for (int i = 0; i < 64; i++) {
            tbl[i][0] = id_pre;
            GeP3 acc = ge_p3_identity();
            for (int j = 1; j < 16; j++) {
                acc = ge_p3_add(acc, cur_base, d2);
                Fe zinv = fe_invert(acc.Z);
                Fe x = fe_mul(acc.X, zinv);
                Fe y = fe_mul(acc.Y, zinv);
                tbl[i][j] = {fe_add(y, x), fe_sub(y, x), fe_mul(fe_mul(x, y), d2)};
            }
            // cur_base *= 16
            for (int k = 0; k < 4; k++)
                cur_base = ge_p3_dbl(cur_base);
        }
    }
};

static const BaseTable &get_base_table() {
    static const BaseTable instance;
    return instance;
}

static GeP3 ge_scalarmult_base_le(const uint8_t a_le[32]) {
    const auto &bt = get_base_table();
    GeP3 h = ge_p3_identity();
    for (int i = 0; i < 32; i++) {
        uint8_t lo = a_le[i] & 0x0F;
        uint8_t hi = a_le[i] >> 4;
        if (lo) h = ge_madd(h, bt.tbl[2 * i][lo]);
        if (hi) h = ge_madd(h, bt.tbl[2 * i + 1][hi]);
    }
    return h;
}

} // namespace

void fill_random_bytes(uint8_t *dst, size_t n) {
    // Thread-local 4 KiB buffer amortizes OS CSPRNG syscalls (128 keys/syscall, 100% lock-free).
    struct ThreadRngBuf {
        uint8_t buf[4096];
        size_t pos = sizeof(buf);
#if !defined(_WIN32)
        int urandom_fd = -1; // POSIX fallback when getrandom()/arc4random_buf() are unavailable
#endif
        ~ThreadRngBuf() {
            volatile unsigned char *p = reinterpret_cast<volatile unsigned char *>(buf);
            for (size_t i = 0; i < sizeof(buf); i++) p[i] = 0;
#if !defined(_WIN32)
            if (urandom_fd >= 0) ::close(urandom_fd);
#endif
        }
        void refill() {
#if defined(_WIN32)
            // BCryptGenRandom writes the whole buffer or fails; no partial-fill retry is needed.
            if (BCryptGenRandom(nullptr, buf, static_cast<ULONG>(sizeof(buf)),
                                BCRYPT_USE_SYSTEM_PREFERRED_RNG) != 0)
                throw std::runtime_error("BCryptGenRandom failed");
            pos = 0;
            return;
#elif defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__)
            arc4random_buf(buf, sizeof(buf));
            pos = 0;
            return;
#elif defined(__linux__)
            size_t got = 0;
            while (got < sizeof(buf)) {
                ssize_t r = getrandom(buf + got, sizeof(buf) - got, 0);
                if (r < 0) {
                    if (errno == EINTR) continue;
                    break;
                }
                if (r == 0) break;
                got += static_cast<size_t>(r);
            }
            if (got == sizeof(buf)) {
                pos = 0;
                return;
            }
#endif
#if !defined(_WIN32)
            if (urandom_fd < 0) {
                do {
                    urandom_fd = ::open("/dev/urandom", O_RDONLY | O_CLOEXEC);
                } while (urandom_fd < 0 && errno == EINTR);
                if (urandom_fd < 0)
                    throw std::runtime_error("failed to open /dev/urandom");
            }
            size_t got2 = 0;
            while (got2 < sizeof(buf)) {
                ssize_t r = ::read(urandom_fd, buf + got2, sizeof(buf) - got2);
                if (r < 0) {
                    if (errno == EINTR) continue;
                    throw std::runtime_error("failed to read /dev/urandom");
                }
                if (r == 0)
                    throw std::runtime_error("unexpected EOF reading /dev/urandom");
                got2 += static_cast<size_t>(r);
            }
#endif
            pos = 0;
        }
    };
    thread_local ThreadRngBuf rng;

    while (n > 0) {
        if (rng.pos >= sizeof(rng.buf))
            rng.refill();
        size_t avail = sizeof(rng.buf) - rng.pos;
        size_t take = (n < avail) ? n : avail;
        std::memcpy(dst, rng.buf + rng.pos, take);
        {
            volatile unsigned char *p = reinterpret_cast<volatile unsigned char *>(rng.buf + rng.pos);
            for (size_t i = 0; i < take; i++) p[i] = 0;
        }
        rng.pos += take;
        dst += take;
        n -= take;
    }
}

void ed25519_pubkey_from_seed(const uint8_t seed[32], uint8_t pubkey[32]) {
    static const bool gcrypt_ready = []() {
        if (!gcry_control(GCRYCTL_INITIALIZATION_FINISHED_P)) {
            gcry_check_version(GCRYPT_VERSION);
            gcry_control(GCRYCTL_DISABLE_SECMEM, 0);
            gcry_control(GCRYCTL_INITIALIZATION_FINISHED, 0);
        }
        return true;
    }();
    (void)gcrypt_ready;

    uint8_t az[64];
    gcry_md_hash_buffer(GCRY_MD_SHA512, az, seed, 32);
    az[0] &= 248;
    az[31] &= 63;
    az[31] |= 64;

    GeP3 A = ge_scalarmult_base_le(az);
    Fe zinv = fe_invert(A.Z);
    Fe x = fe_mul(A.X, zinv);
    Fe y = fe_mul(A.Y, zinv);

    uint8_t x_bytes[32];
    fe_to_bytes(x_bytes, x);
    fe_to_bytes(pubkey, y);
    pubkey[31] |= static_cast<uint8_t>((x_bytes[0] & 1) << 7);
}

void x25519_pubkey_from_scalar_le(const uint8_t scalar_le[32], uint8_t pubkey_le[32]) {
    uint8_t k[32];
    std::memcpy(k, scalar_le, 32);
    k[0] &= 248;
    k[31] &= 127;
    k[31] |= 64;

    // Birational equivalence: Ed25519 basepoint B has u(B) = (1+By)/(1-By) = 9 (X25519 basepoint).
    // Thus for any point P = k*B = (X:Y:Z), its Montgomery u-coordinate is (Z + Y) / (Z - Y) mod p.
    GeP3 P = ge_scalarmult_base_le(k);
    Fe num = fe_add(P.Z, P.Y);
    Fe den = fe_sub(P.Z, P.Y);
    Fe u = fe_mul(num, fe_invert(den));
    fe_to_bytes(pubkey_le, u);
}

void generate_ed25519_keypair(uint8_t seed_out[32], uint8_t pubkey_out[32]) {
    // Reject leading 0x00 byte (1/256 chance) so the OpenPGP MPI is always 249..256 bits (32 bytes),
    // avoiding GnuPG T5120 / T5267 interoperability bugs with stripped leading-zero Ed25519 seeds.
    do {
        fill_random_bytes(seed_out, 32);
    } while (seed_out[0] == 0);
    ed25519_pubkey_from_seed(seed_out, pubkey_out);
}

void generate_cv25519_keypair(uint8_t d_be_out[32], uint8_t pubkey_le_out[32]) {
    uint8_t k_le[32];
    fill_random_bytes(k_le, 32);
    k_le[0] &= 248;
    k_le[31] &= 127;
    k_le[31] |= 64;

    x25519_pubkey_from_scalar_le(k_le, pubkey_le_out);

    // OpenPGP v4 Curve25519Legacy stores secret scalar d as BIG-ENDIAN clamped MPI
    for (int i = 0; i < 32; i++)
        d_be_out[i] = k_le[31 - i];
}

} // namespace fast25519
