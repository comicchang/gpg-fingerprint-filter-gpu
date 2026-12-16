#ifndef GPG_FILTER_FAST_25519_HPP_
#define GPG_FILTER_FAST_25519_HPP_

#include <array>
#include <cstddef>
#include <cstdint>

namespace fast25519 {

// Derives the 32-byte compressed Ed25519 public key (RFC 8032) from a 32-byte seed.
// Uses SHA-512 (via libgcrypt, stateless & lock-free) + precomputed windowed basepoint table.
void ed25519_pubkey_from_seed(const uint8_t seed[32], uint8_t pubkey[32]);

// Derives the 32-byte little-endian X25519 public u-coordinate (RFC 7748) from a 32-byte
// little-endian scalar (applies RFC 7748 / djb-tweak clamping internally).
void x25519_pubkey_from_scalar_le(const uint8_t scalar_le[32], uint8_t pubkey_le[32]);

// Generates an OpenPGP v4 Ed25519 keypair:
//   - seed_out: 32-byte seed with seed_out[0] != 0 (avoids GnuPG T5120/T5267 short-MPI bug)
//   - pubkey_out: 32-byte compressed Ed25519 point (caller prepends 0x40 for OpenPGP MPI)
void generate_ed25519_keypair(uint8_t seed_out[32], uint8_t pubkey_out[32]);

// Generates an OpenPGP v4 Cv25519 (Curve25519Legacy ECDH) keypair:
//   - d_be_out: 32-byte BIG-ENDIAN clamped scalar (bit 255=0, bit 254=1, bits 2..0=0),
//               matching RFC 9580 §5.5.5.6.1.1 / GnuPG MPI wire format directly
//   - pubkey_le_out: 32-byte little-endian u-coordinate (caller prepends 0x40 for OpenPGP MPI)
void generate_cv25519_keypair(uint8_t d_be_out[32], uint8_t pubkey_le_out[32]);

// Thread-local lock-free OS CSPRNG reader (getrandom / arc4random_buf / /dev/urandom).
void fill_random_bytes(uint8_t *dst, size_t n);

} // namespace fast25519

#endif
