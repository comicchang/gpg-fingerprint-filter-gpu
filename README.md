# gpg-fingerprint-filter-gpu

Generate OpenPGP (v4 / LibrePGP v5 / RFC 9580 v6) keys and OpenSSH public keys / `*-cert-v01@openssh.com`
certificates whose fingerprints match a pattern. The program is a small host executable with
optional CPU (ARMv8-SHA2 + GF(2) + SWAR), CUDA, Vulkan, and Metal backends.

Candidate digests stay purely in GPU registers inside a single runtime-JIT fused kernel (zero
intermediate VRAM traffic; only a 260-byte atomic match ring buffer per slot), featuring
Round-75 (`h4`) early exit on SHA-1 and constant-folded Block 0 + pre-expanded extra blocks +
Round-60 (`h7`) early exit on SHA-256. Matched keys are written exclusively (`0600`) as
unprotected secret-key files — import into GnuPG (or `ssh-add` / `ssh-keygen -p`), add a real
User ID, and set a passphrase right away. A vanity fingerprint does not alter cryptographic
strength.

## Quick start

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

# Estimate pattern difficulty without running a search
./build/gpg-fingerprint-filter-gpu --dry-run -a ed25519 "deadbeef|x{10}"

# Search for a vanity OpenPGP Ed25519 or NIST P-384 key
./build/gpg-fingerprint-filter-gpu -a ed25519 "deadbeef" ./out
./build/gpg-fingerprint-filter-gpu -a nistp384 "deadbeef" ./out

# Search for a vanity OpenSSH keypair or *-cert-v01@openssh.com certificate
./build/gpg-fingerprint-filter-gpu -a ssh-ed25519 "^SSH" ./ssh-out
./build/gpg-fingerprint-filter-gpu -a ssh-rsa-cert --ssh-principals alice,ops "^Cert" ./ssh-out
```

> **Tip**: Pass `-a ed25519`, `-a cv25519`, or `-a nistp384` explicitly for OpenPGP. The legacy
> default `-a rsa` (`rsa2048`) is CPU-keygen-heavy and hashes 5 SHA-1 chunks per timestamp instead
> of 1–2.

Available backends are detected at build time. Use `--backend cpu`, `cuda`, `vulkan` (`vk`), or
`metal`; `--device-info` lists what the host can load, and `--list-algorithms` (`-a list`) prints
all supported OpenPGP and OpenSSH modes.

## Supported algorithm families

| Packet / key format | Fingerprint | Algorithms (`-a`) | Typical throughput (Tesla T4 / Apple M4 Pro) |
|---|---|---|---|
| **OpenPGP v4** (RFC 4880) | 40-hex SHA-1 | `ed25519`, `cv25519`, `nistp256/384/521` (`+ecdh`), `brainpool256/384/512` (`+ecdh`), `secp256k1`, `rsa2048/3072/4096` | `ed25519`: ~6.8 / ~3.8 GH/s; `nistp384`: ~3.9 / ~2.1 GH/s |
| **LibrePGP v5** (GnuPG 2.5+) | 64-hex SHA-256 | `ed448` (primary), `cv448` / `x448` (subkey, supports `--primary-key` binding) | `ed448`: ~1.5 / ~0.8+ GH/s (M4 Pro CPU: ~191 MH/s) |
| **OpenPGP v6** (RFC 9580) | 64-hex SHA-256 | `ed25519-v6` (primary), `x25519-v6` (subkey, supports `--primary-key` binding) | `ed25519-v6`: ~1.3+ GH/s (M4 Pro CPU: ~429 MH/s) |
| **OpenSSH Keys & Certs** | `SHA256:<43-char Base64>` | `ssh-ed25519`, `ssh-rsa` (`2048/3072/4096`), `ssh-cert`, `ssh-rsa-cert` | `ssh-rsa`: ~50–70 MH/s CPU (multi-GH/s GPU); `ssh-cert`: ~15.5 MH/s |

## Pattern examples

```bash
./build/gpg-fingerprint-filter-gpu -a ed25519 "deadbeef" ./out
./build/gpg-fingerprint-filter-gpu -a nistp384 "^cafe*beef$" ./out
./build/gpg-fingerprint-filter-gpu -a ed25519 "x{10}|(xy){5}|@asc(9)" ./out
./build/gpg-fingerprint-filter-gpu -a nistp384 "[0-9]{10}" ./out
./build/gpg-fingerprint-filter-gpu -a ssh-rsa "^Cafe*8$" ./ssh-out
```

For OpenPGP hex patterns, each extra fixed hex digit is 16× rarer; backreferences like `x{10}`
match any 10 identical hex digits (`0000000000`..`ffffffffff`), making them 16× faster than a
fixed 10-char literal. For OpenSSH Base64 patterns, each fixed Base64 character is 64× rarer
(6 bits; 16× for the final 43rd character).

## Backends

| Backend | Build requirement | Runtime selection | Status |
|---|---|---|---|
| CPU | C++17, `libgcrypt` | `--backend cpu` | reference path (ARMv8-SHA2 accelerated on Apple silicon / ARM64) |
| CUDA | CUDA toolkit (`libcuda`, `libnvrtc`) | `--backend cuda` | tested on Tesla T4 |
| Vulkan | Vulkan loader + headers (`shaderc` or `glslangValidator`) | `--backend vulkan` | tested via MoltenVK; native Linux Vulkan CI-gated on SPIR-V |
| Metal | macOS + Metal framework | `--backend metal` | tested on Apple silicon (M4 Pro) |

Run the CPU backend and `ctest` when changing kernels or adding a backend; GPU results must match it.

## Import the generated key

For OpenPGP, the output is `<out>/<timestamp>-<fingerprint>.gpg`, containing an unprotected
secret-key packet; see [Importing keys](docs/gpg-import-guide.md) for v4/v5 binding and GnuPG
notes (RFC 9580 v6 targets Sequoia `sq` / OpenPGP.js 6; GnuPG 2.5.24 follows LibrePGP v5). For
OpenSSH keys and `*-cert-v01@openssh.com` certificates, see the
[SSH Vanity Fingerprint Guide](docs/ssh-vanity-guide.md).

## Development

```bash
cmake -S . -B build-cpu -DENABLE_CUDA=OFF -DENABLE_METAL=OFF -DENABLE_VULKAN=OFF
cmake --build build-cpu -j
ctest --test-dir build-cpu --output-on-failure
```

The CPU implementation is the executable specification. Backend-specific code contains only kernel
compilation and dispatch mechanics; pattern semantics, key serialization, and post-match
verification live in shared `src/core/` modules.

## Documentation

- [Build and install](docs/build-and-install.md)
- [CLI and pattern DSL](docs/usage-and-dsl.md)
- [Importing and binding keys](docs/gpg-import-guide.md)
- [SSH public key & OpenSSH certificate vanity guide](docs/ssh-vanity-guide.md)
- [Architecture and kernel design](docs/architecture.md)
- [Benchmarks](bench/README.md)

## License and security

See [LICENSE](LICENSE), [NOTICE](NOTICE), and [SECURITY.md](SECURITY.md).
