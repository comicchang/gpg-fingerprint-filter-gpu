# gpg-fingerprint-filter-gpu

Generate OpenPGP keys whose fingerprints match a pattern. The program is a small host
executable with optional CPU, CUDA, Vulkan, and Metal backends; the CPU backend is the portable
reference path.

It writes an unprotected secret-key packet. Import it, add a User ID, and set a passphrase. A
pretty fingerprint does not change the key's cryptographic strength.

## Quick start

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

./build/gpg-fingerprint-filter-gpu -a nistp384 "deadbeef" ./out
```

The selected backends are detected at build time. Use `--backend cpu`, `cuda`, `vulkan`, or
`metal`; `--device-info` lists what the host can load. If a GPU backend is unavailable, the CPU
fallback still works.

## Pattern examples

```bash
./build/gpg-fingerprint-filter-gpu -a nistp384 "deadbeef" ./out
./build/gpg-fingerprint-filter-gpu -a nistp384 "^cafe.*beef$" ./out
./build/gpg-fingerprint-filter-gpu -a nistp384 "x{8}" ./out
./build/gpg-fingerprint-filter-gpu -a nistp384 "[0-9]{8}" ./out
```

Each extra hex digit is 16× rarer. Ten identical characters is a useful demo; 14+ identical
characters is a multi-week run on one GPU, and 16 is years.

## Backends

| Backend | Build requirement | Runtime selection | Status |
|---|---|---|---|
| CPU | C++17, `libgcrypt` | `--backend cpu` | reference path |
| CUDA | CUDA toolkit | `--backend cuda` | tested on Tesla T4 |
| Vulkan | Vulkan loader + headers | `--backend vulkan` | tested via MoltenVK; native AMD not verified |
| Metal | macOS + Metal toolchain | `--backend metal` | tested on Apple silicon |

Run the CPU backend when changing kernels or adding a backend; GPU results should match it.

## Import the generated key

The output is `<out>/<timestamp>-<fingerprint>.gpg`, containing an unprotected secret-key packet.
See [Importing keys](docs/gpg-import-guide.md) for v4/v5 binding and GnuPG notes. RFC 9580 v6 keys
use a different ecosystem; GnuPG 2.5.24 does not accept their algorithm IDs.

## Development

```bash
cmake -S . -B build-cpu -DENABLE_CUDA=OFF -DENABLE_METAL=OFF -DENABLE_VULKAN=OFF
cmake --build build-cpu -j
ctest --test-dir build-cpu --output-on-failure
```

The CPU implementation is the executable specification. Backend-specific code should contain only
kernel and dispatch mechanics; pattern semantics, key serialization, and fingerprint validation
belong in shared code.

## Documentation

- [Build and install](docs/build-and-install.md)
- [CLI and pattern DSL](docs/usage-and-dsl.md)
- [Importing and binding keys](docs/gpg-import-guide.md)
- [Architecture and kernel design](docs/architecture.md)
- [Benchmarks](bench/README.md)

## License and security

See [LICENSE](LICENSE), [NOTICE](NOTICE), and [SECURITY.md](SECURITY.md).
