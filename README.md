<p align="center">
  <img src="docs/assets/gpg-fingerprint-filter-gpu-banner.png" alt="gpg-fingerprint-filter-gpu — Register-Resident GPU Vanity Filter for OpenPGP v4/v5/v6 &amp; OpenSSH" width="900">
</p>

<h1 align="center">gpg-fingerprint-filter-gpu</h1>

<p align="center">
  <strong>Register-resident, single-kernel GPU vanity fingerprint generator for OpenPGP (v4 / LibrePGP v5 / RFC 9580 v6) and OpenSSH keys &amp; certificates — zero intermediate VRAM traffic across CUDA, Vulkan, Metal, and ARMv8-SHA2 CPU.</strong>
</p>

<p align="center">
  <a href="https://github.com/comicchang/gpg-fingerprint-filter-gpu/actions/workflows/fast-ci.yml"><img src="https://github.com/comicchang/gpg-fingerprint-filter-gpu/actions/workflows/fast-ci.yml/badge.svg" alt="Fast CI"></a>
  <a href="https://github.com/comicchang/gpg-fingerprint-filter-gpu/actions/workflows/repo-hygiene.yml"><img src="https://github.com/comicchang/gpg-fingerprint-filter-gpu/actions/workflows/repo-hygiene.yml/badge.svg" alt="Repo Hygiene"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/C%2B%2B-17-00599C.svg" alt="C++17">
  <img src="https://img.shields.io/badge/Backends-CUDA%20%7C%20Vulkan%20%7C%20Metal%20%7C%20CPU-34d399.svg" alt="Backends">
</p>

<p align="center">
  <strong>English</strong> | <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="#why-this-project">Why</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#benchmarks--highlights">Benchmarks</a> ·
  <a href="#supported-algorithms">Algorithms</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#repository-layout">Layout</a> ·
  <a href="#documentation">Docs</a> ·
  <a href="#license--security-notice">License &amp; Security</a>
</p>

---

## Why This Project

Most vanity key generators either burn host CPU cycles serializing packets per candidate or stream gigabytes of intermediate digests through VRAM. `gpg-fingerprint-filter-gpu` compiles your pattern DSL directly into a **single register-resident GPU kernel** at runtime:

- **Zero intermediate VRAM traffic**: Candidate hashes never leave GPU registers; only matched timestamps are appended to a 260-byte atomic ring buffer per slot.
- **Full-round algebraic & early-exit optimization**: 80-round GF(2) Chunk 0 linear message schedule with Rounds 0–5 constant folding, Round-75 (`h4`) early exit on SHA-1, Block 0 precomputation + Round-60 (`h7`) early exit on SHA-256, and exact trailing-guard subsumption pruning.
- **Architecture-aware CUDA codegen**: Automatic 4-way ILP Chunk 0 + full 4-way ILP Chunk 1 with `h4`-only register retention on `sm_70+` (`regs=40, lmem=0`, 100% Ada SM occupancy) and automatic 2-way ILP (`regs=38, lmem=0`) + occupancy wave-aligned grids on pre-Volta `sm_50..sm_62`.
- **Unified multi-protocol & multi-backend core**: One pure C++17 cryptographic core (`src/core/`, zero GPU SDK headers) drives CUDA, Apple Metal, Vulkan, and reference ARMv8-SHA2 CPU backends via hot-loadable plugins (`dlopen` / `LoadLibraryA`) or optional static linking (`-DGPG_STATIC_BACKENDS=ON`).
- **Host-verified exclusive persistence**: Every GPU match is recomputed and validated on CPU before writing `0600` (`O_EXCL` / `CREATE_NEW`) secret-key files — zero network calls, zero telemetry.

---

## Architecture

<p align="center">
  <img src="docs/assets/architecture-overview.svg" alt="gpg-fingerprint-filter-gpu Architecture Overview" width="100%">
</p>

The CPU backend is the executable specification: backend-specific code (`src/backends/`) handles only kernel compilation and dual-slot async dispatch, while key generation, OpenPGP/OpenSSH packet serialization, pattern AST compilation, and post-match verification live strictly in `src/core/`.

---

## Benchmarks & Highlights

<p align="center">
  <img src="docs/assets/benchmarks-and-profile.svg" alt="CUDA Kernel Optimization Profile on NVIDIA L4 and Dual GTX 1080 Ti" width="100%">
</p>

| Metric | Measured Result | Hardware / Scope |
|---|---|---|
| **Intermediate VRAM traffic** | **`0 bytes`** (`260 B` atomic match ring buffer/slot) | All GPU backends (CUDA, Metal, Vulkan) |
| **Ada (`sm_89`) `nistp384` throughput** | **`7.83 GH/s`** single / **`15.44 GH/s`** dual (`+10.05%` vs baseline) | NVIDIA L4 (72W TDP), `regs=40, lmem=0, occ=6` |
| **Pascal (`sm_61`) `nistp384` throughput** | **`10.76 GH/s`** code-only (`+10.1%`) / **`11.46 GH/s`** tuned | Dual GTX 1080 Ti (heat-soaked), `regs=38, lmem=0, occ=6` |
| **Turing (`sm_75`) & Apple Silicon** | `ed25519`: **`~6.8 / ~3.8 GH/s`** · `nistp384`: **`~3.9 / ~2.1 GH/s`** | Tesla T4 / Apple M4 Pro (Metal) |
| **Offline correctness suite** | **`11,301+` assertions** (CUDA/MSL/Vulkan CPU shims + SPIR-V) | Zero GPU required (`ctest` + `repo_hygiene_check.py`) |

---

## Supported Algorithms

| Packet / Key Format | Fingerprint | Algorithms (`-a`) | Typical Throughput (T4 / M4 Pro) |
|---|---|---|---|
| **OpenPGP v4** (RFC 4880) | 40-hex SHA-1 | `ed25519`, `cv25519`, `nistp256/384/521` (`+ecdh`), `brainpool256/384/512` (`+ecdh`), `secp256k1`, `rsa2048/3072/4096` | `ed25519`: ~6.8 / ~3.8 GH/s; `nistp384`: ~3.9 / ~2.1 GH/s |
| **LibrePGP v5** (GnuPG 2.5+) | 64-hex SHA-256 | `ed448` (primary), `cv448` / `x448` (subkey, supports `--primary-key` binding) | `ed448`: ~1.5 / ~0.8+ GH/s (M4 Pro CPU: ~191 MH/s) |
| **OpenPGP v6** (RFC 9580) | 64-hex SHA-256 | `ed25519-v6` (primary), `x25519-v6` (subkey, supports `--primary-key` binding) | `ed25519-v6`: ~1.3+ GH/s (M4 Pro CPU: ~429 MH/s) |
| **OpenSSH Keys & Certs** | `SHA256:<43-char Base64>` | `ssh-ed25519`, `ssh-nistp256/384/521`, `ssh-rsa` (`2048/3072/4096`), `ssh-cert`, `ssh-rsa-cert` | `ssh-rsa`: ~50–70 MH/s CPU (multi-GH/s GPU); `ssh-cert`: ~15.5 MH/s |

> **Tip**: Pass `-a ed25519`, `-a cv25519`, or `-a nistp384` explicitly for OpenPGP. The legacy default `-a rsa` (`rsa2048`) is CPU-keygen-heavy and hashes 5 SHA-1 chunks per timestamp instead of 1–2.

### Pattern DSL Examples

```bash
./build/gpg-fingerprint-filter-gpu -a ed25519 "deadbeef" ./out
./build/gpg-fingerprint-filter-gpu -a nistp384 "^cafe*beef$" ./out
./build/gpg-fingerprint-filter-gpu -a nistp384 "x{14}|x{14}.|x{14}.." ./out
./build/gpg-fingerprint-filter-gpu -a ed25519 "x{10}|(xy){5}|@asc(9)" ./out
./build/gpg-fingerprint-filter-gpu -a ssh-rsa "^Cafe*8$" ./ssh-out
```

For OpenPGP hex patterns, each extra fixed hex digit is 16× rarer; backreferences like `x{10}` match any 10 identical hex digits (`0000000000`..`ffffffffff`), making them 16× faster than a fixed 10-char literal. For OpenSSH Base64 patterns, each fixed Base64 character is 64× rarer (6 bits; 16× for the final 43rd character).

---

## Quick Start

Build and verify completely offline (only C++17 + `libgcrypt` required; available GPU backends are auto-detected at configure time):

```bash
# 1. Configure & build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel

# 2. Run deterministic offline tests & repository hygiene checks (zero GPU needed)
ctest --test-dir build --output-on-failure
python3 tests/repo_hygiene_check.py

# 3. Inspect available backends & supported algorithms
./build/gpg-fingerprint-filter-gpu --device-info
./build/gpg-fingerprint-filter-gpu --list-algorithms

# 4. Estimate pattern difficulty without running a search
./build/gpg-fingerprint-filter-gpu --dry-run -a nistp384 "x{14}|x{14}.|x{14}.."

# 5. Search for a vanity OpenPGP key or OpenSSH key/certificate
./build/gpg-fingerprint-filter-gpu -a ed25519 "deadbeef" ./out
./build/gpg-fingerprint-filter-gpu -a nistp384 -b 2019-12-31 -t 5y "deadbeef" ./out
./build/gpg-fingerprint-filter-gpu -a ssh-ed25519 "^SSH" ./ssh-out
./build/gpg-fingerprint-filter-gpu -a ssh-rsa-cert --ssh-principals alice,ops "^Cert" ./ssh-out
```

CPU-only build (no GPU SDKs required):

```bash
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_CUDA=OFF -DENABLE_METAL=OFF -DENABLE_VULKAN=OFF
cmake --build build-cpu --parallel
ctest --test-dir build-cpu --output-on-failure
```

### Backends

| Backend | Build Requirement | Runtime Flag | Status |
|---|---|---|---|
| **CPU** | C++17, `libgcrypt` | `--backend cpu` | Reference executable specification (ARMv8-SHA2 on ARM64 / Apple Silicon) |
| **CUDA** | CUDA toolkit (`libcuda`, `libnvrtc`) | `--backend cuda` | Verified on NVIDIA L4 (`sm_89`), Tesla T4 (`sm_75`), GTX 1080 Ti (`sm_61`) |
| **Metal** | macOS + Metal framework | `--backend metal` | Verified on Apple Silicon (M4 Pro) |
| **Vulkan** | Vulkan loader + headers (`shaderc` or `glslangValidator`) | `--backend vulkan` | Tested via MoltenVK; native Linux Vulkan CI-gated on SPIR-V validation |

---

## Repository Layout

| Path | Purpose |
|---|---|
| [`src/core/`](src/core/) | Pure C++17 keygen, RFC 4880 / v5 / v6 / OpenSSH packet engine, GF(2) precomputation, pattern DSL AST, and CUDA/MSL/GLSL/Slang emitter |
| [`src/backends/`](src/backends/) | Shared `gpu_runner` contract, Plugin ABI v1, and CUDA / Metal / Vulkan / CPU runners |
| [`tests/`](tests/) | Deterministic offline suite ([`test_all.cpp`](tests/test_all.cpp)), hygiene & binary-allowlist gate ([`repo_hygiene_check.py`](tests/repo_hygiene_check.py)), and mock Vulkan header |
| [`docs/`](docs/) | User & developer guides plus visual assets ([`docs/assets/`](docs/assets/)) |
| [`bench/`](bench/) | Reproducible benchmark harness ([`bench.py`](bench/bench.py)) and CUDA block/grid sweep tool ([`block_sweep.py`](bench/block_sweep.py)) |
| [`scripts/`](scripts/) | Helper scripts for NIST P-384 verification/import ([`import_nistp384_key.sh`](scripts/import_nistp384_key.sh)) and batch key workflows |
| [`.github/`](.github/) | Fast CI, Repo Hygiene, Cross-Platform workflows, issue/PR templates, and [`CODEOWNERS`](.github/CODEOWNERS) |

---

## Documentation

- [Build and Install](docs/build-and-install.md) — Linux, macOS, Windows (MSYS2), static vs plugin backends
- [CLI and Pattern DSL](docs/usage-and-dsl.md) — Backreferences, character classes, anchors, `--dry-run`, CUDA tuning env vars
- [Importing and Binding OpenPGP Keys](docs/gpg-import-guide.md) — v4/v5/v6 GnuPG/Sequoia import, subkey binding, passphrase & UID hygiene
- [SSH Public Key & OpenSSH Certificate Vanity Guide](docs/ssh-vanity-guide.md) — Base64 patterns, RSA exponent stepping, `*-cert-v01@openssh.com`
- [Architecture and Kernel Design](docs/architecture.md) — Register-resident pipeline, GF(2) schedule, early-exit guards, Plugin ABI
- [Benchmarks](bench/README.md) — Running reproducible throughput and block-size sweeps
- [Roadmap](ROADMAP.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Code of Conduct](CODE_OF_CONDUCT.md)

---

## License & Security Notice

- **License**: Released under the [MIT License](LICENSE). See [NOTICE](NOTICE) for upstream acknowledgments and dynamic-linkage compatibility notes (`libgcrypt` LGPL-2.1-or-later).
- **Key Handling & Disclaimer**: Matched keys are written exclusively (`0600` / `O_EXCL` / `CREATE_NEW`) as **unprotected** secret-key files (`s2k = 0`) so they can be imported locally. Immediately import into GnuPG (or protect with `ssh-keygen -p`), attach your real User ID, remove the `NONAME` placeholder UID, and set a strong passphrase (or run [`scripts/import_nistp384_key.sh`](scripts/import_nistp384_key.sh) for NIST P-384). A vanity fingerprint is purely cosmetic and does not increase or reduce underlying cryptographic strength.
- **Vulnerability Reporting**: See [SECURITY.md](SECURITY.md) — please report cryptographic or permission issues privately via GitHub Security Advisories.
