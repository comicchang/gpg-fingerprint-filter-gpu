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
  <a href="#benchmarks--performance">Benchmarks</a> ·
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
- **Architecture-aware CUDA codegen**: Automatic 4-way ILP Chunk 0 + full 4-way ILP Chunk 1 with `h4`-only register retention on `sm_70+` (`regs=40, lmem=0`, 100% Ada SM occupancy) and automatic 2-way ILP with balanced add trees (`regs=39, lmem=0, occ=6`) + occupancy wave-aligned grids on pre-Volta `sm_50..sm_62`.
- **Unified multi-protocol & multi-backend core**: One pure C++17 cryptographic core (`src/core/`, zero GPU SDK headers) drives CUDA, Apple Metal, Vulkan, and reference ARMv8-SHA2 CPU backends via hot-loadable plugins (`dlopen` / `LoadLibraryA`) or optional static linking (`-DGPG_STATIC_BACKENDS=ON`).
- **Host-verified exclusive persistence**: Every GPU match is recomputed and validated on CPU before writing `0600` (`O_EXCL` / `CREATE_NEW`) secret-key files — zero network calls, zero telemetry.

---

## Architecture

<p align="center">
  <img src="docs/assets/architecture-overview.svg" alt="gpg-fingerprint-filter-gpu Architecture Overview" width="100%">
</p>

The CPU backend is the executable specification: backend-specific code (`src/backends/`) handles only kernel compilation and dual-slot async dispatch, while key generation, OpenPGP/OpenSSH packet serialization, pattern AST compilation, and post-match verification live strictly in `src/core/`.

---

## Benchmarks & Performance

<p align="center">
  <img src="docs/assets/benchmarks-and-profile.svg" alt="CUDA Kernel Optimization Profile on NVIDIA L4 and Dual GTX 1080 Ti" width="100%">
</p>

> **Legend**: **`★`** = silicon-verified measurement in this repository (median of repeated runs; see [`bench/README.md`](bench/README.md)); **`~`** = scaled cross-hardware estimate with methodology disclosed below.

### Measured Highlights vs Legacy Engine (`740efd8`)

| Milestone / Hardware | Measured Result (`★`) | Notes |
|---|---|---|
| **Tesla T4 (`sm_75`) — Fused vs Legacy** | `ed25519`: `3.55 → 6.80–6.85 GH/s` (**1.92×**) · `cv25519`: `1.49 → 3.40–3.64 GH/s` (**2.44×**) | Eliminates ~40 GB intermediate VRAM (`260 B`/slot); `fast_25519` keygen **~300×** faster (`~120k–142k keys/s/core`) |
| **NVIDIA L4 (`sm_89`, 72W TDP)** | `nistp384`: **`7.83 GH/s`** single / **`15.44 GH/s`** dual (**`+10.05%`** vs baseline) | Full 4-way ILP + `h4` cold recompute (`regs=40, lmem=0, occ=6`, 100% Ada SM occupancy) |
| **Dual GTX 1080 Ti (`sm_61`, Pascal)** | `nistp384`: **`10.76 GH/s`** stock / **`11.49 GH/s`** heat-soaked @ 83–84°C *(single card **`6.65 GH/s`** @ 1835 MHz)* | Auto pre-Volta 2-way ILP + balanced `RND*_2` add tree (`regs=39, lmem=0, occ=6, grid=336`, `+1.76%` IPC); tuned with `mem -2000`, `gpc +100 MHz`, 100% fan |
| **Apple M4 Pro (16C GPU / 12C CPU, AC)** | Metal: `ed25519` **`4.54 GH/s`**, `nistp384` **`2.23 GH/s`**, `ed25519-v6` **`1.49 GH/s`**, `ed448` **`836 MH/s`** | Metal dual-pipe `extr`+`mul64` + Carry-Forward `Maj`: **`+10.4%`** on `ed25519-v6` (`1.55 GH/s` kernel), **`+5.8%`** on `ed448` (`862 MH/s` kernel); 12C ARMv8-SHA2 CPU: `ed25519-v6` **`460.2 MH/s`** |

### Measured Multi-Algorithm Matrix (Tesla T4 CUDA vs Apple M4 Pro)

| Algorithm (`-a`) | Format & Blocks / ts | CPU Keygen (1T M4 Pro) | Tesla T4 CUDA (`★`) | M4 Pro Metal (`★`) | M4 Pro Vulkan (`★`) | M4 Pro 12T CPU (`★`) |
|---|---|---:|---:|---:|---:|---:|
| `ed25519` | v4 · 1×SHA-1 | `8.4 µs` | **6.51–6.85 GH/s** | **4.54 GH/s** *(4.70 kernel)* | **4.47 GH/s** | 92–101 MH/s |
| `cv25519` (`x25519`) | v4 · 2×SHA-1 | `7.0 µs` | **3.40–3.64 GH/s** | **2.32 GH/s** | — | 62.6 MH/s |
| `nistp256` / `nistp384` (`+ecdh`) | v4 · 2×SHA-1 | `5.3 / 9.8 ms` | **3.37–3.93 GH/s** | **2.23 GH/s** *(2.32 kernel)* | **1.58 GH/s** | 46.0 MH/s |
| `nistp521` / `brainpool512` (`+ecdh`) | v4 · 3×SHA-1 | `19.7 ms` | **2.30–2.68 GH/s** | **1.44 GH/s** | **0.85 GH/s** | 41.2 MH/s |
| `rsa2048` / `rsa3072` / `rsa4096` | v4 · 5 / 7 / 9×SHA-1 | `40 / 306 / 384 ms` | **0.85 / 0.50 / 0.11 GH/s** | **0.84 / 0.56 / 0.32 GH/s** | — | 23.5 / — / 5.5 MH/s |
| `ed448` / `cv448` | v5 · 2×SHA-256 | `3.8 / 5.2 ms` | **1.31–1.49 GH/s** | **836.1 MH/s** *(862 kernel)* | **740.5 MH/s** | **218.4 MH/s** *(ARMv8-SHA2)* |
| `ed25519-v6` / `x25519-v6` | v6 · 1×SHA-256 | `8.4 / 7.0 µs` | **2.30 GH/s** | **1.49 GH/s** *(1.55 kernel)* | **1.33 GH/s** | **460.2 MH/s** *(ARMv8-SHA2)* |
| `ssh-rsa` / `ssh-ed25519` / `ssh-cert` | OpenSSH SHA-256 | — | GPU (`ssh-rsa`) | **337.0 MH/s** (`ssh-rsa`) | — | **1.18 MH/s** (`ed25519`) · **~15.5 MH/s** (`cert`) |

### Cross-Hardware Throughput & Expected Vanity ETA

#### CUDA (NVIDIA GPUs) — Anchored to Measured T4, GTX 1080 Ti & L4

| GPU | Arch / SMs | `ed25519` (1×SHA-1) | `nistp384` (2×SHA-1) | `ed25519 x{12}` (44b) | `nistp384 x{14}\|..` (50.4b) | `ed25519 x{16}` (60b) |
|---|---|---:|---:|---:|---:|---:|
| **Tesla T4** (`★`) | `sm_75` · 40 SM | **6.51–6.85 GH/s** ★ | **3.93 GH/s** ★ | 43 min | 4.4 d | 5.4 yr |
| **GTX 1080 Ti (1×)** (`★`) | `sm_61` · 28 SM | ~9.4 GH/s | **5.38 GH/s** ★ | ~31 min | **3.2 d** | ~3.9 yr |
| **2× GTX 1080 Ti** (`★`) | `sm_61` · 56 SM | ~18.8 GH/s | **10.76 GH/s** ★ *(11.49 tuned)* | ~16 min | **1.6 d** *(1.5 d tuned)* | ~1.9 yr |
| **NVIDIA L4 (1×)** (`★`) | `sm_89` · 58 SM | ~13.7 GH/s | **7.83 GH/s** ★ | ~21 min | **2.2 d** | ~2.7 yr |
| **2× NVIDIA L4** (`★`) | `sm_89` · 116 SM | ~27.0 GH/s | **15.44 GH/s** ★ | ~11 min | **1.1 d** | ~1.4 yr |
| RTX 3060 *(Est.)* | `sm_86` · 28 SM | ~5.9 GH/s | ~3.4 GH/s | ~49 min | ~5.1 d | ~6.1 yr |
| RTX 4060 *(Est.)* | `sm_89` · 24 SM | ~7.0 GH/s | ~4.0 GH/s | ~42 min | ~4.3 d | ~5.2 yr |
| RTX 3080 *(Est.)* | `sm_86` · 68 SM | ~13.9 GH/s | ~7.9 GH/s | ~21 min | ~2.2 d | ~2.6 yr |
| RTX 4070 *(Est.)* | `sm_89` · 46 SM | ~13.6 GH/s | ~7.8 GH/s | ~22 min | ~2.2 d | ~2.7 yr |
| A100 80GB *(Est.)* | `sm_80` · 108 SM | ~18.2 GH/s | ~10.4 GH/s | ~16 min | ~1.7 d | ~2.0 yr |
| RTX 4080 *(Est.)* | `sm_89` · 76 SM | ~22.8 GH/s | ~13.0 GH/s | ~13 min | ~1.3 d | ~1.6 yr |
| RTX 4090 *(Est.)* | `sm_89` · 128 SM | ~38.5 GH/s | ~22.0 GH/s | ~8 min | ~19.0 h | ~347 d |
| RTX 5090 *(Est.)* | `sm_120` · 170 SM | ~88.0 GH/s | ~50.3 GH/s | ~3 min | ~8.3 h | ~152 d |

<sub>CUDA estimates scale from our measured `sm_89` L4 anchor (`7.83 GH/s` `nistp384` at `58 SM × ~1.98 GHz`, `dc5ae7a` 4-way ILP) via `SM × boost clock × INT32/SM` (`±25–35%` depending on power limit, sustained clock, and Blackwell `2× INT32/SM` dual-issue utilization). `ed25519` scales at `~1.75×` of `nistp384` (measured `1.73×` on T4, `1.82×` on M4 Pro).</sub>

#### Metal (Apple Silicon) — Anchored to Measured Apple M4 Pro (16C)

| Apple Silicon Chip | GPU Cores | `ed25519` (1×SHA-1) | `nistp384` (2×SHA-1) | `ed25519 x{10}` (36b) | `ed25519 x{12}` (44b) | `ed25519 x{14}` (52b) | `ed25519 x{16}` (60b) |
|---|---:|---:|---:|---:|---:|---:|---:|
| M1 *(Est.)* | 8C | ~1.36 GH/s | ~0.67 GH/s | ~50 s | ~3.6 h | ~38.3 d | ~26.8 yr |
| M1 Pro *(Est.)* | 16C | ~2.72 GH/s | ~1.33 GH/s | ~25 s | ~1.8 h | ~19.1 d | ~13.4 yr |
| M4 *(Est.)* | 10C | ~2.84 GH/s | ~1.39 GH/s | ~24 s | ~1.7 h | ~18.4 d | ~12.9 yr |
| M2 Pro *(Est.)* | 19C | ~3.50 GH/s | ~1.71 GH/s | ~20 s | ~1.4 h | ~14.9 d | ~10.5 yr |
| M3 Pro *(Est.)* | 18C | ~3.86 GH/s | ~1.89 GH/s | ~18 s | ~1.3 h | ~13.5 d | ~9.5 yr |
| **M4 Pro** (`★`) | **16C** | **4.54 GH/s** ★ | **2.22 GH/s** ★ | **15 s** | **1.1 h** | **11.5 d** | **8.0 yr** |
| M5 Pro *(Est.)* | 20C | ~6.54 GH/s | ~3.20 GH/s | ~11 s | ~45 min | ~8.0 d | ~5.6 yr |
| M4 Max *(Est.)* | 40C | ~11.35 GH/s | ~5.55 GH/s | ~6 s | ~26 min | ~4.6 d | ~3.2 yr |

<sub>Apple Silicon estimates anchor to our AC-powered Apple M4 Pro 16C measurement on the latest 80-round GF(2) + `t^1` kernel (`★ 4.54 GH/s` on `ed25519`, `★ 2.22 GH/s` on `nistp384`), scaled via median 3DMark / Geekbench 6 Compute ratios and same-generation GPU core counts (`±20%`, subject to chassis thermal headroom).</sub>

#### Pattern Difficulty & ETA Rules of Thumb

| Pattern | Difficulty (`E[H]`) | Notes |
|---|---:|---|
| `x{8}` (8 identical hex) | `28.0 bits` (`2.68×10⁸`) | Seconds on any GPU (all 22 algos matched in `17.8 s` total on M4 Pro Metal) |
| `x{10}` (10 identical hex) | `36.0 bits` (`6.87×10¹⁰`) | Seconds to ~1 min on modern GPUs |
| `x{12}` (12 identical hex) | `44.0 bits` (`1.76×10¹³`) | Minutes to ~2 h on desktop / Apple Silicon GPUs |
| `x{14}\|x{14}.\|x{14}..` (14-in-last-16) | `50.4 bits` (`1.50×10¹⁵`) | `~3×` faster than anchored `x{14}` (~1–2 days on dual L4 / dual 1080 Ti) |
| `x{14}` (14 identical hex) | `52.0 bits` (`4.50×10¹⁵`) | Days to weeks depending on GPU tier |
| `x{16}` (16 identical hex) | `60.0 bits` (`1.15×10¹⁸`) | Months on flagship GPUs (`16×` faster than a fixed 16-hex literal) |
| Fixed 16-hex (`deadbeefdeadbeef`) | `64.0 bits` (`1.84×10¹⁹`) | Multi-year even on flagship GPUs (`--dry-run` warns above 64 bits) |

<sub>ETAs above are **expected (mean)** times (`E[H] / rate`); 50% median arrival time is `0.693 × mean`. Adding `K` disjoint OR-clauses divides expected time by `K`.</sub>

---

## Supported Algorithms

| Packet / Key Format | Fingerprint | Algorithms (`-a`) | Hash Blocks / Timestamp |
|---|---|---|---|
| **OpenPGP v4** (RFC 4880) | 40-hex SHA-1 | `ed25519`, `cv25519`, `nistp256/384/521` (`+ecdh`), `brainpool256/384/512` (`+ecdh`), `secp256k1`, `rsa2048/3072/4096` | `1`–`3` (ECC) · `5`–`9` (RSA) |
| **LibrePGP v5** (GnuPG 2.5+) | 64-hex SHA-256 | `ed448` (primary), `cv448` / `x448` (subkey, supports `--primary-key` binding) | `2` × SHA-256 |
| **OpenPGP v6** (RFC 9580) | 64-hex SHA-256 | `ed25519-v6` (primary), `x25519-v6` (subkey, supports `--primary-key` binding) | `1` × SHA-256 |
| **OpenSSH Keys & Certs** | `SHA256:<43-char Base64>` | `ssh-ed25519`, `ssh-nistp256/384/521`, `ssh-rsa` (`2048/3072/4096`), `ssh-cert`, `ssh-rsa-cert` | `1`–`9` × SHA-256 |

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
