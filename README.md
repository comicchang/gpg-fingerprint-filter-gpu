# gpg-fingerprint-filter-gpu

<p align="center">
  <img src="docs/assets/openpgp-vanity-keys.svg" alt="OpenPGP Vanity Keys" width="760">
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-22d3ee.svg" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/C%2B%2B-17-38bdf8.svg" alt="C++17">
  <img src="https://img.shields.io/badge/OpenPGP-v4%20%7C%20LibrePGP%20v5%20%7C%20RFC%209580%20v6-a78bfa.svg" alt="OpenPGP v4/v5/v6">
  <img src="https://img.shields.io/badge/Backends-CUDA%20%7C%20Vulkan%20%7C%20Metal%20%7C%20CPU-34d399.svg" alt="4 Backends">
  <a href="https://github.com/comicchang/gpg-fingerprint-filter-gpu/pkgs/container/gpg-fingerprint-filter-gpu"><img src="https://img.shields.io/badge/Docker-GHCR%20CUDA%2012.8-fbbf24.svg" alt="Docker GHCR"></a>
</p>

<p align="center">
  <a href="#algorithms--backends">Algorithms &amp; Backends</a> ·
  <a href="#performance--hashrate">Performance</a> ·
  <a href="#expected-search-time-vanity-eta">Vanity ETA</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="docs/build-and-install.md">Build &amp; Docker</a> ·
  <a href="docs/usage-and-dsl.md">CLI &amp; Pattern DSL</a> ·
  <a href="docs/gpg-import-guide.md">GnuPG Import</a> ·
  <a href="bench/README.md">Benchmarks</a>
</p>

This is a small tool for making OpenPGP vanity keys. It generates a key pair, tries many
creation timestamps on the GPU, and keeps the timestamp whose fingerprint ends in the pattern
you asked for. The winning key is verified on the CPU and written locally; there is no network
or account. No GPU? The built-in CPU fallback still works.

The output `<out>/<timestamp>-<fingerprint>.gpg` contains an **unprotected secret-key packet**.
Import it, add your own UID, and set a strong passphrase. A pretty fingerprint changes how the
key looks, not how strong it is.

It supports OpenPGP v4, LibrePGP v5, and RFC 9580 v6. GnuPG 2.5.24 works with the v4/v5 paths
here, but not with the RFC 9580 v6 keys this tool can generate; use an RFC 9580 implementation
for those. The detailed kernel work lives in [`docs/architecture.md`](docs/architecture.md) and
[`bench/README.md`](bench/README.md); this page is the short version.

<p align="center">
  <img src="docs/assets/search-pipeline.svg" alt="CPU generates keypair -> GPU searches timestamps -> CPU verifies and saves 0600 key" width="880">
</p>

---

## Algorithms & Backends

### 4 Runtime-Selectable Compute Backends (`--backend`)

| Backend | Hardware Target | Runtime JIT Compiler | Key Kernel Optimizations |
|---|---|---|---|
| 🟢 **`cuda`** | NVIDIA GPUs (`sm_75` Turing → `sm_120` Blackwell) | `libnvrtc` (CUBIN / PTX) | Inline PTX `lop3.b32` + funnel shift + `__all_sync` Round-75 prune |
| 🍎 **`metal`** | Apple Silicon Macs (`M1` → `M4` series) | Metal `newLibraryWithSource:` | `constant` cache broadcast + `#pragma clang loop unroll(full)` + `simd_all` |
| 🟣 **`vulkan`** (`vk`) | Cross-platform Vulkan 1.1 Compute ICDs | GLSL 4.50 → SPIR-V (`shaderc` / `glslangValidator`) | Pure 32-bit `std430` + 8-byte push constants; subgroup `subgroupAll` Round-75 exit when BASIC+VOTE, full 80 rounds fallback |
| ⚙️ **`cpu`** | Any x86_64 / ARM64 host (always built-in) | Native C++17 `std::thread` | GF(2) precomp + SWAR matcher (works with zero GPU drivers) |

### 22 Supported PGP Key Algorithms (`-a`)

| Standard | Fingerprint | Algorithms (`-a` / `--algorithm`) | Hash Blocks / Timestamp |
|---|---|---|---|
| **OpenPGP v4** (Fast ECC) | 40-hex SHA-1 | `ed25519` (1 block), `cv25519` / `x25519` (2 blocks) — *lock-free `fast_25519` (~130k keys/s/core)* | `1` – `2` × SHA-1 |
| **OpenPGP v4** (NIST / K1) | 40-hex SHA-1 | `secp256k1`, `nistp256` (`+ecdh`), `nistp384` (`+ecdh`), `nistp521` (`+ecdh`) | `2` – `3` × SHA-1 |
| **OpenPGP v4** (Brainpool) | 40-hex SHA-1 | `brainpool256` (`+ecdh`), `brainpool384` (`+ecdh`), `brainpool512` / `p512` (`+ecdh`) | `2` – `3` × SHA-1 |
| **OpenPGP v4** (RSA) | 40-hex SHA-1 | `rsa2048` / `rsa` (5 blocks), `rsa3072` (7 blocks), `rsa4096` (9 blocks) | `5` – `9` × SHA-1 |
| **LibrePGP v5** | 64-hex SHA-256 | `ed448` (primary), `cv448` / `x448` (encryption subkey with `--primary-key`) | `2` × SHA-256 |
| **OpenPGP v6** (RFC 9580) | 64-hex SHA-256 | `ed25519-v6` (primary), `x25519-v6` (encryption subkey with `--primary-key`) | `1` × SHA-256 |

### Algorithm Security & Defaults (2026-12)

**No public cryptanalytic break of RSA/ECC was demonstrated in 2026-12.** The news cycle is a
**post-quantum migration signal**, not a practical break; keep these four layers separate:

- **Classical strength (unchanged):** Ed25519/Cv25519 ≈ 128-bit, RSA-2048 ≈ 112-bit,
  RSA-3072/NIST P-256 ≈ 128-bit, NIST P-384 ≈ 192-bit, Ed448 ≈ 224-bit.
- **Policy signal:** on 2026-12-02 the NSA advised an immediate PQC transition, and the
  ONCD/NSA/CISA joint statement cited AI-assisted findings without an immediate widespread
  threat. Filippo Valsorda reads the language as a downgrade signal for 256-bit ECC/EdDSA.
  [NSA advisory](https://www.nsa.gov/Press-Room/Press-Releases-Statements/Press-Release-View/Article/4662430/nsa-advises-immediate-transition-to-post-quantum-cryptography-to-protect-nation/) ·
  [CISA joint statement](https://www.cisa.gov/news-events/news/joint-statement-recent-advances-cryptographic-and-cybersecurity-capabilities) ·
  [Valsorda analysis](https://words.filippo.io/nsa-advisory/)
- **Post-quantum:** Ed25519/X25519 are **not** PQ-safe. OpenPGP PQ (`ML-KEM-768+X25519`,
  `ML-DSA+Ed25519`, SLH-DSA) is still draft and GnuPG/Sequoia interoperability is unsettled;
  this tool does not generate PQ keys.
- **New-key policy:** under this advisory, treat newly generated 256-bit-curve keys (including
  Ed25519/X25519) as having a **shorter policy lifetime**, not as cryptographically broken. If
  your policy requires a larger classical margin, evaluate NIST P-384/Ed448 or a planned PQ
  migration.
- **This tool's default:** `-a` defaults to **`rsa` (v4 RSA-2048, 5 SHA-1 chunks)**. The v6
  `ed25519-v6`/`x25519-v6` options use a modern SHA-256 packet but the *same* Curve25519
  strength — they do not add PQ security. **GnuPG 2.5.24 follows LibrePGP, not RFC 9580, and
  marks `ietf27`/`ietf25` as `INVALID_ALGO`; v6 keys are not usable there.** Use v4/v5 for
  GnuPG, or an RFC 9580 implementation (Sequoia/OpenPGP.js 6) for v6. A vanity search proves
  throughput, not key strength.

Full evidence and OpenPGP PQC readiness: [`docs/archive/2026-12-04-gpu-search-pqc.md`](docs/archive/2026-12-04-gpu-search-pqc.md).

---

## Performance & Hashrate

- **Measured Hardware Baselines (`★`)**: Timed across all 22 algorithms on **NVIDIA Tesla T4 (`6.51–6.85 GH/s` Ed25519, `3.40–3.64 GH/s` Cv25519 — 1.92× to 2.44× faster than legacy two-stage CUDA while eliminating ~40 GB of intermediate VRAM)**, plus an **AC-powered Apple M4 Pro MacBook Pro** (16-core Metal and 12-thread CPU: `3.59 GH/s` sustained AC median / `3.77 GH/s` cold ABBA on Metal Ed25519, `101.3 MH/s` CPU).
- **Per-backend ETA**: Metal / CUDA tables in **[`bench/README.md` §4](bench/README.md#4-cross-hardware-eta-x16-and-exact-16-hex)**; each percentage is relative to that backend's measured anchor.
- **Experiment & Ablation Records**: Raw JSON logs (`bench/results/`), methodology, and 22-algorithm tables live in **[`bench/README.md`](bench/README.md)**.

---

## Expected Search Time (Vanity ETA)

Baseline vanity definition: **$N$ identical hex digits** (`x{N}` in the Pattern DSL, i.e., any one character in `0-9a-f` repeated $N$ times: `0{N}|1{N}|...|f{N}`). Because 16 choices out of $16^N$ qualify, the expected work is **$E[H] = 16^{N-1} = 2^{4(N-1)}$ hashes** (50% median chance at $0.693 \times E[T]$).

<p align="center">
  <img src="docs/assets/backend-eta-ladders.svg" alt="16-hex vanity ETA by backend: Metal, CUDA" width="100%">
</p>

| Pattern | Difficulty (`E[H]`) |
|---|---:|
| **`x{8}`** (8-same hex) | `28.0 bits` ($16^7 \approx 2.68 \times 10^8$) |
| **`x{10}`** (10-same hex) | `36.0 bits` ($16^9 \approx 6.87 \times 10^{10}$) |
| **`x{12}`** (12-same hex) | `44.0 bits` ($16^{11} \approx 1.76 \times 10^{13}$) |
| **`x{14}`** (14-same hex) | `52.0 bits` ($16^{13} \approx 4.50 \times 10^{15}$) |
| **`x{16}`** (16-same hex) | `60.0 bits` ($16^{15} \approx 1.15 \times 10^{18}$) |
| **16-hex `== given`** (`deadbeefdeadbeef`) | `64.0 bits` ($16^{16} \approx 1.84 \times 10^{19}$) |

Per-device times: **[`bench/README.md` §4](bench/README.md#4-cross-hardware-eta-x16-and-exact-16-hex)**. `x{N}` (`4(N−1)` bits) accepts 16 runs and is `×16` faster than one exact 16-hex literal (`4N` bits); OR-clauses divide the wait linearly.

On this M4 Pro at roughly 2 GH/s, that means `x{10}` ≈ 35 s, `x{12}` ≈ 2.4 h,
`x{14}` ≈ 26 days, and `x{16}` ≈ 18 years. A single **fixed 14-hex string** is ~417 days,
because it has no 16-way choice. Sixteen 14+-character targets are not a practical local run;
8–10 characters are the useful demo range.

---

## Quick Start

```bash
# 1. Build thin host + auto-detected GPU plugins (requires C++17 + libgcrypt)
make -j
make test                                              # Offline assertions; last run: 10,135 (count varies)

# 2. Check available backends & pattern difficulty
./gpg-fingerprint-filter-gpu --device-info
./gpg-fingerprint-filter-gpu --dry-run -a ed25519 "deadbeef|x{10}|@asc(8)"

# 3. Search vanity keys (saved with mode 0600 as <out>/<timestamp>-<fingerprint>.gpg)
./gpg-fingerprint-filter-gpu -a ed25519 "x{8}" ./out
./gpg-fingerprint-filter-gpu -d all -n 5 -a cv25519 -t 2y "deadbeef|x{10}" ./cv25519
```

**Run via Docker (NVIDIA Container Toolkit, CUDA 12.8)**:

```bash
mkdir -m 0700 -p out
docker run --rm --gpus all --user "$(id -u):$(id -g)" -v "$PWD/out:/out" \
  ghcr.io/comicchang/gpg-fingerprint-filter-gpu:latest -a ed25519 -t 2y "x{8}|deadbeef" /out
```

---

## What is verified

| Area | Status |
|---|---|
| macOS Metal: P-384 / P-521 E2E, encryption subkey graft | tested |
| macOS MoltenVK Vulkan: P-384 / P-521 E2E | tested |
| Linux CUDA (Tesla T4): ed25519/cv25519/P-384 + representative v4/v5/v6 E2E | tested |
| Linux CPU-only CMake + CTest | tested |
| Windows GPU runtime | not tested |
| Native AMD Vulkan | not tested (MoltenVK ≠ AMD) |
| Docker CUDA with a real GPU | not tested |
| RFC 9580 v6 with GnuPG 2.5.24 | not usable; GnuPG reports `INVALID_ALGO` |

Exact commands, commits, and evidence levels are in [`docs/FACTS.md`](docs/FACTS.md).

---

## Repository Structure & Documentation

```text
gpg-fingerprint-filter-gpu/
├── src/
│   ├── main.cpp              # CLI entry point & async pipeline coordinator
│   ├── core/                 # OpenPGP v4/v5/v6 packets, fast_25519, GF(2) precomp & KernelDialect
│   └── backends/             # GpuDeviceRunner contract, dlopen registry & 4 compute runners
├── scripts/                  # Batch generation & legacy key-renaming shell helpers
├── tests/                    # Pure-CPU dialect simulators, plugin loader tests & SDK mock headers
├── bench/                    # ABBA runner, Colab notebook, raw JSON, experiments/
└── docs/                     # User guides, FACTS/CHRONICLE, archive/, SVG assets
```

| Topic | Guide |
|---|---|
| **Dependencies, Make/CMake, Windows & Docker** | [`docs/build-and-install.md`](docs/build-and-install.md) |
| **CLI Options, Pattern DSL Syntax & Batch Recipes** | [`docs/usage-and-dsl.md`](docs/usage-and-dsl.md) |
| **Importing v4 / v5 Keys & Binding Subkeys in GnuPG** (v6 via RFC 9580) | [`docs/gpg-import-guide.md`](docs/gpg-import-guide.md) |
| **3-Layer Architecture, Fused Kernels & Plugin ABI** | [`docs/architecture.md`](docs/architecture.md) |
| **Benchmark Harnesses, Raw Logs & Ablation Records** | [`bench/README.md`](bench/README.md) |
| **Current Facts & Evidence Levels** | [`docs/FACTS.md`](docs/FACTS.md) |
| **Experiment Timeline (append-only)** | [`docs/CHRONICLE.md`](docs/CHRONICLE.md) |

---

## Credits & License

- **Upstream & Inspirations**:
  - [cuihaoleo/gpg-fingerprint-filter-gpu](https://github.com/cuihaoleo/gpg-fingerprint-filter-gpu) — Original upstream CUDA + `libgcrypt` OpenPGP v4 fingerprint filter.
  - [chx818/gpg-fingerprint-filter-gpu](https://github.com/chx818/gpg-fingerprint-filter-gpu) — Inspiration for NIST / Brainpool curve coverage (implemented independently against RFC 5639, RFC 6637, and `libgcrypt`).
  - [dotfrankruan/gpg-fingerprint-filter](https://github.com/dotfrankruan/gpg-fingerprint-filter) — Inspiration for Apple Silicon Metal support (implemented independently as a runtime MSL JIT compiler and hot-loadable plugin).
- **License**: [MIT License](LICENSE) — see [NOTICE](NOTICE) for upstream attribution and `libgcrypt` (`LGPL-2.1-or-later` dynamic linkage) compatibility notes, plus [SECURITY.md](SECURITY.md) and [CONTRIBUTING.md](CONTRIBUTING.md).

<details>
<summary>关于用 GPU 给 GPG 凑“靓号”这件事</summary>

为了在 40 或 64 位十六进制指纹末尾凑出几个顺眼字符，让几千个 GPU 核心把时间戳拨回去重算上百亿次——结果发邮件或签 commit 时，大家看到的还是你的名字和邮箱。不过自己 `gpg -K` 扫一眼那串整整齐齐的尾号，确实挺解压的。

</details>

<!-- 🥚 愿每一张发烫的显卡都能按时算出心仪的靓号，且永远别忘了设强口令。 -->
