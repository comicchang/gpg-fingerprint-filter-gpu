# gpg-fingerprint-filter-gpu

<p align="center">
  <img src="docs/assets/openpgp-vanity-keys.svg" alt="OpenPGP Vanity Keys" width="760">
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-22d3ee.svg" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/C%2B%2B-17-38bdf8.svg" alt="C++17">
  <img src="https://img.shields.io/badge/OpenPGP-v4%20%7C%20LibrePGP%20v5%20%7C%20RFC%209580%20v6-a78bfa.svg" alt="OpenPGP v4/v5/v6">
  <img src="https://img.shields.io/badge/Backends-CUDA%20%7C%20ROCm%20%7C%20Metal%20%7C%20OpenCL%20%7C%20Vulkan%20%7C%20CPU-34d399.svg" alt="6 Backends">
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

High-throughput **OpenPGP v4**, **LibrePGP v5**, and **OpenPGP v6 (RFC 9580)** vanity fingerprint generator. Candidate keypairs are generated on the CPU while millions of creation timestamps are evaluated on-device in a single **runtime-JIT fused kernel** (zero intermediate VRAM writes, GF(2) message-schedule precomputation, 2-way ILP, and SWAR bitwise pattern matching). A thin host binary embeds a zero-dependency multi-threaded `cpu` fallback and hot-loads available GPU plugins (`backends/libgpg_backend_*`) at run time.

<p align="center">
  <img src="docs/assets/search-pipeline.svg" alt="CPU generates keypair -> GPU searches timestamps -> CPU verifies and saves 0600 key" width="880">
</p>

---

## Algorithms & Backends

### 6 Runtime-Selectable Compute Backends (`--backend`)

| Backend | Hardware Target | Runtime JIT Compiler | Key Kernel Optimizations |
|---|---|---|---|
| 🟢 **`cuda`** | NVIDIA GPUs (`sm_75` Turing → `sm_120` Blackwell) | `libnvrtc` (CUBIN / PTX) | Inline PTX `lop3.b32` + funnel shift + `__all_sync` Round-75 prune |
| 🔴 **`hip`** (`rocm`) | AMD RDNA / CDNA GPUs (ROCm) | `libhiprtc` | `v_alignbit_b32` / `v_lop3_b32` + wave32/wave64 `__all` prune |
| 🍎 **`metal`** | Apple Silicon Macs (`M1` → `M4` series) | Metal `newLibraryWithSource:` | `constant` cache broadcast + `#pragma clang loop unroll(full)` + `simd_all` |
| 🔵 **`opencl`** | Cross-vendor OpenCL 1.2 GPUs (Intel / AMD / NVIDIA / Apple) | `clBuildProgram` | `rotate()` + 2-way ILP + GF(2) precomputed schedules |
| 🟣 **`vulkan`** (`vk`) | Cross-platform Vulkan 1.1 Compute ICDs | GLSL 4.50 → SPIR-V (`shaderc` / `glslangValidator`) | Pure 32-bit `std430` + 8-byte push constants (zero GLSL extensions) |
| ⚙️ **`cpu`** | Any x86_64 / ARM64 host (always built-in) | Native C++17 `std::thread` | GF(2) precomp + SWAR matcher (works with zero GPU drivers) |

### 22 Supported PGP Key Algorithms (`-a`)

| Standard | Fingerprint | Algorithms (`-a` / `--algorithm`) | Hash Blocks / Timestamp |
|---|---|---|---|
| **OpenPGP v4** (Fast ECC) | 40-hex SHA-1 | `ed25519` (1 block), `cv25519` / `x25519` (2 blocks) — *lock-free `fast_25519` (~130k keys/s/core)* | `1` – `2` × SHA-1 |
| **OpenPGP v4** (NIST / K1) | 40-hex SHA-1 | `secp256k1`, `nistp256` (`+ecdh`), `nistp384` (`+ecdh`), `nistp521` (`+ecdh`) | `2` – `3` × SHA-1 |
| **OpenPGP v4** (Brainpool) | 40-hex SHA-1 | `brainpool256` (`+ecdh`), `brainpool384` (`+ecdh`), `brainpool512` / `p512` (`+ecdh`) | `2` – `3` × SHA-1 |
| **OpenPGP v4** (RSA) | 40-hex SHA-1 | `rsa2048` (5 blocks), `rsa3072` (7 blocks), `rsa4096` / `rsa` (9 blocks) | `5` – `9` × SHA-1 |
| **LibrePGP v5** | 64-hex SHA-256 | `ed448` (primary), `cv448` / `x448` (encryption subkey with `--primary-key`) | `2` × SHA-256 |
| **OpenPGP v6** (RFC 9580) | 64-hex SHA-256 | `ed25519-v6` (primary), `x25519-v6` (encryption subkey with `--primary-key`) | `1` × SHA-256 |

---

## Performance & Hashrate

<p align="center">
  <img src="docs/assets/platform-algorithm-hashrate.svg" alt="Platform x Algorithm Hash Throughput Chart and Heatmap" width="100%">
</p>

- **Measured Hardware Baselines (`★`)**: Timed with ABBA thermal-drift cancellation across all 22 algorithms on **NVIDIA Tesla T4 (`6.51–6.85 GH/s` Ed25519, `3.40–3.64 GH/s` Cv25519 — 1.92× to 2.44× faster than legacy two-stage CUDA while eliminating ~40 GB of intermediate VRAM)** and **Apple M4 Pro (`3.77 GH/s` Metal, `3.70 GH/s` OpenCL, `103.2 MH/s` 12-thread CPU)**.
- **Laptop Power Note (`*`)**: Apple M4 Pro `Metal`, `OpenCL`, and `12-thread CPU` (`103.2 MH/s` Ed25519, `61.9 MH/s` Cv25519, `26.9 MH/s` RSA-2048) figures were recorded on a MacBook Pro notebook, where battery power mode and mobile thermal budgets can limit sustained clocks.
- **Experiment & Ablation Records**: Raw JSON logs, methodology, and 22-algorithm tables live in **[`bench/README.md`](bench/README.md)**.

---

## Expected Search Time (Vanity ETA)

Baseline vanity definition: **$N$ identical hex digits** (`x{N}` in the Pattern DSL, i.e., any one character in `0-9a-f` repeated $N$ times: `0{N}|1{N}|...|f{N}`). Because 16 choices out of $16^N$ qualify, the expected work is **$E[H] = 16^{N-1} = 2^{4(N-1)}$ hashes** (50% median chance at $0.693 \times E[T]$).

<p align="center">
  <img src="docs/assets/vanity-eta-matrix.svg" alt="Expected Time for N-Identical-Hex Vanity Fingerprints Across Platforms" width="100%">
</p>

| Pattern | Difficulty (`E[H]`) | M4 Pro CPU* (`103 MH/s`) | M4 Pro Metal* (`3.77 GH/s`) | Tesla T4 (`6.6 GH/s`) | RX 7900 XTX (`~21.2 GH/s`) | RTX 4090 (`~33.5 GH/s`) | RTX 5090 (`~84.7 GH/s`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`x{8}`** (8-same hex) | `28.0 bits` ($16^7 \approx 2.68 \times 10^8$) | 2.6 s | 71 ms | 41 ms | 13 ms | 8 ms | 3 ms |
| **`x{10}`** (10-same hex) | `36.0 bits` ($16^9 \approx 6.87 \times 10^{10}$) | 11 min | 18 s | 10 s | 3.2 s | 2.1 s | 0.8 s |
| **`x{12}`** (12-same hex) | `44.0 bits` ($16^{11} \approx 1.76 \times 10^{13}$) | 47 hr | 1.3 hr | 44 min | 14 min | 8.8 min | 3.5 min |
| **`x{14}`** (14-same hex) | `52.0 bits` ($16^{13} \approx 4.50 \times 10^{15}$) | 1.4 yr | 14 d | 7.9 d | 2.5 d | 37 hr | 15 hr |
| **`x{16}`** (16-same hex) | `60.0 bits` ($16^{15} \approx 1.15 \times 10^{18}$) | 354 yr | 9.7 yr | 5.5 yr (2,022 d) | 1.7 yr (629 d) | **398 d (~1.1 yr)** | **158 d (~5.2 mo)** |
| **16-hex `== given`** (`deadbeefdeadbeef`) | `64.0 bits` ($16^{16} \approx 1.84 \times 10^{19}$) | 5,664 yr | 155 yr | 89 yr (32,349 d) | 28 yr (10,071 d) | **17.4 yr (6,373 d)** | **6.9 yr (2,521 d)** |

- **`x{N}` (`4(N−1)` bits) vs Exact $N$-hex literal (`4N` bits)**: `x{N}` accepts all 16 single-digit runs (`0{N}|..|f{N}`), whereas a fixed literal (like `8888888888888888` or `deadbeefdeadbeef`) accepts only 1 string out of $16^N$ (**`+4 bits` / `×16` time**). Note that `[0-9]{16}` (*any* 16 decimal digits, merely excluding `a–f`) is only **`10.85 bits`** ($(16/10)^{16} \approx 1,845$ hashes, `< 1 ms`).
- **OR-clauses (`x{12}|(xy){6}|deadbeefcafe`)**: Combine multiple patterns in one pass with zero extra hash cost to divide wait time linearly.

---

## Quick Start

```bash
# 1. Build thin host + auto-detected GPU plugins (requires C++17 + libgcrypt)
make -j
make test                                              # Optional: 10,400+ offline assertions, no GPU needed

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

## Repository Structure & Documentation

```text
gpg-fingerprint-filter-gpu/
├── src/
│   ├── main.cpp              # CLI entry point & async pipeline coordinator
│   ├── core/                 # OpenPGP v4/v5/v6 packets, fast_25519, GF(2) precomp & KernelDialect
│   └── backends/             # GpuDeviceRunner contract, dlopen registry & 6 compute runners
├── scripts/                  # Batch generation & legacy key-renaming shell helpers
├── tests/                    # Pure-CPU dialect simulators, plugin loader tests & SDK mock headers
├── bench/                    # ABBA benchmark runner, Colab notebook & raw JSON measurements
└── docs/                     # Focused topic guides & SVG visual assets
```

| Topic | Guide |
|---|---|
| **Dependencies, Make/CMake, Windows & Docker** | [`docs/build-and-install.md`](docs/build-and-install.md) |
| **CLI Options, Pattern DSL Syntax & Batch Recipes** | [`docs/usage-and-dsl.md`](docs/usage-and-dsl.md) |
| **Importing v4 / v5 / v6 Keys & Binding Subkeys in GnuPG** | [`docs/gpg-import-guide.md`](docs/gpg-import-guide.md) |
| **3-Layer Architecture, Fused Kernels & Plugin ABI** | [`docs/architecture.md`](docs/architecture.md) |
| **Benchmark Harnesses, Raw Logs & Ablation Records** | [`bench/README.md`](bench/README.md) |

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
