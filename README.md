# gpg-fingerprint-filter-gpu

<p align="center">
  <img src="docs/assets/openpgp-vanity-keys.svg" alt="OpenPGP Vanity Keys with an illustrated fingerprint" width="720">
</p>

Generate OpenPGP v4, LibrePGP v5, or OpenPGP v6 keys with fingerprints that match a pattern, such as `deadbeef` or eight identical hex digits. The search tests possible creation timestamps on an NVIDIA GPU (CUDA), an AMD GPU (ROCm/HIP), an Apple GPU (Metal), any OpenCL 1.2-capable GPU/accelerator (AMD, Intel, NVIDIA, Apple), any Vulkan 1.1 compute device, or a portable multi-threaded CPU — all of them selectable at run time. The host binary stays thin: the `cpu` backend is built in and every GPU backend is a hot-loadable module under `backends/`, so a machine without a GPU driver still runs and simply skips the plugins it cannot load.

[Quick start](#quick-start) · [Usage](#usage) · [Pattern syntax](#pattern-dsl) · [Import keys](#importing--merging-keys) · [Algorithm costs](docs/algorithm-costs.md)

Forked from [cuihaoleo/gpg-fingerprint-filter-gpu](https://github.com/cuihaoleo/gpg-fingerprint-filter-gpu).

## How it works

![The CPU generates a keypair, the GPU searches creation timestamps, and the CPU verifies and saves matches](docs/assets/search-pipeline.svg)

- **GPU search.** Each backend JIT-compiles a fused kernel at run time (NVRTC for CUDA, `hiprtc` for HIP, `newLibraryWithSource:` for Metal, `clBuildProgram` for OpenCL 1.2, GLSL 4.50 → SPIR-V via `libshaderc` or the `glslangValidator` CLI for Vulkan — no `.metallib`, `.cl`, `hsaco`, `.spv` or offline compiler) that hashes and matches fingerprints without writing intermediate digests. It uses SHA-1 for v4 and SHA-256 for v5/v6. The SHA-1 path evaluates two timestamps per thread and uses `LOP3.B32` + funnel shifts on CUDA, plain shift/bitwise forms on HIP (clang emits `v_alignbit_b32`/`v_lop3_32`, no PTX), `rotate()` on Metal, and OpenCL's `rotate()` + 2-way ILP with GF(2) schedules. The Vulkan dialect is pure 32-bit GLSL (`layout(local_size_x_id = 0)`, std430 storage buffers, 8-byte push constants, `atomicAdd`) with no GLSL extension dependency at all.
- **Hot-loadable backends.** `gpu_runner.cpp` scans `$GPG_FILTER_BACKEND_DIR`, `<exe_dir>/backends` and `./backends` for `libgpg_backend_<name>.{dylib,so}` (POSIX) or `gpg_backend_<name>.dll` (Windows), loads them through the `platform_compat` dynamic-loader wrapper (`dlopen(RTLD_NOW | RTLD_LOCAL)` / `LoadLibraryA`) and queries the versioned `gpg_filter_backend_v1()` C symbol. A plugin whose driver is missing (no `libcuda`, `libamdhip64`, `libvulkan`, ...) fails to load *for that backend only* and is reported by `--device-info`; `--backend auto` skips it and falls through. `make STATIC_BACKENDS=1` links the same modules into the binary instead.
- **Shared runner utilities.** `gpu_runner.hpp/.cpp` own `GpuMatchBuffer`, `PreparedSearchJob` + `prepare_search_job()` (timestamp-underflow guard, v4/v5/v6 tag validation, GF(2) SHA-1 / padded SHA-256 job bytes) and `collect_matched_timestamps()`, so all six backends agree on the host-side contract. The kernel text itself comes from one data-driven `KernelDialect` table in `pattern_compiler.cpp` (CUDA/HIP/Metal/OpenCL/Vulkan), with the job fields reached through per-dialect accessors instead of post-hoc string rewriting.
- **CPU fallback.** `--backend cpu` runs the same precomputed GF(2) SHA-1 schedule or padded SHA-256 blocks on `std::thread` stripes with the shared SWAR matcher, so the tool works on any machine with no GPU driver at all.
- **SHA-1 shortcuts.** The CPU precomputes timestamp-independent message schedules. For eligible suffix patterns, the GPU checks the last fingerprint word after round 75 and skips the final four rounds for warps/waves/SIMD groups with no candidate (`__all_sync` on CUDA, `__all()` on HIP, `simd_all` on Metal). The HIP loop bound is rounded up to a multiple of 128 so the ballot is converged on both wave32 (RDNA) and wave64 (CDNA/GCN) hardware. OpenCL 1.2 has no portable warp ballot (`cl_khr_subgroups` is optional) and Vulkan would need a subgroup-ballot extension, so those two dialects always run the full 80 rounds.
- **Key choices.** Ed25519 and both forms of Curve25519 use built-in fixed-base multiplication. Ed448, Cv448, RSA, NIST, Brainpool, and SECP-256K1 use libgcrypt. The [algorithm cost table](docs/algorithm-costs.md) separates CPU key generation from GPU work per timestamp.
- **Multiple devices.** Select specific devices with `-d 0,1` or use `-d all`. Each device runs a two-slot pipeline (two CUDA streams, two HIP streams, two `MTLCommandQueue`s, two OpenCL command queues, two Vulkan command buffers/fences, or two CPU worker groups).

---

## Performance and ablation

See [docs/ablation-results.md](docs/ablation-results.md) for the measured T4 ablation, the
performance table, GPU estimates (RTX 3080/4060/4090/5090, RX 6000/7000), and the method behind
the numbers. See [docs/performance-matrix.md](docs/performance-matrix.md) for the all-algorithm
T4/M4 Pro tables, ABBA/cooldown method, Metal/OpenCL gap, and Apple/NVIDIA estimates. The new
`--early-exit=auto|on|off` switch makes Round-75 pruning reproducible; `auto` disables it for
cv25519, where the measured ballot overhead exceeded the four saved rounds.

## Quick start

### Dependencies

- C++17 compiler (`g++`, `clang++`, or MSVC 2019+)
- `libgcrypt` development headers (`pkg-config`; vcpkg on Windows)
  - Ubuntu/Debian: `sudo apt install build-essential pkg-config libgcrypt20-dev`
  - Arch Linux: `sudo pacman -S base-devel pkgconf libgcrypt` (CUDA at `/opt/cuda` is auto-detected)
  - macOS: `brew install libgcrypt pkg-config`, plus the Xcode Command Line Tools (Metal framework)
  - Windows: `vcpkg install libgcrypt:x64-windows` and a CMake configure with
    `-DCMAKE_TOOLCHAIN_FILE=<vcpkg>/scripts/buildsystems/vcpkg.cmake -DVCPKG_TARGET_TRIPLET=x64-windows`
    (the Makefile targets require a POSIX shell, so use CMake + MSVC there; the portable host layer
    uses the Windows ANSI APIs, so keep the executable and plugin directory on an ASCII path)
- Linux/NVIDIA: NVIDIA CUDA Toolkit (Driver API `libcuda` + `libnvrtc`, CUDA 11.1+ recommended; CUDA 12.8+ for native Blackwell `sm_120`, with automatic PTX fallback on older toolkits)
- Linux/AMD (optional): ROCm with `libamdhip64` and `libhiprtc` (`/opt/rocm`, or set `ROCM_PATH`/`HIP_PATH`), plus read access to `/dev/kfd` and `/dev/dri`; the kernel is JIT-compiled by `hiprtc`, so no `hipcc`/`--genco` step is needed
- OpenCL (optional): the macOS OpenCL framework (present by default) or `ocl-icd-opencl-dev` + a vendor ICD on Linux
- Vulkan (optional): `vulkan-loader` + `vulkan-headers` (or the LunarG SDK, `VULKAN_SDK=...`) plus a compute-capable ICD (Mesa RADV/ANV, NVIDIA, AMDVLK, MoltenVK). `libshaderc` is used in-process when found; otherwise the `glslangValidator` CLI (from `glslang`) compiles the GLSL 4.50 kernels at run time
- macOS/Apple Silicon: nothing extra — Metal MSL and OpenCL C are JIT-compiled at run time, no `metallib`, `cl` compiler or Metal Toolchain needed
- CPU backend: always available, zero driver dependencies

### Test without a GPU

```bash
make test
```

This runs the curve test vectors, OpenPGP packet checks, pattern-matching tests, executes the generated CUDA, Metal, OpenCL, HIP, **and** Vulkan GLSL kernel sources on the CPU against libgcrypt ground truth (compiling the Vulkan shaders to real SPIR-V with `glslangValidator` when it is on `PATH`), drives `CpuDeviceRunner` end-to-end through the dual-slot pipeline, and hot-loads a throwaway `dlopen` backend module to test discovery, ABI rejection and registry reload. The generated-kernel and plugin hot-load harnesses need a POSIX C++ toolchain, so the Windows CI job builds and runs the parser, OpenPGP packet, curve and `CpuDeviceRunner` tests instead. The HIP and Vulkan translation units are additionally compiled and linked with `-Wall -Wextra -Werror` against mock `hip/*.h` and `vulkan/vulkan.h` headers (`tests/mock`, `make hip-mock`, `make vulkan-mock`), so both backends are verified on machines without ROCm or a Vulkan SDK.

### Build the CLI

```bash
make
```

`make` builds a **thin host binary** (`gpg-fingerprint-filter-gpu`, linked only against `libgcrypt`, `pthread` and the platform loader — `libdl` on Linux; the Windows CMake build adds the Win32 system libraries) plus one shared module per auto-detected SDK under `backends/` — `libgpg_backend_metal.dylib`, `libgpg_backend_opencl.dylib`, `libgpg_backend_cuda.so`, `libgpg_backend_hip.so`, `libgpg_backend_vulkan.{dylib,so}` on POSIX and `gpg_backend_<name>.dll` on Windows. At run time the host discovers these modules automatically, so `otool -L`/`ldd` on the executable shows no Metal/OpenCL/CUDA/ROCm/Vulkan linkage at all. `make info` prints the detected SDKs and plugin targets, `make help` lists the targets, and `make plugins` builds only the modules. `make` is POSIX-only (Linux/macOS); Windows builds use the CMake target below, which emits the same plugin layout in `<build>/backends`.

Force a build set with `BACKEND=auto|all|cpu|opencl|metal|cuda|hip|vulkan` (e.g. `make BACKEND=vulkan` or `make BACKEND=cpu`), and use `make STATIC_BACKENDS=1` for a single binary that links the modules in instead of loading them. Set `CUDA_PATH` when the toolkit is installed outside the detected locations, `ROCM_PATH` (default `/opt/rocm`) for ROCm, and `VULKAN_SDK` for a non-Homebrew/non-system Vulkan SDK.

Runtime backend probing follows `metal -> cuda -> hip -> opencl -> vulkan -> cpu` on macOS and `cuda -> hip -> metal -> opencl -> vulkan -> cpu` on Linux/Windows; `--backend rocm` is accepted as an alias for `--backend hip` and `--backend vk` for `--backend vulkan`. Plugin search order is `$GPG_FILTER_BACKEND_DIR`, `<exe_dir>/backends`, then `./backends`. Backends are optional by design: a missing driver or an absent module simply yields no devices for that backend, `--backend auto` falls through to the next one, and `--device-info` explains which plugin failed and why.

A CMake build is provided as well (plugin modules land in `<build>/backends`):

```bash
cmake -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure
```

```bash
./gpg-fingerprint-filter-gpu --device-info            # every available backend, or --backend metal
./gpg-fingerprint-filter-gpu --list-algorithms        # algorithm table (also: -a list)
./gpg-fingerprint-filter-gpu --dump-kernel -a ed25519 'x{4}'   # inspect the platform kernel
./gpg-fingerprint-filter-gpu --dump-kernel --backend opencl -a ed25519-v6 'dead'  # inspect another dialect
./gpg-fingerprint-filter-gpu --device-info --backend hip                      # AMD ROCm devices, if any
./gpg-fingerprint-filter-gpu --dump-kernel --backend hip -a ed25519 'x{4}'    # inspect the HIP dialect
./gpg-fingerprint-filter-gpu --dump-kernel --backend vulkan -a ed448 'x{4}'   # inspect the GLSL 4.50 dialect (no GPU needed)
./gpg-fingerprint-filter-gpu --backend=vk -a ed25519 'x{6}' ./out   # --opt=value syntax works too
```

### Run with Docker (NVIDIA Container Toolkit)

Pre-built images are published automatically to GitHub Container Registry (built on CUDA 12.8, supporting Ampere RTX 3080, Ada RTX 4090, and Blackwell RTX 5090):

```bash
# Pull pre-built image
docker pull ghcr.io/comicchang/gpg-fingerprint-filter-gpu:latest

# Generate 1 Ed25519 vanity key into ./out (keeps your host UID/GID and 0600 permissions)
mkdir -m 0700 -p out
docker run --rm --gpus all --user "$(id -u):$(id -g)" \
  -v "$PWD/out:/out" \
  ghcr.io/comicchang/gpg-fingerprint-filter-gpu:latest \
  -a ed25519 -t 2y "x{8}|(xy){4}" /out

# Use all GPUs in batch mode (-d all -n 10)
docker run --rm --gpus all --user "$(id -u):$(id -g)" \
  -v "$PWD/out:/out" \
  ghcr.io/comicchang/gpg-fingerprint-filter-gpu:latest \
  -d all -n 10 -a cv25519 -t 2y "deadbeef|x{10}" /out
```

To build the Docker image locally (or pin an older CUDA version for older host drivers):

```bash
docker build -t gpg-fingerprint-filter-gpu .
# Optional: older host driver example
docker build --build-arg CUDA_VERSION=12.4.1 --build-arg CUDA_PKG_VER=12-4 -t gpg-fingerprint-filter-gpu .
```

The runtime stage copies both the thin host binary and the hot-loadable modules:
`/usr/local/bin/gpg-fingerprint-filter-gpu` + `/usr/local/bin/backends/libgpg_backend_*.so`
(the CUDA module carries the `-lnvrtc`/`-lcuda` dependency; the host itself does not).

---

## Usage

```text
Usage: gpg-fingerprint-filter-gpu [OPTIONS] [<pattern>] <output_dir>

Positional arguments:
  <pattern>                     Fingerprint pattern (omit if using -f/--pattern-file)
  <output_dir>                  Directory to save matched keys (<ts>-<full_fpr>.gpg)

Options:
  -a, --algorithm <ALGO>        PGP algorithm [default: rsa] (case-insensitive, ignores '-' and '_'):
                                  RSA:       rsa, rsa2048, rsa3072, rsa4096
                                  Curve25519: ed25519, cv25519 (alias: x25519)
                                  LibrePGP v5: ed448 (primary), cv448 (alias: x448, encryption subkey)
                                  OpenPGP v6: ed25519-v6 (primary), x25519-v6 (encryption subkey)
                                  NIST ECC:  nistp256, nistp384, nistp521 (+ *ecdh subkeys)
                                  Brainpool: brainpool256 (brainpoolp256r1), brainpool384 (brainpoolp384r1),
                                             brainpool512 (brainpoolp512r1, p512) (+ *ecdh subkeys)
                                  Other ECC: secp256k1 (ECDSA signing key)
  -b, --base-time <TIME>        Base timestamp: 0/now, UNIX epoch, or YYYY-MM-DD [default: now]
  -t, --time-offset <DUR>       Max lookback window (seconds or suffix s/m/h/d/y) [default: 15552000 (180d)]
  -n, --count <N>               Number of keys to generate (0 = unlimited) [default: 1]
  -m, --batch-mode [Y/N]        Continue after match (shorthand for -n 0) [default: N]
  -d, --device <IDS|all>        Device id(s) of the selected backend, e.g. '0', '0,1', 'all' [default: 0]
  -w, --thread-per-block <N>    Threads per block/threadgroup (multiple of 32, 32..1024) [default: 256]
      --backend <auto|cuda|metal|opencl|hip|vulkan|cpu>
                                Runtime backend; 'hip'/'rocm' selects AMD ROCm,
                                'vulkan'/'vk' selects Vulkan compute; 'auto' probes
                                built-in and hot-loaded backends [default: auto]
      --device-info             List devices of every available backend and exit
                                (unloadable plugins and their driver errors are reported too)
      --list-algorithms         Print the supported algorithm table and exit
  -j, --gpg-thread <N>          CPU threads for key generation [default: # of CPUs]
  -f, --pattern-file <FILE>     Load patterns from file (one per line, '#' comments)
      --primary-key <FILE>      Bind cv448 to an ed448 primary or x25519-v6 to an ed25519-v6 primary
      --distinct-vars           Require distinct variable letters (e.g. x != y)
      --dry-run                 Validate pattern, estimate difficulty, and exit (no GPU needed)
      --dump-kernel             Print the generated fused kernel source and exit
  -h, --help                    Show this help message
```

GnuPG 2.5.24 with libgcrypt 1.12.4 can sign with secp256k1 keys. Its ECDH encryption path returns `Unknown algorithm` for this curve, so use a supported ECDH curve for encryption subkeys.


For OpenPGP v6, GnuPG 2.5.24 requires `--allow-9980` to import and use algorithms 27/25. The first matched `ed25519-v6` key is a complete transferable secret key; add an identity before using it as a primary.
### Examples

```bash
# Generate 1 Ed25519 key ending in 8 identical hex digits
./gpg-fingerprint-filter-gpu -a ed25519 "x{8}" ./out

# Generate a Brainpool P-512 primary key & matching Brainpool P-512 ECDH encryption subkey
./gpg-fingerprint-filter-gpu -a p512 "x{8}" ./out
./gpg-fingerprint-filter-gpu -a p512ecdh "88888888" ./out

# Generate 10 Cv25519 (x25519) keys across GPUs 0 and 1 with a 2-year timestamp window
./gpg-fingerprint-filter-gpu -d 0,1 -n 10 -a x25519 -t 2y "deadbeef|x{10}|(xy){5}" ./cv25519

# Distinct variables (xxxxyyyy will NOT match aaaaaaaa)
./gpg-fingerprint-filter-gpu -a ed25519 --distinct-vars "xxxxyyyy" ./out

# Load patterns from a file & inspect difficulty before running on GPU
./gpg-fingerprint-filter-gpu --dry-run -a ed25519 -f patterns.txt

# Create a v6 Ed25519 primary key.
./gpg-fingerprint-filter-gpu -a ed25519-v6 "x{8}" ./v6-primary

# Search v6 X25519 subkeys against that primary and save complete, bound certificates.
./gpg-fingerprint-filter-gpu -a x25519-v6 --primary-key ./v6-primary/<TS>-<64_HEX_FINGERPRINT>.gpg \
  "deadbeef" ./v6-subkeys
```

Matched keys are saved as `<output_dir>/<timestamp>-<fingerprint>.gpg` with `0600` permissions and CPU post-verification. v4 fingerprints contain 40 hex digits; v5/v6 fingerprints contain 64.

---

## Pattern DSL

A plain pattern matches the end of the fingerprint. Use the syntax below for prefixes, alternatives, and more complex patterns.

| Syntax | Meaning | Example |
|---|---|---|
| `0-9`, `a-f` | Literal hex digit (case-insensitive) | `deadbeef` (suffix by default) |
| `g-z` | Backreference variable (same letter = same digit) | `x{8}`, `(xy){4}`, `xxxxa{4}` |
| `.` or `?` | Anonymous wildcard (any hex digit, no backref) | `dead..beef` |
| `[...]` | Character class (supports ranges & `^` negation) | `[0-9]{8}`, `[a-f]{8}`, `[^0-9]{4}` |
| `(...)` & `{N}` | Arbitrarily nested groups & repetition | `((ab){2}c){2}` |
| `^` / `$` / `*` | Anchors: prefix, suffix, prefix+suffix, substring | `^deadbeef`, `^dead*beef$`, `*cafebabe*` |
| `@asc(N)` / `@desc(N)` | Strictly ascending / descending hex run (`2..16`) | `@asc(8)` (`01234567`, ..., `89abcdef`) |
| `@pal(N)` | Palindrome of length `N` (`2..40` for v4, `2..64` for v5/v6) | `@pal(8)` |
| `\|` | Logical OR of multiple alternatives | `x{10}\|deadbeef\|@asc(8)` |

> Pass `--distinct-vars` if you want different variable letters (like `x` and `y` in `xxxxyyyy`) to never bind to the same hex digit.

---

## Importing & Merging Keys

### 1. Import Primary Key (RSA / ECDSA / Ed25519)

```bash
gpg --allow-non-selfsigned-uid --import ./out/<timestamp>-<FINGERPRINT>.gpg
```

The generated v4 file uses a placeholder `NONAME` User ID. Add your real UID and delete `NONAME` before using it as a primary key:

```bash
gpg --edit-key <FINGERPRINT>
gpg> adduid
# Enter Real Name, Email, Comment, confirm (O)
gpg> uid 1
gpg> deluid
gpg> save
```

### 2. Generate and graft OpenPGP v6 keys

v6 uses 64-digit SHA-256 fingerprints. Generate the Ed25519 primary first, then pass that binary, unprotected transferable secret-key file to the X25519 subkey search with `--primary-key`. Each match is exported as a v6 certificate with a signed X25519 subkey binding. The matched subkey fingerprint is preserved. GnuPG 2.5.24 requires `--allow-9980` when importing or using these keys.

```bash
gpg --homedir ./gnupg-v6 --batch --yes --allow-9980 --import ./v6-primary/<PRIMARY_FILE>.gpg
gpg --homedir ./gnupg-v6 --batch --yes --allow-9980 --quick-add-uid <PRIMARY_FINGERPRINT> "Your Name <you@example.com>"
gpg --homedir ./gnupg-v6 --batch --yes --allow-9980 --import ./v6-subkeys/<MATCHED_SUBKEY_FILE>.gpg
```

The primary must be no newer than any searched subkey timestamp. Use a search window whose earliest timestamp is at or after the primary's creation time. Keep the primary secret key available; `--primary-key` reads its unprotected secret material to make each binding signature. GnuPG 2.5.24 does not accept a raw v6 X25519 subkey packet alone, so the complete-certificate export is the normal graft path.

### 3. Generate and bind LibrePGP v5 keys

`ed448` and `cv448` (`x448`) use the LibrePGP v5 format generated by GnuPG, not the native RFC 9580 v6 Ed448/X448 formats. Each has a 64-digit SHA-256 fingerprint. Generate the Ed448 primary first, then pass its binary, unprotected secret-key file to the Cv448 search. Set the time window so every searched timestamp is at or after the primary's creation time.

```bash
./gpg-fingerprint-filter-gpu -a ed448 'x{8}' ./v5-primary
./gpg-fingerprint-filter-gpu -a cv448 --primary-key "${PRIMARY_FILE}" -t 1s 'deadbeef' ./v5-subkeys
gpg --import "${MATCHED_SUBKEY_FILE}"
```

Set `PRIMARY_FILE` to the matched file under `./v5-primary` and `MATCHED_SUBKEY_FILE` to the matched certificate under `./v5-subkeys`. The certificate retains the matched subkey fingerprint. Without `--primary-key`, Cv448 saves only a raw secret-subkey packet, not an importable certificate.

### 4. Merge OpenPGP v4 encryption subkeys (Cv25519 / NIST ECDH / Brainpool ECDH)

Cv25519 (`cv25519` / `x25519`) and the NIST and Brainpool `ecdh` variants cannot sign their own User ID. Import and attach them as encryption subkeys under an existing primary key:

1. The primary key's creation timestamp **must be earlier than or equal to** the subkey's timestamp.
2. To preserve the exact subkey fingerprint, keep its **creation timestamp** and GnuPG's KDF settings (`SHA-256 + AES-128` for 256-bit curves, `SHA-384 + AES-256` for 384-bit curves, `SHA-512 + AES-256` for 512/521-bit curves).
3. **Important**: After attaching the subkey, if you later remove the temporary `NONAME` primary entry, **do not delete its keygrip file** from `~/.gnupg/private-keys-v1.d/` (both entries share the same keygrip!).

```bash
# 1) Import the generated cv25519 key to register its keygrip into gpg-agent
gpg --allow-non-selfsigned-uid --import ./cv25519/<SUBKEY_TS>-<SUBKEY_FPR>.gpg

# 2) Find the keygrip of the imported cv25519 key
gpg --with-keygrip -K <SUBKEY_FPR>

# 3) Attach it as an encryption subkey while pinning the exact creation timestamp
gpg --expert '--faked-system-time=<SUBKEY_TS>!' --ignore-time-conflict --edit-key <PRIMARY_FPR>
gpg> addkey
# Choose: 13 (Existing key)
# Enter the cv25519 keygrip, set usage to Encrypt only (E), Q, set expiration, confirm
gpg> save
```

---

## Credits & License

- **Upstream & Inspirations**:
  - [cuihaoleo/gpg-fingerprint-filter-gpu](https://github.com/cuihaoleo/gpg-fingerprint-filter-gpu) — Original upstream CUDA + libgcrypt OpenPGP v4 fingerprint filter.
  - [chx818/gpg-fingerprint-filter-gpu](https://github.com/chx818/gpg-fingerprint-filter-gpu) — Inspiration for NIST / Brainpool elliptic curve support (re-implemented from scratch against RFC 5639, RFC 6637, and libgcrypt).
  - [dotfrankruan/gpg-fingerprint-filter](https://github.com/dotfrankruan/gpg-fingerprint-filter) — Inspiration for Apple Silicon Metal feasibility and macOS build support (this repository implements an independent runtime MSL JIT compiler and hot-loadable plugin architecture).
- **Documentation**: See [docs/INDEX.md](docs/INDEX.md) for architecture specs, [algorithm costs](docs/algorithm-costs.md), [CHANGELOG.md](CHANGELOG.md), [CONTRIBUTING.md](CONTRIBUTING.md), and [SECURITY.md](SECURITY.md).
- **License**: Released under the [MIT License](LICENSE) (see [NOTICE](NOTICE) for upstream fork and `libgcrypt` LGPL-2.1-or-later dynamic linkage notes).

<details>
<summary>关于用 GPU 给 GPG 凑“靓号”这件事</summary>

为了在 40 或 64 位十六进制指纹末尾凑出 8 个顺眼字符，让几千个 GPU 核心加班把时间戳拨回去重算了上百亿次——结果发邮件或签 commit 时，大家一眼看到的还是你的名字和邮箱。不过自己 `gpg -K` 看一眼那串整整齐齐的尾号，确实挺解压的。

</details>

<!-- 🥚 愿每一张发烫的显卡都能按时算出心仪的靓号，且永远别忘了设强口令。 -->
