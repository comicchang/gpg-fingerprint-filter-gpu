# gpg-fingerprint-filter-gpu

Generate OpenPGP v4 vanity keys whose 40-hex-digit fingerprint matches custom patterns — accelerated on NVIDIA GPUs via fused NVRTC CUDA kernels.

## Highlights

- **Fused Single-Kernel NVRTC Engine**: SHA-1 hashing and pattern matching run inside a single JIT-compiled GPU kernel — `h0..h4` never touch global VRAM (**0 bytes** intermediate hash memory, eliminating the DRAM bandwidth bottleneck).
- **Math & ISA Optimizations (Ampere RTX 3080 → Ada RTX 4090 → Blackwell RTX 5090)**:
  - **2-way ILP** per thread to hide ALU dependency latency on Ampere (`sm_86`) and saturate unified INT32 cores on Blackwell (`sm_120`).
  - **Inline PTX `LOP3.B32` & Funnel-Shift (`__funnelshift_l`)** for SHA-1 round functions and message schedule.
  - **GF(2) Linear Schedule + Constant Folding**: Round 0 and all timestamp-independent SHA-1 chunks (Chunk `1..N-1`) are precomputed on CPU; Chunk 0 uses sparse GF(2) deltas for rounds `1..40`.
  - **Round-75 Early-Exit**: When the pattern constrains the last 8 hex digits (`h4`), warps check `h4` after Round 75 and skip Rounds 76–79 via `__all_sync(__activemask(), ...)`.
  - **SWAR 32-bit Bitwise Pattern Matching**: Compiles hex literals, repeats (`x{8}`, `(xy){4}`), character classes (`[0-9]`, `[a-f]`), and runs (`@asc`, `@desc`) into word-level bitwise operations.
  - **Dual-Stream Async Pipeline & Multi-GPU** (`-d 0,1` / `-d all`).
- **Lock-Free Fast Ed25519 & Cv25519 Keygen**: Self-contained RFC 8032 / RFC 7748 windowed basepoint scalar multiplication (~1000× faster multi-thread throughput than `libgcrypt`'s globally-locked RNG pool), with Ed25519 leading-zero MPI protection (avoids GnuPG T5120/T5267).
- **CPU-Only Self-Test Suite (`make test`)**: Verifies crypto vectors, OpenPGP packets, generated CUDA kernel logic (compiled via CPU shims), SWAR pattern matcher, and concurrency without needing a GPU.

---

## Build & Test

### Dependencies

- C++17 compiler (`g++` or `clang++`)
- `libgcrypt` development headers (`pkg-config`)
  - Ubuntu/Debian: `sudo apt install build-essential pkg-config libgcrypt20-dev`
  - Arch Linux: `sudo pacman -S base-devel pkgconf libgcrypt` (CUDA at `/opt/cuda` is auto-detected)
  - macOS (for `make test`): `brew install libgcrypt pkg-config`
- NVIDIA CUDA Toolkit (Driver API `libcuda` + `libnvrtc`, CUDA 11.1+ recommended; CUDA 12.8+ for native Blackwell `sm_120`, with automatic PTX fallback on older toolkits)

### Compile from Source

```bash
make                    # builds ./gpg-fingerprint-filter-gpu (override CUDA_PATH=/path/to/cuda if needed)
make test               # runs full CPU verification suite (works on Linux & macOS without a GPU)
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
                                  NIST ECC:  nistp256, nistp384, nistp521 (+ *ecdh subkeys)
                                  Brainpool: brainpool256 (brainpoolp256r1), brainpool384 (brainpoolp384r1),
                                             brainpool512 (brainpoolp512r1, p512) (+ *ecdh subkeys)
                                  Other ECC: SECP-256K1 (ECDSA signing key)
  -b, --base-time <TIME>        Base timestamp: 0/now, UNIX epoch, or YYYY-MM-DD [default: now]
  -t, --time-offset <DUR>       Max lookback window (seconds or suffix s/m/h/d/y) [default: 15552000 (180d)]
  -n, --count <N>               Number of keys to generate (0 = unlimited) [default: 1]
  -m, --batch-mode [Y/N]        Continue after match (shorthand for -n 0) [default: N]
  -d, --device <IDS|all>        CUDA device id(s), e.g. '0', '0,1', 'all' [default: 0]
  -w, --thread-per-block <N>    CUDA threads per block (multiple of 32) [default: 256]
  -j, --gpg-thread <N>          CPU threads for key generation [default: # of CPUs]
  -f, --pattern-file <FILE>     Load patterns from file (one per line, '#' comments)
      --distinct-vars           Require distinct variable letters (e.g. x != y)
      --dry-run                 Validate pattern, estimate difficulty, and exit (no GPU needed)
      --dump-kernel             Print generated fused CUDA kernel source and exit
  -h, --help                    Show this help message
```

GnuPG 2.5.24 with libgcrypt 1.12.4 can sign with secp256k1 keys. Its ECDH encryption path returns `Unknown algorithm` for this curve, so use a supported ECDH curve for encryption subkeys.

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
```

Matched keys are automatically saved as `<output_dir>/<timestamp>-<40_HEX_FINGERPRINT>.gpg` with `0600` permissions and CPU post-verification.

---

## Pattern DSL

100% backward-compatible with the original syntax, plus modern extensions:

| Syntax | Meaning | Example |
|---|---|---|
| `0-9`, `a-f` | Literal hex digit (case-insensitive) | `deadbeef` (suffix by default) |
| `g-z` | Backreference variable (same letter = same digit) | `x{8}`, `(xy){4}`, `xxxxa{4}` |
| `.` or `?` | Anonymous wildcard (any hex digit, no backref) | `dead..beef` |
| `[...]` | Character class (supports ranges & `^` negation) | `[0-9]{8}`, `[a-f]{8}`, `[^0-9]{4}` |
| `(...)` & `{N}` | Arbitrarily nested groups & repetition | `((ab){2}c){2}` |
| `^` / `$` / `*` | Anchors: prefix, suffix, prefix+suffix, substring | `^deadbeef`, `^dead*beef$`, `*cafebabe*` |
| `@asc(N)` / `@desc(N)` | Strictly ascending / descending hex run (`2..16`) | `@asc(8)` (`01234567`, ..., `89abcdef`) |
| `@pal(N)` | Palindrome of length `N` (`2..40`) | `@pal(8)` |
| `\|` | Logical OR of multiple alternatives | `x{10}\|deadbeef\|@asc(8)` |

> Pass `--distinct-vars` if you want different variable letters (like `x` and `y` in `xxxxyyyy`) to never bind to the same hex digit.

---

## Importing & Merging Keys

### 1. Import Primary Key (RSA / ECDSA / Ed25519)

```bash
gpg --allow-non-selfsigned-uid --import ./out/<timestamp>-<FINGERPRINT>.gpg
```

The generated file uses a placeholder `NONAME` User ID without a self-signature. Add your real UID and delete `NONAME`:

```bash
gpg --edit-key <FINGERPRINT>
gpg> adduid
# Enter Real Name, Email, Comment, confirm (O)
gpg> uid 1
gpg> deluid
gpg> save
```

### 2. Merge Encryption Subkeys (Cv25519 / NIST ECDH / Brainpool ECDH)

Cv25519 (`cv25519` / `x25519`) and the NIST and Brainpool `ecdh` variants cannot sign their own User ID. Import and attach them as encryption subkeys under an existing primary key:

1. The primary key's creation timestamp **must be earlier than or equal to** the subkey's timestamp.
2. To preserve the exact subkey fingerprint, you must preserve its **creation timestamp** (and keep GnuPG's default RFC 6637 KDF: `SHA-256 + AES-128` for 256-bit curves, `SHA-384 + AES-256` for 384-bit curves, `SHA-512 + AES-256` for 512/521-bit curves).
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
