# CLI Usage & Pattern DSL Reference

[Back to README](../README.md)

## 1. Command-Line Synopsis

```text
Usage: gpg-fingerprint-filter-gpu [OPTIONS] [<pattern>] <output_dir>
```

Matched keys are verified on the CPU and written atomically (`O_EXCL` / `CREATE_NEW`, mode `0600`) to `<output_dir>/<timestamp>-<fingerprint>.gpg` (40 hex chars for OpenPGP v4; 64 hex chars for LibrePGP v5 and OpenPGP v6).

### Core Options

| Flag | Description | Default |
|---|---|---|
| `-a, --algorithm <ALGO>` | Target key algorithm (case-insensitive, `-`/`_` ignored; `-a list` prints all 34: 22 OpenPGP + 12 OpenSSH) | `rsa` (RSA-2048; alias of `rsa2048`) |
| `--backend <NAME>` | `auto`, `cuda`, `metal`, `vulkan` (`vk`), `cpu`, or `slang` (`--dump-kernel`/`--dry-run` only) | `auto` |
| `-d, --device <IDS\|all>` | Comma-separated device ordinals (`0`, `0,1`) or `all` | `0` |
| `-b, --base-time <TIME>` | Upper timestamp bound: `0`/`now`, UNIX epoch, or `YYYY-MM-DD` | `now` |
| `-t, --time-offset <DUR>` | Max backward timestamp search window per key (`s`/`m`/`h`/`d`/`y` suffix) | `15552000` (`180d`) |
| `-n, --count <N>` | Stop after finding `N` matching keys (`0` = unlimited; `-m Y` is alias for `-n 0`) | `1` |
| `-f, --pattern-file <FILE>` | Load multiple patterns from file (one per line, `#` comments, combined via `\|`) | — |
| `--primary-key <FILE>` | Secret primary key file used to bind `cv448` (`ed448`) or `x25519-v6` (`ed25519-v6`) | — |
| `--distinct-vars` | Require different backref letters (`g-z`) to match distinct hex digits (`x != y`) | off |
| `-j, --gpg-thread <N>` | CPU worker threads generating candidate keypairs | `# of CPUs` |
| `-w, --thread-per-block <N>` | GPU block / threadgroup size (multiple of 32 in `32..1024`) | `256` |

> P-384 ECDH is `nistp384ecdh`. It is **not** accepted by
> `--primary-key`: save the raw subkey and graft it with GnuPG's keygrip workflow
> (`docs/gpg-import-guide.md` §2).

### Inspection & Tuning Options

| Flag | Description |
|---|---|
| `--device-info` | List all detected devices across backends (plus load errors for missing drivers) and exit |
| `--list-algorithms` | Print the full 34-algorithm table (22 OpenPGP + 12 OpenSSH) and exit |
| `--dry-run` | Parse pattern, print exact hit probability & difficulty in bits, and exit (no GPU needed) |
| `--dump-kernel` | Print the JIT-generated fused kernel source for the selected `--backend` and `-a` |

> Value flags accept both `--flag value` and `--flag=value` syntax. For OpenSSH-specific flags (`--ssh-principals`, `--ssh-key-id`, `--ssh-valid-after`, `--ssh-valid-before`, `--ssh-ca`, `--ssh-pubkey`, `--ssh-host-cert`, `--ssh-ignore-case`), see [`docs/ssh-vanity-guide.md`](ssh-vanity-guide.md).

### Environment Variables

| Variable | Description | Default |
|---|---|---|
| `GPG_CUDA_GRID_MULT` | CUDA blocks per SM (`1..64`); unset auto-aligns to `2 × occ_blocks` waves | `auto (2× occ)` |
| `GPG_CUDA_MAXRREGCOUNT` | NVRTC `--maxrregcount` cap (`16..255`) | compiler default |
| `GPG_VULKAN_SUBGROUP` | Set `1` to enable Vulkan `subgroupAll` Round-75 early exit | `0` |
| `GPG_FILTER_BACKEND_DIR` | Extra directory searched first for backend plugins | unset |

---

## 2. Pattern DSL Syntax

Plain patterns match the **suffix** (end) of the fingerprint by default.

| Syntax | Meaning | Example | Difficulty (`--dry-run` on v4) |
|---|---|---|---|
| `0-9`, `a-f` | Literal hex digit (`4 bits` per char) | `deadbeef`, `0123456789abcdef` | `32.00 bits` ($16^8$), `64.00 bits` ($16^{16}$) |
| `g-z` | Backreference variable (same letter = same hex digit) | `x{8}`, `(xy){4}`, `x{16}` | `28.00 bits` (`x{8}`), `24.00 bits` (`(xy){4}`), `60.00 bits` (`x{16}`) |
| `.` or `?` | Single-nibble wildcard (`0 bits`, any hex digit) | `dead..beef` | `32.00 bits` ($16^8$) |
| `[...]` | Character class ($-\log_2(k/16)$ bits per char) | `[0-9]{12}`, `[0-9]{16}`, `[^a-f]{8}` | `8.14 bits` (`[0-9]{12}`), `10.85 bits` (`[0-9]{16}`), `5.42 bits` (`[^a-f]{8}`) |
| `(...)` & `{N}` | Nested grouping and exact repetition | `((ab){2}c){2}` | `40.00 bits` ($16^{10}$) |
| `^` / `$` / `*` | Prefix (`^p`), suffix (`p$`), both (`^p*s$`), substring (`*p*`) | `^dead*beef$`, `*cafe*` | `32.00 bits` (`^dead*beef$`), `10.79 bits` (`*cafe*`) |
| `@asc(N)` / `@desc(N)` | Strictly ascending / descending hex run (`N` in `2..16`) | `@asc(8)` (`01234567`..`89abcdef`) | `28.83 bits` ($16^8 / 9 \approx 4.77 \times 10^8$) |
| `@pal(N)` | Hex palindrome of length `N` ($4 \lfloor N/2 \rfloor$ bits) | `@pal(10)` | `20.00 bits` ($16^5$) |
| `\|` | Logical OR across multiple clauses | `deadbeef\|cafebabe\|x{9}` | `30.42 bits` ($16^8 / 3 \approx 1.43 \times 10^9$) |

### Practical Speed Tips

1. **Backreferences are $16\times$ cheaper than fixed literals**: `x{10}` matches `0000000000` through `ffffffffff` (16 valid targets), so it requires $16^9$ hashes instead of $16^{10}$ — **~15 seconds** on an Apple M4 Pro (Metal) instead of ~4 minutes.
2. **Combine wishlists with `|`**: Searching `"deadbeef00|cafebabe00|x{10}|(xy){5}"` in a single pass costs zero extra hash work and multiplies your match rate.
3. **Widen `-t` for slow-keygen curves**: For RSA or Brainpool, pass `-t 2y` (`63072000` seconds) so each expensive CPU keypair feeds 63M GPU timestamp checks instead of 15.5M.

---

## 3. Common Recipes

```bash
# Inspect pattern difficulty before running
./build/gpg-fingerprint-filter-gpu --dry-run -a ed25519 "deadbeef|x{10}|@asc(9)"

# Generate 1 Ed25519 primary key ending in 8 identical hex digits
./build/gpg-fingerprint-filter-gpu -a ed25519 "x{8}" ./out

# Enforce distinct variables (xxxxyyyy matches 11112222, rejects aaaaaaaa)
./build/gpg-fingerprint-filter-gpu -a ed25519 --distinct-vars "xxxxyyyy" ./out

# Multi-GPU batch search across all devices with a 2-year window
./build/gpg-fingerprint-filter-gpu -d all -n 10 -a cv25519 -t 2y "deadbeef|x{10}" ./cv25519

# Persistent multi-pattern batch helper script
./scripts/batch_generate_keys.sh 0 50 ed25519 ./ed25519-pool

# OpenPGP v6 primary + bound X25519 encryption subkey
./build/gpg-fingerprint-filter-gpu -a ed25519-v6 "x{8}" ./v6-primary
./build/gpg-fingerprint-filter-gpu -a x25519-v6 \
  --primary-key ./v6-primary/<TS>-<64_HEX_FPR>.gpg -t 30d "deadbeef" ./v6-subkeys
```
