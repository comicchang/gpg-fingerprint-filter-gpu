# Security Policy

## Scope & Threat Model

`gpg-fingerprint-filter-gpu` generates cryptographic OpenPGP and OpenSSH keypairs/certificates locally on your machine and searches key creation timestamps or public exponents on local compute devices (CUDA, Vulkan, Apple Metal, or multi-threaded CPU).

- **Private key files (`*.gpg` / OpenSSH keys)**: Generated OpenPGP files contain unencrypted secret key material (`s2k = 0`) with a temporary `NONAME` placeholder User ID so they can be imported into GnuPG and protected with your own passphrase; OpenSSH keys are written unprotected so you can immediately encrypt them with `ssh-keygen -p`. Output files are created exclusively (`O_EXCL` / `CREATE_NEW`) with `0600` permissions (or user-only DACL on Windows).
- **No network or telemetry**: The binary makes zero network connections and does not transmit keys, fingerprints, or patterns anywhere.
- **Passphrase & UID hygiene**: Immediately set a strong passphrase (`gpg --edit-key <FPR> passwd` or `ssh-keygen -p`), add your real UID, and delete the `NONAME` UID after importing (see [`docs/gpg-import-guide.md`](docs/gpg-import-guide.md), [`docs/ssh-vanity-guide.md`](docs/ssh-vanity-guide.md), and [`scripts/import_nistp384_key.sh`](scripts/import_nistp384_key.sh)).

## Reporting a Vulnerability

If you discover a cryptographic flaw (for example, weak key generation, biased scalars, invalid OpenPGP packet checksums, or file-permission leaks):

1. **Do not** open a public GitHub issue with exploit details or private key material.
2. Report privately via GitHub Security Advisories on this repository.
3. Include the exact commit hash, algorithm (`-a`), OS/backend (`--backend`), and minimal reproduction steps.
