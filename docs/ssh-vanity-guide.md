# SSH Public Key & OpenSSH Certificate Vanity Fingerprint Guide

[Back to README](../README.md)

## 1. How OpenSSH Fingerprints Work (Plain Keys vs. Certificates)

OpenSSH displays public key fingerprints as **`SHA256:<43-char unpadded Base64>`** (RFC 4648 alphabet `A-Z`, `a-z`, `0-9`, `+`, `/`, 6 bits per character).

Two protocol details govern vanity fingerprint search for SSH authentication and OpenSSH certificates (`*-cert-v01@openssh.com`):

1. **What `ssh-keygen -lf` hashes on a certificate (`*-cert.pub`)**:
   In OpenSSH (`sshkey.c: sshkey_fingerprint_raw`), inspecting a certificate with `ssh-keygen -lf user-cert.pub` or `ssh-keygen -Lf user-cert.pub` (`Public key: ED25519-CERT SHA256:...`) strips the certificate envelope and hashes **the underlying plain public key blob**, while `Signing CA:` shows the CA's plain public key fingerprint.
   - **Fresh key + certificate (`-a ssh-cert` or `-a ssh-rsa-cert`)**: Searches a vanity underlying keypair first, then signs a standard `*-cert-v01@openssh.com` certificate with an ECDSA P-256 CA key so `ssh-keygen -lf user-cert.pub`, `ssh-keygen -Lf user-cert.pub`, and `sshd` `AuthorizedPrincipalsCommand` `%f` all display the exact vanity `SHA256:...` fingerprint.
   - **Fixed existing public key (`-a ssh-cert --ssh-pubkey existing.pub`)**: When certifying an immutable hardware/existing `.pub` key, its plain public key fingerprint is fixed; the engine switches to **precomputed-ephemeral-$k$ 256-bit Montgomery ECDSA P-256 certificate signing** + SHA-256 midstate reuse (>15M valid signed certificates/sec on Apple M4 Pro) to match `SHA256(raw_cert_blob)`.
2. **43rd Base64 character 4-bit boundary**:
   Because $42 \times 6 = 252$ bits leaves only **4 bits** (`h7 & 0xF`) in a 256-bit SHA-256 digest for the 43rd character (shifted left by 2 zero pad bits), only the **16 Base64 characters** whose index is divisible by 4 (`AEIMQUYcgkosw048`) can ever appear at the end of an OpenSSH `SHA256:...` fingerprint. The pattern compiler automatically validates this boundary and computes exact 4-bit tail difficulty.

---

## 2. Supported SSH Modes

| Mode (`-a`) | Artifact Type | Search Mechanism | Measured Speed (Apple M4 Pro) |
|---|---|---|---|
| `ssh-ed25519` | `OPENSSH PRIVATE KEY` + `.pub` | Lock-free `fast_25519` seed search + 1-block (51 B) SHA-256 | ~1.2–1.8 MH/s (CPU) |
| `ssh-nistp256` / `384` / `521` | `OPENSSH PRIVATE KEY` + `.pub` | Montgomery ECDSA batch stepping + 2–3-block SHA-256 | multi-MH/s (CPU) |
| `ssh-rsa` (`ssh-rsa2048`) | `OPENSSH PRIVATE KEY` + `.pub` | Fixed $N = p \cdot q$, odd 31-bit exponent stepping ($e = e_0 - 2k$), precomputed 5-block SHA-256 (+ CUDA/Metal/Vulkan fused kernel) | **~336 MH/s** (Metal GPU) · ~50–70 MH/s (CPU) |
| `ssh-rsa3072` / `ssh-rsa4096` | `OPENSSH PRIVATE KEY` + `.pub` | Fixed $N = p \cdot q$, precomputed 7/9-block SHA-256 exponent stepping | ~35–55 MH/s (CPU) |
| `ssh-cert` / `ssh-nistp*-cert` | `*-cert-v01@openssh.com` (+ key & CA) | Vanity underlying key + ECDSA P-256 / Ed25519 CA signature (or Montgomery `serial` search when `--ssh-pubkey` is passed) | ~1.5 MH/s (fresh key) / ~15.5 MH/s (fixed pubkey) |
| `ssh-rsa-cert` | `ssh-rsa-cert-v01@openssh.com` (+ key & CA) | High-speed `ssh-rsa2048` exponent stepping + CA signature | **~336 MH/s** (Metal GPU) · ~50–70 MH/s (CPU) |

---

## 3. 6-Bit Base64 Pattern DSL

Leading `SHA256:` is optional and stripped automatically. Unlike OpenPGP hex fingerprints, Base64 is **case-sensitive by default** (pass `--ssh-ignore-case` for case-insensitive letter matching).

| Pattern | Meaning | Difficulty |
|---|---|---|
| `^SSH` | Fingerprint starts with `SHA256:SSH...` | `18.00 bits` ($64^3 = 262,144$) |
| `^Cafe` | Fingerprint starts with `SHA256:Cafe...` | `24.00 bits` ($64^4 = 16,777,216$) |
| `CafeA$` (or `CafeA`) | Ends with `...CafeA` (`A` is one of the 16 valid 43rd chars; Round-60 `h7` early exit ON) | `28.00 bits` ($64^4 \times 16$) |
| `^Dev*Ops8$` | Starts with `Dev` and ends with `Ops8` (Round-60 `h7` early exit ON) | `40.00 bits` |
| `*Root*` | Contains `Root` anywhere across the 43-char Base64 string | `18.70 bits` |
| `^[A-Z]{4}` | Starts with 4 uppercase letters | `5.20 bits` |

---

## 4. Quick-Start Examples

```bash
# 1. Inspect difficulty and generated 6-bit Base64 SWAR predicates
./build/gpg-fingerprint-filter-gpu --dry-run -a ssh-rsa "^Cafe*8$"

# 2. Generate a vanity ssh-ed25519 keypair (0600 OPENSSH PRIVATE KEY + .pub)
./build/gpg-fingerprint-filter-gpu -a ssh-ed25519 "^SSH" ./ssh-out
ssh-keygen -lf ./ssh-out/ssh-ed25519-1-*.pub

# 3. High-speed ssh-rsa2048 vanity keypair (24-bit prefix in < 0.3s on M4 Pro)
./build/gpg-fingerprint-filter-gpu -a ssh-rsa "^Cafe" ./ssh-out
ssh-keygen -lf ./ssh-out/ssh-rsa2048-1-*.pub

# 4. Generate an OpenSSH user certificate whose `ssh-keygen -lf` & `-Lf` show `SHA256:Cert...`
./build/gpg-fingerprint-filter-gpu -a ssh-rsa-cert \
  --ssh-principals alice,devops --ssh-key-id "alice@prod" \
  --ssh-valid-after now --ssh-valid-before forever "^Cert" ./ssh-cert-out
ssh-keygen -lf ./ssh-cert-out/*-cert.pub
ssh-keygen -Lf ./ssh-cert-out/*-cert.pub

# 5. Sign an existing user .pub key with an existing unencrypted ECDSA P-256 CA key
./build/gpg-fingerprint-filter-gpu -a ssh-cert \
  --ssh-ca ./ca_ecdsa_p256 --ssh-pubkey ~/.ssh/id_ed25519.pub \
  --ssh-principals alice "^Ops" ./ssh-cert-out
```
