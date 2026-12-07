# Importing & Binding Keys in GnuPG

[Back to README](../README.md) · [Docs Index](INDEX.md)

> **Security first**: Generated `.gpg` files store unencrypted secret key packets (`s2k = 0`, mode `0600`) with a temporary `NONAME` User ID so timestamps can be searched rapidly. Right after importing into GnuPG, **add your real User ID, remove `NONAME`, and set a strong passphrase (`passwd`)**.

---

## 1. OpenPGP v4 Primary Keys (`ed25519`, `rsa*`, `nistp*`, `brainpool*`, `secp256k1`)

```bash
gpg --allow-non-selfsigned-uid --import ./out/<TS>-<FINGERPRINT>.gpg
gpg --edit-key <FINGERPRINT>
```

Inside the `gpg>` prompt:

```text
gpg> adduid          # Enter your real Name, Email, Comment
gpg> uid 1           # Select the placeholder NONAME UID
gpg> deluid          # Delete NONAME
gpg> passwd          # Encrypt the secret key in gpg-agent with a strong passphrase!
gpg> save
```

*(Note: GnuPG 2.5.24 + `libgcrypt` 1.12.4 supports `secp256k1` ECDSA signing keys; use `cv25519`, NIST, or Brainpool ECDH for encryption subkeys.)*

---

## 2. Attaching OpenPGP v4 Encryption Subkeys (`cv25519`, `*ecdh`)

Encryption-only curves (`cv25519`/`x25519`, `nistp*ecdh`, `brainpool*ecdh`) cannot self-sign a User ID. Attach them as an encryption subkey under an existing primary key. P-384 ECDH is `nistp384ecdh` (alias `nistp384ecdh`); `--primary-key` does **not** accept it, so use the keygrip graft below:

1. Ensure your **primary key's creation timestamp is `<=` the subkey's `<SUBKEY_TS>`**.
2. Import the matched file to register its secret keygrip in `gpg-agent`:
   ```bash
   gpg --allow-non-selfsigned-uid --import ./cv25519/<SUBKEY_TS>-<SUBKEY_FPR>.gpg
   gpg --with-keygrip -K <SUBKEY_FPR>
   ```
3. Graft the keygrip onto your primary key while pinning `<SUBKEY_TS>` so the exact vanity fingerprint is preserved:
   ```bash
   gpg --expert '--faked-system-time=<SUBKEY_TS>!' --ignore-time-conflict --edit-key <PRIMARY_FPR>
   ```
   Inside `gpg>`:
   ```text
   gpg> addkey
   # Select: (13) Existing key
   # Paste the 40-hex keygrip of the subkey
   # Toggle capabilities to Encrypt only (E), press Q, set expiration, confirm
   gpg> save
   ```
4. If you later run `gpg --delete-secret-and-public-key <SUBKEY_FPR>` to clean up the standalone `NONAME` entry, **do not delete the shared `.key` file** inside `~/.gnupg/private-keys-v1.d/` — both your primary certificate's subkey and the temporary entry point to the same keygrip.

---

## 3. OpenPGP v6 Keys (`ed25519-v6` + `x25519-v6`, RFC 9580)

OpenPGP v6 uses 64-hex SHA-256 fingerprints and algorithm IDs 27 (Ed25519) / 25 (X25519).

> **GnuPG 2.5.24 cannot use these keys.** GnuPG follows LibrePGP, not RFC 9580:
> `gpg --allow-9980 --import` may parse the packets, but `gpg --check-sigs` reports
> `ietf27`/`ietf25` as `INVALID_ALGO`, and encryption fails with `Unusable public key`.
> `--allow-9980` is for RFC 9980 post-quantum keys, not general RFC 9580 v6 support.
> Use v4 or LibrePGP v5 for GnuPG; use an RFC 9580 implementation (Sequoia `sq` 1.4+ or
> OpenPGP.js 6) for v6.

Generate the v6 certificate with the same binding workflow:

```bash
# 1) Generate v6 Ed25519 primary key
./gpg-fingerprint-filter-gpu -a ed25519-v6 "x{8}" ./v6-primary

# 2) Search v6 X25519 subkey and bind directly to the primary secret key
#    Ensure the searched window (-b / -t) stays >= the primary key's creation timestamp!
./gpg-fingerprint-filter-gpu -a x25519-v6 \
  --primary-key ./v6-primary/<PRIMARY_TS>-<PRIMARY_64HEX>.gpg \
  "deadbeef" ./v6-subkeys

# 3) Import the bound certificate with an RFC 9580 implementation (not GnuPG 2.5.24).
```

---

## 4. LibrePGP v5 Keys (`ed448` + `cv448` / `x448`)

GnuPG's `ed448` and `cv448` use 64-hex SHA-256 LibrePGP v5 packets. Pass `--primary-key` when searching `cv448` so each hit is emitted as an importable certificate with a valid subkey binding signature:

```bash
./gpg-fingerprint-filter-gpu -a ed448 "x{8}" ./v5-primary
./gpg-fingerprint-filter-gpu -a cv448 \
  --primary-key ./v5-primary/<PRIMARY_TS>-<PRIMARY_64HEX>.gpg \
  "deadbeef" ./v5-subkeys

gpg --import ./v5-subkeys/<SUBKEY_TS>-<SUBKEY_64HEX>.gpg
```
