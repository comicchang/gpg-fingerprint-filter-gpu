# Importing & Binding Keys in GnuPG

[Back to README](../README.md)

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

Encryption-only curves (`cv25519`/`x25519`, `nistp*ecdh`, `brainpool*ecdh`) cannot self-sign a User ID. Attach them as an encryption subkey under an existing primary key. P-384 ECDH is `nistp384ecdh`; `--primary-key` does **not** accept it, so use the keygrip graft below:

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
./build/gpg-fingerprint-filter-gpu -a ed25519-v6 "x{8}" ./v6-primary

# 2) Search v6 X25519 subkey and bind directly to the primary secret key
#    Ensure the searched window (-b / -t) stays >= the primary key's creation timestamp!
./build/gpg-fingerprint-filter-gpu -a x25519-v6 \
  --primary-key ./v6-primary/<PRIMARY_TS>-<PRIMARY_64HEX>.gpg \
  "deadbeef" ./v6-subkeys

# 3) Import the bound certificate with an RFC 9580 implementation (not GnuPG 2.5.24).
```

---

## 4. LibrePGP v5 Keys (`ed448` + `cv448` / `x448`)

GnuPG's `ed448` and `cv448` use 64-hex SHA-256 LibrePGP v5 packets. Pass `--primary-key` when searching `cv448` so each hit is emitted as an importable certificate with a valid subkey binding signature:

```bash
./build/gpg-fingerprint-filter-gpu -a ed448 "x{8}" ./v5-primary
./build/gpg-fingerprint-filter-gpu -a cv448 \
  --primary-key ./v5-primary/<PRIMARY_TS>-<PRIMARY_64HEX>.gpg \
  "deadbeef" ./v5-subkeys

gpg --import ./v5-subkeys/<SUBKEY_TS>-<SUBKEY_64HEX>.gpg
```

---

## 5. Verifying a `nistp384` Vanity Key & Retiring an Existing Ed25519 Key

Use the helper script [scripts/import_nistp384_key.sh](../scripts/import_nistp384_key.sh) to verify a generated `nistp384` `.gpg` key in an isolated temporary `GNUPGHOME` before touching your real keyring:

```bash
# 1) Offline verification in an isolated temp GNUPGHOME (safe, zero side effects)
./scripts/import_nistp384_key.sh ~/Downloads/<TS>-<FPR>.gpg

# 2) Import into your real keyring and print guided gpg --edit-key / Ed25519 retirement steps
./scripts/import_nistp384_key.sh --import ~/Downloads/<TS>-<FPR>.gpg
```

Recommended migration checklist from legacy `ed25519` to `nistp384`:
1. **Verify & import** the `nistp384` primary key, run `adduid` -> remove placeholder `NONAME` (`uid 1`, `deluid`) -> set a strong passphrase (`passwd`).
2. **Add a NIST P-384 encryption subkey**: inside `gpg --expert --edit-key <NEW_FPR>`, run `addkey` -> `(10) ECC (encrypt only)` -> `(4) NIST P-384` (or graft a vanity `nistp384ecdh` subkey via Section 2 above).
3. **Generate a backup revocation certificate** immediately: `gpg --output <NEW_FPR>.rev.asc --gen-revoke <NEW_FPR>` and store it offline.
4. **Transition & retire Ed25519**: optionally cross-sign the new key with your old Ed25519 key (`gpg -u <OLD_ED25519_FPR> --sign-key <NEW_FPR>`), update GitHub / Git signing (`git config --global user.signingkey <NEW_FPR>`), then revoke the old Ed25519 key with reason `3 = Key is no longer used` and publish the revocation.
