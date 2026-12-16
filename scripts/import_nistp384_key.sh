#!/usr/bin/env bash
# Verify a generated OpenPGP v4 NIST P-384 vanity key in an isolated temporary GNUPGHOME,
# optionally import it into your real GnuPG keyring, and print exact Ed25519 -> NIST P-384
# migration & retirement commands.
set -euo pipefail

DO_IMPORT=0
OLD_KEY=""
KEY_FILE=""

usage() {
    cat <<'EOF'
Usage:
  import_nistp384_key.sh [--import] [--old-key <ED25519_FPR>] <path-to-key.gpg>

Options:
  --import               Import the verified key into your active GnuPG keyring
                         (default: verify-only in a temporary GNUPGHOME).
  --old-key <FPR>        Optional legacy Ed25519 key fingerprint to prefill
                         cross-signing and retirement commands.
  -h, --help             Show this help message.
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --import)
            DO_IMPORT=1
            shift
            ;;
        --old-key)
            if [ $# -lt 2 ]; then
                echo "Error: --old-key requires a fingerprint" >&2
                exit 2
            fi
            OLD_KEY="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        -*)
            echo "Error: unknown option '$1'" >&2
            usage >&2
            exit 2
            ;;
        *)
            if [ -n "$KEY_FILE" ]; then
                echo "Error: unexpected extra argument '$1'" >&2
                exit 2
            fi
            KEY_FILE="$1"
            shift
            ;;
    esac
done

if [ -z "$KEY_FILE" ]; then
    usage >&2
    exit 2
fi
if [ ! -f "$KEY_FILE" ]; then
    echo "Error: key file not found: $KEY_FILE" >&2
    exit 1
fi
if ! command -v gpg >/dev/null 2>&1; then
    echo "Error: 'gpg' not found on PATH" >&2
    exit 1
fi

TMP_HOME="$(mktemp -d "/tmp/gpg-p384.XXXXXX")"
chmod 700 "$TMP_HOME"
trap 'rm -rf "$TMP_HOME"' EXIT

echo "[1/3] Inspecting secret-key packets offline (isolated GNUPGHOME, no gpg-agent)..."
LIST_OUT="$(GNUPGHOME="$TMP_HOME" gpg --batch --no-autostart --allow-non-selfsigned-uid \
    --import-options show-only --with-colons --with-keygrip --import "$KEY_FILE")"
PKT_OUT="$(GNUPGHOME="$TMP_HOME" gpg --batch --no-autostart --list-packets "$KEY_FILE")"
FPR="$(printf '%s\n' "$LIST_OUT" | awk -F: '$1 == "fpr" { print $10; exit }')"
GRP="$(printf '%s\n' "$LIST_OUT" | awk -F: '$1 == "grp" { print $10; exit }')"
CREATED="$(printf '%s\n' "$LIST_OUT" | awk -F: '$1 == "sec" { print $6; exit }')"
CURVE="$(printf '%s\n' "$LIST_OUT" | awk -F: '$1 == "sec" { print $17; exit }')"

if ! printf '%s\n' "$PKT_OUT" | grep -q ":secret key packet:"; then
    echo "Error: file does not contain an OpenPGP secret key packet: $KEY_FILE" >&2
    exit 1
fi

if [ -z "$FPR" ]; then
    echo "Error: no secret key found in $KEY_FILE" >&2
    exit 1
fi

echo "[2/3] Verified secret key metadata:"
echo "  File       : $KEY_FILE"
echo "  Fingerprint: $FPR"
echo "  Curve      : ${CURVE:-unknown}"
echo "  Created    : ${CREATED:-unknown}"
echo "  Keygrip    : ${GRP:-unknown}"

if [ "${CURVE:-}" != "nistp384" ]; then
    echo "Warning: expected curve 'nistp384', got '${CURVE:-unknown}'" >&2
fi

BASE_NAME="$(basename "$KEY_FILE")"
case "$BASE_NAME" in
    *"$FPR"*)
        echo "  Filename   : matches fingerprint"
        ;;
    *)
        echo "Warning: filename '$BASE_NAME' does not contain fingerprint '$FPR'" >&2
        ;;
esac

if [ "$DO_IMPORT" -eq 1 ]; then
    echo "[3/3] Importing into active GnuPG keyring..."
    gpg --allow-non-selfsigned-uid --import "$KEY_FILE"
    echo "Imported successfully."
else
    echo "[3/3] Verify-only mode complete (active keyring untouched)."
    echo "      Re-run with --import to import into your keyring."
fi

OLD_PLACEHOLDER="${OLD_KEY:-<OLD_ED25519_FPR>}"
cat <<EOF

=== Next Steps (Bind UID, Add P-384 Encryption Subkey, Retire Ed25519) ===

1. Import (if not already run with --import):
   gpg --allow-non-selfsigned-uid --import "$KEY_FILE"

2. Bind real UID, remove placeholder NONAME, set passphrase, and add NIST P-384 encryption subkey:
   gpg --expert --edit-key "$FPR"
   # Inside gpg>:
   #   adduid        -> enter Name, Email, Comment
   #   uid 1         -> select placeholder NONAME
   #   deluid        -> delete NONAME
   #   passwd        -> set a strong passphrase immediately
   #   addkey        -> (10) ECC (encrypt only) -> (4) NIST P-384 -> set expiration
   #   save

3. Generate offline revocation certificate for the new NIST P-384 key:
   gpg --output "${FPR}.rev.asc" --gen-revoke "$FPR"

4. Update Git signing & export public key:
   git config --global user.signingkey "$FPR"
   gpg --armor --export "$FPR" > "${FPR}.pub.asc"

5. Optional transition cross-sign & retire legacy Ed25519 key ($OLD_PLACEHOLDER):
   gpg -u "$OLD_PLACEHOLDER" --sign-key "$FPR"
   gpg --output "${OLD_PLACEHOLDER}.rev.asc" --gen-revoke "$OLD_PLACEHOLDER"
   # Choose reason: 3 = Key is no longer used ("Migrated to NIST P-384 $FPR")
   # Then: gpg --import "${OLD_PLACEHOLDER}.rev.asc"
EOF
