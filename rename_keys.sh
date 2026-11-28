#!/usr/bin/env bash
# Legacy helper: renames old `<ts>.<rand>.gpg` files to `<timestamp>-<40_hex_fingerprint>.gpg`.
# Note: newer versions of gpg-fingerprint-filter-gpu already output `<timestamp>-<fingerprint>.gpg` directly.

set -euo pipefail

WORK_FOLDER="${1:-}"
if [ -z "$WORK_FOLDER" ]; then
    echo "Usage: $0 <work_folder>"
    echo "Batch rename legacy gpg keys in WORK_FOLDER to <timestamp>-<full_fingerprint>.gpg"
    echo "WARNING: back up your keys before running this script"
    exit 1
fi

if [ ! -d "$WORK_FOLDER" ]; then
    echo "Error: directory not found: $WORK_FOLDER" >&2
    exit 1
fi

# Prevent leading '-' from being parsed as a find option
if [[ "$WORK_FOLDER" == -* ]]; then
    WORK_FOLDER="./$WORK_FOLDER"
fi

# Safe null-delimited loop (handles spaces and special characters in paths)
while IFS= read -r -d '' filename; do
    pkt_info=$(gpg --batch --no-options --no-default-keyring --no-auto-check-trustdb \
        --trust-model always --no-autostart --show-keys --allow-non-selfsigned-uid \
        --with-colons --with-fingerprint -- "$filename" 2>/dev/null || true)
    timestamp=$(printf '%s\n' "$pkt_info" | awk -F: '$1 == "pub" || $1 == "sec" { print $6; exit }')
    fingerprint=$(printf '%s\n' "$pkt_info" | awk -F: '$1 == "fpr" { print $10; exit }')

    if ! [[ "$timestamp" =~ ^[0-9]+$ ]] || ! [[ "$fingerprint" =~ ^[0-9A-Fa-f]{40,64}$ ]]; then
        echo "Invalid timestamp/fingerprint for $filename, skipping" >&2
        continue
    fi

    new_filename="$(dirname -- "$filename")/${timestamp}-${fingerprint}.gpg"
    if [ -e "$new_filename" ]; then
        echo "File $new_filename already exists, skipping" >&2
        continue
    fi

    echo "Rename $filename -> $new_filename"
    mv -n -- "$filename" "$new_filename"
done < <(find "$WORK_FOLDER" -type f \( -name "*.gpg" -o -name "*.asc" -o -name "*.key" \) -not -name "*-*" -print0)
