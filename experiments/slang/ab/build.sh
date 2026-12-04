#!/usr/bin/env bash
# Compile the Slang ed25519 A/B kernel to SPIR-V.
# This is an experiment: the production tool does not link or ship this SPIR-V.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${1:-/tmp/gpg-slang-ab}"
SLANGC="${SLANGC:-slangc}"

command -v "$SLANGC" >/dev/null 2>&1 || {
    echo "slangc not found; set SLANGC=/path/to/slangc" >&2
    exit 1
}
mkdir -p "$OUT"
"$SLANGC" "$HERE/ed25519.slang" -target spirv -entry main -stage compute \
    -o "$OUT/ed25519.spv"
echo "wrote $OUT/ed25519.spv"
ls -l "$OUT/ed25519.spv"