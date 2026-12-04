#!/usr/bin/env bash
# Grid-coverage check for the Slang ed25519 A/B.
#
# The committed ed25519.slang has a fixed DEADBEEF predicate. This script generates a
# temporary variant whose check_full accepts every h0..h4, runs a 1M-offset window, and
# requires the raw match count (debug hook) to equal total_offsets. It verifies the
# grid-stride coverage, not the hash oracle.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
OUT="${1:-/tmp/gpg-slang-fullhash}"
SLANGC="${SLANGC:-slangc}"
BIN="${BIN:-$ROOT/gpg-fingerprint-filter-gpu}"
TOTAL="${TOTAL:-1000000}"

command -v "$SLANGC" >/dev/null 2>&1 || { echo "slangc not found; set SLANGC" >&2; exit 1; }
[ -x "$BIN" ] || { echo "build first: make -j4 BACKEND=vulkan VULKAN_SDK=/opt/homebrew" >&2; exit 1; }
command -v timeout >/dev/null 2>&1 || { echo "timeout not found" >&2; exit 1; }
mkdir -p "$OUT"

python3 - "$HERE/ed25519.slang" "$OUT/ed25519_fullhash.slang" <<'PY'
import sys

src = open(sys.argv[1], encoding="utf-8").read()
old = """bool check_full(u32 h0, u32 h1, u32 h2, u32 h3, u32 h4) {
    if (h4 == 0xDEADBEEFu) {
        if (h3 == 0xDEADBEEFu) return true;
    }
    return false;
}"""
new = """bool check_full(u32 h0, u32 h1, u32 h2, u32 h3, u32 h4) {
    return (h0 ^ h1 ^ h2 ^ h3 ^ h4) != 0xFFFFFFFFu;
}"""
if old not in src:
    raise SystemExit("fullhash: check_full body changed; update this script")
open(sys.argv[2], "w", encoding="utf-8").write(src.replace(old, new, 1))
PY

"$SLANGC" "$OUT/ed25519_fullhash.slang" -target spirv -entry main -stage compute \
    -o "$OUT/ed25519_fullhash.spv"
printf 'loops='; spirv-dis "$OUT/ed25519_fullhash.spv" | grep -c 'OpLoopMerge'
ls -l "$OUT/ed25519_fullhash.spv"

if [ -z "${VK_ICD_FILENAMES:-}" ] && [ -f /opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json ]; then
    export VK_ICD_FILENAMES=/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json
fi

set +e
out=$(GPG_VULKAN_DEBUG_COUNT=1 GPG_VULKAN_SPIRV="$OUT/ed25519_fullhash.spv" \
    timeout 60 "$BIN" --backend vulkan -a ed25519 -b 4102444800 -t "$TOTAL" -n 0 -w 256 \
    deadbeefdeadbeef "$OUT/vkout" 2>&1)
rc=$?
set -e
[ "$rc" -eq 0 ] || [ "$rc" -eq 124 ] || { printf '%s\n' "$out" >&2; exit "$rc"; }

line=$(printf '%s\n' "$out" | grep -E 'raw match count=' | tail -1 || true)
[ -n "$line" ] || { printf '%s\n' "$out" >&2; echo "fullhash: no debug count; is GPG_VULKAN_DEBUG_COUNT wired?" >&2; exit 1; }

read -r count offsets <<<"$(printf '%s\n' "$line" | sed -n 's/.*raw match count=\([0-9][0-9]*\) offsets=\([0-9][0-9]*\).*/\1 \2/p')"
[ -n "${count:-}" ] && [ -n "${offsets:-}" ] || { echo "fullhash: cannot parse: $line" >&2; exit 1; }
printf 'coverage: %s / %s\n' "$count" "$offsets"
[ "$offsets" -eq "$TOTAL" ] && [ "$count" -eq "$offsets" ] || {
    echo "fullhash: coverage mismatch (expected $TOTAL, got $count/$offsets)" >&2
    exit 1
}