#!/usr/bin/env bash
# Slang unroll controls for the ed25519 Vulkan A/B.
#
# Questions:
#   - Is the 5.2x due to [ForceUnroll], or does Slang unroll constant-trip loops anyway?
#   - Does the direct SPIR-V path matter vs -emit-spirv-via-glsl?
#
# This script only compiles and, when RUN=1, runs the existing built tool with the
# external-SPIR-V hook. It does not modify production files.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
OUT="${1:-/tmp/gpg-slang-controls}"
SLANGC="${SLANGC:-slangc}"
BIN="${BIN:-$ROOT/gpg-fingerprint-filter-gpu}"
PATTERN="${PATTERN:-deadbeefdeadbeef}"
SECONDS_PER_RUN="${SECONDS_PER_RUN:-6}"
RUN="${RUN:-1}"

command -v "$SLANGC" >/dev/null 2>&1 || {
    echo "slangc not found; set SLANGC=/path/to/slangc" >&2
    exit 1
}
mkdir -p "$OUT"

# The only difference from ed25519.slang: drop the three [ForceUnroll] lines.
sed -E '/^[[:space:]]*\[ForceUnroll\][[:space:]]*$/d' \
    "$HERE/ed25519.slang" > "$OUT/ed25519_nounroll.slang"

compile() {
    local name="$1" src="$2"
    shift 2
    local args=("$@")
    "$SLANGC" "$src" -target spirv -entry main -stage compute "${args[@]}" \
        -o "$OUT/$name.spv" >/dev/null
    local loops size
    loops=$(spirv-dis "$OUT/$name.spv" | grep -c 'OpLoopMerge' || true)
    size=$(wc -c < "$OUT/$name.spv" | tr -d ' ')
    printf '%-16s %8s bytes  loops=%s\n' "$name" "$size" "$loops"
}

echo "== compile =="
compile ed25519_O3           "$HERE/ed25519.slang"
compile ed25519_nounroll_O3  "$OUT/ed25519_nounroll.slang"
compile ed25519_O0           "$HERE/ed25519.slang"        -O0
compile ed25519_nounroll_O0  "$OUT/ed25519_nounroll.slang" -O0
compile ed25519_viaglsl      "$HERE/ed25519.slang"        -emit-spirv-via-glsl

echo
if cmp -s "$OUT/ed25519_O3.spv" "$OUT/ed25519_nounroll_O3.spv"; then
    echo "O3: [ForceUnroll] and no-attribute SPIR-V are IDENTICAL"
else
    echo "O3: [ForceUnroll] and no-attribute SPIR-V differ"
fi

[ "$RUN" = "1" ] || exit 0
[ -x "$BIN" ] || { echo "RUN=1 but tool not built: $BIN" >&2; exit 1; }
command -v timeout >/dev/null 2>&1 || { echo "timeout not found" >&2; exit 1; }

if [ -z "${VK_ICD_FILENAMES:-}" ] && [ -f /opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json ]; then
    export VK_ICD_FILENAMES=/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json
fi

echo
echo "== run (${SECONDS_PER_RUN}s each) =="
for name in ed25519_O3 ed25519_nounroll_O3 ed25519_O0 ed25519_nounroll_O0 ed25519_viaglsl; do
    line=$(GPG_VULKAN_SPIRV="$OUT/$name.spv" timeout "$SECONDS_PER_RUN" "$BIN" \
        --backend vulkan -a ed25519 -b 4102444800 -t 200000000 -n 0 -w 256 \
        "$PATTERN" "$OUT/vkout" 2>&1 | grep -E 'Done:' | tail -1 || true)
    printf '%-20s %s\n' "$name" "$line"
done