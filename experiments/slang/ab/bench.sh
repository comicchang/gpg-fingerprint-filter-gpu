#!/usr/bin/env bash
# Interleaved local A/B on MoltenVK:
#   glsl   = the production Vulkan GLSL path (shaderc -O, #pragma unroll ignored)
#   manual = the same GLSL with the three dynamic-round loops expanded by manual_unroll.py
#   slang  = experiments/slang/ab/ed25519.slang compiled to SPIR-V
#
# Requirements: a built tool with the Vulkan backend, slangc, glslc, timeout.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
BIN="$ROOT/gpg-fingerprint-filter-gpu"
OUT="${1:-/tmp/gpg-slang-ab}"
SLANGC="${SLANGC:-slangc}"
GLSLC="${GLSLC:-glslc}"
PATTERN="${PATTERN:-deadbeefdeadbeef}"
SECONDS_PER_RUN="${SECONDS_PER_RUN:-9}"
PAIRS="${PAIRS:-2}"

[ -x "$BIN" ] || { echo "build first: make -j4 BACKEND=vulkan VULKAN_SDK=/opt/homebrew" >&2; exit 1; }
command -v "$SLANGC" >/dev/null 2>&1 || { echo "slangc not found" >&2; exit 1; }
command -v "$GLSLC" >/dev/null 2>&1 || { echo "glslc not found" >&2; exit 1; }
command -v timeout >/dev/null 2>&1 || { echo "timeout not found (coreutils)" >&2; exit 1; }

# MoltenVK is the local Vulkan ICD on macOS; users on other machines can override.
if [ -z "${VK_ICD_FILENAMES:-}" ] && [ -f /opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json ]; then
    export VK_ICD_FILENAMES=/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json
fi

mkdir -p "$OUT"
rm -rf "$OUT/vkout"
"$HERE/build.sh" "$OUT"

"$BIN" --backend vulkan --dump-kernel -a ed25519 -b 4102444800 -t 200000000 \
    -n 0 -w 256 "$PATTERN" "$OUT/vkout" > "$OUT/ed25519.glsl"
python3 "$HERE/manual_unroll.py" "$OUT/ed25519.glsl" "$OUT/ed25519_manual.glsl"
"$GLSLC" -O -fshader-stage=compute "$OUT/ed25519_manual.glsl" -o "$OUT/ed25519_manual.spv"

RESULTS="$OUT/results.tsv"
: > "$RESULTS"

run() {
    local tag="$1" spv="$2" out
    if [ -n "$spv" ]; then
        out=$(GPG_VULKAN_SPIRV="$spv" timeout "$SECONDS_PER_RUN" "$BIN" --backend vulkan \
            -a ed25519 -b 4102444800 -t 200000000 -n 0 -w 256 "$PATTERN" "$OUT/vkout" \
            2>&1 | grep -E "Done:" || true)
    else
        out=$(env -u GPG_VULKAN_SPIRV timeout "$SECONDS_PER_RUN" "$BIN" --backend vulkan \
            -a ed25519 -b 4102444800 -t 200000000 -n 0 -w 256 "$PATTERN" "$OUT/vkout" \
            2>&1 | grep -E "Done:" || true)
    fi
    printf '%s\t%s\n' "$tag" "$out" | tee -a "$RESULTS"
}

for _ in $(seq 1 "$PAIRS"); do
    run glsl ""
    run manual "$OUT/ed25519_manual.spv"
    run slang "$OUT/ed25519.spv"
    run slang "$OUT/ed25519.spv"
    run manual "$OUT/ed25519_manual.spv"
    run glsl ""
done

echo
echo "results: $RESULTS"
echo "Expected shape: glsl ~0.70 GH/s, manual/slang ~3.6 GH/s on M4 Pro MoltenVK."