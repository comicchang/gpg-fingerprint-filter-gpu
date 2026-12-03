#!/usr/bin/env bash
# Compile the Slang code-generation probes to CUDA source, SPIR-V assembly and Metal source.
# This does not build or link any part of the production tool.
set -euo pipefail

SLANGC="${SLANGC:-slangc}"
OUT="${1:-/tmp/gpg-slang-probe}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

command -v "$SLANGC" >/dev/null 2>&1 || {
    echo "slangc not found; set SLANGC=/path/to/slangc" >&2
    exit 1
}
mkdir -p "$OUT"

"$SLANGC" "$HERE/sha1_probe.slang" -target cuda -entry main -stage compute -o "$OUT/sha1_probe.cu"
"$SLANGC" "$HERE/sha1_probe.slang" -target spirv-asm -entry main -stage compute -o "$OUT/sha1_probe.spvasm"
"$SLANGC" "$HERE/sha1_probe.slang" -target metal -entry main -stage compute -o "$OUT/sha1_probe.metal"
"$SLANGC" "$HERE/inline_ptx_probe.slang" -target cuda -entry main -stage compute -o "$OUT/inline_ptx_probe.cu"

echo "wrote:"
ls -l "$OUT"
echo
echo "CUDA ballot/any/all counts:"
grep -c "__ballot_sync" "$OUT/sha1_probe.cu" || true
grep -c "__all_sync" "$OUT/sha1_probe.cu" || true
echo "SPIR-V subgroup any/all:"
grep -c "OpGroupNonUniformAny\|OpGroupNonUniformAll" "$OUT/sha1_probe.spvasm" || true
echo "Metal simd_any/all:"
grep -c "simd_any\|simd_all" "$OUT/sha1_probe.metal" || true
echo "Inline PTX:"
grep -n "lop3.b32\|__funnelshift_l" "$OUT/inline_ptx_probe.cu" || true