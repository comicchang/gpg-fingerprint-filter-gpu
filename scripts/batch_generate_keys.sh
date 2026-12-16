#!/usr/bin/env bash

set -euo pipefail

if [ "$#" -lt 3 ] || [ "$#" -gt 4 ]; then
    echo "Usage: $0 <GPU_SPEC> <KEY_COUNT> <ALGO> [OUTPUT_FOLDER]"
    echo
    echo "Examples:"
    echo "  $0 0   100  ed25519           (GPU 0, 100 ed25519 keys -> ./ed25519)"
    echo "  $0 0,1 1000 cv25519 ~/output  (GPUs 0+1, 1000 cv25519 keys -> ~/output)"
    echo "  $0 all 0    ed25519 ./out     (All GPUs, unlimited keys -> ./out)"
    exit 1
fi

GPU_SPEC="$1"
KEY_COUNT="$2"
ALGO="$3"
OUTPUT_FOLDER="${4:-./$ALGO}"

if [ -z "$GPU_SPEC" ] || [ -z "$KEY_COUNT" ] || [ -z "$ALGO" ]; then
    echo "Error: GPU_SPEC, KEY_COUNT, and ALGO must be non-empty" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"

BIN="${GPG_FILTER_BIN:-}"
if [ -z "$BIN" ]; then
    if [ -x "$REPO_ROOT/build/gpg-fingerprint-filter-gpu" ]; then
        BIN="$REPO_ROOT/build/gpg-fingerprint-filter-gpu"
    elif [ -x "$REPO_ROOT/build-cpu/gpg-fingerprint-filter-gpu" ]; then
        BIN="$REPO_ROOT/build-cpu/gpg-fingerprint-filter-gpu"
    elif [ -x "$REPO_ROOT/gpg-fingerprint-filter-gpu" ]; then
        BIN="$REPO_ROOT/gpg-fingerprint-filter-gpu"
    else
        echo "Error: gpg-fingerprint-filter-gpu binary not found. Build it first with: cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build" >&2
        exit 1
    fi
fi

mkdir -m 0700 -p -- "$OUTPUT_FOLDER"

# Single persistent process using native -n <count> and -d <gpu> (no per-key CUDA/NVRTC restart!).
# Note: `23{11}` matches `2` followed by eleven `3`s (`233333333333`, 48-bit suffix).
exec "$BIN" \
    -d "$GPU_SPEC" \
    -n "$KEY_COUNT" \
    -a "$ALGO" \
    -t 2y \
    -- \
    "x{12}|xxxxxxxxy{8}|yyyyxxxxxxxxy{4}|yyyyyyyyxxxxy{4}|yyyyxxxxy{8}|wwwwxxxxy{8}|xxxxxxxxxxxxy{4}|xxxxyyyyxxxxyyyy|wwwwxxxxyyyyzzzz|(wxyz){4}|1145141919810|23{11}" \
    "$OUTPUT_FOLDER"
