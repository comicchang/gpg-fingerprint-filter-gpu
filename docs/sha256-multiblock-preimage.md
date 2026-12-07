# SHA-256 Multi-Block Search Jobs (PQC Foundation)

**Status:** implemented on `exp/vulkan-unroll`. This is the P2 foundation, not a PQ key
generator: it lets the SHA-256 search job represent larger OpenPGP preimages (up to 48 blocks).
Actual ML-KEM/ML-DSA packet construction is still separate future work.

## Why

The fingerprint search hashes the OpenPGP public-key packet. Existing v6 (Ed25519/X25519)
preimages are one SHA-256 block; LibrePGP v5 (Ed448/X448) are two. Future PQ subkeys are much
larger: roughly 20 blocks for ML-KEM-768+X25519, 32 for ML-DSA-65+Ed25519, and 42 for
ML-DSA-87. Before adding any PQ algorithm, the job/kernel must stop assuming 1–2 blocks.

## Design

- `Sha256SearchJob` now holds `w[kMaxSha256Blocks][16]` with `kMaxSha256Blocks = 48`.
  That is 4 + 48×64 = **3076 bytes**, below the CUDA 4 KiB by-value kernel-argument limit.
- `build_sha256_search_block()` accepts 10..3063-byte preimages and computes
  `n_blocks = ceil((n + 9) / 64)`. It zeroes the creation-time field at offsets 6..9 and writes
  standard SHA-256 padding plus the 64-bit bit length into the last block.
- The generated kernels keep the **1/2-block fast path** exactly as before: block 0 (with
  timestamp ORed into W1/W2), optional block 1, then no loop when `n_chunk <= 2`.
- For `n_chunk > 2`, a single runtime copy loop handles blocks 2..n_blocks. The 64-round
  SHA-256 schedule inside `sha256_compress()` remains constant-indexed; only the block copy
  is dynamic. This is the part that must not reintroduce dynamic indexing in the round state.
- Vulkan flattens the job to `u32 w[768]` (same layout), avoiding nested-array indexing in
  GLSL; the other dialects use `w[48][16]`.
- The CPU fallback carries the chaining state across all blocks.

## Verification

- `make check`: passes (see [`FACTS.md`](FACTS.md) for the current count).
- `test_sha256_multiblock_builder`: 10/47/78/119/1216/1984/2624/3063-byte preimages produce
  the expected block count and padded words; 3064 bytes is rejected.
- `test_sha256_multiblock_vulkan_kernel_on_cpu`: synthetic 20/32/42-block preimages run through
  the exact generated Vulkan GLSL CPU shim, against libgcrypt ground truth and the pattern
  matcher; all offsets match.
- Existing v5/v6 cases still pass. The fast path was split back out after a first measurement
  showed ~6–9% loss when the loop was always present; after the split:
  - `ed25519-v6` (1 block): **1.18 GH/s** (restored baseline)
  - `ed448` (2 blocks): **555 MH/s** (within run-to-run noise of the prior 566 MH/s)
- Tests cover CUDA/Metal/Vulkan source shapes; actual multi-block GPU execution is
  only exercised through the Vulkan CPU shim here. Native GPU multi-block runs need a PQ packet
  builder or a synthetic GPU harness.

## Limits / next

- No OpenPGP PQ packet builder yet. `gpg_helper.cpp` still builds normal v4/v5/v6 packets and
  uses a single `public_params[0]`; a PQ algorithm needs a real multi-field packet.
- The cap is 48 blocks, chosen for ML-DSA-87 (~42) and the 4 KiB by-value limit. If a future
  algorithm needs more, move CUDA to a device-buffer job instead of raising this blindly.
- Do not treat this as "PQC support"; it is the hash-job prerequisite.