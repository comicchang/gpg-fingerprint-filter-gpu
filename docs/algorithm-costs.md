# Algorithm support and search cost

[Back to the README](../README.md)

The CPU generates a keypair once. The GPU can then test millions of creation timestamps for that keypair by changing the timestamp in its public-key packet. These are two separate costs. Both columns below use this project's **OpenPGP v4 Ed25519** as **1×**.

- **CPU / key** is single-thread wall time on an Apple M4 Pro with libgcrypt 1.12.4. The Ed25519 baseline was about **8.2 µs per key** across two runs. Fast cases use three batches and report rounded medians. Each RSA and legacy finite-field result uses three individual keys, so the ratios only describe the order of magnitude. ECDSA and ECDH on the same Weierstrass curve use the same key generation in this project.
- **GPU / timestamp** is an instruction-count estimate for the hash and its message schedule, before pattern matching. Each block is 64 bytes, including hash padding. The first SHA-1 block changes with the timestamp. Later blocks use message schedules precomputed on the CPU, so the model charges about **0.72×** for each additional SHA-1 block. For a possible SHA-256 kernel with the same approach, the model uses **2.3×** for the first block and **1.55×** per additional block. Figures are rounded. GPU occupancy, register pressure, match patterns and early exits can change observed throughput. These figures have not been measured on an RTX 3080 or 5090. [SHA-1 precomputation](../sha1_precomp.cpp) · [CUDA kernel generator](../pattern_compiler.cpp)

## What yesterday's optimization changed

The following numbers separate **key generation** from **GPU search**. They are not one end-to-end speedup. The CPU figures are reproducible on the same M4 Pro environment; the CUDA figures are source-level bounds because no RTX 3080/5090 was available for the run.

| Change | Before | After / estimate | What the number means |
| --- | ---: | ---: | --- |
| Ed25519 key generation | 404.5 keys/s with libgcrypt, 1 thread | ~119,500 keys/s (`8.37 µs/key`) | **~295×** versus the old single-thread harness. The old 4/8-thread runs stayed at 433.5/423.4 keys/s, so the old path scaled only ~1.05×. |
| Cv25519 key generation | 387.5 keys/s with libgcrypt, 1 thread | ~142,000 keys/s (`7.04 µs/key`) | **~367×** versus the old single-thread harness. The old 4/8-thread runs reached 426.2/430.6 keys/s, only ~1.11× scaling. |
| Intermediate GPU hashes | Reported ~1.26 GB allocation in the old split pipeline | ~520 bytes of match state | **Not a speed multiplier.** Hash words stay in registers; the figure describes memory footprint and removes the old intermediate DRAM traffic. |
| SHA-1 schedule work in Chunk 0 | >300 estimated schedule instructions | ~126 estimated instructions | About **58% less schedule work**, or **2.38× for that schedule portion alone**. Compression rounds, register pressure and pattern checks remain. This is not a measured whole-kernel 2.38×. |
| Extra SHA-1 chunks | Each block expanded on the GPU | Fixed `WK[0..79]` arrays built once on the CPU | Removes the message-expansion work from every extra block. It matters most for RSA-3072/4096; no hardware throughput multiplier was measured. |
| Fused SHA-1 + matcher | Two-stage pipeline | One NVRTC kernel | Removes a kernel boundary and intermediate hash transfers. The source proves less traffic; it does not prove an end-to-end × value without a GPU benchmark. |
| Round-75 early exit | Always 80 SHA-1 rounds | 76 rounds for warps with no h4 candidate | At most **5% fewer compression rounds** for eligible suffix patterns (`4/80`). The real gain depends on pattern selectivity and warp convergence. |
| 2-way ILP, LOP3, funnel shift | Compiler-generated scalar logic | Interleaved lanes and explicit integer/bitwise instructions | Latency/throughput optimization; **no honest × value from source inspection**. Needs per-GPU timing. |
| Two streams / multiple GPUs | Serial or one-device path | Two in-flight slots and `-d 0,1` / `-d all` | Two independent GPUs should approach **2×** only when the workload is large enough; no 3080/5090 measurement exists. |

The old key-generation measurements came from agy's libgcrypt harness: Ed25519 `404.463 keys/s` at one thread and `423.401 keys/s` at eight; Cv25519 `387.458` and `430.588`. The current constructor medians were `8.37 µs` and `7.04 µs` per key. The optimization commit is [4b2e13c](https://github.com/comicchang/gpg-fingerprint-filter-gpu/commit/4b2e13c). The broad README claim of “~1000×” is not supported by these directly comparable measurements; the defensible measured range is about **295–367× per core** for the two fast key generators. [agy transcript evidence](https://github.com/comicchang/gpg-fingerprint-filter-gpu/commit/4b2e13c)

For the GPU, the only safe combined estimate is structural: current work removes bandwidth and schedule overhead, but the kernel remains SHA-1-round and register-pressure limited. A real comparison needs the same pattern, timestamp window, block size, CUDA toolkit and GPU, with warm-up excluded and several timed runs. Until then, treat the GPU rows above as engineering estimates, not benchmark results.

## Implemented

| Algorithm | CPU / key | GPU / timestamp | Fingerprint hash blocks |
| --- | ---: | ---: | ---: |
| Ed25519, v4 | 1.0× | 1.0× | 1 |
| Cv25519 ECDH, v4 (`x25519` alias) | 0.86× | 1.7× | 2 |
| SECP-256K1 ECDSA | ~550× | 1.7× | 2 |
| NIST P-256 ECDSA / ECDH | ~650× | 1.7× / 1.7× | 2 / 2 |
| NIST P-384 ECDSA / ECDH | ~1,200× | 1.7× / 1.7× | 2 / 2 |
| NIST P-521 ECDSA / ECDH | ~2,400× | 2.4× / 2.4× | 3 / 3 |
| Brainpool P-256 ECDSA / ECDH | ~1,100× | 1.7× / 1.7× | 2 / 2 |
| Brainpool P-384 ECDSA / ECDH | ~1,700× | 1.7× / 2.4× | 2 / 3 |
| Brainpool P-512 ECDSA / ECDH | ~2,400× | 2.4× / 2.4× | 3 / 3 |
| RSA-2048 | ~4,900× | 3.9× | 5 |
| RSA-3072 | ~37,000× | 5.3× | 7 |
| RSA-4096 | ~47,000× | 6.8× | 9 |
| Ed448, LibrePGP v5 | ~460× | Unmeasured | 2 SHA-256 |
| Cv448 ECDH, LibrePGP v5 (`x448` alias) | ~640× | Unmeasured | 2 SHA-256 |

Measured RSA medians were about **40 ms**, **306 ms**, and **384 ms**. The three RSA-4096 samples ranged from **0.22 to 1.31 s** because prime search has variable cost. The Brainpool P-384 ECDH packet adds a four-byte KDF parameter field. That takes the v4 fingerprint input from 118 to 122 bytes and requires a third SHA-1 block. [Algorithm table](../gpg_helper.cpp) · [Packet tests](../tests/test_all.cpp)

The v5 kernel expands both SHA-256 schedules on the GPU. The ~3.9× model assumes that the second schedule is precomputed, so it does not describe the current kernel's throughput.

## Candidates

CPU figures tagged **estimated** use the measured building blocks or the stated extrapolation. GPU figures assume a kernel that precomputes the fixed block schedules. The implementation column describes changes needed from the current v4 build.

| Algorithm / format | CPU / key | GPU / timestamp | Implementation difficulty |
| --- | ---: | ---: | --- |
| Ed25519, OpenPGP v6 primary | ~1.0× estimated | ~2.3× (1 SHA-256 block) | **Implemented.** Reuses the existing Ed25519 key generation. Each output includes the v6 primary packet, direct self-signature, and placeholder UID certification; expensive signing runs only for matched keys. |
| X25519, OpenPGP v6 encryption subkey | ~0.86× estimated | ~2.3× (1 SHA-256 block) | **Implemented.** Search the subkey fingerprint, pass a v6 Ed25519 secret primary with `--primary-key`, then sign the subkey binding only for matches. The matched subkey fingerprint is preserved. |
| Ed448 / X448, OpenPGP v6 | ~460× / ~640× | ~3.9× / ~3.9× (2 blocks each) | **Medium after v6.** RFC 9580 defines fixed-width keys. Cross-tool testing is needed since GnuPG 2.5.24's `ed448` and `cv448` output LibrePGP v5. |
| SECP-256K1 ECDH, v4 | ~550× estimated | ~1.7× (2 SHA-1 blocks) | **Low code effort, blocked on interoperability.** GnuPG 2.5.24 with libgcrypt 1.12.4 rejected encryption with an ECDH subkey generated by GnuPG itself. |
| RSA-8192, v4 | ~370,000–1,200,000× estimated | ~12.5× (17 SHA-1 blocks) | **Medium.** Extrapolated at roughly 3–10 s per key from RSA-4096. The current kernel accepts at most 11 blocks. The longer schedule needs a different parameter layout to support the existing CUDA 11 path. |
| Kyber-768 + Brainpool P-256, LibrePGP v5 | ~1,500× estimated | ~33× (~21 blocks) | **High.** GnuPG's default `pqc` encryption subkey. Requires a compound key codec, SHA-256 and newer libgcrypt than the current Ubuntu 24.04 image ships. |
| ML-KEM-768 + X25519, OpenPGP v6 | ~450× estimated | ~32× (20 blocks) | **High.** Requires composite key import and binding, a newer libgcrypt, and a long-message SHA-256 path. |
| ML-KEM-768 + X25519, OpenPGP v4 subkey | ~450× estimated | ~14.7× (20 SHA-1 blocks) | **High.** RFC 9980 permits this v4 subkey. GnuPG's `mlk768` selects v6. Extending the v4 search still requires a compound key codec, a newer libgcrypt, and a larger kernel parameter layout. |
| ML-KEM-768 + NIST P-384 / Brainpool P-384, OpenPGP v6 | ~1,600× / ~2,200× estimated | ~33× / ~33× (21 blocks each) | **Medium after the first composite key.** GnuPG's `pqc9980` preset uses the Brainpool variant as its encryption subkey. |
| ML-KEM-1024 + X448 / NIST P-521 / Brainpool P-512, OpenPGP v6 | ~1,100× / ~2,800× / ~2,900× estimated | ~41× / ~43× / ~43× (26 / 27 / 27 blocks) | **Medium after the first composite key.** The larger packet increases GPU work on each timestamp. |
| DSA-2048 / ElGamal-2048, v4 | ~61,000× / ~33,000× | ~9.6× / ~6.8× (13 / 9 SHA-1 blocks) | **Excluded from implementation.** RFC 9580 prohibits generation of new DSA and ElGamal keys. |

The separately measured ML-KEM primitives took about **3.7 ms** (768) and **3.4 ms** (1024) per key on this machine. Each composite CPU estimate adds the corresponding classical curve cost. The samples describe this environment. The table covers the two RFC 9980 ML-KEM combinations, four additional combinations recognized by GnuPG 2.5.24, and the default LibrePGP `pqc` preset. CPU cost for other LibrePGP Kyber variants follows the same sum. Their GPU cost depends on the encoded packet length. RFC 9980 also defines composite ML-DSA and SLH-DSA signatures outside the GnuPG 2.5.24 generation paths evaluated here. The fingerprint uses the public-key packet, so message ciphers, signature digests, and compression do not enter these costs. [GnuPG 2.5.24 key generation](https://github.com/gpg/gnupg/blob/gnupg-2.5.24/g10/keygen.c) · [RFC 9580](https://www.rfc-editor.org/rfc/rfc9580.html) · [RFC 9980](https://www.rfc-editor.org/rfc/rfc9980.html) · [Ubuntu libgcrypt](https://packages.ubuntu.com/noble/libgcrypt20-dev)

The v6 workflow generates the primary once (`-a ed25519-v6`), then generates and grafts X25519 subkeys in a second run (`-a x25519-v6 --primary-key <primary-secret-file>`). Hash throughput is unchanged by key separation; the per-match v6 binding signature is outside the timestamp search loop.

The same RSA or Weierstrass curve keypair can be wrapped in other packet versions where the chosen tooling supports it. The CPU cost stays in the same range. To estimate the GPU cost, use the version's fingerprint prefix, public-key material and hash padding to count blocks, then apply the corresponding SHA-1 or SHA-256 model above.
