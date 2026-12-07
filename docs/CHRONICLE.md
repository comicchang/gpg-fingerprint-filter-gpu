# Experiment Chronicle

> Append-only. New entries go at the end; do not rewrite earlier records. Current facts live in
> [`FACTS.md`](FACTS.md).

## 2026-12-07

- Removed OpenCL and HIP/ROCm from source, build, tests, CI, Docker, and docs. Final backend set:
  CUDA, Vulkan, Metal, CPU.
- Fixed the Colab/Linux `make check` failure: test cleanup now consumes `std::system()`'s return
  value instead of discarding it (`783d974`).
- Fast-forwarded `master` from `bec017d` to `783d974`; local `make test` 10,135 assertions,
  `make check` and CMake/CTest green.

## 2026-12-08

- Oracle-Gemini reviewed the repository and recommended fixing the `rsa` alias, separating user
  docs from experiment records, archiving the 2026-12 research snapshot, and adding
  `FACTS.md` / `CHRONICLE.md`. Implemented in this round.
- Local 22-algorithm Metal smoke: one `x{8}` key each, 17.8 s total.
- Local P-384 vanity pair (`x{10}`):
  - primary `12A70B11A85D2FC758DDEF194465E70000000000` (ts `1739108502`)
  - bound P-384 ECDH subkey; GnuPG 2.5.24 graft + encrypt/decrypt round-trip passed.
  - exported to `local/vanity-p384-final/` (secret + public, mode `0600`).
- Local 16-key fixed-pattern demo (`00000000`…`ffffffff`), one per representative algorithm:
  143.6 s on Metal; 16 `.gpg` files under `local/vanity-16/`.
- GnuPG 2.5.24 interoperability: LibrePGP v5 `ed448`/`cv448` import + encrypt/decrypt passed;
  RFC 9580 v6 `ed25519-v6`/`x25519-v6` is parsed but marked `INVALID_ALGO`, encryption fails.
- Ran M4 Pro Metal and MoltenVK Vulkan ABBA rounds for ed25519, P-384, P-521, Ed448, and
  ed25519-v6; raw JSON under `bench/results/local-m4pro-*-abba-20261208.json`. Metal:
  3.805 / 2.090 / 1.415 / 0.780 / 1.340 GH/s; Vulkan: 3.855 / 1.565 / 0.845 / 0.594 / 1.230 GH/s.
