# Changelog

## Unreleased

- Removed the OpenCL and HIP/ROCm backends. Supported runtime backends are CUDA, Vulkan, Metal,
  and CPU.
- Added OpenPGP v4, LibrePGP v5, and RFC 9580 v6 key generation. GnuPG 2.5.24 supports the v4/v5
  paths; RFC 9580 v6 algorithm IDs are not usable there.
- Switched the documented build and test path to CMake/CTest and removed the Makefile and Docker
  packaging.
- Consolidated user documentation to four guides: build, CLI/DSL, key import, and architecture.
- Removed checked-in benchmark results and experimental notes. `bench/bench.py` remains the
  benchmark runner.
- Extended Chunk 0 GF(2) linear schedule to all 80 SHA-1 rounds with Rounds 0–5 constant folding,
  eliminating the 16-word rolling-window register array across CUDA, Metal, and Vulkan.
- Added CUDA tuning controls (`GPG_CUDA_GRID_MULT`, `GPG_CUDA_MAXRREGCOUNT`), NVRTC register/occupancy
  diagnostics, and `bench/block_sweep.py`.
- Deduplicated shared core object compilation and fixed `GPG_STATIC_BACKENDS=ON` macro/include
  wiring in CMake.
- Added OpenSSH public key and certificate vanity fingerprint search (`ssh-ed25519`, `ssh-nistp*`,
  `ssh-rsa*`, `ssh-cert`, `ssh-rsa-cert`) with 6-bit Base64 SWAR matching, double-buffered GPU
  `ssh-rsa` exponent stepping, `--ssh-valid-after`/`--ssh-valid-before`, and Montgomery ECDSA P-256
  fixed-pubkey certificate signing.
- Added SHA-256 Round-60 `h7` early exit, Block 0 schedule precomputation, ARMv8-SHA2 CPU
  acceleration, and Slang shader codegen dialect (`--backend slang` for `--dump-kernel`/`--dry-run`).
- Added exact `check_h4`/`check_h7` logical subsumption pruning for multi-clause trailing guards.
- Collapsed Lane-B Chunk 0 GF(2) message schedule via odd/even `tB = tA ^ 1u` pairs and upgraded
  CUDA SHA-1 to 4-way ILP Chunk 0 (`t ^ {0,1,2,3}`) plus full 4-way ILP Chunk 1 with `h4`-only
  register retention and cold single-lane recompute for selective 2-chunk patterns (`regs=40`,
  `lmem=0`, 100% Ada SM occupancy; >+10% cumulative throughput on NVIDIA L4).
- Preserved first-candidate NVRTC compilation diagnostics on arch fallback in `cuda_runner.cpp`.
- Added automatic occupancy wave-aligned CUDA launch grids (`2 * sm_count * occ_blocks` when
  `GPG_CUDA_GRID_MULT` is unset) to eliminate tail-wave GPU stalls, and automatic 2-way ILP
  selection on pre-Volta GPUs (`sm_50..sm_62`, e.g. GTX 1080 Ti: `regs=38, lmem=0, occ=6`,
  `+8.6%` steady-state throughput).
- Hardened Fast CI on `ubuntu-24.04` with mandatory Vulkan SPIR-V validation and static-backends gate,
  and added `scripts/import_nistp384_key.sh` for NIST P-384 key verification and Ed25519 retirement.
- Added open-source release polish: flagship bilingual `README.md` / `README.zh-CN.md`, custom hero banner,
  GitHub social preview, architecture & measured CUDA profile SVGs (`docs/assets/`), GitHub Pro community
  files (`CODE_OF_CONDUCT.md`, `ROADMAP.md`, `.github/CODEOWNERS`), and automated offline repository hygiene
  gate (`tests/repo_hygiene_check.py` + `.github/workflows/repo-hygiene.yml`).
- Polished CLI diagnostics and test hygiene (`--list-algorithms` now reports all 34 algorithms: 22 OpenPGP +
  12 OpenSSH; updated `GPG_CUDA_GRID_MULT` help default to `auto (2x occ)`; eliminated `-Wshadow` warnings in
  `tests/test_all.cpp`), and refreshed architecture/DSL/SSH docs and Apple M4 Pro benchmarks (`4.54 GH/s` Metal
  `ed25519`, `2.22 GH/s` `nistp384`, `4.47 GH/s` Vulkan `ed25519`, `460.2 MH/s` ARMv8-SHA2 CPU `ed25519-v6`).
- Optimized Apple Silicon Metal backend (`Apple9` M4 Pro): added dual-pipe `extr` + `mul64` SHA-256 rotate/shift
  scheduling (2:1 hardware balance via runtime-uniform `DispatchParams` multipliers for `n_chunk <= 2`),
  Carry-Forward `Maj` (`b ^ ((a^b) & (b^c))`, -64 ops/block), balanced SHA-1 add trees, overflow-safe pure 32-bit
  `n_iters` hot loops, `kMetalTargetBlocks = 16384`, shared `MTLCommandQueue`, `commandBufferWithUnretainedReferences`,
  and 4-byte match-count reset (`ed25519-v6`: `1.35 → 1.49 GH/s` CLI / `1.55 GH/s` GPU `+12.4%`; `ed448`:
  `790 → 836 MH/s` CLI / `862 MH/s` GPU `+8.6%`; `ed25519` GPU kernel `4.70 GH/s`).
- Verified balanced `RND*_2` add tree on Pascal `sm_61` GP102 (2× GTX 1080 Ti: `-31 IADD`, `+1.76%` IPC,
  `11.49 GH/s` heat-soaked @ 83–84°C / `6.65 GH/s` single-card @ 1835 MHz) and documented GP102 instruction
  pipe rates (`IADD`/`LOP3` ~120 ops/clk/SM vs half-rate `SHF`/`LEA.HI`/`IADD3` ~62–64 ops/clk/SM).
