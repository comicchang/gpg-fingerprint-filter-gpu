# Roadmap

This document tracks major architectural milestones completed in `gpg-fingerprint-filter-gpu` and planned future work.

## Completed

- **Core Cryptography & Packet Formats**
  - OpenPGP v4 (RFC 4880) with Ed25519, Cv25519, NIST P-256/384/521 (`+ecdh`), Brainpool 256/384/512 (`+ecdh`), secp256k1, and RSA 2048/3072/4096
  - LibrePGP v5 (GnuPG 2.5+) with Ed448 primary keys and Cv448/X448 subkeys (`--primary-key` binding)
  - OpenPGP v6 (RFC 9580) with `ed25519-v6` and `x25519-v6`
  - OpenSSH public keys (`ssh-ed25519`, `ssh-nistp*`, `ssh-rsa*`) and `*-cert-v01@openssh.com` certificates (`ssh-cert`, `ssh-rsa-cert`) with Montgomery ECDSA P-256 signing
- **Register-Resident Fused GPU Kernels**
  - Runtime dialect JIT (`CUDA`, `Metal`, `Vulkan`, and `Slang` codegen inspection) with zero intermediate VRAM traffic (260-byte atomic match ring buffer per slot)
  - Full 80-round GF(2) Chunk 0 linear schedule, Round-75 (`h4`) SHA-1 early exit, Block 0 constant folding + Round-60 (`h7`) SHA-256 early exit, and exact trailing-guard logical subsumption pruning
  - Architecture-aware CUDA optimization: 4-way ILP Chunk 0 + full 4-way ILP Chunk 1 with `h4`-only register retention on `sm_70+` (`regs=40, lmem=0`, 100% Ada occupancy) and automatic 2-way ILP (`regs=38, lmem=0`) + occupancy wave-aligned grids on pre-Volta `sm_50..sm_62`
- **Engineering, Testing & CI Hardening**
  - Hot-loadable plugin ABI v1 (`dlopen`/`LoadLibraryA`) + `GPG_STATIC_BACKENDS=ON` single-binary option
  - Deterministic offline test suite (`11,301+` assertions across CPU-shim CUDA/MSL/Vulkan equivalence, packet validation, and mandatory Linux SPIR-V validation)
  - Automated repository hygiene gate (`tests/repo_hygiene_check.py`) covering sanitization, binary allowlist, `.gitignore` self-containment, Markdown link integrity, and SVG validation

## Planned

- **Post-Quantum OpenPGP Support**: Evaluate PQC draft composite formats (ML-DSA / SLH-DSA) once GnuPG / Sequoia wire formats stabilize.
- **Native Vulkan & Metal Multi-Way ILP**: Port architecture-adaptive 2-way/4-way Chunk 1 `h4`-retention strategies to Metal (Apple M-series) and native Linux Vulkan GPUs where register budgets allow.
- **Persistent Checkpoint / Resume Metadata**: Optional structured JSON progress snapshots for multi-day multi-host vanity campaigns without touching secret-key material.
- **Prebuilt Release Artifacts**: Automated tagged release binaries and checksums via the cross-platform workflow (`ubuntu-24.04`, `macos-latest`, `windows-latest`).
