# Facts & Evidence

> **Purpose:** current, citable facts for this repository. Keep raw measurements in
> `bench/results/` and external logs; this page only indexes them.
>
> **Evidence levels:** 🟢 E1 = real hardware/end-to-end; 🟡 E2 = white-box or simulated
> reproduction; 🟠 E3 = source/static inference; ⚪ E4 = unresolved or not measured.

## Build and runtime surface (🟢 E1, 2026-12-08)

- `master` at `3682942`; backends: **CUDA, Vulkan, Metal, CPU**.
- `make test` → **10,135 assertions**; exact count varies with randomized cases.
- `make check` → exit 0 (Linux/Colab and macOS).
- `make` → host binary + Metal + Vulkan plugins.
- CMake + CTest → **1/1 passed**; CPU-only CMake (`CUDA/METAL/VULKAN=OFF`) → **1/1 passed**.
- Removed `--backend hip/opencl/rocm` → exit 1 with a clear CLI error.

## CUDA / Tesla T4 (🟢 E1, Colab)

- Auto window: **402,000,000**; legacy baseline fits in 16 GB.
- `ed25519`: legacy 3.56 → current **6.80 GH/s** (1.91×).
- `cv25519`: legacy 1.65 → current **3.62 GH/s** (2.19×).
- Current-only, 2 samples: `nistp384` 3.930, `nistp384ecdh` 3.895,
  `nistp521` 2.680, `ed448` 1.490, `rsa3072` 0.504 GH/s.
- P-384 CUDA E2E: `…161914CCDEADBEEF`, 3.74 GH/s, 1.75 s; GnuPG import and
  P-384 ECDH graft/encrypt/decrypt passed.
- CUDA E2E matrix generated `…DEADBEEF` for `nistp521`, `nistp521ecdh`,
  `rsa3072`, `ed448`, `cv448` (bound), `ed25519-v6`, `x25519-v6` (bound).
- Colab `make check`: exit 0 after the test cleanup fix.

## Apple M4 Pro (🟢 E1, local)

- Representative ABBA medians (2026-12-08, `bench/results/local-m4pro-*-abba-20261208.json`):

| Algorithm | Metal | Vulkan |
|---|---:|---:|
| `ed25519` | 3.805 GH/s | 3.855 GH/s |
| `nistp384` | 2.090 GH/s | 1.565 GH/s |
| `nistp521` | 1.415 GH/s | 0.845 GH/s |
| `ed448` | 0.780 GH/s | 0.594 GH/s |
| `ed25519-v6` | 1.340 GH/s | 1.230 GH/s |

- Earlier P-384 run: 2.08 GH/s; P-521 1.35 GH/s on Metal; Vulkan P-384 1.05 GH/s.
- All **22 algorithms** generated one `x{8}` key on Metal in **17.8 s** total.
- 16 fixed 8-character repeated targets (`00000000`…`ffffffff`) generated in
  **143.6 s** (RSA keygen dominates); outputs in `local/vanity-16/`.
- P-384 final local pair (`local/vanity-p384-final/`):
  - primary `12A70B11A85D2FC758DDEF194465E70000000000` (ts `1739108502`)
  - bound P-384 ECDH subkey; GnuPG 2.5.24 graft + encrypt + decrypt round-trip passed.
  - secret export is `12A70B11A85D2FC758DDEF194465E70000000000-secret.gpg`, mode `0600`.

## OpenPGP / GnuPG interoperability (🟢 E1)

- GnuPG 2.5.24 + LibrePGP v5 `ed448`/`cv448`: import, binding signatures, encrypt,
  decrypt **pass**.
- RFC 9580 v6 `ed25519-v6`/`x25519-v6`: GnuPG 2.5.24 parses the packets but reports
  `ietf27`/`ietf25` as **`INVALID_ALGO`**; encryption fails with
  `Unusable public key`. v6 requires an RFC 9580 implementation (Sequoia/OpenPGP.js 6).
- GnuPG 2.4.4 can import v4 P-384/P-521/RSA-3072; v5/v6 import is version-dependent.

## Vanity feasibility (🟠 E3 calculation)

At roughly 2 GH/s on this M4 Pro:

| Target | Expected hashes | Expected time |
|---|---:|---:|
| `x{10}` (10 identical) | 6.87e10 | ~35 s |
| `x{12}` | 1.76e13 | ~2.4 h |
| `x{14}` | 4.50e15 | ~26 days |
| `x{16}` | 1.15e18 | ~18 years |
| fixed 10-hex string | 1.10e12 | ~9 min |
| fixed 14-hex string | 7.20e16 | ~417 days |

`x{N}` accepts 16 possible repeated digits and is **16× easier** than one fixed
N-character string. Sixteen 14+-character targets are not a practical local run.

## Not verified (⚪ E4)

- Windows GPU runtime (only host CI).
- Native AMD Vulkan (MoltenVK results do not transfer).
- Docker CUDA with a real GPU.
- v6 import/encryption with Sequoia or OpenPGP.js 6 (not installed).
- Multi-GPU scaling and 2e9 window on ≥80 GB hardware.

## Open experiment directions

1. Native AMD/NVIDIA Vulkan: subgroup on/off + P-384/P-521 E2E; do not infer from MoltenVK.
2. Windows MSVC + CUDA/Vulkan runtime: plugin load, device enumeration, one E2E key.
3. Docker CUDA with `--gpus all`: `--device-info`, one P-384 E2E, file mode `0600`.
4. RFC 9580 v6 with Sequoia/OpenPGP.js 6: import, check binding signature, encrypt/decrypt.
5. Long run: multi-GPU slots and a 2e9 window on ≥80 GB; watch keygen starvation and memory.
