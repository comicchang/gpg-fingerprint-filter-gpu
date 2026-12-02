# Build, Installation & Docker Guide

[Back to README](../README.md) · [Docs Index](INDEX.md)

## 1. System Dependencies

Only a **C++17 compiler** and **`libgcrypt`** development headers are required. GPU SDKs are optional and auto-detected at build time; missing drivers or SDKs never block building or running the host binary.

| Platform / Backend | Required Packages / SDK |
|---|---|
| **Ubuntu / Debian** | `sudo apt install build-essential pkg-config libgcrypt20-dev` |
| **Arch Linux** | `sudo pacman -S base-devel pkgconf libgcrypt` |
| **macOS (Apple Silicon / Intel)** | `brew install libgcrypt pkg-config` + Xcode Command Line Tools (`Metal` and `OpenCL` ship with macOS; no `metallib` offline toolchain needed) |
| **Windows (MSYS2 MinGW64)** | `pacman -S mingw-w64-x86_64-{gcc,cmake,ninja,pkgconf,libgcrypt}` |
| **Windows (MSVC + vcpkg)** | `vcpkg install libgcrypt:x64-windows` + CMake `-DCMAKE_TOOLCHAIN_FILE=<vcpkg>/scripts/buildsystems/vcpkg.cmake` (keep executable and `backends/` on an ASCII path) |
| **NVIDIA CUDA (optional)** | CUDA Toolkit (`libcuda` + `libnvrtc`; CUDA 11.1+, CUDA 12.8+ for native Blackwell `sm_120`, older toolkits auto-fallback to PTX) |
| **AMD ROCm / HIP (optional)** | ROCm (`/opt/rocm` or `ROCM_PATH`) with `libamdhip64` + `libhiprtc`, plus access to `/dev/kfd` and `/dev/dri` |
| **OpenCL 1.2 (optional)** | Built-in on macOS; `ocl-icd-opencl-dev` + vendor ICD on Linux |
| **Vulkan 1.1 Compute (optional)** | `libvulkan-dev` (or LunarG `VULKAN_SDK`) + `libshaderc-dev` or `glslang-tools` (`glslangValidator` on `PATH`) |

---

## 2. Build with Make (Linux & macOS)

```bash
make -j            # Build thin host binary + all auto-detected GPU plugins under ./backends/
make info          # Print detected SDKs, flags, and plugin targets
make test          # Run pure-CPU verification suite (all 5 GPU dialects + CPU runner + dlopen ABI)
make check         # Run make test + header-less HIP/Vulkan -Werror mock builds
```

### Plugin vs Static Build

By default, `./gpg-fingerprint-filter-gpu` links only `libgcrypt`, `pthread`, and `libdl`, embedding the zero-dependency `cpu` fallback. Detected GPU backends are compiled into `./backends/libgpg_backend_<name>.{dylib,so}` and hot-loaded at run time:

- **Select specific backend(s) at build time**:
  ```bash
  make BACKEND=cpu
  make BACKEND=cuda CUDA_PATH=/usr/local/cuda
  make BACKEND=hip  ROCM_PATH=/opt/rocm
  make BACKEND=vulkan
  ```
- **Single static binary (no `backends/` directory)**:
  ```bash
  make STATIC_BACKENDS=1
  ```
- **Plugin search path at run time**: `$GPG_FILTER_BACKEND_DIR` → `<exe_dir>/backends` → `./backends`.

---

## 3. Build with CMake (Linux, macOS & Windows)

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

Plugin modules are emitted into `build/backends/` (`libgpg_backend_<name>.dylib`/`.so` on POSIX, `gpg_backend_<name>.dll` on Windows). Pass `-DGPG_STATIC_BACKENDS=ON` for a single static binary, or `-DENABLE_<BACKEND>=OFF` (`CUDA`, `HIP`, `METAL`, `OPENCL`, `VULKAN`) to disable specific plugins.

---

## 4. Run with Docker (NVIDIA Container Toolkit)

Pre-built images based on CUDA 12.8 (`sm_75` Turing through `sm_120` Blackwell) are published to GitHub Container Registry:

```bash
docker pull ghcr.io/comicchang/gpg-fingerprint-filter-gpu:latest

mkdir -m 0700 -p out
docker run --rm --gpus all --user "$(id -u):$(id -g)" \
  -v "$PWD/out:/out" \
  ghcr.io/comicchang/gpg-fingerprint-filter-gpu:latest \
  -a ed25519 -t 2y "x{8}|(xy){4}" /out
```

Build locally (or pin an older CUDA toolkit to match older host drivers):

```bash
docker build -t gpg-fingerprint-filter-gpu .
docker build --build-arg CUDA_VERSION=12.4.1 --build-arg CUDA_PKG_VER=12-4 -t gpg-fingerprint-filter-gpu .
```
