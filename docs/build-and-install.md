# Build and Install

[Back to README](../README.md)

CMake is the only build entry point. The host binary links `libgcrypt`, `pthread`, and `libdl`;
GPU backends are optional plugins.

## Dependencies

| Platform / backend | Packages |
|---|---|
| Ubuntu / Debian | `build-essential cmake pkg-config libgcrypt20-dev` |
| Arch Linux | `base-devel cmake pkgconf libgcrypt` |
| macOS | `brew install libgcrypt pkg-config`; Xcode Command Line Tools |
| Windows MSYS2 | `mingw-w64-x86_64-{gcc,cmake,ninja,pkgconf,libgcrypt}` |
| Windows MSVC | `vcpkg install libgcrypt:x64-windows` plus the vcpkg toolchain file |
| CUDA (optional) | CUDA Toolkit (`libcuda`, `libnvrtc`) |
| Vulkan (optional) | Vulkan loader + headers; `glslangValidator` or shaderc |

## Configure, build, test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

CPU-only build:

```bash
cmake -S . -B build-cpu \
  -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_CUDA=OFF -DENABLE_METAL=OFF -DENABLE_VULKAN=OFF
cmake --build build-cpu --parallel
ctest --test-dir build-cpu --output-on-failure
```

GPU SDKs are detected at configure time. Missing SDKs never block the host or CPU backend.

## Backend plugins

By default, detected GPU backends are built as plugins under `build/backends/` and loaded at run
time. The host checks:

1. `$GPG_FILTER_BACKEND_DIR`
2. `<exe_dir>/backends`
3. `./backends`

To build a single static binary, pass `-DGPG_STATIC_BACKENDS=ON`. To disable a backend, pass
`-DENABLE_CUDA=OFF`, `-DENABLE_METAL=OFF`, or `-DENABLE_VULKAN=OFF`.

## Run

```bash
mkdir -m 0700 -p out
./build/gpg-fingerprint-filter-gpu --backend cpu -a nistp384 "deadbeef" ./out
```

Use `--device-info` to see which plugins and devices the host can load. The output files contain
unprotected secret-key packets; read [Importing and binding keys](gpg-import-guide.md) before use.
