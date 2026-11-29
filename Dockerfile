# syntax=docker/dockerfile:1

ARG CUDA_VERSION=12.8.1
ARG CUDA_PKG_VER=12-8
ARG UBUNTU_VERSION=24.04

# --- Stage 1: Build & CPU Self-Test ---
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION} AS builder

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        g++ \
        make \
        pkg-config \
        libgcrypt20-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY Makefile *.hpp *.cpp ./
COPY tests ./tests

# Run full CPU verification suite + build the thin host binary and every auto-detected backend
# module (CUDA here: libgpg_backend_cuda.so with -lnvrtc/-lcuda) against real libnvrtc & libcuda stubs
RUN make test && make -j"$(nproc)" && ls -l backends

# --- Stage 2: Minimal CUDA Runtime (~350MB vs ~3GB full runtime) ---
FROM nvidia/cuda:${CUDA_VERSION}-base-ubuntu${UBUNTU_VERSION} AS runtime

ARG CUDA_PKG_VER=12-8
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        "cuda-nvrtc-${CUDA_PKG_VER}" \
        libgcrypt20 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /src/gpg-fingerprint-filter-gpu /usr/local/bin/gpg-fingerprint-filter-gpu
# Hot-loadable GPU backend modules (libgpg_backend_cuda.so carries the -lnvrtc/-lcuda dependency);
# the host binary itself links only libgcrypt, pthread and libdl and embeds the cpu fallback.
COPY --from=builder /src/backends /usr/local/bin/backends

LABEL org.opencontainers.image.title="gpg-fingerprint-filter-gpu" \
      org.opencontainers.image.description="GPU-accelerated OpenPGP v4/v5/v6 vanity fingerprint generator (CUDA/HIP/Metal/OpenCL/Vulkan backends + portable CPU, runtime JIT)" \
      org.opencontainers.image.source="https://github.com/comicchang/gpg-fingerprint-filter-gpu"

ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    CUDA_DEVICE_ORDER=PCI_BUS_ID

WORKDIR /work
ENTRYPOINT ["gpg-fingerprint-filter-gpu"]
CMD ["--help"]
