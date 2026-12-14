# syntax=docker/dockerfile:1
# Multi-stage build for the gpuemu daemon + CLI.
#
# Stage 1 (builder) — Rust toolchain on bookworm compiles the `gpuemu` and
# `gpuemu-daemon` binaries in release mode. BuildKit cache mounts keep the cargo
# registry and target dir between local rebuilds.
#
# Stage 2 (runtime) — debian:bookworm-slim with the gpuemu binaries and the Python
# client installed via pip. PyTorch / Triton are NOT preinstalled by default
# (they bloat the image by several GB); set --build-arg WITH_TORCH=1 to opt in
# for the CI image used by integrations/github-action.
#
# Published by .github/workflows/release.yml as ghcr.io/skelf-labs/gpuemu:
#   vX.Y.Z, latest              lean image (linux/amd64, linux/arm64)
#   vX.Y.Z-with-torch, ci       WITH_TORCH=1 (linux/amd64)

# ----- Stage 1: builder -----
FROM rust:1.100-bookworm AS builder

# Optional: cap cargo parallelism, e.g. --build-arg BUILD_JOBS=4.
ARG BUILD_JOBS

# nng-sys builds the bundled NNG C library with CMake.
RUN apt-get update && \
    apt-get install -y --no-install-recommends cmake && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY Cargo.toml Cargo.lock ./
COPY crates/ crates/
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/build/target \
    cargo build --release --locked -p gpuemu -p gpuemu-daemon ${BUILD_JOBS:+-j $BUILD_JOBS} && \
    mkdir -p /out && \
    cp target/release/gpuemu target/release/gpuemu-daemon /out/

# ----- Stage 2: runtime -----
FROM debian:bookworm-slim AS runtime

ARG WITH_TORCH=0

# Links the ghcr.io package to the repository.
LABEL org.opencontainers.image.source="https://github.com/skelf-labs/gpuemu" \
      org.opencontainers.image.description="gpuemu CLI and daemon: runs and checks GPU kernels without a GPU" \
      org.opencontainers.image.licenses="MIT OR Apache-2.0"

# Runtime deps + Python for the gpuemu-py client.
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        ca-certificates \
        libgomp1 \
        python3 \
        python3-pip \
        python3-venv \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /out/gpuemu /usr/local/bin/gpuemu
COPY --from=builder /out/gpuemu-daemon /usr/local/bin/gpuemu-daemon
RUN chmod +x /usr/local/bin/gpuemu /usr/local/bin/gpuemu-daemon

# Install the Python client. Without --break-system-packages this fails on
# Debian 12 (PEP 668); the image is single-purpose so the warning is moot.
COPY gpuemu-py /tmp/gpuemu-py
RUN pip install --break-system-packages --no-cache-dir /tmp/gpuemu-py && \
    rm -rf /tmp/gpuemu-py

# Optional: PyTorch (CPU) + Triton for the CI variant used by the GitHub Action.
# triton 3.0.0 is the release paired with torch 2.4.0. The CPU wheel index is an
# *extra* index so torch's dependencies still resolve from PyPI.
RUN if [ "$WITH_TORCH" = "1" ]; then \
        pip install --break-system-packages --no-cache-dir \
            --extra-index-url https://download.pytorch.org/whl/cpu \
            torch==2.4.0+cpu triton==3.0.0 numpy ; \
    fi

# Default working dir for `docker run -v $PWD:/work`.
WORKDIR /work

# The image's default ENTRYPOINT is the gpuemu CLI; commands like
# `docker run ghcr.io/skelf-labs/gpuemu:vX.Y.Z version` work as-is. `gpuemu ci`
# needs a running daemon; see integrations/github-action/action.yml.
ENTRYPOINT ["gpuemu"]
CMD ["--help"]
