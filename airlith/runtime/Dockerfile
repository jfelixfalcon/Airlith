# syntax=docker/dockerfile:1.7
# ==============================================================================
# Airlith v0.7.0 Slim Multi-Arch Container (linux/amd64 + linux/arm64 DGX Spark!)
# - ZERO Python, ZERO PyTorch, ZERO CUDA Toolkit, ZERO cuBLAS/cuDNN, ZERO LLVM!
# - Natively cross-compiles pure-Rust binary on $BUILDPLATFORM (15s for arm64 —
#   zero QEMU Rust compilation!) and copies ONLY the ~2.4 MB binary +
#   minimal target-arch glibc dynamic loader (<10 MB total) into FROM scratch!
# ==============================================================================
FROM --platform=$BUILDPLATFORM rust:1.90-slim AS builder

ARG TARGETARCH
WORKDIR /src
COPY Cargo.toml Cargo.lock* ./
COPY src ./src

RUN set -eu \
    && if [ "$TARGETARCH" = "arm64" ]; then \
         DEBIAN_FRONTEND=noninteractive apt-get update -qq \
         && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
              gcc-aarch64-linux-gnu libc6-dev-arm64-cross \
         && rm -rf /var/lib/apt/lists/* \
         && rustup target add aarch64-unknown-linux-gnu \
         && CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc \
              cargo build --release --target aarch64-unknown-linux-gnu \
         && cp target/aarch64-unknown-linux-gnu/release/airlith-server /airlith-server; \
       else \
         cargo build --release \
         && cp target/release/airlith-server /airlith-server; \
       fi \
    && ls -lh /airlith-server

FROM --platform=$TARGETPLATFORM debian:bookworm-slim AS sysroot

RUN set -eu \
    && ARCH="$(uname -m)" \
    && if [ "$ARCH" = "aarch64" ]; then \
         TRIPLET="aarch64-linux-gnu"; \
         LOADER_SRC="/lib/ld-linux-aarch64.so.1"; \
         LOADER_DST="/rootfs/lib/ld-linux-aarch64.so.1"; \
       else \
         TRIPLET="x86_64-linux-gnu"; \
         LOADER_SRC="/lib64/ld-linux-x86-64.so.2"; \
         LOADER_DST="/rootfs/lib64/ld-linux-x86-64.so.2"; \
       fi \
    && mkdir -p "/rootfs/lib/${TRIPLET}" /rootfs/lib /rootfs/lib64 /rootfs/models /rootfs/cache/airlith /rootfs/cache/nv /rootfs/tmp \
    && chmod -R 0777 /rootfs/cache /rootfs/tmp \
    && cp -L "$LOADER_SRC" "$LOADER_DST" \
    && for lib in libc.so.6 libm.so.6 libdl.so.2 libpthread.so.0 librt.so.1 libgcc_s.so.1; do \
         for dir in "/lib/${TRIPLET}" "/usr/lib/${TRIPLET}"; do \
           if [ -e "${dir}/${lib}" ]; then \
             cp -L "${dir}/${lib}" "/rootfs/lib/${TRIPLET}/${lib}"; \
             break; \
           fi; \
         done; \
       done \
    && ls -lh "/rootfs/lib/${TRIPLET}/"

FROM scratch
LABEL org.opencontainers.image.title="airlith-zero-sdk" \
      org.opencontainers.image.description="Airlith Zero-SDK Driver-Direct LLM Inference Engine (Slim FROM scratch)" \
      org.opencontainers.image.source="https://github.com/jfelixfalcon/Airlith" \
      org.opencontainers.image.licenses="Apache-2.0"
COPY --from=sysroot /rootfs /
COPY --from=builder /airlith-server /airlith-server
ENV LD_LIBRARY_PATH=/host-nvidia-libs:/lib/x86_64-linux-gnu:/lib/aarch64-linux-gnu \
    CUDA_CACHE_PATH=/cache/nv \
    CUDA_CACHE_MAXSIZE=2147483648
USER 65532:65532
EXPOSE 8090
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD ["/airlith-server", "--healthcheck"]
ENTRYPOINT ["/airlith-server"]
CMD ["--host", "0.0.0.0", "--port", "8090"]
