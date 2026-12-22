# syntax=docker/dockerfile:1.7
# ==============================================================================
# TESSERA v0.6.0 Slim Multi-Arch Container (linux/amd64 + linux/arm64 DGX Spark!)
# - ZERO Python, ZERO PyTorch, ZERO CUDA Toolkit, ZERO cuBLAS/cuDNN, ZERO LLVM!
# - Builds pure-Rust binary in rust:1.88-slim and copies ONLY the binary +
#   minimal glibc dynamic loader (~7.5 MB) needed to dlopen("libcuda.so.1") into
#   FROM scratch! Supports both x86_64 and aarch64 (NVIDIA DGX Spark GB10 / Jetson).
# ==============================================================================
FROM rust:1.88-slim AS builder

WORKDIR /src
COPY Cargo.toml ./
COPY src ./src

RUN cargo build --release \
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
    && mkdir -p "/rootfs/lib/${TRIPLET}" /rootfs/lib /rootfs/lib64 /rootfs/models /rootfs/cache/tessera /rootfs/cache/nv /rootfs/tmp \
    && chmod -R 0777 /rootfs/cache /rootfs/tmp \
    && cp target/release/tessera-server /rootfs/tessera-server \
    && cp -L "$LOADER_SRC" "$LOADER_DST" \
    && for lib in libc.so.6 libm.so.6 libdl.so.2 libpthread.so.0 librt.so.1 libgcc_s.so.1; do \
         for dir in "/lib/${TRIPLET}" "/usr/lib/${TRIPLET}"; do \
           if [ -e "${dir}/${lib}" ]; then \
             cp -L "${dir}/${lib}" "/rootfs/lib/${TRIPLET}/${lib}"; \
             break; \
           fi; \
         done; \
       done \
    && ls -lh /rootfs/tessera-server "/rootfs/lib/${TRIPLET}/"

FROM scratch
LABEL org.opencontainers.image.title="tessera-zero-sdk" \
      org.opencontainers.image.description="TESSERA Zero-SDK Driver-Direct LLM Inference Engine (Slim FROM scratch)" \
      org.opencontainers.image.source="https://github.com/jfelixfalcon/TESSERA" \
      org.opencontainers.image.licenses="Apache-2.0"
COPY --from=builder /rootfs /
ENV LD_LIBRARY_PATH=/host-nvidia-libs:/lib/x86_64-linux-gnu:/lib/aarch64-linux-gnu \
    CUDA_CACHE_PATH=/cache/nv \
    CUDA_CACHE_MAXSIZE=2147483648
EXPOSE 8090
ENTRYPOINT ["/tessera-server"]
CMD ["--host", "0.0.0.0", "--port", "8090"]
