# syntax=docker/dockerfile:1.7
# ==============================================================================
# Profile B (Ultra-Thin Universal Edge): llama.cpp Vulkan SPIR-V + CPU Server
# - ONE ~150-220 MB container that runs across NVIDIA, AMD, Intel GPUs (via dynamic
#   host Vulkan SPIR-V shader compilation) AND falls back seamlessly to CPU!
# - Exposes OpenAI-compatible API (/v1/chat/completions, /v1/embeddings, JSON schema,
#   tool calling, slot-based continuous batching, prompt caching).
# ==============================================================================
FROM ubuntu:24.04 AS builder

ARG LLAMA_CPP_REF=master
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential \
      cmake \
      ninja-build \
      git \
      ca-certificates \
      pkg-config \
      libvulkan-dev \
      glslc \
      libcurl4-openssl-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
RUN git clone --depth 1 --branch "${LLAMA_CPP_REF}" https://github.com/ggml-org/llama.cpp.git .

RUN set -eu \
    && cmake -B build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DGGML_VULKAN=ON \
      -DGGML_NATIVE=OFF \
      -DGGML_OPENMP=ON \
      -DLLAMA_BUILD_TESTS=OFF \
      -DLLAMA_BUILD_EXAMPLES=OFF \
      -DLLAMA_BUILD_SERVER=ON \
      -DLLAMA_BUILD_TOOLS=ON \
      -DBUILD_SHARED_LIBS=ON \
    && cmake --build build --target llama-server -j "$(nproc)" \
    && mkdir -p /out/bin /out/lib \
    && cp build/bin/llama-server /out/bin/ \
    && find build -name 'lib*.so*' -exec cp -a {} /out/lib/ \; \
    && (strip --strip-unneeded /out/bin/llama-server /out/lib/lib*.so* 2>/dev/null || true)

# ==============================================================================
# Ultra-Minimal Runtime Stage (~130-200 MB uncompressed!)
# ==============================================================================
FROM ubuntu:24.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    HOME=/cache \
    LD_LIBRARY_PATH=/app/lib

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      libgomp1 \
      libvulkan1 \
      libcurl4t64 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd -r -g 65532 airlith \
    && useradd -r -u 65532 -g 65532 -d /cache -s /usr/sbin/nologin airlith \
    && mkdir -p /app/lib /models /cache \
    && chmod -R 0777 /cache

COPY --from=builder /out/bin/llama-server /app/llama-server
COPY --from=builder /out/lib/ /app/lib/

USER 65532:65532
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["/bin/bash", "-c", "exec 3<>/dev/tcp/127.0.0.1/8080"]
ENTRYPOINT ["/app/llama-server"]
CMD ["--host", "0.0.0.0", "--port", "8080"]
