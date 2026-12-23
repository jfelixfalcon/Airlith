# syntax=docker/dockerfile:1.7
# ==============================================================================
# Profile B (Ultra-Thin NVIDIA PTX-JIT Edge): llama.cpp Minimal CUDA Server
# - Uses PTX-ONLY virtual ISA (-DCMAKE_CUDA_ARCHITECTURES="80-virtual") so ONE
#   tiny binary dynamically JIT-compiles via the NVIDIA driver for Ampere (sm_80),
#   Ada (sm_89 / RTX 4090 / L40S), Hopper (sm_90), AND Blackwell (sm_100 / DGX Spark sm_121)!
# - Copies ONLY libcudart + libcublas + libcublasLt (~400-650 MB total vs 26 GB vLLM!)
# ==============================================================================
ARG CUDA_VERSION=12.8.1
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu24.04 AS builder

ARG LLAMA_CPP_REF=master
ARG CUDA_ARCHS="80-virtual"
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential \
      cmake \
      ninja-build \
      git \
      ca-certificates \
      libcurl4-openssl-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
RUN git clone --depth 1 --branch "${LLAMA_CPP_REF}" https://github.com/ggml-org/llama.cpp.git .

RUN set -eu \
    && ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1 \
    && cmake -B build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DGGML_CUDA=ON \
      -DGGML_CUDA_NCCL=OFF \
      -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS}" \
      -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,/usr/local/cuda/lib64/stubs" \
      -DCMAKE_SHARED_LINKER_FLAGS="-Wl,-rpath-link,/usr/local/cuda/lib64/stubs" \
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
    && cp -a /usr/local/cuda/lib64/libcudart.so* /out/lib/ \
    && cp -a /usr/local/cuda/lib64/libcublas.so* /out/lib/ \
    && cp -a /usr/local/cuda/lib64/libcublasLt.so* /out/lib/ \
    && (strip --strip-unneeded /out/bin/llama-server /out/lib/libllama*.so* /out/lib/libggml*.so* 2>/dev/null || true)

# ==============================================================================
# Ultra-Minimal CUDA Runtime Stage (~500-950 MB unpacked!)
# ==============================================================================
FROM ubuntu:24.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    HOME=/cache \
    LD_LIBRARY_PATH=/app/lib \
    CUDA_CACHE_PATH=/cache/nv \
    CUDA_CACHE_MAXSIZE=2147483648

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      libgomp1 \
      libcurl4t64 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd -r -g 65532 airlith \
    && useradd -r -u 65532 -g 65532 -d /cache -s /usr/sbin/nologin airlith \
    && mkdir -p /app/lib /models /cache/nv \
    && chmod -R 0777 /cache

COPY --from=builder /out/bin/llama-server /app/llama-server
COPY --from=builder /out/lib/ /app/lib/

# Verify zero unexpected missing runtime shared libraries (only host libcuda.so.1 is external)
RUN (! ldd /app/llama-server /app/lib/libggml-cuda.so | grep "not found" | grep -v "libcuda.so.1")

USER 65532:65532
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["/bin/bash", "-c", "exec 3<>/dev/tcp/127.0.0.1/8080"]
ENTRYPOINT ["/app/llama-server"]
CMD ["--host", "0.0.0.0", "--port", "8080"]
