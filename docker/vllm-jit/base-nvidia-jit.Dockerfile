# syntax=docker/dockerfile:1.7
# ==============================================================================
# Profile A (Layers 1-3): Lean, Deduplicated NVIDIA JIT-First Base Pack
# - Supports linux/amd64 (datacenter/workstation) AND linux/arm64 (DGX Spark GB10 sm_121)
# - Starts from python:3.12-slim (eliminates 5-8 GB duplicate /usr/local/cuda devel image)
# - Relies on Triton JIT (TRITON_ATTN) + PTX dynamic driver compilation instead of
#   shipping gigabytes of FlashAttention / FlashInfer / CUTLASS multi-arch SASS fatbinaries.
# ==============================================================================
ARG PYTHON_VERSION=3.12
FROM python:${PYTHON_VERSION}-slim-bookworm

ARG TORCH_VERSION=2.14.0
ARG TORCH_INDEX_URL=https://pypi.org/simple
ARG EXTRA_TORCH_INDEX_URL=https://download.pytorch.org/whl/cu130

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_NO_CACHE=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

# Layer 1: Minimal OS runtime + minimal gcc/libc6-dev (~45 MB) for Triton runtime JIT launchers
# (ZERO g++/nvcc/CUDA devel headers!)
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      gcc \
      libc6-dev \
      libgomp1 \
      libnuma1 \
      libstdc++6 \
      libatomic1 \
      curl \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --upgrade pip uv

# Layer 2 & 3: Single-copy PyTorch + Triton + CUDA runtime wheels (deduplicated & pruned)
RUN uv pip install --python /opt/venv/bin/python \
      --index-url "${TORCH_INDEX_URL}" \
      --extra-index-url "${EXTRA_TORCH_INDEX_URL}" \
      "torch==${TORCH_VERSION}" \
    && find /opt/venv -type f -name "*.a" -delete \
    && find /opt/venv -type d -name "__pycache__" -exec rm -rf {} + \
    && find /opt/venv -type d \( -name "test" -o -name "tests" -o -name "benchmark" -o -name "benchmarks" \) -exec rm -rf {} + \
    && rm -rf /opt/venv/lib/python*/site-packages/torch/include \
              /opt/venv/lib/python*/site-packages/torch/share \
              /root/.cache /tmp/*

# Expose bundled single-copy NVIDIA runtime libraries on dynamic linker path
RUN python3 -c 'import glob, os; dirs=sorted(set(os.path.dirname(p) for p in glob.glob("/opt/venv/lib/python*/site-packages/nvidia/*/lib/*.so*") + glob.glob("/opt/venv/lib/python*/site-packages/nvidia/*/lib64/*.so*"))); open("/etc/ld.so.conf.d/nvidia-venv.conf","w").write("\n".join(dirs)+"\n")' \
    && ldconfig

# Default dynamic JIT cache paths (mounted to RWO PVC + synced via local OCI registry)
ENV HOME=/cache \
    VLLM_USE_FLASHINFER_SAMPLER=0 \
    VLLM_CACHE_ROOT=/cache/vllm \
    TRITON_CACHE_DIR=/cache/triton \
    CUDA_CACHE_PATH=/cache/nv \
    TORCHINDUCTOR_CACHE_DIR=/cache/inductor \
    CUDA_CACHE_MAXSIZE=4294967296 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1

RUN groupadd -r -g 65532 airlith \
    && useradd -r -u 65532 -g 65532 -d /cache -s /usr/sbin/nologin airlith \
    && mkdir -p /models /cache/vllm /cache/triton /cache/nv /cache/inductor \
    && chmod -R 0777 /cache

USER 65532:65532
HEALTHCHECK --interval=60s --timeout=5s --start-period=5s --retries=3 \
    CMD ["/opt/venv/bin/python", "-c", "import os; os.stat('/opt/venv/bin/python')"]
