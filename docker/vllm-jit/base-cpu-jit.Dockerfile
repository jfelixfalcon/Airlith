# syntax=docker/dockerfile:1.7
# ==============================================================================
# Profile A (Layers 1-3): Minimal CPU Base Pack (fallback / non-GPU nodes)
# ==============================================================================
ARG PYTHON_VERSION=3.12
FROM python:${PYTHON_VERSION}-slim-bookworm

ARG TORCH_VERSION=2.14.0
ARG CPU_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_NO_CACHE=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      libgomp1 \
      libnuma1 \
      libstdc++6 \
      curl \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --upgrade pip uv

RUN uv pip install --python /opt/venv/bin/python \
      --index-url "${CPU_INDEX_URL}" \
      "torch==${TORCH_VERSION}" \
    && find /opt/venv -type f -name "*.a" -delete \
    && find /opt/venv -type d -name "__pycache__" -exec rm -rf {} + \
    && find /opt/venv -type d \( -name "test" -o -name "tests" \) -exec rm -rf {} + \
    && rm -rf /opt/venv/lib/python*/site-packages/torch/include \
              /opt/venv/lib/python*/site-packages/torch/share \
              /root/.cache /tmp/*

ENV HOME=/cache \
    VLLM_TARGET_DEVICE=cpu \
    VLLM_CACHE_ROOT=/cache/vllm \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1

RUN groupadd -r -g 65532 airlith \
    && useradd -r -u 65532 -g 65532 -d /cache -s /usr/sbin/nologin airlith \
    && mkdir -p /models /cache/vllm \
    && chmod -R 0777 /cache

USER 65532:65532
HEALTHCHECK --interval=60s --timeout=5s --start-period=5s --retries=3 \
    CMD ["/opt/venv/bin/python", "-c", "import os; os.stat('/opt/venv/bin/python')"]
