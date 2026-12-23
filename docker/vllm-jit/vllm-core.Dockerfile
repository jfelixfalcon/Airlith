# syntax=docker/dockerfile:1.7
# ==============================================================================
# Profile A (Layer 4 ONLY): Hardware-Agnostic Thin vLLM Core Layer (~150-350 MB zstd)
# - Built ON TOP of any vendor JIT base (nvidia-amd64, nvidia-arm64/DGX Spark, amd-rocm, intel-xpu)
# - Installs vllm (--no-deps) + lean serving dependencies while excluding heavy unused bloat:
#   no Ray, no FlashInfer/CUTLASS multi-arch wheels, no Video/Audio codecs (PyNvVideoCodec,
#   torchaudio, torchcodec, opencv), no Numba/second LLVM, no OpenTelemetry bloat.
# - Updating vLLM or adding new open-source model definitions ONLY changes this thin top layer!
# ==============================================================================
ARG BASE_IMAGE=localhost:5001/ai/base-nvidia-jit:cu13-torch2.14
FROM ${BASE_IMAGE}

# Base packs default to non-root (65532:65532); elevate only for build-time pip install
USER root

ARG VLLM_VERSION=0.35.0
ARG RELEASE_TAG=v1

# Layer 4a: Core OpenAI server, Hugging Face model stack, and structured output engines
RUN uv pip install --python /opt/venv/bin/python \
      "transformers<5.26.0,>=5.16.1" \
      "huggingface_hub>=2.0.0" \
      "tokenizers>=0.23.3" \
      "safetensors>=0.6.2" \
      "sentencepiece" \
      "tiktoken>=0.6.0" \
      "fastapi<0.137.0,>=0.133.0" \
      "uvicorn[standard]" \
      "starlette>=1.0.1" \
      "aiohttp>=3.14.4" \
      "openai>=2.25.0" \
      "pydantic>=2.12.0" \
      "orjson>=3.11.6" \
      "prometheus_client>=0.18.0" \
      "prometheus-fastapi-instrumentator>=8.0.0" \
      "xgrammar==0.2.9" \
      "llguidance<1.8.0,>=1.7.0" \
      "outlines_core==0.2.14" \
      "lark==1.2.2" \
      "partial-json-parser" \
      "jsonschema>=4.23.0" \
      "pyzmq>=25.0.0" \
      "msgspec" \
      "einops" \
      "compressed-tensors==0.20.1" \
      "depyf==0.20.0" \
      "cloudpickle" \
      "psutil" \
      "blake3" \
      "py-cpuinfo" \
      "numpy" \
      "requests>=2.33.0" \
      "tqdm" \
      "cachetools" \
      "regex" \
      "protobuf>=5.29.6" \
      "pyyaml" \
      "six>=1.16.0" \
      "pillow>=13.0.0" \
      "cbor2" \
      "ijson" \
      "pybase64" \
      "setproctitle" \
      "python-json-logger" \
      "watchfiles" \
      "gguf" \
      "mistral_common>=1.13.0" \
      "oss-harmony>=0.0.11" \
      "model-hosting-container-standards<1.0.0,>=0.1.14" \
    && uv pip install --python /opt/venv/bin/python --no-deps "torchvision==0.29.2" "vllm==${VLLM_VERSION}" \
    && find /opt/venv -type d -name "__pycache__" -exec rm -rf {} + \
    && find /opt/venv -type d \( -name "test" -o -name "tests" \) -exec rm -rf {} + \
    && rm -rf /root/.cache /tmp/*

# Layer 4b: Air-gap release metadata (changes cleanly on config/patch bumps)
RUN printf 'VLLM_VERSION=%s\nRELEASE_TAG=%s\n' "${VLLM_VERSION}" "${RELEASE_TAG}" > /opt/venv/airgap-release.env

RUN mkdir -p /models /cache/vllm /cache/triton /cache/nv /cache/inductor \
    && chmod -R 0777 /cache

USER 65532:65532
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["curl", "-fsS", "http://127.0.0.1:8000/health"]
ENTRYPOINT ["vllm", "serve"]
CMD ["--help"]
