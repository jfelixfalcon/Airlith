# What Is vLLM? A Practical Guide, Architecture Breakdown & Air-Gap Reference

> **Purpose:** Establish a shared, ground-truth understanding of what **vLLM** is, what problems it solves, why its official container balloons to ~20–26 GB, how it is used in practice, and which of its capabilities you actually need before choosing an air-gapped deployment strategy.

---

## 1. What Is vLLM?

**vLLM** (Virtual Large Language Model) is an open-source, high-throughput, memory-efficient inference and serving engine for Large Language Models (LLMs) and Vision-Language Models (VLMs). Originally developed at UC Berkeley's Sky Computing Lab, it has become the de facto standard serving runtime for self-hosted open-weights models (Llama, Qwen, DeepSeek, Mistral, Gemma, etc.).

At its core, vLLM is **not a model** and **not a training framework**. It is a specialized **model server** that sits between your applications and your GPUs, turning raw model weights into a fast, production-grade HTTP API (typically OpenAI-compatible).

```mermaid
flowchart LR
    Apps["Client Apps / Agents / UIs<br/>(OpenAI SDK, curl, LangChain)"] -->|"HTTP / SSE<br/>/v1/chat/completions"| API["vLLM API Server<br/>(FastAPI / Tokenization)"]
    API --> Core["EngineCore<br/>(Unified Scheduler + KV Block Manager)"]
    Core --> GPU["GPU Workers<br/>(PagedAttention, CUDA Graphs, Quantized Kernels)"]
    Weights[("Model Weights<br/>Local Disk / PVC / Object Store")] -.->|"Loaded at startup"| GPU
```

### The Core Problems vLLM Solves

Serving LLMs naively (e.g., calling Hugging Face `transformers.generate()` inside FastAPI) fails quickly in production because LLM inference is **memory-bandwidth bound** and **KV-cache memory bound**:

1. **KV-Cache Memory Fragmentation -> Solved by PagedAttention**
   - During text generation, the model stores Key and Value tensors (the **KV cache**) for every token in every active prompt so it doesn't recompute them on every generated token.
   - Naive engines pre-allocate a contiguous block of GPU VRAM for each request's *maximum possible context length* (e.g., 32K tokens), wasting 60–80% of VRAM on unused space and fragmentation.
   - **PagedAttention** borrows virtual memory paging from operating systems: it splits the KV cache into small, fixed-size non-contiguous blocks and maps them via block tables. This cuts KV-cache waste to near zero (~4%) and lets multiple requests share prompt blocks via copy-on-write.

2. **Idle GPU Bubbles -> Solved by Continuous (Iteration-Level) Batching**
   - In static batching, if 8 requests enter a batch together and 7 finish in 50 tokens while 1 takes 2,000 tokens, 7 GPU slots sit idle waiting for the straggler.
   - vLLM schedules requests **per token iteration**: as soon as one request finishes, a waiting request slots in immediately on the very next forward pass.

3. **vLLM V1 Architecture (Modern Engine Core)**
   - **Process Isolation:** Decouples the HTTP frontend/tokenization from an isolated asynchronous `EngineCore` loop so CPU work completely overlaps with GPU execution.
   - **Unified Token-Budget Scheduler:** Treats prompt tokens (prefill) and generated tokens (decode) uniformly under a single per-step token budget, making **chunked prefill** native so long prompts don't stall interactive token streaming.
   - **Zero-Overhead Automatic Prefix Caching (APC):** Automatically caches and reuses KV blocks for shared prompt prefixes (system prompts, RAG context, multi-turn chat history, agentic tool definitions) with `<1%` overhead even at a 0% cache hit rate.
   - **Piecewise CUDA Graphs:** Captures GPU kernel sequences to eliminate Python/host launch overhead across dynamic batch shapes.

---

## 2. Why Do Teams Use vLLM? (Superpowers vs. Commodity Features)

When evaluating alternatives for an air-gapped environment, the single most important exercise is separating features that are **commodities** (available in tiny 300 MB–1.5 GB native engines) from features that are **genuinely unique to vLLM** (hard to replicate without PyTorch/CUDA bulk).

| Capability | Commodity or vLLM Superpower? | Available in Lightweight Alternatives? |
| :--- | :--- | :--- |
| **OpenAI-compatible REST API** (`/v1/chat/completions`, streaming) | Commodity | Yes (`llama.cpp`, `mistral.rs`, Ollama, MLC-LLM) |
| **Single-GPU & Basic Multi-GPU Inference** | Commodity | Yes (`llama.cpp`, `mistral.rs`) |
| **4-bit / 8-bit Quantization** (GGUF, AWQ, GPTQ) | Commodity | Yes (`llama.cpp` GGUF; `mistral.rs` ISQ/GGUF/AWQ) |
| **Structured Outputs (JSON Schema / Grammar) & Tool Calling** | Commodity | Yes (`llama.cpp` GBNF/JSON schema; `mistral.rs`) |
| **Prompt / Prefix Caching** | Mostly Commodity | Yes (`llama.cpp` slot caching, `mistral.rs` prefix cache; vLLM V1 excels at massive multi-tenant scale) |
| **Embeddings & Reranking** | Commodity (vLLM is often *overkill*) | Yes — Hugging Face TEI, `llama.cpp`, ONNX Runtime are smaller and often faster |
| **Extreme Multi-Tenant Throughput** (50–500+ concurrent streams) | **vLLM Superpower** | Partial (`mistral.rs` has PagedAttention; `llama.cpp` degrades above ~15–30 concurrent slots) |
| **Datacenter FP8 / FP4 / Marlin Kernels (H100 / B200 / L40S)** | **vLLM Superpower** | Limited outside vLLM / SGLang / TensorRT-LLM |
| **Multi-Node Tensor & Pipeline Parallelism** (e.g., 405B–671B MoE across nodes) | **vLLM Superpower** | Rarely supported cleanly in lightweight engines |
| **Multi-LoRA Dynamic Adapter Serving** (hundreds of adapters on 1 base model) | **vLLM Superpower** | Partial (`mistral.rs` supports LoRA; vLLM is most mature) |
| **Day-0 Hugging Face Model Support** (brand-new architectures/VLMs) | **vLLM Superpower** | Native C++/Rust engines sometimes lag days/weeks on brand-new architectures |
| **Speculative Decoding & Disaggregated Prefill/Decode** | **vLLM Superpower** | Basic draft-model speculative decoding exists in `llama.cpp`/`mistral.rs`; disaggregated serving is datacenter-tier |

> [!IMPORTANT]
> Many organizations deploy vLLM simply because "everyone uses vLLM" or because an upstream chart defaulted to it — even when their actual workload is 2–10 concurrent internal users running an 8B–70B model on 1–2 GPUs. Identifying which column above actually applies to you unlocks 10x–50x smaller air-gap artifacts.

---

## 3. Why Is the Official vLLM Container ~20–26 GB?

Containers were designed to package a single lightweight process and its minimal userland libraries (~50 MB–500 MB). The official `vllm/vllm-openai` image (~9–10 GB compressed download, **~20–26 GB uncompressed on disk**) breaks that paradigm because it bundles an entire multi-generation GPU development workstation and deep-learning ecosystem inside one image.

```mermaid
flowchart TD
    Total["vllm/vllm-openai (~20–26 GB uncompressed)"]
    Total --> PyTorch["PyTorch + C++ Extensions<br/>(~4–6 GB)"]
    Total --> CUDA["CUDA Runtime + Toolkit + cuDNN + NCCL + cuBLAS<br/>(~5–8 GB — often DUPLICATED!)"]
    Total --> Kernels["Custom GPU Kernels<br/>FlashAttention, FlashInfer, Triton/LLVM, CUTLASS, DeepGEMM<br/>(~3–5 GB)"]
    Total --> Fatbin["Multi-Arch Fatbinaries<br/>sm_70, sm_75, sm_80, sm_86, sm_89, sm_90, sm_100<br/>(70–85% dead code for any single fleet!)"]
    Total --> PyEco["Python Ecosystem & OS<br/>Ubuntu, Ray, Transformers, FastAPI, Vision/Audio libs<br/>(~2–4 GB)"]
```

### The 5 Root Causes of the 26 GB Footprint

1. **Multi-Architecture GPU Fatbinaries (Biggest Hidden Waste):**
   To make one public image work on every NVIDIA GPU ever sold (Volta V100 through Blackwell B200), PyTorch, cuBLAS, cuDNN, FlashAttention, FlashInfer, and vLLM's own C++/CUDA extensions compile separate machine code (SASS + PTX) for **6 to 8 GPU architectures** into every shared library. If your air-gapped enclave only runs A100 (`sm_80`) or L40S (`sm_89`), up to **80% of the compiled GPU code is dead weight**.
2. **Duplicate CUDA Libraries Inside the Same Image:**
   Official images often start from an `nvidia/cuda` base layer (populating `/usr/local/cuda/lib64`) AND install PyTorch/vLLM via `pip`, which pulls PyPI's `nvidia-cublas-cu12`, `nvidia-cudnn-cu12`, `nvidia-nccl-cu12`, `nvidia-cusolver-cu12`, `nvidia-cusparse-cu12`, etc. into `site-packages/nvidia/` — shipping **two overlapping copies** of multi-gigabyte CUDA libraries.
3. **Runtime Compilers & JIT Toolchains:**
   vLLM uses `torch.compile` (Inductor), Triton (which embeds a huge LLVM compiler stack), FlashInfer JIT, and sometimes `nvcc` / `gcc` / CUDA headers to compile kernels dynamically at runtime instead of ahead-of-time.
4. **Kitchen-Sink Python Dependencies:**
   Ray (for multi-node clusters you may not use), full Hugging Face `transformers`, audio/video/image decoders, multiple structured-output backends, telemetry stacks, and C/C++ build artifacts.
5. **Monolithic Delivery & Unpacking Penalty in Air-Gaps:**
   When exported via `docker save` (tarball) or pulled with gzip layers:
   - Updating a 5 MB Python patch in vLLM often forces re-transferring gigabytes if layers aren't cleanly stratified or content-addressed.
   - Single-threaded gzip decompression of a 26 GB image causes severe cold-start latency on air-gapped cluster nodes and burns `/var/lib/containerd` disk space.

---

## 4. Common Use Cases & Workload Profiles

| Use Case | Typical Traffic Profile | Key Engine Needs | Is vLLM Required? |
| :--- | :--- | :--- | :--- |
| **Enterprise Multi-Tenant Chat / API Gateway** | 50–500+ concurrent users, spiky traffic, strict TTFT/TPOT SLAs | PagedAttention, continuous batching, APC, FP8, Prometheus metrics | **Strongly Recommended** (or SGLang / TRT-LLM) |
| **Internal Air-Gapped RAG / Document Q&A** | 5–25 concurrent users, long shared prompts, medium output | OpenAI API, long context, prefix caching, structured JSON | **Optional** (`mistral.rs` or `llama.cpp` often suffices) |
| **Agentic / Tool-Calling Workflows** | Repeated long system + tool schemas, multi-step loops | Fast prefix caching, reliable function calling, JSON schema | **Helpful** (APC shines here; `llama.cpp`/`mistral.rs` also work well at moderate concurrency) |
| **Offline Batch Extraction / Classification** | High-volume asynchronous queue, latency-insensitive | High total tokens/sec, guided JSON decoding | **Strong Fit** (high batch efficiency), or batched native engine |
| **IDE Code Completion / Internal Copilot** | Low-latency single-user / small-team requests, Fill-in-the-Middle (FIM) | Ultra-low TTFT, small/medium coding models (7B–32B) | **Often Overkill** (`llama.cpp` / `mistral.rs` excel here) |
| **Multi-LoRA Fine-Tuned Serving** | Many team/task adapters sharing one base 8B–70B model | Dynamic per-request LoRA routing | **Strongly Recommended** |
| **Embeddings & Reranking** | High-QPS short texts for vector search | Low latency, small footprint | **No** — use Hugging Face TEI, `llama.cpp`, or ONNX Runtime |

---

## 5. Practical How-Tos

### How-To 1: Running vLLM with an OpenAI-Compatible API (Online / Standard)

> **Never bake model weights into container images.** Always store weights on a host path, PVC, or internal artifact store and mount them read-only at runtime.

```bash
docker run --rm --gpus all \
  --ipc=host \
  -p 8000:8000 \
  -v /data/models:/models:ro \
  vllm/vllm-openai:latest \
  --model /models/Qwen2.5-7B-Instruct \
  --served-model-name qwen2.5-7b \
  --host 0.0.0.0 \
  --port 8000 \
  --gpu-memory-utilization 0.90 \
  --max-model-len 16384 \
  --enable-prefix-caching
```

Key flags to understand:
- `--ipc=host` (or `--shm-size=8g`): Required for PyTorch / NCCL shared-memory tensor communication (especially with multi-GPU tensor parallelism).
- `--gpu-memory-utilization 0.90`: Fraction of GPU VRAM vLLM reserves for weights + KV cache pool.
- `--max-model-len`: Caps max sequence length (directly controls KV cache budget and concurrency).
- `--tensor-parallel-size N`: Shards a large model across `N` GPUs on the same host (e.g., `2`, `4`, `8`).
- `--enforce-eager`: Disables CUDA graph capture / `torch.compile` (faster startup, lower memory overhead, avoids JIT compiler requirements in stripped containers, small throughput tradeoff).

---

### How-To 2: Running vLLM Fully Offline (Air-Gap Mode)

By default, Hugging Face libraries and vLLM may attempt outbound DNS/HTTP calls (checking model hub revisions, downloading tokenizers/chat templates, or sending anonymous usage stats). Lock all of those down explicitly:

```bash
docker run --rm --gpus all \
  --network none \
  --ipc=host \
  -v /airgap/models:/models:ro \
  -v /airgap/cache:/tmp/cache \
  -e HF_HUB_OFFLINE=1 \
  -e TRANSFORMERS_OFFLINE=1 \
  -e VLLM_NO_USAGE_STATS=1 \
  -e DO_NOT_TRACK=1 \
  -e VLLM_CACHE_ROOT=/tmp/cache/vllm \
  -e TRITON_CACHE_DIR=/tmp/cache/triton \
  -e TORCHINDUCTOR_CACHE_DIR=/tmp/cache/inductor \
  vllm/vllm-openai:latest \
  --model /models/Meta-Llama-3.1-8B-Instruct \
  --tokenizer /models/Meta-Llama-3.1-8B-Instruct \
  --trust-remote-code \
  --download-dir /models
```

**Air-Gap Checklist for Model Artifacts:**
- Ensure the local model directory contains **all** required files: `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `*.safetensors`, and `model.safetensors.index.json` (plus any custom `.py` modeling files if `--trust-remote-code` is needed).
- If using `tiktoken`-based models, pre-bundle the `.tiktoken` vocabulary files locally and point `TIKTOKEN_CACHE_DIR` to them — otherwise startup will hang trying to fetch vocabulary encodings from the internet!
- Pre-populate or persist `VLLM_CACHE_ROOT` / `TRITON_CACHE_DIR` on a writable volume so restarts skip recompilation.

---

### How-To 3: Querying vLLM (OpenAI-Compatible Client & Structured Output)

Because vLLM exposes the OpenAI API spec, **any client code you write works identically across vLLM, `llama-server`, `mistral.rs`, SGLang, or Ollama** — meaning you can swap the backend inference engine later without rewriting your applications!

#### With `curl`
```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen2.5-7b",
    "messages": [
      {"role": "system", "content": "You are a concise engineering assistant."},
      {"role": "user", "content": "Explain PagedAttention in two sentences."}
    ],
    "temperature": 0.2,
    "max_tokens": 128
  }'
```

#### With Python (`openai` SDK) + Structured JSON Output
```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="not-needed-locally",
)

resp = client.chat.completions.create(
    model="qwen2.5-7b",
    messages=[{"role": "user", "content": "Extract host and port from: connect to db01 on 5432"}],
    response_format={
        "type": "json_schema",
        "json_schema": {
            "name": "endpoint",
            "schema": {
                "type": "object",
                "properties": {
                    "host": {"type": "string"},
                    "port": {"type": "integer"},
                },
                "required": ["host", "port"],
            },
        },
    },
)
print(resp.choices[0].message.content)
```

---

### How-To 4: Sizing GPU VRAM & KV Cache

A quick rule of thumb for estimating VRAM before picking a model or engine:

$$\text{Total VRAM} \approx \text{Model Weights} + \text{KV Cache} + \text{Activations \& Runtime Overhead (~1.5–3 GB)}$$

$$\text{Model Weights (GB)} \approx \text{Parameters (Billions)} \times \frac{\text{Bits per Weight}}{8}$$

| Model Size | FP16 / BF16 (16-bit) | FP8 / INT8 (8-bit) | AWQ / GPTQ / Q4_K_M (4-bit) | Typical GPU Hardware (with KV headroom) |
| :--- | :--- | :--- | :--- | :--- |
| **8B** | ~16 GB | ~8 GB | ~5 GB | 1× L4 / T4 / RTX 4090 (24 GB) |
| **14B** | ~28 GB | ~14 GB | ~9 GB | 1× L4 / A10G (quantized) or 1× L40S (48 GB) |
| **32B** | ~64 GB | ~32 GB | ~19 GB | 1× L40S (48 GB, quantized) or 1× A100/H100 (80 GB) |
| **70B** | ~140 GB | ~70 GB | ~40 GB | 2× L40S (48 GB, quantized) or 2× H100 (80 GB, FP8) |

*(Note: Remember that KV cache grows linearly with `batch_size × sequence_length`. Models with Grouped-Query Attention (GQA) or Multi-Head Latent Attention (MLA) use dramatically less KV cache than older Multi-Head Attention models.)*

---

### How-To 5: Auditing Where Your 26 GB Actually Goes

Before optimizing or replacing the container, inspect the exact breakdown of the image you currently transfer:

```bash
# 1. Inspect uncompressed layer sizes
docker history --human --no-trunc vllm/vllm-openai:latest

# 2. Check compressed vs. uncompressed sizes
docker images vllm/vllm-openai:latest

# 3. Inspect top disk consumers inside the container
docker run --rm --entrypoint bash vllm/vllm-openai:latest -c '
  du -sh /usr/local/cuda* /usr/local/lib/python*/dist-packages/torch \
         /usr/local/lib/python*/dist-packages/nvidia \
         /usr/local/lib/python*/dist-packages/vllm \
         /usr/local/lib/python*/dist-packages/triton \
         /usr/local/lib/python*/dist-packages/ray 2>/dev/null | sort -hr
'

# 4. (Optional) Interactive layer explorer
dive vllm/vllm-openai:latest
```

---

### How-To 6: Benchmarking Your Actual Concurrency (Before Choosing an Engine)

Never guess whether you need vLLM's throughput — measure **Time to First Token (TTFT)**, **Time Per Output Token (TPOT)**, and **total output tokens/sec** at *your real concurrency*:

```bash
# Run against ANY OpenAI-compatible server (vLLM, llama-server, mistral.rs)
vllm bench serve \
  --backend openai-chat \
  --base-url http://localhost:8000 \
  --endpoint /v1/chat/completions \
  --model qwen2.5-7b \
  --dataset-name random \
  --random-input-len 1024 \
  --random-output-len 256 \
  --max-concurrency 10 \
  --num-prompts 100
```

Run the exact same benchmark script against candidate lightweight engines (`llama-server`, `mistral.rs`, or a slimmed vLLM build) to compare apples-to-apples latency, throughput, memory usage, and container footprint.

---

## 6. Pre-Planning Requirements Checklist

Answer these questions before locking in an implementation architecture (see companion brainstorm: [airgap-alternatives-brainstorm.md](airgap-alternatives-brainstorm.md)):

1. **Hardware inside the air-gap:** Exact GPU model(s) (e.g., A100, H100, L40S, L4, T4, RTX, AMD ROCm, CPU-only), GPU count per node, and host NVIDIA driver / CUDA version.
2. **Models & Formats:** Which models (parameter sizes, dense vs. MoE, text-only vs. vision/multimodal, embeddings) and are GGUF / quantized weights acceptable, or do you require Safetensors / FP8 / exact Hugging Face parity?
3. **Concurrency & SLA:** Peak simultaneous requests (e.g., 1–5, 10–30, 100+), typical prompt length, and target latency.
4. **API & Features Required:** Chat completions, embeddings, tool calling, JSON structured output, Multi-LoRA, prefix caching, Prometheus metrics?
5. **Runtime Environment:** Kubernetes, Docker/Podman Compose, bare-metal Linux, or HPC (Apptainer/Slurm)? Can we manage shared host/PVC layers or a local OCI registry (Harbor/Nexus/Zot)?
6. **Air-Gap Transfer Constraints:** Transfer medium (USB/optical/data diode/hard drive), hard file-size limit per transfer, update cadence, and security/signing/CVE-scanning policies.
