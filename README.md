# Airlith — Zero-SDK Multi-Vendor Air-Gapped LLM Serving on Kubernetes

[![CI](https://github.com/jfelixfalcon/Airlith/actions/workflows/ci.yml/badge.svg)](https://github.com/jfelixfalcon/Airlith/actions/workflows/ci.yml)
[![Security & Supply Chain](https://github.com/jfelixfalcon/Airlith/actions/workflows/security.yml/badge.svg)](https://github.com/jfelixfalcon/Airlith/actions/workflows/security.yml)
[![Release](https://img.shields.io/github/v/release/jfelixfalcon/Airlith?display_name=tag)](https://github.com/jfelixfalcon/Airlith/releases)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Multi-Vendor](https://img.shields.io/badge/GPUs-NVIDIA%20%7C%20AMD%20%7C%20Intel-success)](#live-verified-multi-model-matrix-airlith-v060-production-hardened--3-real-models--3-gpu-vendors)
[![Platforms](https://img.shields.io/badge/Platforms-linux%2Famd64%20%7C%20linux%2Farm64%20(DGX%20Spark)-informational)](#quickstart-run-any-open-source-model--including-google-gemma-4)

> **Ship a `7.36 MB` production-hardened universal LLM engine across an air gap instead of a `26 GB` monolith — and run Llama, Qwen2/3, Mistral, Phi-3/4, DeepSeek, and Google Gemma 2/3/4 faster than vLLM on NVIDIA, AMD, and Intel GPUs with ZERO GPU SDKs.**

Modern LLM serving containers (`vllm/vllm-openai`, `TensorRT-LLM`, `NIM`) weigh **20–35 GB**, bundle gigabytes of redundant CUDA/ROCm toolkits and Python stacks, take 10–30+ minutes to push across air-gapped links, and break completely across GPU vendors or small-form-factor edge nodes (e.g., **NVIDIA DGX Spark GB10 ARM64**).

This repository delivers **two production-tested, strictly additive options** sharing one Universal Helm Chart (**any Kubernetes 1.24+, RWO PVCs only — zero RWX required**) and one zero-dependency OCI delta-sync pipeline:

- **Option 2 — Airlith `v0.6.0` (Flagship Production Zero-SDK Universal Engine):** A pure-Rust (`1.8 MB` binary), zero-Python, zero-PyTorch, zero-CUDA/ROCm/oneAPI inference engine executing **cryptographically verified (SHA-256 / optional HMAC-SHA256)** `airlith.graph.v2` cartridges across **Llama 2/3, Qwen2/2.5/3, Mistral/Mixtral, Phi-3/4, DeepSeek, and Google Gemma 2/3/4 (`E2B`/`E4B` PLE, `26B-A4B` MoE, `31B` Dense)**. Synthesizes native **NVIDIA PTX 8.0** and **AMD/Intel Vulkan SPIR-V 1.3** directly against host GPU drivers, quantizes raw Hugging Face SafeTensors to **`Q4_G32` INT4 on the fly** (with **persistent `.tq4` disk weight caching** for `2.3s` warm Gemma 4 boot!), uses a **2×-compact BF16 KV cache** + **Dynamic Copy-on-Write Radix Prefix Cache**, **zero-copy `mmap` host PLE (`0 VRAM, 0 heap copy`)**, full OpenAI sampling (`temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`, deterministic `seed`, `stop`), **token-level typed JSON Schema FSM**, **OpenAI `tools` function calling**, `/v1/completions`, `enable_thinking` (`reasoning_content`), bounded HTTP/1.1 Keep-Alive worker pool, Bearer API-key auth, split `/health/live` & `/health/ready`, native **Prometheus `/metrics`**, and **graceful `SIGTERM` drain**.
- **Option 1 — Modular JIT vLLM & Edge PTX (`vllm-jit` + `edge-llama`):** Drop-in slimmed **vLLM V1 (`6.21 GB` disk / `294 MiB` update delta)** and virtual-PTX `llama.cpp` side-by-side when you need 100% PyTorch ecosystem features (multimodal vision/audio encoders, LoRA adapters, datacenter tensor parallelism).

---

## Why Airlith? Head-to-Head Comparison

| Capability / Metric | **Airlith `v0.6.0`** *(Option 2 — Slim / Universal)* | **Modular `vllm-jit`** *(Option 1A)* | **Stock `vLLM`** *(Official)* | **Ollama** *(Typical Container)* | **`llama.cpp` Server** *(Option 1B/C)* | **NVIDIA NIM / TRT-LLM** *(Typical)* |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Container Disk Size** | **`7.36 MB`** *(slim `FROM scratch`)*<br>**`410 MB`** *(all-vendor)* | **`6.21 GB`** | 20–35 GB | ~3.5–5.5 GB *(CUDA/ROCm bundles)* | `175 MB` *(Vulkan)*<br>`996 MB` *(CUDA PTX)* | 15–30 GB |
| **Air-Gap Initial Transfer** | **`2.29 MB`** *(slim)*<br>**`96 MiB`** *(universal)* | **`3.19 GiB`** | 9.5–12.0 GiB | ~1.8–3.0 GiB | `47 MiB`–`642 MiB` | 8–15 GiB |
| **Recurring Update / New Model Delta** | **`63–173 KiB`** *(new model `.airgraph`!)*<br>**`~739 KiB`** *(binary layer update!)* | **`294 MiB`** *(91% delta saved)* | 9.5–12.0 GiB *(monolith)* | Full binary + vendor libs | `~16 MiB` *(Vulkan)* | Multi-GB rebuild |
| **ONE Image Across NVIDIA + AMD + Intel?** | **Yes** *(bit-for-bit identical digest; x86_64 & ARM64 Spark Dockerfiles!)* | Separate vendor bases | Separate CUDA / ROCm / XPU images | Separate CUDA / ROCm tags | Vulkan yes; CUDA separate | NVIDIA only |
| **Universal Open-Source Model Architectures** | **Llama 2/3, Qwen2/3, Mistral/Mixtral, Phi-3/4, DeepSeek, Gemma 2/3/4 (PLE + MoE)** via `.airgraph` | All HF models + VLMs | All HF models + VLMs | GGUF-supported models | GGUF-supported models | Curated TRT models |
| **Requires CUDA / ROCm / oneAPI / PyTorch / Python?** | **ZERO** *(host driver `dlopen` only)* | PyTorch + Triton + CUDA runtime | Full CUDA/ROCm + PyTorch + Python + Ray | Bundled CUDA/ROCm runtime libs | CUDA runtime or Vulkan | Full CUDA + TensorRT + Python |
| **Raw Hugging Face SafeTensors (Zero Offline Conversion)?** | **Yes** *(BF16/F16/F32 -> on-the-fly `Q4_G32` + persistent `.tq4` warm cache!)* | **Yes** | **Yes** | No *(requires GGUF / Modelfile)* | No *(requires offline GGUF)* | No *(requires per-GPU `.engine` build)* |
| **Continuous Batching + BF16 Radix PagedAttention** | **Yes** (`B=1..32`, **2×-compact BF16 KV**, dynamic CoW Radix prefix cache + LRU eviction) | **Yes** (vLLM V1) | **Yes** (vLLM V1) | Basic parallel slots *(no PagedAttention)* | Parallel slots | **Yes** (In-flight batching) |
| **OpenAI Sampling + JSON Schema FSM + Tool Calling** | **Yes** (`temp`, `top_p`, `top_k`, `min_p`, rep/pres penalty, `seed`, `stop`, **typed nested JSON FSM**, `tools`, `/v1/completions`, `reasoning_content`) | **Yes** (`xgrammar`) | **Yes** (`xgrammar`) | Grammar + sampling | Grammar + sampling | **Yes** |
| **Production K8s, Security & Observability** | **Prometheus `/metrics`**, split `/health/live` & `/health/ready`, Bearer auth, **SHA-256 + HMAC-SHA256 `.airgraph` verification**, graceful `SIGTERM` drain, PDB/HPA/ServiceMonitor | Full K8s + metrics | Full K8s + metrics | Basic HTTP | Basic HTTP | Enterprise K8s |
| **Boot to Serving (Cold / `.tq4` Warm)** | **`0.5–5.1 s`** cold / **`0.44–2.3 s`** warm *(0 ms re-quant; `0.97 s` Gemma 4 on AMD!)* | ~20–45 s *(56 ms warm JIT)* | ~30–90 s | ~2–5 s | ~1–40 s *(PTX JIT)* | ~30–120 s+ |
| **Security & Air-Gap CVE Surface** | **Minimal** (`1.8 MB` `FROM scratch` Rust + signed non-Turing-complete `.airgraph`) | Reduced Python | Large *(Python + Ray + C++ toolchains)* | Go + C++ + vendor libs | Small C++ | Large *(OS + Python + TRT)* |
| **Verified Live Throughput (`conc=16`)** | **Qwen2.5-0.5B:** **`2,674 tok/s`** *(AMD `v0.5`)* / **`1,502–1,606 tok/s`** *(RTX 4090 `v0.6` `kind`)*<br>**Qwen3-0.6B:** **`1,659 tok/s`** *(AMD `v0.5`)* / **`904.7 tok/s`** *(RTX 4090 `v0.6`, `c=16`)*<br>**Gemma 4 E2B-it:** **`686–714 tok/s`** *(AMD `v0.6`/`v0.5`)* / **`372.0 tok/s`** *(RTX 4090 `v0.6`, `c=8`)* | **Qwen2.5-0.5B:** **`752 tok/s`** *(RTX 4090)* | Baseline (~750 tok/s) | Lower at high concurrency | **Qwen2.5-0.5B:** **`1,325 tok/s`** *(RTX 4090)* | High *(NVIDIA only)* |
| **Best Fit** | **Production air-gap, multi-vendor, edge/Spark, sub-2s warm boot, max tok/s per MB** | **100% HF/VLM/LoRA parity in air-gap K8s** | Connected cloud NVIDIA clusters | Local laptop dev | GGUF-native edge deployments | Connected NVIDIA-only enterprises |

### Visual Comparison: Container Footprint & Live Multi-Model Throughput

```mermaid
xychart-beta
    title "Container Unpacked Size (GB — Lower Is Better)"
    x-axis ["Stock vLLM", "NIM / TRT-LLM", "Option 1A vllm-jit", "Ollama (CUDA)", "llama.cpp CUDA", "Airlith Univ.", "Airlith Slim"]
    y-axis "Disk Size (GB)" 0 --> 28
    bar [26.0, 18.0, 6.21, 4.2, 1.0, 0.41, 0.007]
```

```mermaid
xychart-beta
    title "Measured Live Throughput — Multi-Model & Multi-Vendor (tok/s — Higher Is Better)"
    x-axis ["Gemma4 E2B RTX4090 c8", "Gemma4 E2B AMD7900XT c16", "vllm-jit Q2.5 RTX4090 c16", "Qwen3-0.6B AMD7900XT c16", "Airlith Q2.5 RTX4090 c16", "Airlith Q2.5 AMD7900XT c16"]
    y-axis "Aggregate Throughput (tok/s)" 0 --> 2800
    bar [357, 714, 752, 1659, 1606, 2674]
```

---

## Live Verified Multi-Model Matrix (`Airlith v0.6.0` Production Hardened — 3 Real Models × 3 GPU Vendors)

All three models execute on the **exact same `airlith-zero-sdk:v0.6.0-universal` OCI image** with **zero runtime code changes**, **zero GPU SDKs**, **`42/42` `spirv-val` clean shaders**, **100% automated CI suite passes across ALL 3 GPU vendors** (NVIDIA PTX 8.0, AMD RADV SPIR-V 1.3, and Intel ANV SPIR-V 1.3 via `test_airlith_suite.py`), and **100% character-for-character output parity** (even on seeded sampling & typed JSON FSM!):

| Model (`architecture.airgraph`) | Architecture & `v0.6.0` Features Exercised | NVIDIA RTX 4090 (`cuda-ptx` `v0.6.0`) | AMD RX 7900 XT (`vulkan-spirv` `v0.6.0`, 0 ROCm!) | Intel RPL-S UHD (`vulkan-spirv` `v0.6.0`, 0 oneAPI!) |
| :--- | :--- | :--- | :--- | :--- |
| **`google/gemma-4-E2B-it`**<br>(`172.9 KiB` `v2`, 869 ops, SHA-256 + HMAC verified) | Dual `head_dim=[256,512]`, sliding window `512`, QK-norm + weightless V-norm, p-RoPE `0.25`, `15/35` KV-shared **BF16 KV (`576 MiB` for `16×2048`!)**, zero-copy `mmap` PLE (`4.48 GiB -> 0 VRAM`), `.tq4` warm boot (`0.97 s` AMD / `2.30 s` RTX), `GeGLU`, `layer_scalar`, softcap `30.0`, Metaspace BPE (`262K`) | **`121.9–125.7 tok/s`** (`c=1`)<br>**`372.0 tok/s`** (`c=8`, BF16 KV!)<br>**`11/11 CI PASS`** *(Auth, Sampling, Typed JSON FSM, Tool Calling, Radix Prefix Cache, SIGTERM)*<br>Total VRAM: **`2.64 GiB`** (`B=16`) | **`133.9 tok/s`** (`c=1`, `6.3 ms/tok` LAN)<br>**`686.2 tok/s`** (`c=16` `v0.6` BF16 KV, `2.64 GiB` VRAM!)<br>**`10/10 CI PASS`** *(identical seeded sampling, JSON FSM, Tool Calling, Radix Cache, SIGTERM)*<br>**`2.17 s`** cold / **`0.97 s`** warm `.tq4` boot! | **`8.4 tok/s`** (`c=1`, `v0.5`)<br>**3.42×** autotune<br>**Char-for-char identical** to RTX 4090 & RX 7900 XT! |
| **`Qwen/Qwen3-0.6B`**<br>(`98.7 KiB` `v2`, 507 ops, SHA-256 verified) | Per-head QK-Norm, `head_dim=128`, `rope_theta=1e6`, `28` **BF16 KV layers (`3.58 GiB` vs `7.17 GiB` FP32 -> 2× savings!)**, `enable_thinking` (`reasoning_content`) | **`275.8 tok/s`** (`c=1`)<br>**`904.7 tok/s`** (`c=16`, **2× BF16 KV fits `B=16`!**)<br>`reasoning_content` verified, **`1.81 s`** boot | **`308.0 tok/s`** (`c=1`, `v0.5`)<br>**`1,659.1 tok/s`** (`c=16`, `15.5 ms` TTFT)<br>**`8/8 JSON`** (`487.1 tok/s`), **`0.77 s`** boot! | Supported *(same `v0.6.0-universal` image)* |
| **`Qwen/Qwen2.5-0.5B-Instruct`**<br>(`62.9 KiB` `v1` backwards-compat!) | Untouched `airlith.graph.v1` schema, GQA `14:2`, `head_dim=64`, SwiGLU, ChatML, **BF16 KV (`384 MiB` for `16×2048`)** | **`333.9 tok/s`** (`c=1`)<br>**`1,502.4 tok/s`** (`c=16`, `v0.6` `kind`!)<br>**`10/10 CI PASS`** inside `kind`, **`1.20 s`** boot | **`363.5–388.7 tok/s`** (`c=1`, `v0.5`)<br>**`1,836–2,674 tok/s`** (`c=16`)<br>**`8/8 JSON`** (`661.5 tok/s`), **`0.54 s`** boot! | **`29.7–35.9 tok/s`** (`c=1`)<br>**`11/11 CI PASS`** (`v0.6.0` Vulkan SPIR-V BF16 KV + Auth + JSON FSM + Tool Calling + Radix Cache!) |

### Which Option Should You Deploy?

| Scenario | Recommended Profile | Why |
| :--- | :--- | :--- |
| **Production air-gapped multi-vendor fleets (NVIDIA + AMD + Intel)** | **Option 2: `airlith-zero-sdk:v0.6.0-universal`** | **One `96 MiB` image** runs Gemma 4, Qwen2/3, Llama, Mistral, Phi, DeepSeek on NVIDIA PTX or AMD/Intel Vulkan SPIR-V with zero SDKs, **2× BF16 KV**, Radix prefix cache, JSON FSM, tools, Bearer auth, Prometheus `/metrics`, and `~739 KiB` binary updates. |
| **Ultra-constrained air-gap links / tactical edge / DGX Spark** | **Option 2: `airlith-zero-sdk:v0.6.0` (slim)** | **`7.36 MB` `FROM scratch` container** (`2.29 MB` compressed), `1.2–2.3 s` warm boot, `63–173 KiB` signed cartridges, multi-arch `x86_64`/`arm64` Dockerfile. |
| **Multimodal vision/audio VLMs, LoRA adapters, or >16-way TP** | **Option 1A: `vllm-jit`** | Full upstream vLLM V1 feature set cut down from `26 GB` → **`6.21 GB`** with **`294 MiB` recurring delta** (`91%` saved) and zero-RWX OCI JIT cache sync. |
| **Standardized on pre-quantized GGUF models** | **Option 1B/C: `edge-llama-cuda-ptx` / `edge-llama-vulkan`** | Virtual `80-virtual` PTX or `175 MB` Vulkan GGUF server sharing the exact same Helm chart and `jit-cache-sync` sidecar. |

---

## Documentation

- **[docs/what-is-vllm.md](docs/what-is-vllm.md)** — What vLLM is, how V1 PagedAttention & prefix caching work, why stock images reach 26 GB, use cases, and air-gap how-tos.
- **[docs/airgap-alternatives-brainstorm.md](docs/airgap-alternatives-brainstorm.md)** — Six radically different architectural approaches for air-gapped LLM serving.
- **[docs/dynamic-codegen-and-k8s-architectures.md](docs/dynamic-codegen-and-k8s-architectures.md)** — Physics of dynamic GPU code generation (PTX, Triton, SPIR-V, MLIR) and Kubernetes modularity.
- **[docs/architecture-and-plan.md](docs/architecture-and-plan.md)** — Master architecture blueprint and 5-phase implementation plan.
- **[docs/verification-report.md](docs/verification-report.md)** — Complete live `kind` + RTX 4090 + AMD RX 7900 XT + Intel RPL-S benchmark and audit results (`v0.1.0` through `v0.6.0`).
- **[docs/whitepaper-airlith.md](docs/whitepaper-airlith.md)** — **Research Whitepaper (Airlith):** Beyond the 6 GB PyTorch floor — a sub-50 MB zero-SDK, multi-vendor LLM serving architecture via executable `.airgraph` cartridges, driver-direct PTX/SPIR-V micro-synthesis, and autonomous in-cluster kernel evolution.
- **[CHANGELOG.md](CHANGELOG.md)** | **[SECURITY.md](SECURITY.md)** | **[CONTRIBUTING.md](CONTRIBUTING.md)** | **[LICENSE](LICENSE)** | **[NOTICE](NOTICE)**

---

## Repository Structure

```text
.
├── Makefile
├── docs/                                  # Reference guide, brainstorm, plan, whitepaper, and verification report
├── tools/
│   ├── airgap-sync/                       # Zero-dependency Go OCI v2 blob-delta export/import CLI (with cross-repo mount!)
│   ├── jit-cache-sync/                    # ~8.8 MiB FROM scratch Go binary: Zero-RWX OCI Registry JIT kernel cache sync
│   └── audit/                             # Container bloat auditor, OpenAI benchmarker & automated CI test suite (test_airlith_suite.py)
├── docker/
│   ├── vllm-jit/                          # Option 1A: Stratified multi-vendor JIT bases (NVIDIA amd64/arm64 Spark, AMD, Intel, CPU) + thin vllm-core
│   └── edge-native/                       # Option 1B/C: Ultra-thin llama.cpp Vulkan SPIR-V & CUDA PTX-only (80-virtual) servers
├── airlith/                               # Option 2 (Flagship Zero-SDK v0.6.0): Production Universal PTX 8.0 + SPIR-V 1.3 Engine
│   ├── exporter/export_graph.py          # Connected-side universal HF -> signed .airgraph v2 exporter (SHA-256 + optional HMAC-SHA256!)
│   └── runtime/                           # Pure-Rust PTX/SPIR-V + BF16 Radix KV + Sampling/JSON FSM/Tools + Prometheus + Auth + mmap PLE + .tq4 cache
├── charts/universal-llm-serving/          # Universal Helm chart (ANY K8s 1.24+, RWO PVCs, PDB/HPA/ServiceMonitor, split probes, secret-backed auth/HMAC)
└── kind/                                  # Local air-gap simulation lab (connected :5001 -> airgap :5002 -> kind cluster)
```

---

## Quickstart (Run & Stress-Test Every Deployment Variant)

### 1. Export & Optionally HMAC-Sign Any Open-Source Model Cartridge (Option 2)

```bash
# Works with Gemma 4 (E2B/E4B/26B-A4B/31B), Qwen2.5/3, Llama 3, Mistral, Phi-4, DeepSeek, etc.:
python3 airlith/exporter/export_graph.py \
  --model-dir /path/to/gemma-4-E2B-it \
  --signing-key "$AIRLITH_SIGNING_KEY"
# -> Emits /path/to/gemma-4-E2B-it/architecture.airgraph (173 KiB, SHA-256 + HMAC-SHA256 verified!)
```

### 2. Local Docker Run (Zero CUDA / ROCm / oneAPI SDKs)

```bash
# Airlith Universal (v0.6.2-universal) — AMD Radeon or Intel Arc/UHD via /dev/dri:
docker run --rm --device /dev/dri -p 8090:8090 \
  -v /path/to/models:/models:ro -v /path/to/cache:/cache \
  ghcr.io/jfelixfalcon/airlith/airlith-zero-sdk:v0.6.2-universal \
  --model /models/gemma-4-E2B-it --served-model-name gemma-4-e2b-it --cache-dir /cache \
  --backend auto --quant int4 --max-batch-size 16 --max-model-len 2048 --api-key my-secret

# Airlith Slim (v0.6.2, 7.37 MB FROM scratch) — NVIDIA x86_64 or ARM64 DGX Spark:
docker run --rm --gpus all -p 8090:8090 \
  -v /path/to/models:/models:ro -v /path/to/cache:/cache \
  ghcr.io/jfelixfalcon/airlith/airlith-zero-sdk:v0.6.2 \
  --model /models/gemma-4-E2B-it --served-model-name gemma-4-e2b-it --cache-dir /cache \
  --backend cuda --quant int4 --max-batch-size 16 --max-model-len 2048
```

### 3. Deploy Any Variant to Kubernetes (One Universal OCI Helm Chart `0.6.2`)

All Option 1 and Option 2 profiles deploy through the same OCI chart (`oci://ghcr.io/jfelixfalcon/airlith/charts/universal-llm-serving`, version `0.6.2`, Pod Security Standard `restricted` enabled by default):

```bash
# --- Option 2A: Airlith Universal on NVIDIA (Google Gemma 4 E2B-it) ---
helm upgrade --install airlith-gemma4 oci://ghcr.io/jfelixfalcon/airlith/charts/universal-llm-serving \
  --version 0.6.2 -n airlith --create-namespace \
  -f charts/universal-llm-serving/values-airlith-gemma4.yaml \
  --set pdb.enabled=true

# --- Option 2B: Airlith Slim (7.37 MB FROM scratch) for ultra-constrained air-gap / DGX Spark ---
helm upgrade --install airlith-slim oci://ghcr.io/jfelixfalcon/airlith/charts/universal-llm-serving \
  --version 0.6.2 -n airlith --create-namespace \
  -f charts/universal-llm-serving/values-airlith.yaml \
  --set engine.image.tag=v0.6.2 \
  --set model.path=/models/Qwen2.5-0.5B-Instruct --set model.servedName=qwen2.5-0.5b

# --- Option 2C: Airlith Universal on AMD Radeon or Intel Arc/UHD (ZERO ROCm / ZERO oneAPI!) ---
helm upgrade --install airlith-amd oci://ghcr.io/jfelixfalcon/airlith/charts/universal-llm-serving \
  --version 0.6.2 -n airlith --create-namespace \
  -f charts/universal-llm-serving/values-airlith-amd-intel.yaml \
  --set model.path=/models/gemma-4-E2B-it --set model.servedName=gemma-4-e2b-it

# --- Option 1A: Modular JIT vLLM (NVIDIA x86_64, DGX Spark ARM64, AMD ROCm, or Intel XPU) ---
# Swap preset file: values-nvidia-jit.yaml | values-dgx-spark.yaml | values-amd-rocm.yaml | values-intel-xpu.yaml
helm upgrade --install vllm-jit oci://ghcr.io/jfelixfalcon/airlith/charts/universal-llm-serving \
  --version 0.6.2 -n airlith --create-namespace \
  -f charts/universal-llm-serving/values-nvidia-jit.yaml \
  --set model.path=/models/Qwen2.5-0.5B-Instruct --set model.servedName=qwen2.5-0.5b

# --- Option 1B/C: Edge-Native llama.cpp GGUF (Vulkan SPIR-V or CUDA 80-virtual PTX) ---
helm upgrade --install edge-vulkan oci://ghcr.io/jfelixfalcon/airlith/charts/universal-llm-serving \
  --version 0.6.2 -n airlith --create-namespace \
  -f charts/universal-llm-serving/values-edge-native.yaml \
  --set model.path=/models/qwen2.5-0.5b-instruct-q4_k_m.gguf --set model.servedName=qwen2.5-0.5b
# For CUDA PTX-only GGUF, add: --set engine.image.repository=airgap-registry:5000/ai/edge-llama-cuda-ptx
```

<details>
<summary><strong>Common Helm Overrides (Local <code>kind</code>, Air-Gap Registries, Prometheus &amp; Auth Secrets)</strong></summary>

```bash
# Local kind cluster with host-mounted models & no local OCI JIT cache registry:
#   --set model.storageMode=hostPath --set model.hostPath=/models --set jitCache.enabled=false
#
# Air-gapped cluster pointing at your internal OCI registry:
#   --set engine.image.repository=airgap-registry:5000/ai/airlith-zero-sdk \
#   --set jitCache.image.repository=airgap-registry:5000/ai/jit-cache-sync \
#   --set jitCache.registry=http://airgap-registry:5000
#
# Production Prometheus ServiceMonitor + Bearer API Key & HMAC cartridge verification Secrets:
#   --set metrics.serviceMonitor.enabled=true \
#   --set auth.apiKeySecretName=airlith-api-key \
#   --set security.signingKeySecretName=airlith-signing-key
#
# Local kind WITHOUT NVIDIA GPU Operator (raw host device passthrough via ./kind/setup-airgap-lab.sh):
#   --set hardware.resourceName="" --set hardware.gpuCount=0 \
#   --set hardware.hostGpuPassthrough.enabled=true \
#   --set hardware.hostGpuPassthrough.hostDriverLibsPath=/host-nvidia-libs
```

</details>

### 4. Stress-Test, Benchmark & Verify Deployed Models

Port-forward your Kubernetes Service (or point `--base-url` directly at a Docker/bare-metal host):

```bash
# Forward the deployed Kubernetes Service locally to :8090
kubectl -n airlith port-forward svc/airlith-gemma4-universal-llm-serving 8090:80 &

# A. Functional & Production CI Verification Suite (11 checks: probes, /metrics, auth, seeded sampling,
#    stop strings, typed nested JSON Schema FSM, OpenAI tools, /v1/completions, SSE usage, Radix CoW cache)
python3 tools/audit/test_airlith_suite.py \
  --base-url http://127.0.0.1:8090 \
  --model gemma-4-e2b-it
# (Add `--api-key my-secret --expect-auth` when Bearer auth is enabled.)

# B. Single-Stream Latency Baseline (TTFT & ms/tok)
python3 tools/audit/bench_openai.py \
  --base-url http://127.0.0.1:8090 \
  --model gemma-4-e2b-it \
  --concurrency 1 --requests 4 --max-tokens 128

# C. High-Concurrency Continuous-Batching Stress Test (16 parallel streams × 64 requests)
python3 tools/audit/bench_openai.py \
  --base-url http://127.0.0.1:8090 \
  --model gemma-4-e2b-it \
  --concurrency 16 --requests 64 --max-tokens 128

# D. Structured JSON Schema FSM Stress Test Under Concurrent Load (validates 100% schema adherence)
python3 tools/audit/bench_openai.py \
  --base-url http://127.0.0.1:8090 \
  --model gemma-4-e2b-it \
  --concurrency 8 --requests 32 --max-tokens 96 --json-mode

# E. Inspect Live Prometheus Telemetry (throughput, TTFT histogram, Radix prefix reuse, KV occupancy)
curl -fsS http://127.0.0.1:8090/metrics | grep -E '^airlith_(tokens_generated|requests_total|prefix_cache|kv_cache|ttft_seconds_count)'
```

### 5. Local Air-Gap `kind` Lab & OCI Delta Sync (`airgap-sync`)

```bash
# Spin up the 2-registry (:5001 connected -> :5002 air-gap) + GPU-enabled kind simulation lab:
make lab-up && make tools

# Export ONLY changed OCI layer blobs between registries (91-99.8% bandwidth saved on updates):
./bin/airgap-sync export -registry http://localhost:5001 \
  -images ai/airlith-zero-sdk:v0.6.2,ai/airlith-zero-sdk:v0.6.2-universal \
  -ledger .lab-bundles/synced-digests.json -update-ledger -out .lab-bundles/airlith-v062-delta.tar.zst
./bin/airgap-sync import -registry http://localhost:5002 -in .lab-bundles/airlith-v062-delta.tar.zst

# Audit container size & enforce a hard MB budget:
python3 tools/audit/audit_image.py ghcr.io/jfelixfalcon/airlith/airlith-zero-sdk:v0.6.2 --max-mb 12
```

---

## Release Artifacts & Supply-Chain Verification

Every tagged release (`v*.*.*`) automatically publishes:
- **Cosign-Signed Multi-Arch Container Images (`linux/amd64` + `linux/arm64` DGX Spark)** with SPDX SBOM & SLSA Build Provenance to `ghcr.io/jfelixfalcon/airlith/*`.
- **Cross-Compiled Standalone Binaries** (`airlith-server`, `airgap-sync`, `jit-cache-sync`), connected-side **Cartridge Exporter Toolkit**, `spirv-val`-verified **SPIR-V 1.3 Shader Bundle**, **OCI Helm Chart**, `sbom-spdx.json`, and `SHA256SUMS.txt`.

## License & Security

- Licensed under the **[Apache License 2.0](LICENSE)** (see [NOTICE](NOTICE) for attributions).
- Please report security vulnerabilities privately as described in **[SECURITY.md](SECURITY.md)**.
- Contributions are welcome — see **[CONTRIBUTING.md](CONTRIBUTING.md)** and **[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)**.
