# Deep Dive: Dynamic GPU Code Generation & Modular Kubernetes Architectures for Air-Gapped LLM Serving

> **Context:** Refining the brainstorm around four strict constraints:
> 1. **Any GPU** (exploring dynamic code generation / JIT compilation)
> 2. **Any open-source model** (day-0 Hugging Face architectures, dense, MoE, VLM, embeddings)
> 3. **Full feature parity ("all features just in case")** (PagedAttention, continuous batching, prefix caching, guided JSON, tool calling, LoRA, multi-GPU TP)
> 4. **Kubernetes** (air-gapped cluster)

See also:
- [what-is-vllm.md](what-is-vllm.md)
- [airgap-alternatives-brainstorm.md](airgap-alternatives-brainstorm.md)

---

## 1. The Physics Check: Why Dynamic Code Generation Is the Right Instinct (and Where Its Limits Are)

The reason `vllm/vllm-openai` is ~20–26 GB is **Ahead-of-Time (AOT) combinatorial explosion**:

$$\text{Binary Size} \propto N_{\text{GPU architectures}} \times N_{\text{data types}} \times N_{\text{kernel libraries}}$$

**Dynamic code generation (JIT / portable IR lowering)** collapses $N_{\text{GPU architectures}}$ from 7–8 down to **1**, compiling native machine code on the target node instead of shipping gigabytes of dead SASS code across the air-gap.

However, there are **two hard physical realities** to keep in mind:

1. **You can eliminate multi-generation SASS bloat with JIT, but you cannot eliminate vendor driver/runtime ABI boundaries inside PyTorch/vLLM.**
   - Within **NVIDIA**, virtual PTX + Triton JIT can cover T4 -> A100 -> L40S -> H100 -> Blackwell from one portable kernel source.
   - Across **vendors** (NVIDIA CUDA vs. AMD ROCm vs. Intel XPU), PyTorch/vLLM still requires each vendor's runtime libraries (`cuBLAS`/`NCCL` vs. `rocBLAS`/`RCCL` vs. `oneMKL`/`oneCCL`). Only **Vulkan/SPIR-V** or **MLIR/TVM** bridges *all* vendors from one single binary — and those currently trade away either day-0 Hugging Face model coverage or datacenter vLLM features.
2. **Don't rebuild the LLM engine from scratch — reinvent the packaging, compilation, and K8s assembly layer.**
   - Supporting *any open-source model* + *all vLLM features* is a moving target of 150+ rapidly evolving architectures (MoE, MLA, Mamba, VLMs, FP8/FP4 quantization). Rewriting vLLM from scratch in C++/Rust/MLIR would trap you in permanent catch-up.
   - Instead, you can keep upstream **vLLM's engine & model catalog** while completely rethinking **how GPU code is generated, packaged, transferred, and assembled on Kubernetes**.

---

## 2. Dynamic Code Generation Spectrum (How Each Approach Works)

| Dynamic Codegen Mechanism | Portable Representation | Compiled On Target By | GPU Vendor Support | Footprint | Tradeoff vs. "Any Model + All Features" |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Vulkan / SPIR-V** (`llama.cpp`, IREE) | SPIR-V compute shaders | Host GPU driver (Mesa/NVIDIA/Intel) | **NVIDIA, AMD, Intel, ARM** | **~150–350 MB** | Trails vLLM on massive concurrency, Multi-LoRA, and brand-new non-GGUF HF models |
| **MLIR / Mojo Compiler** (Modular MAX) | MLIR Graph IR | MAX Compiler at load time | NVIDIA, AMD, CPU | **~730 MB – 1.8 GB** | Proprietary engine core; smaller day-0 model catalog than vLLM |
| **Apache TVM / IREE** (MLC-LLM, IREE) | TVM Relax / MLIR `.vmfb` | TVM / IREE compiler | NVIDIA, AMD, Intel, Vulkan | **~1–3 GB** | Missing several vLLM serving features (Multi-LoRA, V1 APC parity, fast day-0 models) |
| **Triton JIT + PTX-Only** (inside vLLM) | Python Triton IR + Virtual PTX | Triton LLVM + host CUDA/ROCm driver | Multi-gen NVIDIA (or AMD w/ ROCm base) | **~3–6 GB** (per vendor) | Cold-start JIT warmup (solved via PVC cache); slight perf gap vs. hand-tuned Hopper SASS |
| **In-Cluster Source/Wheel Build** (Cluster JIT Factory) | Source / Portable IR + minimal SDK | K8s `Job` running on target GPU node | **Any GPU the cluster actually has** | **~500 MB – 2 GB** transfer | One-time 5–15 min build/warmup Job per new GPU SKU inside the air-gap |

---

## 3. Four Kubernetes-Native Architectures Built for Your 4 Constraints

### Architecture 1: "Modular Lego Pod" — Thin vLLM + Dynamic GPU Backend Mounting (K8s OCI Image Volumes)

**The Insight:** Stop shipping ONE 26 GB image that holds every GPU backend. Leverage **Kubernetes OCI Image Volumes (`KEP-4639`, GA in K8s v1.36 / Beta in v1.33)** + **vLLM's Pluggable Hardware Architecture (`vllm.platform_plugins`)** to assemble the pod dynamically on the target node!

```mermaid
flowchart TB
    subgraph AirgapRegistry["Air-Gap OCI Registry (Harbor / Zot)"]
        CoreImg["1. Thin Core Container (~400 MB)<br/>OS + Python + vLLM Core + Transformers<br/>(Hardware-Agnostic!)"]
        NV80["2a. Backend Volume: nvidia-sm80 (~2 GB)"]
        NV89["2b. Backend Volume: nvidia-sm89 (~2 GB)"]
        NV90["2c. Backend Volume: nvidia-sm90 (~2 GB)"]
        AMD["2d. Backend Volume: amd-rocm (~2.5 GB)"]
        ModelImg["3. Model Weights Volume / PVC"]
    end

    subgraph K8s["Air-Gapped Kubernetes Cluster"]
        Webhook["Mutating Webhook / Operator<br/>Reads Node GPU Label (NFD / GPU Operator)<br/>Injects matching Backend Volume"]
        subgraph Pod["Inference Pod (on L40S Node)"]
            Container["Thin vLLM Core (~400 MB)<br/>LD_LIBRARY_PATH=/opt/gpu/lib<br/>PYTHONPATH=/opt/gpu/site-packages"]
            Mount1["RO OCI Image Volume: /opt/gpu -> nvidia-sm89"]
            Mount2["RO Model Volume: /models"]
            Cache["RW PVC: /cache (Triton/PTX JIT cache)"]
        end
        Webhook -.-> Pod
    end

    CoreImg --> Container
    NV89 --> Mount1
    ModelImg --> Mount2
```

- **Why this crushes the 26 GB rule:**
  - The actual **vLLM application container** drops to **~400–600 MB** — completely hardware-agnostic!
  - Every hardware backend is a small, independently versioned, single-architecture OCI artifact (~1.5–3 GB compressed) that **almost never changes**.
  - On every vLLM upgrade (supporting a brand-new open-source model!), you transfer **only the ~400 MB core image** across the air-gap.
  - Because each backend is small and isolated, you can ship *only* the backends a given site needs — or all of them as small modular pieces (no single 26 GB monolith anywhere).
- **Fallback for K8s < 1.33:** Replace `spec.volumes[].image` with a **GPU-Node DaemonSet** that unpacks/stages `/opt/gpu-backend` on each GPU node once, or a shared ReadOnlyMany PVC!

---

### Architecture 2: "PTX + Triton-Only Dynamic vLLM" (True JIT Codegen Inside One Portable Image)

**The Insight:** Keep one portable NVIDIA container (or one per vendor: NVIDIA / AMD / Intel), but strip out **all multi-architecture SASS fatbinaries** and let **Triton + CUDA Driver PTX JIT** dynamically generate native machine code for whatever GPU the Pod lands on!

```mermaid
flowchart LR
    Image["Portable JIT vLLM Image (~3–5 GB uncompressed / ~1.5–2 GB zstd)<br/>• Zero multi-arch SASS fatbinaries<br/>• No FlashAttention/FlashInfer prebuilt wheels<br/>• VLLM_ATTENTION_BACKEND=TRITON_ATTN<br/>• PTX-only virtual ISA for custom ops<br/>• Deduplicated minimal CUDA runtime"]
    Image -->|"First boot on ANY NVIDIA GPU"| JIT["Dynamic Codegen at Startup<br/>Triton IR -> LLVM -> PTX -> Driver SASS"]
    JIT -->|"Cached once per GPU SKU"| PVC[("Shared K8s PVC<br/>/cache/triton + /cache/nv")]
    PVC -->|"Subsequent pod starts = instant!"| Serving["Full-Feature vLLM Serving"]
```

- **How it shrinks 26 GB -> ~3–5 GB uncompressed (~1.5–2 GB compressed):**
  1. Drop `flash-attn` & `flashinfer` multi-arch `.so` wheels; run vLLM V1's native **`TRITON_ATTN`** dynamic backend.
  2. Strip unused GPU SASS architectures from PyTorch/cuBLAS or compile custom ops as **PTX-only** virtual bytecode (driver JITs to native SASS at startup).
  3. Deduplicate `/usr/local/cuda` vs. `site-packages/nvidia/*` libraries.
  4. Drop Ray (if single-node) and unused audio/video/build bloat.
  5. Mount a shared Kubernetes PVC for `VLLM_CACHE_ROOT`, `TRITON_CACHE_DIR`, and `CUDA_CACHE_PATH` (keyed by GPU architecture) so JIT compilation happens **once per GPU model**, not on every Pod restart.
- **Honest limitations:**
  - Still requires separate vendor runtime libs for NVIDIA vs. AMD vs. Intel (cannot merge CUDA + ROCm into one tiny image — combine with Architecture 1 if multi-vendor!).
  - Some cutting-edge Hopper/Blackwell WGMMA FP8 optimizations run ~10–20% slower on pure Triton vs. hand-tuned CUTLASS SASS (though Triton closes this gap every quarter).

---

### Architecture 3: "In-Cluster GPU Compiler Factory" (Ship Source/IR Across Air-Gap, Build Native Single-Arch Images Inside K8s)

**The Insight:** Why pre-compile gigabytes of machine code *before* crossing the air-gap when your air-gapped Kubernetes cluster **has the exact target GPUs right there**?!

```mermaid
flowchart LR
    subgraph Connected["Connected Side"]
        Bundle["Tiny Transfer Bundle (~500 MB – 2 GB)<br/>• Thin base + compiler image (seeded once)<br/>• Pure-Python wheels + vLLM/kernel source tarballs<br/>• Vendor minimal SDK mirror (delta-synced)"]
    end

    Bundle -->|"Crosses Air-Gap<br/>(Tiny, fast, auditable!)"| Airgap

    subgraph Airgap["Air-Gapped Kubernetes Cluster"]
        Detect["1. K8s GPU Discovery Job<br/>Detects exact local GPUs (e.g., sm_89 + gfx942)"]
        Build["2. In-Cluster Build Job (Kaniko / BuildKit)<br/>Compiles single-arch vLLM + warms Triton cache<br/>ONLY for detected local GPUs!"]
        Reg[("3. Local Air-Gap Registry<br/>vllm-local:sm89 (~3–4 GB)<br/>vllm-local:gfx942 (~3–4 GB)")]
        Serve["4. Production Inference Pods<br/>Zero dead code, 100% native peak perf!"]
        Detect --> Build --> Reg --> Serve
    end
```

- **Why this is so powerful:**
  - **Tiny air-gap transfers forever:** Updating vLLM to support a brand-new model means shipping a **~50–150 MB** source/wheel delta across the air-gap!
  - **Supports literally ANY GPU** (NVIDIA of any generation, AMD, Intel) with **zero performance sacrifice** (you get full native SASS/FlashAttention/FP8 speed!).
  - **100% open-source & auditable:** Security teams often *prefer* compiling from audited source inside the air-gap over trusting opaque 26 GB third-party binary blobs!
- **Tradeoffs:**
  - Requires a one-time build/warmup `Job` inside the cluster whenever you add a new GPU type or upgrade C++/CUDA extensions (pure Python model updates take seconds).
  - Needs a local OCI registry (Harbor, Zot, or Registry v2) and a build runner (BuildKit/Kaniko) inside the air-gap.

---

### Architecture 4: "Two-Tier Universal Gateway" (Tiny Dynamic SPIR-V Default + Modular vLLM On-Demand)

**The Insight:** Pair a **universal ~250–400 MB Vulkan/SPIR-V engine (`llama.cpp` or `mistral.rs`)** with **Architecture 1 or 3** behind a single Kubernetes AI Gateway (e.g., Envoy AI Gateway / LiteLLM / vLLM Semantic Router):

- **Tier 1 (~300 MB, runs on ANY GPU — NVIDIA, AMD, Intel, even CPU):** Handles standard models (GGUF), low/medium-concurrency services, edge nodes, dev/test clusters, and embeddings — zero vendor SDK pain.
- **Tier 2 (Modular / In-Cluster vLLM):** Spins up on datacenter GPUs when a workload specifically needs day-0 Safetensors architectures, Multi-LoRA, FP8 high-concurrency serving, or multi-node TP.
- **Client apps never change** — everything speaks standard OpenAI `/v1/*` APIs.

---

## 4. Recommended Combination to Explore Further

Notice how **Architecture 1 (Modular K8s OCI Volumes)** + **Architecture 2 (Triton/PTX JIT)** + **OCI Delta Transfer (`skopeo`/`hauler`/`zstd`)** compose together cleanly:

1. **Core vLLM App Container:** **~400–600 MB** (hardware-agnostic Python + vLLM core + model registry).
2. **Pluggable Vendor Runtime Volume (seeded once per vendor via OCI Image Volume or Node DaemonSet):**
   - NVIDIA JIT Pack (~2–3 GB compressed, PTX + Triton + minimal deduplicated CUDA — covers **all NVIDIA GPUs**)
   - AMD JIT Pack (~2–3 GB compressed, Triton + minimal ROCm — covers **AMD GPUs**)
   - CPU / Vulkan Pack (~300 MB — covers **any fallback / Intel / non-CUDA GPU**)
3. **Persistent Kernel Cache PVC:** Stores JIT-compiled PTX/SASS/Triton kernels per GPU SKU so Pod restarts are instant.
4. **Air-Gap Delivery:** `skopeo` / `hauler` / `zarf` using `zstd` OCI layouts -> **only changed blobs (~200–500 MB per update)** ever cross the air-gap!
