# Master Architecture & Implementation Plan: Modular, Multi-Vendor, Air-Gapped LLM Serving on Kubernetes

> **Status:** Architecture Blueprint (Ready for Review Before Implementation)
> **Related Docs:**
> - [what-is-vllm.md](what-is-vllm.md) — Core vLLM concepts, use cases, how-tos, and 26 GB bloat breakdown
> - [airgap-alternatives-brainstorm.md](airgap-alternatives-brainstorm.md) — Broad alternatives exploration
> - [dynamic-codegen-and-k8s-architectures.md](dynamic-codegen-and-k8s-architectures.md) — Dynamic codegen physics and K8s modular patterns

---

## 1. Locked-In Requirements

| Requirement | Constraint | Architectural Consequence |
| :--- | :--- | :--- |
| **Hardware** | **Multi-vendor** (NVIDIA x86_64, NVIDIA ARM64 **DGX Spark GB10 `sm_121`**, AMD ROCm, Intel XPU, CPU) | Cannot hardcode one vendor or one SASS architecture; must decouple hardware backends from the serving core and leverage dynamic JIT codegen within each vendor |
| **Models** | **Any open-source model** (dense, MoE, VLMs, embeddings, day-0 HF weights) | Must preserve upstream vLLM / Hugging Face model coverage (not limited to GGUF-only runtimes) |
| **Features** | **All vLLM features "just in case"** (PagedAttention, continuous batching, APC, tool calling, structured JSON, Multi-LoRA, multi-GPU TP) | Keep genuine vLLM V1 engine for the full-feature tier; optionally pair with a tiny native edge engine behind the same OpenAI API |
| **Platform** | **Any Kubernetes version & runtime**, local **OCI Registry**, **RWO PVCs only (no RWX)** | **Cannot** depend on K8s 1.36 OCI Image Volumes or RWX PVCs; must use universal K8s primitives + local OCI Registry as the cluster-wide shared store |
| **Primary Pain** | **Air-gap transfer size & time** + **edge small-form-factor feasibility (e.g., DGX Spark)** | Eliminate 25–35 GB uncompressed fat images and eliminate monolithic re-transfers via stratified `zstd` OCI blob-delta sync |
| **Security / Runtime** | **Dynamic JIT / non-immutable binaries allowed** | Unlocks Triton IR + PTX virtual ISA dynamic compilation with persistent per-GPU-SKU kernel caching |

---

## 2. The Honest Physics Floor (Setting Realistic Size Targets)

Before writing a line of code, we must respect two hard engineering boundaries:

1. **Full-Feature vLLM Physics Floor (~4–6 GB uncompressed / ~1.8–2.8 GB `zstd` per vendor):**
   Even after stripping all multi-arch SASS fatbinaries, compilers, Ray, duplicate CUDA stacks, and FlashAttention wheels, genuine PyTorch + Triton (LLVM) + minimal vendor BLAS (`libcublas`/`libcublasLt` or `rocBLAS`) + vLLM core still weighs **~4–6 GB uncompressed**.
   - That is already a **5×–7× reduction** on disk (critical for DGX Spark, dropping from 25–35 GB -> ~4–6 GB) and a **~40×–70× reduction** on recurring air-gap updates (**~150–350 MB** delta per update!).
2. **Ultra-Small Edge Physics Floor (~250 MB – 1.0 GB uncompressed / ~100–400 MB `zstd`):**
   If you need **sub-1 GB total footprint** on ultra-constrained edge devices (or want one single binary that runs across NVIDIA + AMD + Intel via Vulkan/SPIR-V), you **must** drop Python & PyTorch and use a native compiled engine (`llama.cpp` or `mistral.rs`).

### The Solution: **One Unified OpenAI-Compatible Platform, Two Plug-and-Play Runtime Profiles**

Because **every client speaks the standard OpenAI HTTP API** (`/v1/chat/completions`, `/v1/embeddings`, etc.), our Kubernetes platform exposes one consistent interface backed by two cleanly engineered profiles:

| Profile | Engine | Uncompressed on Node | Initial Air-Gap Seed (`zstd`) | Per-Update Air-Gap Transfer | Best For |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Profile A: Modular JIT vLLM** *(Primary — 100% Features)* | Stripped vLLM V1 + Triton JIT + PTX-only ops + Deduplicated minimal vendor runtime | **~4–6 GB** *(down from 26–35 GB)* | **~1.8–2.8 GB** per vendor/CPU-arch | **~150–350 MB** *(core layer delta only!)* | Any open-source model on day 0, all vLLM features, datacenter GPUs, **DGX Spark**, AMD MI-series, Intel XPU |
| **Profile B: Universal Native Edge** *(Optional Ultra-Thin Tier)* | `llama.cpp` (`llama-server` Vulkan SPIR-V / minimal CUDA) and/or `mistral.rs` | **~300 MB – 1.0 GB** | **~120–400 MB** | **~50–150 MB** | Tiny edge boxes, ultra-low-bandwidth air-gaps, mixed/consumer GPUs (NVIDIA/AMD/Intel via single SPIR-V binary), embeddings |

---

## 3. End-to-End System Architecture

```mermaid
flowchart TB
    subgraph Connected["1. Connected Build Factory (Internet Side)"]
        BasePacks["Slow-Changing Vendor JIT Base Layers<br/>(Updated 1–2×/year)<br/>• base-nvidia-amd64-jit (~2 GB zstd)<br/>• base-nvidia-arm64-jit / DGX Spark (~2 GB zstd)<br/>• base-amd-rocm-jit (~2.5 GB zstd)<br/>• base-intel-xpu-jit (~2 GB zstd)<br/>• edge-vulkan-native (~200 MB zstd)"]
        CoreLayer["Fast-Changing Thin App Layer<br/>(Updated Monthly/Weekly)<br/>• vllm-core (~150–350 MB zstd)<br/>Pure Python vLLM V1 + Transformers + Plugins"]
        Ledger["Air-Gap Sync Ledger<br/>(Tracks sha256 blobs already in air-gap)<br/>skopeo / oras / hauler + zstd"]
        BasePacks --> Ledger
        CoreLayer --> Ledger
    end

    Ledger -->|"Delta Bundle ONLY<br/>(~150–350 MB per release!)"| AirgapReg

    subgraph Airgap["2. Air-Gapped Kubernetes Cluster (Any K8s Version, RWO PVCs Only)"]
        AirgapReg[("Local OCI Registry<br/>(Harbor / Zot / Distribution)<br/>Stores:<br/>1. Stratified Engine Images<br/>2. Pre-Warmed JIT Kernel Caches<br/>3. Optional Model OCI Artifacts")]

        subgraph Node1["GPU Node A (e.g., DGX Spark ARM64 GB10)"]
            Init1["InitContainer: jit-cache-sync<br/>Detects GPU SKU (sm_121)<br/>oras pull local-reg/jit-cache:vX-sm121 -> /cache"]
            Pod1["Inference Container<br/>vllm-jit:nvidia-arm64 (~4.5 GB disk)<br/>TRITON_ATTN + PTX JIT<br/>Writes new kernels -> RWO PVC /cache"]
            Push1["Post-Warmup Hook / Sidecar<br/>oras push new cache -> Local OCI Registry<br/>(Zero RWX needed!)"]
            PVC1[("RWO PVC<br/>/models + /cache")]
            Init1 --> Pod1 --> Push1
            Pod1 <--> PVC1
        end

        subgraph Node2["GPU Node B (e.g., AMD MI300X or NVIDIA H100)"]
            Pod2["Inference Container<br/>Auto-selected vendor tag via Node Label<br/>Pulls warm JIT cache in 2s from OCI Registry!"]
            PVC2[("RWO PVC<br/>/models + /cache")]
            Pod2 <--> PVC2
        end

        AirgapReg <--> Init1
        Push1 --> AirgapReg
        AirgapReg <--> Pod2
    end
```

---

## 4. Deep Dive Into the 5 Engineering Components

### Component 1: Stratified, JIT-First Container Images (Killing the 26 GB Monolith)

Every image is strictly ordered from **least-frequently changed (bottom)** to **most-frequently changed (top)** so OCI layer deduplication works maximally in both the air-gap transfer and on every node's disk:

1. **Layer 1 — Minimal OS + Python (~120 MB):** Debian/Ubuntu slim + `python3.12` + `libgomp1` + `libnuma1` + `ca-certificates`. Zero build tools (`gcc`, `g++`, `nvcc`, `cmake`, headers removed in multi-stage build).
2. **Layer 2 — Single-Copy Minimal Vendor Runtime (~1.0–1.8 GB uncompressed):**
   - **NVIDIA (`amd64` & `arm64` DGX Spark):** Copy *only* required shared libraries (`libcudart`, `libcublas`, `libcublasLt`, `libnccl`, `ptxas` for Triton) — **strictly deduplicated** so `site-packages/nvidia/*` does NOT ship a second copy! Optionally split `libcudnn` into a separate VLM add-on layer only if needed.
   - **AMD (`amd64`):** Minimal ROCm runtime + `rocBLAS` + `RCCL` + `hipblaslt` (pruned to active targets where possible).
   - **Intel (`amd64`):** Minimal oneAPI Level Zero + SYCL runtime.
3. **Layer 3 — JIT-First PyTorch + Triton (~1.8–2.5 GB uncompressed):**
   - PyTorch stripped of dead multi-arch SASS fatbinaries (compiled/pruned to PTX virtual ISA or minimal baseline + Triton LLVM).
   - **Drop prebuilt `flash-attn` and `flashinfer` multi-arch `.so` wheels** — route attention through vLLM V1's dynamic **`TRITON_ATTN`** backend (and Triton Fused MoE / Triton quantized kernels where available).
   - Any remaining tiny custom vLLM C++/CUDA ops compiled **PTX-only** (tens of MB instead of gigabytes of SASS!).
4. **Layer 4 — Thin vLLM Core & Model Definitions (~300–500 MB uncompressed / ~150–300 MB `zstd`):**
   - Pure Python `vllm` core, `transformers`, `tokenizers`, `fastapi`, `uvicorn`, `xgrammar` / structured-output engine, `prometheus_client`.
   - **Ray omitted by default** (available as an optional +200 MB layer ONLY for multi-node TP deployments!).
   - **This is the ONLY layer that changes for most new open-source model releases and vLLM upgrades.**

> **Why Stratified OCI Images over `hostPath` DaemonSets as Default?**
> Stratified OCI images require **zero `hostPath` privileges**, pass strict Kubernetes `PodSecurity` policies, work identically on **any Kubernetes version (1.24–1.36+) and any container runtime (`containerd`, `CRI-O`, Docker)**, and still guarantee that only the ~150–350 MB top layer crosses the air-gap on upgrades!

---

### Component 2: Air-Gap OCI Blob-Delta Sync Pipeline (Never `docker save` Again)

Instead of exporting monolithic `.tar` archives:
1. Build and push all stratified images to a staging OCI layout using **`zstd`** layer compression (`compression=zstd,compression-level=19,force-compression=true`).
2. Maintain a lightweight **Sync State Ledger** (`synced-digests.json` — just a list of `sha256` blob digests already confirmed present in the air-gap registry).
3. On each release, our sync CLI (`airgap-sync export`):
   - Inspects the OCI manifests for all target images using `skopeo` / `oras` / `regctl`.
   - Computes `missing_blobs = required_blobs - synced_digests`.
   - Packs **only `missing_blobs` + manifests** into a single `.tar` (already `zstd`-compressed blobs) with a SHA-256 verification manifest!
4. Inside the air-gap, `airgap-sync import` pushes only the new blobs + manifests into the local OCI registry (`skopeo` / `oras` / `hauler`) — existing bottom layers are immediately reused by digest!

**Expected transfer impact:**
- **First-ever seed for one vendor/arch:** ~1.8–2.8 GB (vs. ~10–12 GB compressed / 26 GB uncompressed today)
- **Subsequent vLLM updates (new models, security fixes):** **~150–350 MB** (takes seconds to copy and import!)

---

### Component 3: Zero-RWX Cluster-Wide JIT Kernel Cache (Using Your Local OCI Registry!)

Because JIT compilation (Triton IR -> LLVM -> PTX/AMDGCN -> native SASS) takes 30–180 seconds on a cold GPU, we never want every Pod restart or new replica to recompile from scratch — **and we do NOT have RWX PVCs!**

**Our Zero-RWX Solution:** Treat the **local OCI Registry** as the cluster-wide read/write cache for compiled kernels, paired with each Pod's local **RWO PVC**!

1. **Deterministic Cache Key:**
   ```
   <registry>/ai-jit-cache:<engine-digest-short>-<gpu-vendor>-<gpu-arch>-<driver-major>
   # Example for DGX Spark:
   registry.local/ai-jit-cache:a1b2c3d4-nvidia-sm121-drv570
   ```
2. **Pod Startup (`InitContainer`, ~50 MB `oras` + GPU probe):**
   - Probes local GPU SKU (`nvidia-smi --query-gpu=compute_cap`, `rocminfo`, `sycl-ls`).
   - Checks if the Pod's local RWO PVC (`/cache`) already has that cache key.
   - If empty/stale, runs `oras pull` from the local OCI registry (~50–200 MB) into `/cache` in ~2 seconds! If the cache doesn't exist in the registry yet (first time this GPU SKU runs this engine version), it proceeds cleanly with an empty cache.
3. **Runtime Execution & Warmup:**
   - Main container sets `VLLM_CACHE_ROOT=/cache/vllm`, `TRITON_CACHE_DIR=/cache/triton`, `CUDA_CACHE_PATH=/cache/nv`, `TORCHINDUCTOR_CACHE_DIR=/cache/inductor`, `VLLM_ATTENTION_BACKEND=TRITON_ATTN`.
   - On a cold GPU SKU, vLLM warms up & compiles optimal native kernels into `/cache`.
4. **Publish Once (`postStart` / Warmup Job):**
   - Once ready (`/health` returns 200), if the cache tag didn't exist in the local OCI registry, a lightweight hook runs `oras push` to publish the compiled `/cache` bundle to `registry.local/ai-jit-cache:<key>`.
   - Every future Pod on any node with that GPU SKU starts **instantly** — zero RWX required!

---

### Component 4: Universal Kubernetes Deployment Layer (Helm Chart)

A single Helm chart (`charts/universal-llm-serving`) compatible with **any Kubernetes 1.24+ cluster**:
- **Hardware Profiles (`values.yaml`):**
  - `hardware.vendor`: `nvidia` | `amd` | `intel` | `vulkan` | `cpu`
  - `hardware.arch`: `amd64` | `arm64` (multi-arch OCI index resolves automatically!)
  - `engine.profile`: `vllm-jit` (full features) | `edge-native` (`llama.cpp` / `mistral.rs` ultra-thin)
- **DGX Spark / Unified-Memory Edge Preset (`values-dgx-spark.yaml`):**
  - Automatically tunes `--gpu-memory-utilization 0.80–0.85` (leaving clean headroom for the ARM64 OS & K8s kubelet sharing the 128 GB unified LPDDR5x pool), sets `--ipc=host` / generous `/dev/shm` `emptyDir` (`medium: Memory`), and pins `linux/arm64` scheduling.
- **100% Air-Gap Hardening Built In:**
  - `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `VLLM_NO_USAGE_STATS=1`, `DO_NOT_TRACK=1`, `TIKTOKEN_CACHE_DIR=/models/tiktoken`.
  - No external DNS/egress assumptions; verified under `NetworkPolicy` blocking all egress except local OCI registry & cluster DNS.
- **RWO-Only Storage Design:**
  - `StatefulSet` with `volumeClaimTemplates` (RWO PVC for `/cache` and optional `/models`), or direct `local` / node-local PV for edge single-node boxes like DGX Spark.
- **Unified OpenAI-Compatible Service:**
  - Exposes standard `/v1/*` API + `/health` + `/metrics` (Prometheus) identically across both `vllm-jit` and `edge-native` profiles.

---

### Component 5: Verification, Size-Budget & Benchmark Suite

We will prove every claim empirically — no guesswork:
1. **Hard Size Budgets (CI-Enforced):**
   - `vllm-core` update delta: **< 400 MB `zstd`**
   - `vllm-jit` total uncompressed image: **< 6 GB** (stretch goal: **< 4.5 GB**)
   - `edge-native` total uncompressed image: **< 600 MB** (`llama-server` Vulkan/CUDA)
2. **Layer & Deduplication Audit Script:** Verifies zero duplicate CUDA/ROCm libraries (`site-packages/nvidia` vs `/usr/local/cuda`), zero `.a` static libs, zero `nvcc`/headers, zero pip/apt caches, and confirms clean layer boundary between base and `vllm-core`.
3. **True Air-Gap Test:** Boots containers with `--network=none` (and K8s zero-egress `NetworkPolicy`) against local model weights to prove zero hidden internet calls.
4. **Apples-to-Apples Performance Benchmark:** Measures **TTFT**, **TPOT**, **Throughput (tok/s)**, **Cold Start**, and **Warm Start** at concurrency `1, 4, 16, 64` comparing:
   - Baseline stock `vllm/vllm-openai` (26 GB)
   - Our `vllm-jit` (4–6 GB, Triton + PTX)
   - Optional `edge-native` (~400 MB)

---

## 5. Phased Implementation Roadmap

```mermaid
flowchart LR
    P0["Phase 0<br/>Baseline Audit &<br/>Size Profiling"] --> P1["Phase 1<br/>Air-Gap OCI Delta<br/>Sync Tooling"]
    P1 --> P2["Phase 2<br/>JIT-First vLLM PoC<br/>(NVIDIA x86_64)"]
    P2 --> P3["Phase 3<br/>Multi-Vendor &<br/>DGX Spark ARM64"]
    P3 --> P4["Phase 4<br/>Universal K8s Chart &<br/>OCI JIT Cache Sync"]
    P4 --> P5["Phase 5<br/>Optional Ultra-Thin<br/>Edge Native Profile"]
```

- **Phase 0 — Baseline Audit & Size Profiling (1–2 days):**
  - Script an automated dissection of stock `vllm/vllm-openai` (every directory >50 MB, duplicate `.so` libraries, fatbinary arch inventory via `cuobjdump`).
  - Lock exact target size budgets and benchmark baseline on your test GPU.
- **Phase 1 — Air-Gap OCI Delta Sync CLI (2–3 days):**
  - Build `airgap-sync` wrapper around `skopeo` / `oras` with `zstd`, digest ledger (`synced-digests.json`), SHA-256 verification, and offline import into a local registry.
  - Immediate win: cuts recurring transfers immediately even before custom images finish!
- **Phase 2 — JIT-First Minimal vLLM Prototype (NVIDIA x86_64) (4–6 days):**
  - Multi-stage stratified Dockerfile: deduplicated CUDA runtime + stripped/PTX PyTorch + Triton (`TRITON_ATTN`) + thin `vllm-core` layer.
  - Validate text models, tool calling, structured JSON, prefix caching, and benchmark performance delta vs. stock 26 GB image.
  - Measure exact compressed/uncompressed sizes and verify `vllm-core` delta < 400 MB.
- **Phase 3 — Multi-Vendor & DGX Spark ARM64 Matrix (4–7 days):**
  - Add **`linux/arm64` NVIDIA JIT** build target (DGX Spark GB10 `sm_121` support, unified memory defaults).
  - Add **`amd-rocm-jit`** and **`intel-xpu-jit`** stratified vendor base Dockerfiles sharing the exact same `vllm-core` top layer!
  - Set up automated multi-arch Buildx / CI build matrix.
- **Phase 4 — Universal Kubernetes Helm Chart + Zero-RWX OCI JIT Cache (3–5 days):**
  - Implement Helm chart working across any K8s 1.24+ cluster (RWO PVCs only).
  - Implement `jit-cache-sync` `InitContainer` + post-warmup `oras push` hook so compiled Triton/PTX kernels share across nodes via the local OCI registry.
  - Add `values-dgx-spark.yaml`, `values-nvidia.yaml`, `values-amd.yaml`, and offline `NetworkPolicy` templates.
- **Phase 5 — Optional Ultra-Thin Edge Native Profile (~350 MB) (2–3 days):**
  - Build minimal multi-stage `llama.cpp` (Vulkan SPIR-V + minimal CUDA) and/or `mistral.rs` container wired into the exact same Helm chart & OpenAI API contract for ultra-constrained edge deployments.

---

## 6. Key Technical Risks & Mitigations

| Risk | Why It Matters | Mitigation |
| :--- | :--- | :--- |
| **`libcublasLt` / `libcudnn` Size Floor** | NVIDIA's prebuilt `libcublasLt` (~600 MB) and `libcudnn` (~900 MB) can quietly push images over budget | Measure exact symbols needed in Phase 0; deduplicate `site-packages/nvidia` completely; isolate `cudnn` as an optional VLM layer if text-only models don't require it |
| **JIT Cold-Start Timeouts on K8s Probes** | First boot on an unseen GPU SKU compiles Triton/PTX kernels for 1–3 min, which can trip K8s `livenessProbe` | Use generous `startupProbe` (e.g., 10 min) separate from `readinessProbe`, plus OCI-registry JIT cache pre-warming |
| **DGX Spark (`sm_121`) Driver / CUDA 13 Compatibility** | GB10 Blackwell (`sm_121`) requires recent CUDA/Triton toolchains | Pin tested CUDA 12.8–13.x + Triton commit for the `arm64` JIT pack and validate PTX/Triton kernels directly on `sm_121` |
| **VLM / Quantized Kernel Fallback** | Some exotic quantization kernels (AWQ/GPTQ/FP8/MoE) may need small C++/CUDA extensions beyond `TRITON_ATTN` | Compile vLLM's own C++/CUDA extensions as **PTX-only** (single virtual ISA -> tiny binary size, JIT-compiled by driver for any NVIDIA GPU) instead of 7× SASS |
| **Host GPU Driver Mismatch** | Containers depend on host kernel driver ABI (NVIDIA / ROCm / Intel Level Zero) | Publish a crisp compatibility matrix and include a preflight check in the `InitContainer` that fails fast with an actionable error if the host driver is too old |

---

## 7. Quick Decision Checkpoints Before Starting Phase 0

1. **Scope of Initial Build:** Do we start with **both Profile A (Modular JIT vLLM) AND Profile B (Ultra-Thin Edge Native `llama.cpp`/Vulkan)**, or prove **Profile A (Modular JIT vLLM + Air-Gap Delta Sync + Zero-RWX OCI Cache)** first?
2. **Hardware Available to Test Right Now:** Which GPU(s) do you have access to in your lab/dev environment today for Phase 0–3 testing (e.g., an x86_64 NVIDIA box, a DGX Spark, an AMD box, or CPU-only CI for now)?
3. **Target Local Registry & Transfer Medium:** Which OCI registry runs inside your air-gap (Harbor, Zot, Nexus, Docker Registry v2), and does it support OCI artifacts (for `oras` JIT cache storage)?
