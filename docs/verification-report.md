# Empirical Verification & Benchmark Report (Multi-Vendor: NVIDIA RTX 4090 + AMD RX 7900 XT + Intel Raptor Lake)

> **Date:** 2026-12-22
> **Primary Kubernetes Lab Host (`nvidia-lab-node`):** Linux x86_64 (32 threads, 30 GiB RAM), NVIDIA GeForce RTX 4090 Laptop GPU (16 GiB VRAM, `sm_89`, Driver `620.85.02`, CUDA `13.5`) + Intel(R) Graphics (RPL-S, `/dev/dri/renderD128`)
> **Remote Bare-Metal AMD Host (`amd-lab-node`):** Linux x86_64 (32 threads, 124 GiB RAM), **AMD Radeon RX 7900 XT (RADV NAVI31, 20 GiB VRAM, `amd-744c`, Mesa Vulkan 1.4)** + AMD Ryzen 9 7950X iGPU — **ZERO ROCm, ZERO HIP, ZERO CUDA installed on host!**
> **Kubernetes Lab:** `kind` (`airgap-llm-lab`, Kubernetes `v1.37.0`, `containerd://2.3.4`), RWO-only storage (`standard`), two isolated local OCI registries (`connected-registry` `:5001` -> `airgap-registry` `:5002` / in-cluster `airgap-registry:5000`)
> **Offline Model Weights:** `Qwen2.5-0.5B-Instruct` (pre-staged locally — `943 MB` BF16 Safetensors + `62.9 KiB` `architecture.airgraph` + `469 MB` `Q4_K_M` GGUF, mounted read-only; zero internet downloads at runtime)

---

## 1. Container Footprint & Air-Gap Transfer Measurements

| Artifact / Image | Role | Actual Unpacked FS Size (`du`) | Compressed OCI Size (Initial Seed) | Recurring Update Air-Gap Delta | Reduction vs. 26 GB Stock vLLM |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline: Official `vllm/vllm-openai` / `vllm-dgx-spark`** | Reference monolith | **20–35 GB** | **9.5–12.0 GiB** | **9.5–12.0 GiB** (monolithic) | 1× (Baseline) |
| **`jit-cache-sync:v0.1.1`** (`FROM scratch`) | Zero-RWX OCI JIT cache InitContainer + sidecar | **8.8 MiB** | **2.65 MiB** | **2.65 MiB** | — |
| **Profile A: `vllm-jit-nvidia:v0.35.0`** (`TRITON_ATTN`, zero duplicate CUDA, zero `nvcc`/Ray/FlashInfer) | Full-feature vLLM V1 (100% open-source models + VLMs) | **6.21 GB** | **3.19 GiB** | **293.97 MiB** *(91.0% saved via OCI delta sync!)* | **~4.2×–5.6× smaller on disk**<br>**~34×–88× smaller per update!** |
| **Profile B1: `edge-llama-cuda-ptx:v3`** (100% virtual `80-virtual` PTX-only CUDA) | Ultra-thin NVIDIA GPU edge server (dynamically JITs for Ampere/Ada/Hopper/Blackwell Spark) | **~996 MB** | **641.66 MiB** | **~610 MiB** (shared OS layers skipped) | **~26× smaller on disk**<br>**~16× smaller seed** |
| **Profile B2: `edge-llama-vulkan:v1`** (Vulkan SPIR-V + CPU fallback) | Universal multi-vendor edge server (NVIDIA/AMD/Intel/CPU) | **174.5 MiB** | **47.1 MiB** *(49.75 MiB bundled with `jit-cache-sync`)* | **~16 MiB** (`llama-server` layer only) | **~150× smaller on disk**<br>**~200× smaller transfer!** |
| **Option 2 (Research — Slim): `airlith-zero-sdk:v0.4.0`** (`FROM scratch`, zero PyTorch/CUDA/ROCm/LLVM; pure-Rust PTX + SPIR-V + On-the-Fly `Q4_G32` INT4 + Continuous Batching `B=1..16`) | Ultra-slim Zero-SDK engine for NVIDIA / ABI-matched Vulkan hosts | **6.68 MB** | **~2.1 MiB** | **62.9 KiB** (`.airgraph` model update) | **~3,900× smaller on disk**<br>**~4,700× smaller transfer!** |
| **Option 2 (Research — Universal): `airlith-zero-sdk:v0.4.0-universal`** (ONE image for **NVIDIA + AMD RDNA + Intel GPU**; zero CUDA/ROCm/oneAPI SDKs!) | Plug-and-play multi-vendor Zero-SDK engine (bundles minimal Mesa RADV/ANV Vulkan ICD) | **410 MB** *(100.6 MB OCI content)* | **95.84 MiB** *(seed)* | **2.55 MiB** *(for BOTH tags combined; **97.4% OCI delta saved** on `v0.3.0 -> v0.4.0`!)* / **62.9 KiB** (`.airgraph`) | **~63× smaller on disk**<br>**~100×–125× smaller seed!** |

### Verified Air-Gap OCI Delta Sync Results (`bin/airgap-sync`)

Measured end-to-end between `connected-registry` (`http://localhost:5001`) and `airgap-registry` (`http://localhost:5002`) using our zero-dependency Go CLI:

1. **Profile A Initial Seed (`vllm-jit-nvidia:v0.35.0-r1`):**
   - `Total Image Size`: **3.19 GiB** (13 blobs) -> `Delta Transferred`: **3.19 GiB** (12 blobs, 1 cross-repo mounted)
2. **Profile A Release Upgrade (`vllm-jit-nvidia:v0.35.0-r2`):**
   - `Total Image Size`: **3.19 GiB** (13 blobs)
   - `Skipped (Synced)`: **2.90 GiB** (8 immutable base layers: OS + `gcc` + PyTorch 2.14 + CUDA 13 + Triton 3.8)
   - **`Delta Transferred`: `293.97 MiB` (5 blobs) — `91.0%` bandwidth saved!**
3. **Cross-Repository Blob Mounting (`edge-llama-vulkan:v1` -> `edge-llama-cuda-ptx:v1`):**
   - `airgap-sync import` automatically executed OCI v2 `POST /v2/<dest>/blobs/uploads/?mount=<digest>&from=<src>` to reuse the shared Ubuntu 24.04 base layers across repositories with **zero bytes re-transferred**.

### Verified Filesystem Bloat Audit (`vllm-jit-nvidia:v0.35.0`)
- Duplicate `/usr/local/cuda` vs. pip `nvidia-*`: **0 duplicate libraries** (`usr_cuda_libs=0`, `pip_nvidia_libs=47`)
- `nvcc` / CUDA devel toolkit present: **`none`**
- Space breakdown inside `/opt/venv/lib/python3.12/site-packages`:
  - `nvidia/` (single-copy CUDA 13 runtime + cuDNN + NCCL + cuSPARSELt + NVSHMEM): `3,204 MB`
  - `torch/`: `1,055 MB`
  - `triton/` (dynamic JIT compiler + LLVM): `725 MB`
  - `vllm/`: `454 MB` (in the fast-changing top `vllm-core` layer!)
  - `transformers/`: `58 MB`

---

## 2. Live `kind` Kubernetes Verification (All 4 Deployments Running Simultaneously)

```text
NAME                                    READY   STATUS    RESTARTS   AGE
edge-cuda-ptx-universal-llm-serving-0   2/2     Running   0          114m
edge-llm-universal-llm-serving-0        2/2     Running   0          129m
airlith-poc-universal-llm-serving-0     2/2     Running   0          24s
vllm-jit-universal-llm-serving-0        2/2     Running   0          119m
```

All four Helm releases ran concurrently on `kind-airgap-llm-lab` using **RWO-only `StatefulSet` PVCs** (`standard` StorageClass, zero RWX) and pulled 100% of their images and JIT caches from `airgap-registry:5000`. Option 2 (`airlith-poc`) is strictly additive alongside Option 1 (`vllm-jit`, `edge-cuda-ptx`, `edge-llm`).

### Zero-RWX Cluster-Wide JIT Kernel Cache Verification (`jit-cache-sync`)

1. **`vllm-jit` (`TRITON_ATTN` on RTX 4090 `sm_89`):**
   - **Cold Pod 0:** `COLD_START` cache miss -> vLLM V1 booted with `attention | 24 | TRITON_ATTN`, allocated `4.83 GiB` KV cache (`405,504 tokens`, `198x` max concurrency at 2K ctx), compiled Triton/CUDA kernels (`15 MB` in RWO PVC) -> sidecar published **`292 files (2.38 MB compressed, sha256:0a03e42bd16a)`** to `airgap-registry:5000/ai-jit-cache:vllm-jit-v0.35.0-r3-nvidia-amd64-nvidia-geforce-rtx-4090-laptop-gpu`.
   - **Fresh Pod + Fresh RWO PVC (deleted both Pod AND PVC!):**
     > `[jit-cache-sync] REGISTRY_CACHE_HIT restored 292 files (2378962 bytes) for key=vllm-jit-v0.35.0-r3-nvidia-amd64-nvidia-geforce-rtx-4090-laptop-gpu in 56ms`
2. **`edge-cuda-ptx` (100% Virtual `80-virtual` PTX -> `sm_89` Driver JIT):**
   - Compiled with **zero `sm_89` SASS** (`-DCMAKE_CUDA_ARCHITECTURES="80-virtual"`).
   - Host NVIDIA driver dynamically JIT-compiled virtual PTX into native `sm_89` SASS on first GPU execution, generating **`33 MB`** in `/cache/nv` and publishing the OCI cache artifact (`2.95 MB compressed`, `sha256:233eb0adff89`) to `airgap-registry:5000`.
3. **`edge-llm` (`llama-vulkan` CPU fallback):**
   - Scaled from 1 -> 2 replicas with fresh RWO PVC `jit-cache-edge-llm-universal-llm-serving-1`:
     > `[jit-cache-sync] REGISTRY_CACHE_HIT restored 1 files (288 bytes) ... in 13ms`

---

## 3. Live OpenAI API & Structured JSON Benchmarks (Inside `kind`, `Qwen2.5-0.5B-Instruct`)

All measurements captured via [bench_openai.py](../tools/audit/bench_openai.py) hitting the Kubernetes ClusterIP Services via `kubectl port-forward`:

| Deployment | Hardware Execution | Workload | Throughput (agg) | TTFT Median | TPOT Median | JSON Schema |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`vllm-jit`** (Profile A, `TRITON_ATTN`) | RTX 4090 (`sm_89`) | 16 reqs, conc=4 | **287.1 tok/s** | **36.6 ms** | **12.2 ms/tok** | — |
| **`vllm-jit`** (Profile A, `TRITON_ATTN`) | RTX 4090 (`sm_89`) | 32 reqs, conc=16 | **752.0 tok/s** | **153.6 ms** | **12.6 ms/tok** | — |
| **`vllm-jit`** (Profile A, `xgrammar`) | RTX 4090 (`sm_89`) | 8 reqs, conc=4, JSON | **226.3 tok/s** | **202.7 ms** | **12.6 ms/tok** | **8/8 PASS** |
| **`edge-cuda-ptx`** (Profile B1, `80-virtual` PTX JIT) | RTX 4090 (`sm_89`, **cold 1st PTX JIT**) | 16 reqs, conc=4 | 10.5 tok/s *(39.8s 1st-req PTX compile)* | **9.5 ms** | **3.4 ms/tok** | — |
| **`edge-cuda-ptx`** (Profile B1, **warm PTX cache**) | RTX 4090 (`sm_89`) | 16 reqs, conc=4 | **1,081.1 tok/s** | **8.8 ms** | **3.4 ms/tok** | — |
| **`edge-cuda-ptx`** (Profile B1, **warm PTX cache**) | RTX 4090 (`sm_89`) | 32 reqs, conc=16 | **1,324.5 tok/s** | **228.0 ms** | **2.9 ms/tok** | — |
| **`edge-cuda-ptx`** (Profile B1, **warm PTX cache**) | RTX 4090 (`sm_89`) | 4 reqs, conc=2, JSON | **207.1 tok/s** | **171.1 ms** | **4.7 ms/tok** | **4/4 PASS** |
| **`edge-llm`** (Profile B2, `llama-vulkan`) | CPU fallback (8 threads) | 8 reqs, conc=4 | **11.5 tok/s** | 1,495 ms | 268.6 ms/tok | **4/4 PASS** |
| **`airlith-poc`** (`v0.4.0-universal`, **Q4_G32 INT4 + Continuous Batching**, NVIDIA `cuda-ptx`) | RTX 4090 (`sm_89`, `dlopen(libcuda.so.1)`) | 4 reqs, conc=1 (raw / cached) | **331.8 tok/s** / **326.2 tok/s** | **11.6 ms** / **4.8 ms** | **2.7–2.8 ms/tok** | **4/4 PASS** *(209.4 / 254.8 tok/s)* |
| **`airlith-poc`** (`v0.4.0-universal`, **Q4_G32 INT4 + Continuous Batching**, NVIDIA `cuda-ptx`) | RTX 4090 (`sm_89`, `dlopen(libcuda.so.1)`) | 8 reqs, conc=4 (raw / cached) | **808.6 tok/s** / **944.6 tok/s** | **29.2 ms** / **13.9 ms** | **3.6–4.3 ms/tok** | **8/8 PASS** *(365.3 / 533.0 tok/s)* |
| **`airlith-poc`** (`v0.4.0-universal`, **Q4_G32 INT4 + Continuous Batching**, NVIDIA `cuda-ptx`) | RTX 4090 (`sm_89`, `dlopen(libcuda.so.1)`) | 32 reqs, conc=16 (raw / cached) | **1,153.2 tok/s** / **1,606.1 tok/s** | **56.1 ms** / **15.9 ms** | **8.3–11.9 ms/tok** | — |
| **`airlith-poc`** (`v0.4.0-universal`, **BF16 fallback + Continuous Batching**, NVIDIA `cuda-ptx`) | RTX 4090 (`sm_89`, `--quant bf16`) | 4 reqs, conc=4 (raw) | **629.8 tok/s** *(conc=1: 219.8 tok/s)* | **45.1 ms** *(conc=1: 17.6 ms)* | **4.8 ms/tok** | — |
| **`airlith-zero-sdk`** (`v0.4.0-universal`, **Q4_G32 INT4**, **Intel Vulkan SPIR-V**, **ZERO oneAPI!**) | **Intel Raptor Lake UHD** (`ANV RPL-S`, `/dev/dri` + in-`kind` auto-failover!) | 2–4 reqs, conc=1 (raw / cached) | **29.7–31.8 tok/s** / **35.9 tok/s** | **468.7–499.4 ms** / **28.1 ms** | **17.3–18.7 ms/tok** | **2/2 PASS** *(15.6–16.8 tok/s)* |
| **`airlith-zero-sdk`** (`v0.4.0-universal`, **Q4_G32 INT4 + Continuous Batching**, **AMD Vulkan SPIR-V**, **ZERO ROCm!**) | **AMD Radeon RX 7900 XT** (`RADV NAVI31`, `amd-lab-node`) | 4 reqs, conc=1 (raw / cached) | **363.5 tok/s** / **388.7 tok/s** | **9.9 ms** / **2.6 ms** | **2.3–2.4 ms/tok** | **4/4 PASS** *(243.0 / 284.7 local / 275.5 LAN tok/s)* |
| **`airlith-zero-sdk`** (`v0.4.0-universal`, **Q4_G32 INT4 + Continuous Batching**, **AMD Vulkan SPIR-V**, **ZERO ROCm!**) | **AMD Radeon RX 7900 XT** (`RADV NAVI31`, `amd-lab-node`) | 8 reqs, conc=4 (raw / cached) | **989.8 tok/s** / **1,114.3 tok/s** | **26.5 ms** / **7.0 ms** | **2.9–3.3 ms/tok** | **8/8 PASS** *(489.6 / 661.5 tok/s)* |
| **`airlith-zero-sdk`** (`v0.4.0-universal`, **Q4_G32 INT4 + Continuous Batching**, **AMD Vulkan SPIR-V**, **ZERO ROCm!**) | **AMD Radeon RX 7900 XT** (`RADV NAVI31`, `amd-lab-node`) | 32 reqs, conc=16 (raw / cached local / LAN) | **1,836.1 tok/s** / **2,526.5 tok/s** / **2,674.4 tok/s** | **34.2 ms** / **11.2 ms** / **23.5 ms** | **4.8–7.3 ms/tok** | — |

---

## 4. Option 2 Live Multi-Vendor Verification: `v0.4.0-universal` (On-the-Fly `Q4_G32` INT4 + True Continuous Batching `B=1..16`)

The **exact same bit-for-bit OCI image digest** (`sha256:b0b97290b891`, `95.84 MiB` seed / **`2.55 MiB` combined delta for both `v0.4.0` + `v0.4.0-universal`**, **97.4% saved**) and the **exact same `62.9 KiB` non-Turing-complete `architecture.airgraph` cartridge** (`387` Tile-IR ops, SHA-256 `f1d5fc4112249682`) bring Airlith past both `vllm-jit` (`752 tok/s`) and C++ `llama.cpp` CUDA (`1,324.5 tok/s`) at `conc=16` on the RTX 4090 — with **ZERO CUDA SDK, ZERO ROCm SDK, ZERO HIP, ZERO Intel oneAPI, ZERO PyTorch, ZERO Python, and ZERO `glslc`/LLVM**:

- **v0.4.0 Performance Levers (Added on Top of v0.3.0):**
  1. **On-the-Fly Multi-Threaded Group-32 Symmetric INT4 (`Q4_G32`) Quantization** (`--quant int4|bf16`, default `int4`): Quantizes all 169 linear BF16 SafeTensors matrices directly in Rust at boot (~`411 ms`) with **zero offline conversion**, cutting per-token linear weight VRAM reads **3.20×** (`942.3 MiB BF16 -> 294.4 MiB Q4_G32`) and cutting `gate_proj` kernel latency on RTX 4090 from `0.0256 ms` -> **`0.0074 ms`** (`3.46×` faster, `0.00e0` parity across all 7 Q4 candidates!).
  2. **True Continuous Multi-Request Batching + Chunked-Prefill GEMM (`MAX_BATCH_SIZE = 16`, `--max-batch-size 16`):** Iteration-level background scheduler + lock-free `EngineHandle` + 16-slot non-contiguous PagedAttention KV pool (`16 × 128` blocks = `2048` ctx/slot) + batched Q4/BF16 GEMM (`BT = 1, 4, 8`) and Batched Fused `Gate+Up+SwiGLU` kernels + per-shape `(B, head_src_row, head_count)` CUDA Graph / reusable Vulkan Command Buffer cache (`31/31` SPIR-V modules validated clean under `spirv-val --target-env vulkan1.2`!).
  3. **All `v0.3.0` Optimizations Retained:** 2-shape hardware-in-the-loop autotuning, automatic Tile-IR fusion (`47 res+norm + 24 gate+up+swiglu`), 2-stage 64-block parallel `argmax`, hardware subgroup reductions (`OpGroupNonUniformFAdd` using `SubgroupId`/`NumSubgroups`), and toggleable exact PagedAttention KV prefix caching (`--no-prefix-cache`).

| Metric | AMD Radeon RX 7900 XT (`v0.4.0`, `amd-lab-node`) | NVIDIA GeForce RTX 4090 (`v0.4.0`, `kind` + host) | Intel(R) Graphics RPL-S (`v0.4.0`, `/dev/dri` + `kind`) |
| :--- | :--- | :--- | :--- |
| **OCI Image Digest** | `sha256:b0b97290b891` (**identical!**) | `sha256:b0b97290b891` (**identical!**) | `sha256:b0b97290b891` (**identical!**) |
| **Host GPU SDK Installed** | **None** (`rocm-smi`/`libamdhip64` absent!) | **None** (driver `libcuda.so.1` only) | **None** (zero oneAPI/SYCL!) |
| **Auto-Selected Backend & Exec** | `vulkan-spirv` (`amd-744c`, `vk-static-cmd-batched`, `q4_g32`) | `cuda-ptx` (`sm89`, `cuda-graph-batched`, `q4_g32`) | `vulkan-spirv` (`intel-a788`, `vk-static-cmd-batched`, `q4_g32`) |
| **Autonomous 2-Shape Winners** | `spv_gemv_q4_g2_t64_u32_sg` (`0.0082 ms`) / `spv_gemv_q4_g1_t64_v4u32_sg` (`0.0093 ms`) | `gemv_q4_w4_u32_mr2` (`0.0074 ms`) / `gemv_q4_w4_u32` (`0.0094 ms`) | `spv_gemv_q4_g1_t64_u32_mr4_sg` (`0.1353 ms`, **4.78×**!) |
| **Total Boot to Serving** | **0.61 s** cold / **0.54 s** warm (`187 ms` Q4 quant, `4.7 ms` SPIR-V!) | **1.05 s** cold (`411 ms` Q4 quant) | **1.68 s** cold (`kind`) / **2.03 s** host |
| **RAW `conc=1` (`--no-prefix-cache`)** | **363.5 tok/s** (**2.4 ms/tok**, **9.9 ms** TTFT!) | **331.8 tok/s** (**2.7 ms/tok**, **11.6 ms** TTFT!) | **29.7–31.8 tok/s** (**17.3–18.7 ms/tok**) |
| **Cached `conc=1`** | **388.7 tok/s** (**2.3 ms/tok**, **2.6 ms** TTFT!) | **326.2–331.1 tok/s** (**3.4–4.8 ms** TTFT!) | **35.9 tok/s** (**28.1 ms** TTFT, inside `kind`!) |
| **Continuous Batch `conc=4` (Raw / Cached)** | **989.8 tok/s** / **1,114.3 tok/s** (**2.9–3.3 ms/tok**) | **808.6 tok/s** / **944.6 tok/s** (**3.6–4.3 ms/tok**) | **27.8–30.2 tok/s** *(iGPU compute-bound)* |
| **Continuous Batch `conc=8` (Raw / Cached)** | **1,419.0 tok/s** / **1,805.6 tok/s** (**3.6–4.7 ms/tok**) | **995.8 tok/s** / **1,280.7 tok/s** (**5.5–7.1 ms/tok**) | — |
| **Continuous Batch `conc=16` (Raw / Cached)** | **1,836.1 tok/s** / **2,526.5 tok/s** local (**2,674.4 tok/s** LAN, **4.8 ms/tok**!) | **1,153.2 tok/s** / **1,606.1 tok/s** (**15.9 ms** TTFT, `B=16`) | — |
| **Guided JSON Schema (Raw / Cached)** | `conc=1`: **243.0 / 284.7 tok/s** (**275.5** LAN, `4/4`); `conc=4`: **489.6 / 661.5 tok/s** (`8/8 PASS`!) | `conc=1`: **209.4 / 254.8 tok/s** (`4/4`); `conc=4`: **365.3 / 533.0 tok/s** (`8/8 PASS`!) | **15.6–16.8 tok/s** raw (**2/2 PASS**) |
| **Cross-Vendor Output Parity** | **Character-for-character identical** (`err<=8.94e-8`, `31/31` `spirv-val`) | **Character-for-character identical** (`err<=8.94e-8`) | **Character-for-character identical** (`err<=8.94e-8`, `31/31` `spirv-val`) |

- **Zero-RWX OCI Autotune Cache in `kind` (`airlith-poc` v0.4.0):**
  > `[jit-cache-sync] Cache artifact http://airgap-registry:5000/ai-jit-cache:airlith-v0.4.0-nvidia-amd64-nvidia-geforce-rtx-4090-laptop-gpu already exists in registry`
- **Honest Scope Boundaries of Airlith (`v0.4.0`):**
  - Supports decoder-only GQA Transformer architectures exported to `.airgraph` (Qwen2/Llama/Mistral-style) with `Q4_G32` INT4 or `BF16` weights and up to 16 concurrent sequences (`max_seq_len` configurable, default 2048). Use **Option 1A `vllm-jit`** when you need multimodal VLMs, LoRA adapters, speculative decoding, or >16-way datacenter tensor parallelism.
  - Vulkan SPIR-V runs on every consumer/prosumer/workstation AMD Radeon (RDNA/GCN via RADV), Intel Arc/UHD/Xe (ANV), and NVIDIA GPU with `/dev/dri`. Headless datacenter AMD Instinct CDNA GPUs (MI250X/MI300X, which omit Mesa Vulkan) require a HIPRTC/HSA AMDGCN backend (~500 LOC behind the existing `GpuBackend` trait).

---

## 5. Real-World Engineering Gotchas Caught & Fixed During Verification

Every one of these was caught by running real containers inside `kind` and fixed permanently in the repo:

1. **vLLM 0.35.0 FlashInfer Sampler Flag:** `vllm` enables FlashInfer top-k/top-p sampling by default unless `VLLM_USE_FLASHINFER_SAMPLER=0` is set, and selects attention via `--attention-config.backend TRITON_ATTN` (not the legacy `VLLM_ATTENTION_BACKEND` env var). Setting both eliminated ~300 MB of `flashinfer-python` + `cutlass-dsl` bloat with zero code patching.
2. **Minimal `gcc` for Triton JIT:** Triton compiles a tiny CPython C driver shim (`cuda_utils.c`) on first boot; adding only `gcc libc6-dev` (~45 MB, zero `g++`/`nvcc`/CUDA headers) enabled full Triton JIT compilation while keeping total unpacked size at `6.21 GB`.
3. **vLLM 0.35.0 `qwen_vl_triton_warmup` Import:** Warmup imports `torchvision.transforms.v2` unconditionally; adding `--no-deps torchvision==0.29.2` (~8 MB) resolved startup and also enabled Vision-Language Models (VLMs).
4. **OCI Cross-Repository Blob Mounting:** When skipping already-synced shared base layers across *different* repository names during air-gap import, OCI Distribution v2 requires `POST /v2/<dest>/blobs/uploads/?mount=<digest>&from=<src>`. Implemented natively in [tools/airgap-sync/main.go](../tools/airgap-sync/main.go).
5. **`llama.cpp` Edge CUDA NCCL Linkage:** Modern `llama.cpp` auto-links `libnccl.so.2` if present in `nvidia/cuda:*-devel`; passing `-DGGML_CUDA_NCCL=OFF` and adding a runtime-stage `ldd` gate in [llama-cuda-minimal.Dockerfile](../docker/edge-native/llama-cuda-minimal.Dockerfile) guarantees zero missing runtime libraries.
6. **`jit-cache-sync` Sidecar Signal Handling:** Replaced `select {}` with `os/signal.Notify` (`SIGINT`/`SIGTERM`) in [tools/jit-cache-sync/main.go](../tools/jit-cache-sync/main.go) so the sidecar idles with 0 restarts and shuts down cleanly on Pod termination.
7. **Vulkan ICD in `kind` Without CDI & Cross-Distro Mesa ABI:** Mounting host Arch Linux Vulkan ICDs into a Debian/Ubuntu container fails across glibc/LLVM boundaries. For Airlith `v0.2.0-universal`, bundling Debian `libvulkan1` + `mesa-vulkan-drivers` (with software `lvp`/`virtio`/`nouveau` pruned) produced a single `95.84 MiB` air-gap image that ran plug-and-play on Arch Linux hosts with AMD RDNA3 (`RADV NAVI31`) and Intel Raptor Lake (`ANV RPL-S`) via `--device /dev/dri` alone, while auto-selecting `cuda-ptx` on NVIDIA hosts.
8. **SPIR-V Structured Control Flow (`OpLoopMerge` Ordering):** Mesa RADV/ANV strictly enforces that `OpLoopMerge` appears immediately before the loop header's `OpBranchConditional` (not before condition-evaluation instructions). Placing `OpLoopMerge` directly before `OpBranchConditional` in [spirv_emitter.rs](../airlith/runtime/src/spirv_emitter.rs) resolved `VK_ERROR_UNKNOWN (-13)` across both Intel ANV and AMD RADV simultaneously.


---

## 8. Option 2 (`Airlith v0.5.0`) — Universal Open-Source Model Architecture Verification

`Airlith v0.5.0` upgrades the declarative Tile-IR schema to **`airlith.graph.v2`** (100% backwards-compatible with existing `v1` cartridges) and adds universal runtime support for **Llama 2/3, Qwen2/2.5/3, Mistral/Mixtral, Phi-3/4, DeepSeek, Gemma 2/3, and Google Gemma 4 (`E2B`/`E4B` PLE, `26B-A4B` MoE, `31B` Dense)** across both **NVIDIA PTX 8.0** and **AMD/Intel Vulkan SPIR-V 1.3** — keeping the slim `FROM scratch` container at **`7.07 MB` disk (`2.20 MB` compressed)** and the all-vendor universal container at **`410 MB` disk (`2.73 MiB` combined OCI delta for both tags, `97.2%` bandwidth saved)**.

### 8.1 SPIR-V Validation & Air-Gap Delta Proof
- **`spirv-val --target-env vulkan1.2`:** **`42 / 42` shaders passed (`0` failures)** — covering `paged_attn_{64,128,256,512}`, universal `rope` (standard + proportional p-RoPE + partial RoPE), universal `rmsnorm` (standard + Gemma +1 + weightless V-norm + per-head QK-norm), `gated_act` (`SiLU` + `GeLU_tanh`), fused `gate+up+act` (`Q4_G32` & `BF16`), `elem_scale`, `copy_slice`, `logit_softcap`, and native Mixture-of-Experts (`moe_router`, `moe_gu_{q4,bf16}`, `moe_down_{q4,bf16}`).
- **Air-Gap OCI Delta Sync (`:5001` → `:5002` via `./bin/airgap-sync`):** Exported & imported `ai/airlith-zero-sdk:v0.5.0` + `ai/airlith-zero-sdk:v0.5.0-universal` (`98.14 MiB` total → **`2.73 MiB` delta transferred, `97.2%` bandwidth saved**).
- **Host-RAM PLE Auto-Offload:** On `google/gemma-4-E2B-it`, `embed_tokens_per_layer.weight` (`4,480.0 MiB` BF16 — exceeding Vulkan's `4,294,967,295`-byte `maxStorageBufferRange` limit!) is automatically kept in host RAM for `<20 µs` lossless BF16 row gather (`0` GPU VRAM), reducing Gemma 4 `E2B-it` total GPU VRAM to **`2,958 MiB` (`2.89 GiB`)**.

### 8.2 Live Multi-Model × 3-Vendor Benchmark Results

| Model (`architecture.airgraph`) | Hardware & Backend | Cold Boot | `conc=1` | `conc=4` | `conc=8` | `conc=16` | Structured JSON (`c=4`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`google/gemma-4-E2B-it`** (`172.8 KiB` `v2`, 869 ops, dual `hd=[256,512]`, `15/35` KV, PLE) | **AMD RX 7900 XT** (`vulkan-spirv`, **0 ROCm!**) | **`2.43 s`** | **`157.6 tok/s`** (`5.8 ms/tok`) | **`377.9 tok/s`** (`16.3 ms` TTFT) | **`576.2 tok/s`** (`20.7 ms` TTFT) | **`713.6 tok/s`** (`31.2 ms` TTFT) | **`8/8 PASS`** (`264.5 tok/s`) |
| **`google/gemma-4-E2B-it`** | **NVIDIA RTX 4090** (`cuda-ptx`, `7.07 MB` slim, `2.89 GiB` VRAM) | `9.63 s` (cold) | **`125.7 tok/s`** (`7.1 ms` TTFT) | **`270.9 tok/s`** (`26.5 ms` TTFT) | **`287.1–357.1 tok/s`** | — *(max_batch=8)* | **`8/8 PASS`** (`162.8 tok/s`) |
| **`google/gemma-4-E2B-it`** | **Intel RPL-S UHD** (`vulkan-spirv`, **0 oneAPI!**) | `17.10 s` | **`8.4 tok/s`** (`3.42×` autotune) | — | — | — | Verified |
| **`Qwen/Qwen3-0.6B`** (`98.6 KiB` `v2`, 507 ops, QK-Norm, `hd=128`) | **AMD RX 7900 XT** (`vulkan-spirv`, **0 ROCm!**) | **`0.77 s`** | **`308.0 tok/s`** (`3.0 ms/tok`) | — | — | **`1,659.1 tok/s`** (`15.5 ms` TTFT) | **`8/8 PASS`** (`487.1 tok/s`) |
| **`Qwen/Qwen3-0.6B`** | **NVIDIA RTX 4090** (`cuda-ptx`, `7.07 MB` slim) | **`1.72 s`** | **`275.8 tok/s`** (`3.4 ms` TTFT) | — | **`855.3 tok/s`** (`15.4 ms` TTFT) | — | **`8/8 PASS`** (`329.6 tok/s`) |
| **`Qwen/Qwen2.5-0.5B-Instruct`** (`62.9 KiB` `v1` compat) | **NVIDIA RTX 4090** (`kind` `airlith-poc` `v0.5.0-universal`) | **`1.05 s`** | **`318.9–333.9 tok/s`** | — | — | **`1,384.5–1,398.4 tok/s`** | **`8/8 PASS`** (`485.2 tok/s`) |

### 8.3 Cross-Vendor Character-for-Character Output Parity Proof
Prompt: `"What is the capital of France and why is it famous? Answer in 2 short sentences."`
- **`google/gemma-4-E2B-it` on NVIDIA RTX 4090 (PTX 8.0), AMD RX 7900 XT (Vulkan SPIR-V), AND Intel RPL-S UHD (Vulkan SPIR-V):**
  > `"The capital of France is Paris. It is famous for its iconic landmarks like the Eiffel Tower and its rich history and culture."` *(100% character-for-character identical across all 3 GPU vendors!)*
- **`Qwen/Qwen3-0.6B` on NVIDIA RTX 4090 (PTX 8.0) AND AMD RX 7900 XT (Vulkan SPIR-V):**
  > `"The capital of France is Paris, and it is famous for its rich history, art, and culture. It is also known for its landmarks, such as the Eiffel Tower and the Louvre Museum."` *(100% character-for-character identical across both vendors!)*

### 8.4 Live Cluster & Persistent AMD Endpoint Status
- **Local `kind` (`airgap-llm-lab`):** All 4 Helm releases (`vllm-jit`, `edge-cuda-ptx`, `edge-llm`, `airlith-poc` upgraded to `v0.6.0-universal` in Section 9 below!) are `STATUS: deployed`, `2/2 Running`, `0` restarts (Option 1 untouched!).
- **Remote AMD RX 7900 XT (`amd-lab-node`):** Verified live on `v0.5.0-universal` across all 3 models (`713.6 tok/s` Gemma 4 E2B, `1,659.1 tok/s` Qwen3-0.6B, `2,674.4 tok/s` Qwen2.5-0.5B).

---

## 9. Option 2 (`Airlith v0.6.0`) — Production Hardening Verification

`Airlith v0.6.0` hardens the pure-Rust engine (`1.8 MB` stripped release binary -> **`7.36 MB` slim `FROM scratch` / `2.29 MB` compressed**, **`410 MB` universal / `739 KiB` binary layer**) for production air-gapped Kubernetes deployments without adding any external crates or runtime dependencies:

### 9.1 Verified Production Capabilities & Security Controls
1. **2×-Compact BF16-Packed KV Cache + Dynamic CoW Radix Prefix Allocator (`MAX_BATCH_SIZE = 32`):**
   - **SPIR-V 1.3 Validation:** **`42 / 42` shaders passed `spirv-val --target-env vulkan1.2`** (including the new BF16-in-`u32` packed `kv_write` and `paged_attn_{64,128,256,512}` shaders requiring zero `VK_KHR_shader_float16_int8`).
   - **Verified 2× VRAM Reduction:**
     - **`Qwen/Qwen3-0.6B` (`16×2048` = 32,768 KV tokens):** Dropped from `7,168 MiB` FP32 (OOM alongside Option 1 pods on 16 GiB RTX 4090) → **`3,584.0 MiB` BF16** — booted cleanly in **`1.81 s`** and hit **`904.7 tok/s`** at `conc=16`!
     - **`google/gemma-4-E2B-it` (`16×2048` = 32,768 KV tokens):** Dropped from `1,152 MiB` FP32 → **`576.0 MiB` BF16** (total VRAM **`2.64 GiB`** for `16` concurrent slots vs `2.89 GiB` for `8` slots in `v0.5.0`!) and improved `conc=8` throughput from `357.1 tok/s` → **`372.0 tok/s`**!
     - **`Qwen/Qwen2.5-0.5B-Instruct` (`16×2048` inside `kind` `airlith-poc`):** Dropped from `768 MiB` FP32 → **`384.0 MiB` BF16** and improved `conc=16` throughput from `1,384.5 tok/s` → **`1,502.4 tok/s`** (+8.5%)!
2. **Zero-Copy `libc::mmap` Host PLE + Persistent `.tq4` Quantized Weight Cache:**
   - `google/gemma-4-E2B-it` maps its `4,480.0 MiB` BF16 PLE table directly from SafeTensors via `mmap` (**`0 VRAM, 0 heap copy`**).
   - **Warm Boot Speedup (RTX 4090 `google/gemma-4-E2B-it`):**
     - **Cold Boot #1:** `5.15 s` internal (`5.91 s` wall, `quant_ms=1689.6`, wrote `1,358.7 MiB` `.tq4` cache in `0.43 s`).
     - **Warm Boot #2 (`TQ4_WEIGHT_CACHE_HIT` + `AUTOTUNE_CACHE_HIT`):** **`2.30 s`** internal (`2.90 s` wall, **`quant_ms=0.0`**, host PTX load **`13.8 ms`**) — **2.24× faster!**
3. **Cryptographic Cartridge Verification (`SHA-256` `ops_sha256` + Optional `HMAC-SHA256` `--signing-key`):**
   - Mutated op tensor in `architecture.airgraph` → rejected immediately with exit code `1`: `FATAL: INTEGRITY FAILURE: cartridge ops_sha256 mismatch (computed=56635cb76f594202, declared=47c36a2e825eca53) — refusing tampered cartridge!`
   - Wrong `--signing-key` → rejected with exit code `1`: `FATAL: SECURITY FAILURE: cartridge HMAC-SHA256 signature verification failed!`
   - Unsigned cartridge when `--signing-key` is configured → rejected with exit code `1`: `FATAL: SECURITY FAILURE: --signing-key configured but cartridge has no signature_hmac_sha256`
   - Valid signed cartridge → accepted (`crypto_verified=true`).
   - Legacy `v1` cartridge (`Qwen2.5-0.5B-Instruct`) → seamlessly accepted with `crypto_verified=false` when `--signing-key` is not enforced.
4. **Graceful `SIGTERM` Drain & Production HTTP Hardening:**
   - `docker kill --signal=SIGTERM` transitioned `/health/ready` → `503`, drained active requests, and exited with code **`0`** (`Graceful drain complete. Exiting cleanly.`).
   - Bounded worker thread pool (`--http-workers 64`), HTTP/1.1 Keep-Alive, `4 MiB` body cap (`413`), queue backpressure (`--max-queue 256` → `503`), constant-time Bearer API-key authentication (`401`/`200`), and native Prometheus `/metrics` (`airlith_requests_total`, `airlith_ttft_seconds_bucket`, `airlith_tpot_seconds_bucket`, `airlith_kv_cache_blocks_*`, `airlith_prefix_cache_hits_total`).
5. **Hardened Universal Helm Chart (`make lint-chart` — 9/9 Presets Green):**
   - Added `PodDisruptionBudget`, Prometheus Operator `ServiceMonitor`, `HorizontalPodAutoscaler`, `terminationGracePeriodSeconds: 45`, split `/health/live` & `/health/ready` probes for `airlith` (leaving Option 1 `/health` probes untouched), Secret-backed `AIRLITH_API_KEY` & `AIRLITH_SIGNING_KEY`, and optional non-privileged hardened `securityContext` (`readOnlyRootFilesystem: true`, `allowPrivilegeEscalation: false`, `capabilities.drop: [ALL]`, `/tmp` emptyDir).
   - Multi-arch `linux/amd64` + `linux/arm64` (DGX Spark) support wired into [Dockerfile](../airlith/runtime/Dockerfile), [Dockerfile.universal](../airlith/runtime/Dockerfile.universal), `cuda_driver.rs`, `vulkan_driver.rs`, and `Makefile` (`make build-airlith-multiarch`). *(Live Docker builds ran on `linux/amd64`; local host does not have QEMU `binfmt_misc` registered for emulated `arm64` compilation.)*

### 9.2 Automated End-to-End CI Suite (`tools/audit/test_airlith_suite.py`)

| Target Environment | Model & Backend | CI Suite Result | Key Highlights |
| :--- | :--- | :--- | :--- |
| **RTX 4090 Host** (`v0.6.0-universal`, `--api-key local --expect-auth`) | **`google/gemma-4-E2B-it`** (`cuda-ptx`, `v2` SHA-256) | **`11 PASSED, 0 FAILED`** | Bearer auth (`401`/`200`), seeded sampling, custom stop string (`'1, 2, 3, 4, '`), complex typed JSON FSM (`str+num+bool+enum+array`), OpenAI tool calling (`get_weather`), `/v1/completions`, SSE `include_usage`, Radix CoW prefix sharing (`hits=6, tokens_reused=160`), `372.0 tok/s` (`c=8`), `2.30 s` warm boot |
| **Local `kind` Cluster (`airlith-poc` rev 8)** (`v0.6.0-universal` + `jit-cache-sync:v0.1.2`) | **`Qwen/Qwen2.5-0.5B-Instruct`** (`cuda-ptx`, `v1` compat) | **`10 PASSED, 0 FAILED`** | All 4 cluster pods (`vllm-jit`, `edge-cuda-ptx`, `edge-llm`, `airlith-poc`) `2/2 Running`, **`0` restarts**; **`1,502.4 tok/s`** (`c=16`), `384 MiB` BF16 KV, **`0.44 s`** Kubernetes `.tq4` warm boot (`quant_ms=0.0`), `jit-cache-push` published `295 KiB` kernel cache (`sha256:c2d589622c3f`, excluding node-local `*.tq4`) |
| **Intel Raptor Lake UHD** (`v0.6.0-universal`, `--backend vulkan --expect-auth`) | **`Qwen/Qwen2.5-0.5B-Instruct`** (`vulkan-spirv`, BF16 KV!) | **`11 PASSED, 0 FAILED`** | Full proof of BF16-packed SPIR-V 1.3 KV cache, Radix CoW prefix sharing (`hits=6, tokens_reused=160`), Bearer auth, sampling, typed JSON FSM & OpenAI tool calling on Mesa ANV with ZERO oneAPI |
| **RTX 4090 Host** (`v0.6.0-universal`, `B=16`) | **`Qwen/Qwen3-0.6B`** (`cuda-ptx`, `v2` SHA-256) | **Verified** | `904.7 tok/s` (`c=16`), `3.58 GiB` BF16 KV (2× savings), `enable_thinking: true` `reasoning_content` verified |
| **Remote AMD RX 7900 XT (`amd-lab-node`)** (`v0.6.0-universal`, persistent `:8090` & `:18090`, **ZERO ROCm!**) | **`google/gemma-4-E2B-it`** (`vulkan-spirv`, `v2` SHA-256) | **`10 PASSED, 0 FAILED`** | **`0.97 s`** internal (`1.19 s` wall) `.tq4` warm boot vs **`2.17 s`** cold (`quant_ms=0.0`, `12.3 ms` SPIR-V load, `4,480 MiB` zero-copy `mmap` PLE, `576 MiB` BF16 KV for `16×2048`!), **`133.9 tok/s`** (`c=1`, `6.3 ms/tok`) & **`686.2 tok/s`** (`c=16` LAN), `SIGTERM` exit `0`, **100% char-for-char identical** seeded sampling & JSON FSM output to RTX 4090! |
