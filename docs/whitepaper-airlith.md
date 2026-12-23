# Airlith: Sub-50 MB Universal Air-Gapped LLM Serving via Executable Graph Cartridges, Driver-Direct Micro-Synthesis, and Autonomous In-Cluster Kernel Evolution

> **Research Whitepaper — Version 1.0 (December 2026)**
> **Domain:** Systems for Machine Learning, GPU Compilers, Air-Gapped & Edge Kubernetes Infrastructure
> **Empirical Baseline:** Built upon our verified measurements in [verification-report.md](verification-report.md), where best-practice engineering reduced stock vLLM from **26–35 GB -> 6.21 GB** (full vLLM) and **~996 MB** (PTX-only CUDA `llama.cpp`), exposing the irreducible physics floor of today's container-centric ML stack.

---

## Abstract

Modern Large Language Model (LLM) serving systems (vLLM, SGLang, TensorRT-LLM) routinely produce **20–35 GB uncompressed container images** (~10–12 GB compressed) — violating every foundational principle of containerization and rendering frequent air-gapped transfers and edge deployments (such as ARM64 NVIDIA DGX Spark appliances) operationally brittle. Even aggressive best-practice optimization (deduplicating CUDA, removing compilers, and replacing multi-architecture SASS fatbinaries with Triton JIT) hits an irreducible **~4–6 GB uncompressed floor per GPU vendor**, dictated by three coupled monoliths: **PyTorch (~1.1 GB)**, **vendor math SDKs (`cuBLAS`/`cuDNN`/`NCCL`/`ROCm`, ~3.2 GB)**, and **general-purpose LLVM compilers (`Triton`, ~725 MB)**.

We propose **Airlith** (*Air-Gap Lithography: post-monolithic direct-to-silicon LLM synthesis*), a zero-SDK inference architecture that breaks all three floors simultaneously to deliver **equal or strictly greater capabilities than vLLM in a single sub-10 MB slim (or ~96 MiB all-vendor) container image (>3,500× smaller on disk than stock vLLM)**. Airlith rests on four core architectural inversions:

1. **Executable Model Cartridges (`.airgraph`):** Moving model architecture logic *out* of the serving container and into a declarative, non-Turing-complete **~20–80 KB symbolic tile-graph bytecode** generated once on the connected side via `torch.export` — delivering day-0 support for *any* open-source model with **zero Python, zero PyTorch, zero container updates, and zero `--trust-remote-code` RCE risk**.
2. **Driver-Direct Micro-Synthesis (Zero SDK, Zero LLVM):** Eliminating `cuBLAS`, `cuDNN`, `ROCm SDK`, and embedded LLVM by compiling Airlith's ~15 canonical LLM tile primitives via a **<4 MB domain-specific micro-emitter** straight into target intermediate assembly (**PTX** -> host `libnvidia-ptxjitcompiler.so` via `dlopen("libcuda.so.1")`; **SPIR-V / AMDGCN** -> host Vulkan / Level Zero / HSA drivers).
3. **Fused Persistent Monokernels & Autonomous Air-Gapped Kernel Evolution:** Fusing whole transformer decode steps into persistent GPU monokernels to eliminate host launch overhead, then running a numerically verified, hardware-in-the-loop evolutionary autotuner during idle cycles — persisting winning hardware-specialized binaries into the cluster's existing **local OCI Registry** (Zero-RWX).
4. **Capabilities Strictly Beyond vLLM:** Sub-second cold starts and zero-copy unified-memory model hot-swapping (ideal for DGX Spark), **heterogeneous multi-vendor pipeline & prefill/decode disaggregation** across mixed NVIDIA + AMD + Intel GPU pools, and a memory-safe `FROM scratch` supply chain with minimal CVE surface.

---

## 1. The Hidden Axioms Behind the 26 GB Container

To leap past incremental optimization, we must examine the empirical anatomy of what remains *after* best-practice slimming. In our live RTX 4090 / `kind` measurements ([verification-report.md](verification-report.md)), stripping multi-arch FlashAttention/FlashInfer fatbinaries, `nvcc`, duplicate `/usr/local/cuda`, and Ray cut stock vLLM from **~26–35 GB down to 6.21 GB unpacked (3.19 GiB compressed)**.

Inspecting the remaining 6.21 GB reveals **where the wall actually lives**:

| Component in Slimmed `vllm-jit` | Measured Size | Why Today's Stack Forces Us to Ship It | What LLM Inference *Actually* Needs |
| :--- | :--- | :--- | :--- |
| `nvidia/cu13` + `cudnn` + `nccl` + `cusparselt` + `nvshmem` | **3,204 MB** | Linked via `DT_NEEDED` by `libtorch_cuda.so`; bundles FFT, dense QR/SVD solvers, conv training heuristics, and 7-generation SASS tables | ~12 inference primitives (GEMM, Attention, Norm, RoPE, Act, MoE, Scatter, AllReduce) |
| `torch` | **1,055 MB** | Hugging Face models execute as imperative Python calling PyTorch eager APIs (~2,500 operators + autograd engine) | Zero autograd, zero training ops, zero Python runtime |
| `triton` (embedded LLVM) | **725 MB** | General-purpose compiler required to lower arbitrary user Python into GPU bytecode | Domain-specific lowering for 15 fixed tile operators (<4 MB emitter) |
| `vllm` + `transformers` + Python deps | **~920 MB** | Hardcodes 150+ `modeling_*.py` implementations inside every container | Only the declarative graph of the *currently served model* (~50 KB!) |

### The Four Flawed Axioms of Current AI Serving

1. **Axiom 1 — "Model architecture code belongs in the serving container."**
   *Consequence:* Every new open-source model requires upgrading a multi-GB container across the air-gap, and executing arbitrary untrusted Python (`--trust-remote-code`).
2. **Axiom 2 — "Every container must ship its own multi-GB vendor SDK and compiler."**
   *Consequence:* Containers duplicate optimizing GPU compilers (`libnvidia-ptxjitcompiler.so`, Vulkan/SPIR-V/IGC/HSA compilers) that **already live in the host GPU driver**.
3. **Axiom 3 — "Peak performance requires 700 MB pre-tuned vendor BLAS libraries (`cuBLAS`/`rocBLAS`)."**
   *Consequence:* Containers ship massive heuristic lookup tables for 8 generations of GPUs and arbitrary scientific workloads — yet still pay discrete kernel-launch and HBM round-trip overhead between every single transformer layer.
4. **Axiom 4 — "A serving cluster must be hardware-homogeneous per model."**
   *Consequence:* Because PyTorch/NCCL/RCCL lock an entire process to one vendor SDK, enterprises cannot pool mixed NVIDIA + AMD + Intel GPUs (or pair a datacenter H100 prefill node with edge DGX Spark / AMD decode nodes).

**Airlith rejects all four axioms.**

---

## 2. The Airlith Architecture

Airlith splits the AI lifecycle cleanly at the **exact mathematical interface** between *model semantics* (connected side) and *silicon execution* (air-gapped target hardware):

```mermaid
flowchart TB
    subgraph Connected["CONNECTED INGESTION FACTORY (Internet Side — Runs Once per Model)"]
        HF["Any Day-0 Open-Source Model<br/>(HuggingFace PyTorch / MoE / MLA / Mamba / VLM)"]
        Exporter["Airlith Symbolic Exporter<br/>(torch.export / FX -> 15 Canonical Tile-Ops)<br/>Verifies numeric parity & bounded memory safety"]
        Cartridge["Executable Model Cartridge<br/>• model.safetensors (weights)<br/>• tokenizer.json<br/>• architecture.airgraph (~20–80 KB bytecode!)"]
        HF --> Exporter --> Cartridge
    end

    Cartridge -->|"Crosses Air-Gap Once<br/>(ZERO container rebuild!)"| AirgapStore
    TinyBin["ONE Universal Airlith Container (~35 MB FROM scratch)<br/>Ships ONCE per year — runs on NVIDIA + AMD + Intel + CPU!"] -->|"~15 MB zstd"| AirgapReg

    subgraph Airgap["AIR-GAPPED KUBERNETES CLUSTER (Any K8s, RWO PVCs Only, Multi-Vendor)"]
        AirgapReg[("Local OCI Registry<br/>• airlith:v1 (~35 MB)<br/>• Evolved Kernel Cache<br/>  (per GPU SKU + Model)")]
        AirgapStore[("Model Weights + .airgraph<br/>(RWO PVC / Object Store)")]

        subgraph Runtime["Inside Any Pod (~35 MB Static Rust/Zig Binary — ZERO Python, ZERO CUDA/ROCm SDK)"]
            Ctrl["Control Plane & Scheduler<br/>• OpenAI API + Streaming<br/>• V1 Unified Token-Budget Scheduler<br/>• PagedAttention + Zero-Overhead APC<br/>• xGrammar/CFG Structured Outputs<br/>• Dynamic Multi-LoRA Graph Splicing"]
            Synth["Driver-Direct Micro-Synthesizer (<4 MB)<br/>• Tile-Graph Fusion -> Persistent Monokernels<br/>• Direct PTX / SPIR-V / AMDGCN Emitter<br/>• Zero LLVM!"]
            Driver["dlopen() Host Driver Bridge<br/>• NVIDIA: libcuda.so.1 + ptxjitcompiler<br/>• AMD: libhsa / Vulkan RADV<br/>• Intel: libze_loader / Vulkan<br/>• CPU: AVX-512 / NEON"]
            Evo["Autonomous Micro-Autotuner<br/>• Background tile/swizzle evolution<br/>• Formal numeric parity gate<br/>• Pushes winners to Local OCI Registry"]
            Ctrl --> Synth --> Driver
            Evo -.->|"Hot-swap faster cubin/spv"| Driver
            Evo <-->|"Zero-RWX Cache Sync"| AirgapReg
        end
        AirgapStore --> Runtime
    end
```

---

## 3. Deep Technical Design of the Four Inventions

### 3.1 Executable Model Cartridges (`.airgraph` Symbolic Tile Bytecode)

Instead of shipping Python + PyTorch + 150 model implementations inside the serving container, Airlith introduces **`.airgraph`**: a compact, versioned, statically verifiable binary IR packaged alongside `.safetensors` weights.

#### How Any Open-Source Model Becomes a `.airgraph` on Day 0
On the connected side (where PyTorch and Hugging Face already exist), `airlith-export` runs **once** per model release:
1. Traces the model's `prefill` and `decode` step with symbolic dynamic dimensions (`B` = total active tokens in continuous batch, `S` = ragged sequence lengths, `P` = KV block table indices, `L` = active LoRA adapter IDs).
2. Lowers PyTorch ATen ops into **15 canonical, closed-world Airlith Symbolic Tile Operators**:

| Category | Canonical Airlith Tile-IR Primitives | Architectures Covered |
| :--- | :--- | :--- |
| **Linear / Quantized** | `TileGEMM(A, B, scale, zp, fmt)` (`BF16`, `FP16`, `FP8`, `NVFP4`, `INT4/AWQ/GPTQ`, `GGUF Q-blocks`) | All Dense, Quantized, and GGUF models |
| **Sequence Mixing** | `PagedAttn(Q, K_pool, V_pool, block_tbl, mask_cfg)` (MHA, GQA, MQA, MLA latent projection, sliding window) | Llama, Qwen, DeepSeek-V3/R1, Mistral, Gemma |
| **Recurrent / Linear** | `ChunkedSSMScan(x, A, B, C, state_pool)` & `LinearAttnStep` | Mamba / Mamba-2, Jamba, Qwen3-Next / GDN hybrids |
| **Sparse Routing** | `MoERouteTopK` + `GroupedTileGEMM` + `ScatterCombine` | Mixtral, DeepSeek-MoE, Qwen-MoE, Llama-4 |
| **Pointwise / Norm** | `FusedRMSNorm`, `LayerNorm`, `RoPE(1D/2D/MRoPE)`, `ElementwiseDAG` (`SiLU`, `GeLU`, `SwiGLU`, `Softcap`) | All modern Transformers & VLMs |
| **Memory & Adaptation** | `KVCacheWritePaged`, `LoRASegmentedGEMM`, `PatchConv2D` | Multi-LoRA hot-swapping, Vision-Language Models |
| **Distributed** | `CollectiveAllReduce`, `CollectiveAllGather`, `P2PKVTransfer` | Multi-GPU TP, Pipeline Parallelism, Disaggregated Prefill/Decode |

3. Runs a **deterministic verifier** confirming:
   - Every tensor shape algebraically resolves given runtime `(B, max_seq, num_blocks)`.
   - Zero arbitrary host syscalls, zero dynamic code loading, zero unbounded loops (**strictly non-Turing-complete**).
   - Output logits match reference PyTorch within tolerance (`cos_sim > 0.9999`, `max_abs_err < 1e-3`).

#### Security & Operational Payoff
- **Zero Container Churn for New Models:** A newly released architecture (even a hybrid Attention + SSM + MoE + Vision model) requires **zero changes to the ~35 MB Airlith runtime** as long as it decomposes into the 15 canonical primitives.
- **Eliminates `--trust-remote-code` RCE:** Air-gapped security teams no longer have to audit or execute untrusted upstream Python code inside privileged GPU pods. Every `.airgraph` file is purely declarative, inspectable, and cryptographically signable via Cosign.

---

### 3.2 Driver-Direct Micro-Synthesis (Zero SDK, Zero LLVM)

Why did our best-practice `vllm-jit` container still weigh **6.21 GB**? Because it shipped **3.2 GB of NVIDIA userland SDK libraries** (`libcublasLt`, `libcudnn`, `libcusolver`, `libcufft`, `libnccl`) plus **725 MB of LLVM inside Triton**.

Airlith observes a radical fact about every GPU-equipped Linux node: **the host GPU driver already contains an optimizing backend compiler and hardware ISA assembler.**

```mermaid
flowchart LR
    TGraph[".airgraph Symbolic Ops<br/>(~50 KB)"] --> Fusion["Graph Fuser & Tiler<br/>(Rust/Zig — ~1.5 MB)<br/>Identifies Persistent Monokernels"]
    Fusion --> Emitters["Direct IR Micro-Emitters (~2.5 MB, ZERO LLVM!)"]
    Emitters -->|"NVIDIA Node"| PTX["PTX Text Emitter<br/>(mma.sync / wgmma / cp.async / TMA)"]
    Emitters -->|"AMD / Intel / Any GPU"| SPIRV["SPIR-V Binary Emitter<br/>(coopmat / subgroup / joint_matrix)"]
    Emitters -->|"CPU / ARM64 Fallback"| SIMD["Native SIMD Micro-Kernels<br/>(AVX-512 / AVX2 / NEON / SVE2)"]

    PTX -->|"dlopen(libcuda.so.1)<br/>cuModuleLoadDataEx"| HostNV["Host NVIDIA Driver<br/>(libnvidia-ptxjitcompiler.so -> SASS)"]
    SPIRV -->|"dlopen(libvulkan.so.1 / libze_loader.so)"| HostVK["Host AMD / Intel / NVIDIA Driver<br/>(RADV / IGC -> Native GPU ISA)"]
```

#### Why No LLVM Is Needed
LLVM is 700+ MB because it compiles arbitrary C/C++/Rust/Python control flow with SSA optimization, alias analysis, and 20 CPU/GPU targets. Airlith's micro-emitter **only generates structured, affine, hardware-tiled loops for 15 known tensor algebra patterns**:
- **Direct PTX Emission (~1 MB of code):** Emitting valid PTX virtual assembly for warp-tiled MMA (`mma.sync.aligned.m16n8k16`, Hopper `wgmma.mma_async`, Blackwell `tcgen05.mma`), shared-memory XOR swizzling, asynchronous `cp.async` / TMA double-buffering, and fused FlashAttention softmax reductions requires **zero LLVM IR** — the host NVIDIA driver's `libnvidia-ptxjitcompiler.so` handles register allocation, instruction scheduling, and SASS lowering automatically!
- **Direct SPIR-V Binary Emission (~1 MB of code):** SPIR-V is a clean, compact 32-bit word binary format. Generating SPIR-V modules directly with `SPV_KHR_cooperative_matrix` (supported across NVIDIA, AMD RDNA3/4/CDNA, and Intel Arc/Xe!) bypasses `glslc`, `shaderc`, and LLVM completely.
- **Direct Driver Binding (`dlopen`):** At startup, the single static binary probes `/dev/nvidia0`, `/dev/kfd`, and `/dev/dri/renderD*`, dynamically opens ONLY the host driver shared library already mapped into the container (`libcuda.so.1`, `libvulkan.so.1`, `libze_loader.so`, or `libhsa-runtime64.so`), and queries the exact silicon properties (SM/CU count, shared memory per block, warp/wavefront width, tensor-core ISA version, unified memory flag).

#### Total Footprint Budget of the Airlith Container

| Subsystem Inside `airlith:v1` (`FROM scratch`) | Estimated Binary Size |
| :--- | :--- |
| Async HTTP/2 + OpenAI / gRPC Server + Prometheus Metrics (Rust/Hyper) | ~5 MB |
| V1 Token-Budget Continuous Scheduler + PagedAttention + Zero-Overhead Prefix Cache | ~3 MB |
| Native Rust Tokenizer (`tokenizers` + `tiktoken`) + Grammar/JSON FSA Engine (`llguidance`) | ~8 MB |
| `.airgraph` Loader, Verifier, Symbolic Shape Engine, & Multi-LoRA Graph Splicer | ~3 MB |
| Direct PTX + SPIR-V + AMDGCN + CPU SIMD Micro-Emitters & Persistent Monokernel Fuser | ~4 MB |
| Hardware-in-the-Loop Evolutionary Autotuner + OCI Registry v2 Cache Client (`jit-cache-sync`) | ~5 MB |
| Driver-Agnostic Collective / Disaggregated KV Transport (TCP / RDMA / SHM / P2P) | ~4 MB |
| **Total Static Binary (`FROM scratch` Container)** | **~32–45 MB uncompressed (~14–18 MB `zstd`!)** |

**Result:** A **~600×–800× reduction** from the 26–35 GB vLLM container — and **ONE SINGLE IMAGE** runs on NVIDIA x86_64, NVIDIA ARM64 DGX Spark, AMD ROCm, Intel XPU, and CPU!

---

### 3.3 Persistent Monokernels & Autonomous Air-Gapped Kernel Evolution

Shipping a 4 MB micro-emitter without `libcublasLt.so` raises the defining research question: **Can a zero-SDK micro-synthesizer match — or surpass — vendor BLAS libraries in real-world throughput and latency?**

Airlith achieves parity and wins on key regimes via **two compounding techniques**:

#### 1. Whole-Layer Persistent "Monokernels" (Eliminating the HBM & Launch Wall)
During autoregressive decoding (especially at batch sizes 1–32 and on unified-memory edge appliances like DGX Spark), discrete operator execution (`RMSNorm` -> write HBM -> launch `cuBLAS QKV` -> write HBM -> launch `RoPE` -> write HBM -> launch `PagedAttn`...) wastes **20–45% of wall time** on kernel launch jitter and intermediate global memory round-trips.

Because Airlith owns the complete `.airgraph` DAG and emits raw PTX/SPIR-V directly:
- It compiles **cross-operator persistent megakernels** that keep threadblocks resident across an entire transformer layer (or decode loop), coordinating inter-block barriers via fast device atomics / cluster barriers and streaming activations directly through on-chip SRAM/registers.
- For **small-to-medium batches and edge devices (DGX Spark LPDDR5x)**, persistent monokernel fusion **outperforms discrete `cuBLAS` + Python vLLM** because it eliminates host synchronization and cuts memory traffic!

#### 2. Autonomous Air-Gapped Evolutionary Autotuning (Backed by the Local OCI Registry)
Vendor libraries like `libcublasLt.so` spend 600+ MB storing static, offline-tuned heuristic tables across hundreds of shapes and 8 GPU generations. Airlith replaces static bloat with **in-situ, zero-RWX hardware evolution**:

```mermaid
sequenceDiagram
    participant Pod as Airlith Pod (Cold GPU SKU)
    participant Evo as Background Micro-Autotuner
    participant GPU as Local GPU (e.g., DGX Spark sm_121)
    participant Reg as Local Air-Gap OCI Registry

    Pod->>Reg: Pull tuned kernel pack for (tgraph_hash, sm_121)
    Reg-->>Pod: 404 (First time this GPU SKU runs this model)
    Pod->>GPU: Emit safe baseline tile kernels (<2s) -> Start serving immediately!
    loop During idle GPU gaps / 60s calibration budget
        Evo->>Evo: Mutate tile params (BM, BN, BK, stages, swizzle, split-K, warp layout)
        Evo->>GPU: Emit candidate PTX/SPIR-V -> Host driver JIT -> Benchmark latency
        Evo->>GPU: Numeric Parity Gate: max_abs_err(candidate, baseline) < 1e-3
        alt Faster AND Numerically Verified
            Evo->>Pod: Atomic hot-swap kernel pointer in active dispatch table
        end
    end
    Evo->>Reg: Push evolved cubin/spv pack (~2–10 MB OCI artifact)
    Note over Reg: Every future Pod on sm_121 pulls peak-tuned binaries in <100ms!
```

- **Zero Cold-Start Blocking:** Serving begins within ~2 seconds using safe universal baseline tiles.
- **Formal Numerical Guardrail:** No mutated kernel can ever enter production without passing a deterministic bit-bounded equivalence test against the reference baseline kernel on random + boundary tensors.
- **Self-Improving Fleet Memory (Zero RWX):** Once one node discovers the optimal kernel schedule for `(model_tgraph, gpu_sku, quantization_fmt)`, it pushes the ~2–10 MB compiled kernel pack to the local OCI registry. Every other node with that GPU SKU immediately downloads peak-tuned native code in milliseconds!
- **Optional LLM-Guided Kernel Synthesis (Research Extension):** Building on 2025/2026 findings (*Astra*, *GPU Kernel Scientist*), an air-gapped cluster can optionally run a bounded offline optimization `Job` where a local coding LLM proposes higher-level PTX/tile-schedule transformations for novel operators (e.g., a brand-new sparse attention pattern), gated strictly by Airlith's sandboxed compiler, memory-bounds verifier, and numerical parity harness.

---

### 3.4 Capabilities Strictly Beyond vLLM

Dropping Python, PyTorch, and single-vendor SDK lock-in does not merely shrink the container — it unlocks **four capabilities that monolithic vLLM fundamentally cannot provide**:

| New Capability | Why Monolithic vLLM Cannot Do It | How Airlith Achieves It |
| :--- | :--- | :--- |
| **1. Heterogeneous Multi-Vendor Pipeline & Prefill/Decode Disaggregation** | PyTorch + NCCL/RCCL hard-lock a serving pool to one homogeneous GPU vendor | `.airgraph` is hardware-neutral; P2P KV-cache pages (`BF16`/`FP8` raw byte blocks) transfer over standard RDMA/TCP/UCX between an **NVIDIA Prefill node** and an **AMD or Intel Decode node**! |
| **2. Sub-Second Model Hot-Swapping & Edge Scale-to-Zero** | 26 GB image pulls + 20–60s Python/EngineCore init make dynamic swapping impractical | 35 MB container + `mmap`/zero-copy unified memory (DGX Spark) + pre-cached OCI kernels enable **<1–2s cold starts** and millisecond LoRA/model context switching! |
| **3. Zero-RCE Model Supply Chain (No `--trust-remote-code`)** | Novel HF models ship arbitrary Python scripts executed with full Pod privileges | `.airgraph` bytecode is declarative, bounds-checked, and non-Turing-complete — zero Python execution inside the air-gap! |
| **4. Minimal Audit Surface (<10 CVEs)** | 400+ Ubuntu/Debian packages + 100+ Python libraries = endless air-gap CVE waiver churn | Single `FROM scratch` memory-safe Rust/Zig binary with zero OS shell, zero glibc/Python CVEs, and a reproducible SLSA-verified SBOM. |

---

## 4. Comparative Matrix: Today vs. Our Verified Best-Practice Build vs. Airlith

| Dimension | Stock `vllm/vllm-openai` | Verified `vllm-jit` *(Built Today)* | Verified `edge-llama-cuda-ptx` *(Built Today)* | **Airlith *(Proposed Research)*** |
| :--- | :--- | :--- | :--- | :--- |
| **Unpacked Container Size** | 20–35 GB | 6.21 GB | ~996 MB | **~35–45 MB** *(~700× smaller!)* |
| **Initial Air-Gap Seed** | 9.5–12.0 GiB (per vendor) | 3.19 GiB (per vendor) | 642 MiB (NVIDIA only) | **~15–20 MB** *(ALL vendors in 1 image!)* |
| **New Open-Source Model Update** | 10–26 GB container update | ~294 MiB delta update | C++ hand-port + 610 MiB rebuild | **~50 KB `.airgraph` file (0 MB container update!)** |
| **GPU Support** | Separate 26 GB image per vendor | Separate 3.2 GiB base per vendor | NVIDIA only (`vulkan` lacks full features) | **NVIDIA + AMD + Intel + CPU in 1 binary** |
| **Mixed-Vendor Model Pooling** | No (homogeneous only) | No | No | **Yes (heterogeneous PP & Prefill/Decode)** |
| **All vLLM V1 Features (PagedAttn, APC, Multi-LoRA, JSON, TP)** | Yes | Yes | Partial (no Multi-LoRA / V1 APC / day-0 HF) | **Yes (native Rust control plane)** |
| **Cold Start / Edge (DGX Spark)** | 30–90s + 30 GB disk burn | 15–30s + 6.2 GB disk | 2–5s (warm cache) | **<2s + 35 MB disk + zero-copy unified mem** |
| **Security / `--trust-remote-code`** | High risk (arbitrary Python) | High risk (arbitrary Python) | Low risk (fixed C++ models) | **Zero Python RCE (declarative verified IR)** |
| **Maturity / Engineering Effort** | Production today | Verified in `kind` today | Verified in `kind` today | **Research R&D (6–12 mo to production parity)** |

---

## 5. Honest Feasibility Analysis & Hard Engineering Challenges

A credible research proposal must confront its hardest engineering obstacles directly rather than waving them away:

### Challenge 1: Matching Cutting-Edge Tensor-Core Utilization (Hopper WGMMA & Blackwell `tcgen05` TMA)
- **The Risk:** Writing a direct PTX emitter that hits 90%+ of `cuBLASLt` / CUTLASS peak FLOP/s on Hopper (`sm_90`) and Blackwell (`sm_100`/`sm_121`) requires emitting complex asynchronous Tensor Memory Accelerator (TMA) descriptors, warp-group matrix instructions (`wgmma` / `tcgen05`), and carefully pipelined shared-memory barriers.
- **Mitigation:**
  1. **Prioritize decode-bound monokernels first** (where memory bandwidth, not peak tensor-core FLOP/s, is the bottleneck — direct PTX reaches 90–95% of peak HBM/LPDDR5x bandwidth easily!).
  2. **Hybrid Escape Hatch for Prefill GEMMs:** Leverage **NVIDIA's new TileIR / `cuTile` MLIR-free assembler (`tileiras`)** or optional **host-mounted vendor BLAS plugin** ONLY on H100/B200 prefill nodes if prefill throughput trails by >15%, keeping the core container <50 MB!
  3. **Evolutionary Autotuning:** Let hardware-in-the-loop search explore CTA tile sizes, Split-K factors, and pipeline stages automatically on the actual target GPU.

### Challenge 2: Capturing Exotic Day-0 PyTorch Models into `.airgraph`
- **The Risk:** Brand-new Hugging Face models occasionally contain Python control flow (data-dependent routing, dynamic image-tile splitting in VLMs, custom Triton ops) that can cause graph breaks during `torch.export`.
- **Mitigation:**
  - Separate **vision preprocessing / dynamic tokenization** into a tiny sandboxed **WASM component** (`.wasm`, ~100 KB inside the cartridge!) while keeping all GPU tensor math inside the 15 canonical `.airgraph` ops.
  - Because `MoERouteTopK` and `PagedAttn` are **first-class canonical primitives** (not decomposed into raw scatter/gather loops), data-dependent MoE routing and ragged variable-length batching remain **100% static graph nodes** with dynamic runtime shapes!

### Challenge 3: Multi-GPU Collectives Without Shipping 242 MB of `libnccl` / `librccl`
- **The Risk:** Multi-GPU Tensor Parallelism relies heavily on high-bandwidth NVLink / XGMI / InfiniBand AllReduce kernels.
- **Mitigation:**
  - **Intra-Node (NVLink / PCIe P2P):** Direct PTX/SPIR-V custom P2P AllReduce kernels using `cuMemMap` / `cuIpcOpenMemHandle` (identical to vLLM's own `custom_all_reduce`, which ALREADY bypasses NCCL for small-to-medium TP messages because direct P2P kernels have lower latency than NCCL — and weigh only **~50 KB**!).
  - **Inter-Node (Multi-Node TP / Disaggregated KV):** Standard RDMA (`libibverbs` via host `dlopen`) or TCP/UCX ring/tree collectives compiled natively into the Rust runtime (~2 MB).

### Challenge 4: Driver ABI Stability Across Heterogeneous Air-Gapped Fleets
- **The Risk:** Direct `dlopen("libcuda.so.1")` / `libvulkan.so.1` must remain compatible across older and newer host drivers.
- **Mitigation:** Target **CUDA Driver API v11.8+ / v12.0+ stable ABI** for core memory/module functions (`cuInit`, `cuCtxCreate`, `cuMemAlloc`, `cuModuleLoadDataEx`, `cuLaunchKernel`), dynamically querying PTX ISA version (`cuDriverGetVersion`) so the PTX emitter automatically emits the exact highest PTX version supported by the host driver (e.g., PTX 8.0 on older drivers, PTX 8.7+ on CUDA 13 / DGX Spark).

---

## 6. Phased Research & Proof-of-Concept Roadmap

We can validate Airlith empirically right inside this repository on our existing **RTX 4090 + `kind` air-gap lab** without boiling the ocean:

### Stage 1 — "Zero-SDK Proof of Physics" (2–3 Weeks, Verifiable on Local RTX 4090)
- Build a **<10 MB `FROM scratch` Rust prototype** that loads `Qwen2.5-0.5B-Instruct` (`model.safetensors` + a generated `architecture.airgraph`).
- Use **zero CUDA toolkit, zero PyTorch, zero `libcublas`**, calling ONLY `dlopen("libcuda.so.1")`!
- Emit raw PTX text directly from Rust for `RMSNorm`, `RoPE`, `TileGEMM`, `PagedAttn`, and `SwiGLU`, JIT-compiled by the host's `libnvidia-ptxjitcompiler.so`.
- **Success Criterion:** Generate coherent text from `Qwen2.5-0.5B-Instruct` inside a **<15 MB container** running in `kind` on our RTX 4090 with `--network=none`!

### Stage 2 — "Monokernel + Autonomous OCI-Backed Evolution" (4–6 Weeks)
- Add the **V1 Continuous Batching Scheduler + PagedAttention + xGrammar JSON FSA** in Rust.
- Implement **Persistent Decode Monokernel Fusion** and the **Evolutionary Micro-Autotuner** wired directly into our existing `jit-cache-sync` OCI Registry protocol.
- **Success Criterion:** Match or beat our measured `vllm-jit` (`752 tok/s`) and approach `edge-cuda-ptx` (`1,324 tok/s`) at batch 1–32 in a **<35 MB container**, demonstrating live speedups after 60 seconds of autonomous autotuning!

### Stage 3 — "True Multi-Vendor & Heterogeneous Disaggregation" (6–10 Weeks)
- Add the **Direct SPIR-V Cooperative Matrix Emitter** (targeting AMD RADV + Intel Level Zero/Vulkan + NVIDIA Vulkan) and the **Connected `torch.export` -> `.airgraph` Transpiler** covering Llama, Qwen, DeepSeek-MoE, and VLMs.
- Demonstrate a **single ~35 MB container** serving Prefill on an NVIDIA GPU and Decode on an AMD/Intel/CPU node inside the exact same Kubernetes cluster!

---

## 7. Conclusion

The 26 GB vLLM container is not an unavoidable law of physics — it is an artifact of bundling a **10-year-old imperative Python training ecosystem** and **static multi-generation vendor SDKs** into a deployment runtime that only executes **~15 mathematical primitives**.

Our live experiments in `kind` proved that best-practice container engineering (`vllm-jit` + OCI delta sync + Zero-RWX OCI JIT caching) delivers immediate production relief today (**26–35 GB -> 6.21 GB disk**, **294 MiB update deltas**, **56 ms Triton cache restores**). **Airlith** shows the path beyond that floor: by moving model definitions into **~50 KB declarative `.airgraph` cartridges**, emitting **PTX/SPIR-V directly to the host GPU driver's built-in compiler**, and **evolving hardware-specific persistent monokernels inside the air-gap**, we can collapse the universal multi-vendor LLM runtime to **~35 MB** — finally restoring containers to what they were always meant to be, while unlocking heterogeneous multi-vendor pooling, sub-second edge boot on DGX Spark, and a zero-RCE air-gapped supply chain.

---

## References & Related Prior Art

1. Kwon et al., *"Efficient Memory Management for Large Language Model Serving with PagedAttention"* (SOSP 2023) & **vLLM V1 Architecture** (2025–2026).
2. Tillet et al., *"Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations"* (MAPL 2019).
3. NVIDIA **TileIR / cuTile** (`cuda_tile` MLIR dialect & `tileiras`, CUDA 13.1+, 2025–2026).
4. **tinygrad** — Minimalist lazy-evaluation tensor runtime and kernel compiler without PyTorch/CUDA SDK dependencies.
5. **IREE / MLIR** & **Apache TVM / MLC-LLM** — Portable graph compilation to `.vmfb` / native GPU runtimes.
6. **Persistent GPU Monokernels / Megakernels** for low-latency LLM decoding (2025–2026 systems literature).
7. **Astra** & **GPU Kernel Scientist** — Multi-agent / evolutionary GPU kernel synthesis and autotuning using hardware timing feedback (arXiv 2025–2026).
8. *"Characterizing WebGPU Dispatch Overhead for LLM Inference Across Four GPU Vendors"* (arXiv, Feb 2026).
9. **eBPF for GPU Observability & Device Bytecode Compilation** (Linux Plumbers Conference / `eInfer`, 2025–2026).
10. **Kubernetes KEP-4639** (*OCI Images as VolumeSource*, Stable in K8s v1.36, 2026).
