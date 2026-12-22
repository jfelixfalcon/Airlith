# Brainstorm: Rethinking vLLM for Air-Gapped Environments (Solving the 26 GB Container Problem)

> **Core Premise:** A 26 GB container image violates almost every principle of containerization (minimal attack surface, fast distribution, single responsibility, immutable thin layers). Rather than accepting a 26 GB tarball as "just how AI works," this document maps out **six fundamentally different architectural approaches** to deliver the capabilities vLLM provides at a fraction of the size and transfer cost.

See also: [what-is-vllm.md](what-is-vllm.md) for the technical breakdown of vLLM's features and why its official image reaches 26 GB.

---

## The Mental Shift: Separate 3 Concerns That vLLM Mash-Bundles Together

Every LLM deployment actually consists of three lifecycles with completely different sizes and change frequencies:

```mermaid
flowchart LR
    A["1. Hardware Runtime<br/>CUDA Driver / cuBLAS / NCCL<br/>Changes: Yearly"] --> B["2. Inference Engine<br/>Server Binary / Scheduler / API<br/>Changes: Monthly"]
    B --> C["3. Model Weights<br/>Safetensors / GGUF<br/>Changes: Per Model Release"]
```

`vllm/vllm-openai` jams **Layer 1 (for 7 different GPU generations, twice!) + Compilers + PyTorch + Layer 2** into a single 26 GB blob. Every viable solution attacks this from one or more angles: **replace Layer 2**, **decouple Layer 1 from Layer 2**, **strip dead code**, or **change how bytes cross the air-gap**.

---

## Approach 1: Drop Python & PyTorch Completely — Native Compiled Inference Engines
**Target Container Size:** **~100 MB – 1.5 GB** (a **17× to 250× reduction** from 26 GB)

Instead of shipping Python + PyTorch + Triton/LLVM + CUDA Toolkit, use a compiled **C++ or Rust** inference engine that exposes the exact same **OpenAI-compatible HTTP API** (`/v1/chat/completions`, `/v1/embeddings`, tool calling, JSON structured outputs).

### Leading Candidates

#### A. `llama.cpp` (`llama-server`) — Ultra-Minimal C/C++
- **How small can it get?**
  - CPU or Vulkan minimal image: **~50–150 MB**
  - Custom multi-stage CUDA build (targeting your exact GPU arch `CMAKE_CUDA_ARCHITECTURES` + copying only `libcudart`, `libcublas`, `libcublasLt`): **~350–500 MB**
  - Official `ghcr.io/ggml-org/llama.cpp:server-cuda`: ~2–2.5 GB compressed
- **What you keep:** OpenAI-compatible API, FlashAttention, KV cache quantization, speculative decoding, grammar/JSON-schema structured outputs, tool calling, vision/multimodal models, prompt caching, multi-GPU split, and slotted concurrent batching (`--parallel N`).
- **Model format:** Single-file **GGUF** (which is itself ideal for air-gapping: 1 file, built-in metadata & tokenizer, checksum-friendly, flexible quantization `Q4_K_M` to `Q8_0` / `FP16`).
- **Where it falls short:** Throughput trails vLLM at high concurrency (>20–30 simultaneous requests) because slot-based batching is less flexible than vLLM's PagedAttention; no multi-node TP or native FP8/Marlin datacenter kernels.

#### B. `mistral.rs` — High-Performance Rust Engine *With* PagedAttention
- **How small can it get?** **~400 MB – 2 GB** (single Rust binary + minimal CUDA runtime libs, zero Python, zero PyTorch).
- **What you keep:** **True PagedAttention**, continuous batching, prefix caching, OpenAI-compatible HTTP server, Safetensors + GGUF + AWQ/GPTQ + In-Situ Quantization (ISQ), LoRA adapters, speculative decoding, tool calling, vision models, multi-GPU tensor parallelism.
- **Where it falls short:** Smaller community/ecosystem than vLLM or `llama.cpp`; bleeding-edge Hugging Face architectures may take slightly longer to land.

#### C. Specialized Lightweight Engines (When Splitting Workloads)
- **Hugging Face TEI (Text Embeddings Inference):** Rust binary for embeddings & rerankers (~500 MB–1.5 GB, far faster and leaner than vLLM for vector workloads).
- **MLC-LLM (TVM Ahead-of-Time Compilation):** Compiles model + GPU kernels AOT specifically for your target GPU — tiny runtime footprint, zero JIT compiler needed at runtime.
- **ONNX Runtime GenAI:** Lean C++ runtime for standard transformer models on CPU/GPU.

---

## Approach 2: "Un-Monolith" vLLM — Decouple the Immutable GPU Base from a Thin App Container
**Target App Container Size:** **~100 MB – 500 MB** (keeping 100% genuine vLLM!)

If you **truly need vLLM**, challenge the assumption that every container must carry its own private copy of CUDA + cuDNN + NCCL + PyTorch.

### Option 2A: Host-Mounted / Shared-PVC Read-Only ML Runtime
In an air-gapped enclave, you typically control the GPU nodes tightly. Place the slow-changing runtime stack (CUDA libs + PyTorch venv or read-only SquashFS/EROFS bundle) **once** on the host or a shared read-only PVC (e.g., `/opt/ml-runtime/cu128-torch27`), and mount it into a tiny vLLM container.

```mermaid
flowchart TB
    subgraph Node["Air-Gapped GPU Node"]
        HostRuntime["Read-Only Shared Runtime<br/>/opt/ml-runtime/cu128-torch27<br/>(Updated 1–2×/year)"]
        Models["Read-Only Model Store<br/>/data/models"]
        subgraph Pod["Thin vLLM Container (~200–400 MB)"]
            App["vLLM Code + Target-Arch Extensions<br/>PYTHONPATH=/opt/ml-runtime/..."]
        end
        HostRuntime -.->|"RO Bind Mount / PVC"| Pod
        Models -.->|"RO Bind Mount / PVC"| Pod
    end
```

- **Pros:** Keeps 100% upstream vLLM capabilities; container images become truly thin (~200–400 MB) and fast to scan, sign, and ship; multiple AI services on the node share the exact same runtime copy in page cache.
- **Cons:** Couples container to a versioned runtime ABI on the host/PVC (must version-tag runtime mounts carefully, e.g., `v2026.1`); breaks strict "container runs identically on any random laptop" portability — which rarely matters in controlled air-gaps!

### Option 2B: NVIDIA CDI + Host CUDA Library Injection
Use NVIDIA Container Toolkit's **Container Device Interface (CDI)** to expose host-installed CUDA runtime libraries (`libcudart`, `libcublas`, `libnccl`) into containers instead of duplicating gigabytes of CUDA libs inside every AI image.

---

## Approach 3: Keep Containers, Fix the Transfer — Layered OCI Delta Sync (Stop Using `docker save`)
**Initial Transfer:** ~4–10 GB (once) | **Subsequent Update Transfers:** **~150 MB – 600 MB**

Many air-gap pain points come from exporting monolithic `.tar` archives (`docker save`) where every small upgrade re-ships the entire 26 GB image.

### How It Works
1. **Stratify Your Custom Dockerfile by Change Frequency:**
   - **Layer 1 (Annual):** Base OS + stripped CUDA runtime
   - **Layer 2 (Semi-Annual):** Target-arch PyTorch
   - **Layer 3 (Monthly):** vLLM + Python server code (only ~200–500 MB!)
2. **Use Content-Addressable OCI Layouts + Delta Diffing:**
   - Instead of `docker save`, sync into an **OCI layout directory** using **`skopeo`**, **`regctl`**, **`hauler`**, or **`zarf`**.
   - Track which blob digests (`sha256:...`) already exist inside your air-gapped registry (Harbor, Zot, Distribution).
   - Export **only missing blobs** for each release!
3. **Switch Compression from Gzip to `zstd` / `zstd:chunked`:**
   - Better compression ratio on binary wheels & `.so` files (often cutting transfer size by 30–50% vs. gzip and 65%+ vs. uncompressed).
   - `containerd` 1.5+ unpacks `zstd` in parallel (~2.5–3× faster cold starts on GPU nodes).

- **Pros:** Zero compromise on container isolation, K8s compatibility, or vLLM features; solves the *recurring transfer* pain across ALL your containers, not just vLLM.
- **Cons:** Still consumes multi-GB storage inside the air-gapped registry and node disk (though deduplicated across images).

---

## Approach 4: Bespoke Single-Target "Diet vLLM" Build
**Target Container Size:** **~4–7 GB uncompressed / ~2–3 GB compressed** (down from 26 GB / 10 GB)

If you must ship a self-contained vLLM container, build it strictly for **your** hardware instead of NVIDIA's entire 10-year catalog:

1. **Compile for ONE GPU Architecture:** Set `TORCH_CUDA_ARCH_LIST="8.9"` (e.g., L40S) or `"8.0"` (A100) or `"9.0"` (H100) when building PyTorch/vLLM/FlashAttention — strips ~60–75% of compiled CUDA fatbinary bloat.
2. **Eliminate Duplicate CUDA Stacks:** Don't ship both `/usr/local/cuda` AND `site-packages/nvidia/*` pip wheels. Use one minimal runtime base (`nvidia/cuda:*-base`) + exact `.so` libraries required.
3. **True Multi-Stage Runtime (No `devel` Tools):** Drop `nvcc`, C++ compilers, headers, static `.a` libraries, tests, docs, and pip/apt caches. (Run with `--enforce-eager` or pre-compiled kernels if eliminating runtime JIT compilation.)
4. **Prune Unused Subsystems:** Drop `ray` (if single-node), drop unused multimodal/audio codecs (`opencv`, `librosa`), strip debug symbols (`strip --strip-unneeded`), and drop unused attention backends.
5. **Re-compress with `zstd -19`** for transfer media.

- **Pros:** Still a standard, self-contained OCI container running genuine vLLM; dramatically smaller CVE surface and transfer weight.
- **Cons:** Requires maintaining a custom build pipeline (CI job with a GPU or cross-compile build runner on the connected side).

---

## Approach 5: Question the Container Itself — Air-Gap-Native Packaging
**Target Artifact Size:** **~50 MB (native binary)** to **~3–6 GB (SquashFS `.sif`, zero unpack)**

In air-gapped HPC, defense, and enterprise enclaves, Docker/OCI containers are sometimes the wrong packaging abstraction for multi-GB GPU runtimes:

| Format | How It Works | Air-Gap Advantage |
| :--- | :--- | :--- |
| **Apptainer / Singularity (`.sif`)** | Single compressed read-only SquashFS image | Runs directly from compressed file (**zero 26 GB unpack** to `/var/lib/docker`), native `--nv` host GPU/CUDA integration, built-in cryptographic signing |
| **Offline Wheelhouse (`uv` / `pip`)** | Local directory of wheels + pinned lockfile installed onto host/venv | Only the changed `vllm-*.whl` (~100–200 MB) crosses the air-gap; zero OS/base-image duplication |
| **Nix Flake Closure (`nix copy`)** | Content-addressed dependency graph | Exact reproducible delta transfers (`nix copy --from ...`), bit-for-bit verifiable, shared store across all apps |
| **Static/Native Binary + `systemd`** | `llama-server` or `mistral.rs` deployed like nginx | ~50–200 MB total; zero container runtime overhead; trivial security audit |

---

## Approach 6: Hybrid / Tiered Serving + Build-Inside-Airgap

Two orthogonal force-multipliers that pair well with any approach above:

1. **Right-Size the Engine per Workload (Don't Use One Hammer for Everything):**
   - Embeddings / Reranking -> **TEI** or **ONNX Runtime** (~200–800 MB)
   - Low/Medium-QPS Chat, Code, Internal Agents -> **`llama.cpp`** or **`mistral.rs`** (~350 MB–1.5 GB)
   - High-QPS Multi-Tenant / Massive MoE (only if actually needed) -> **Diet vLLM** or **Thin vLLM**
2. **Build Inside the Air-Gap:**
   - Mirror minimal source tarballs + incremental Python/Rust/apt package deltas across the air-gap (tens of MBs per update) and run your `Dockerfile` build inside the enclave against locally cached base images.

---

## Side-by-Side Comparison Matrix

| Approach | Uncompressed Image Size | Per-Update Air-Gap Transfer | Keeps 100% vLLM Features? | High Concurrency (100+ reqs) | CVE / Audit Footprint | Build/Ops Effort |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline: Official `vllm-openai`** | ~20–26 GB | ~9–26 GB | Yes | Excellent | Very High | Low |
| **1A. `llama.cpp` minimal CUDA** | **~350–500 MB** | **~150–250 MB** | No (covers ~80% of common needs) | Moderate (best <25–30) | **Very Low** | Low–Med |
| **1B. `mistral.rs` minimal CUDA** | **~500 MB–2 GB** | **~200–800 MB** | Mostly (has PagedAttention + OpenAI API) | High | **Low** | Low–Med |
| **2. Thin vLLM + Host/PVC Runtime** | **~200–400 MB** (+ shared base) | **~100–300 MB** | Yes | Excellent | Low (app) / Med (host) | Medium |
| **3. Stratified OCI Delta Sync (`skopeo`/`hauler`)** | ~8–20 GB (in registry) | **~150–600 MB** | Yes | Excellent | Medium–High | Low–Med |
| **4. Single-Arch "Diet vLLM"** | **~4–7 GB** | **~2–3 GB** (or ~300 MB w/ deltas) | Yes (for target GPU) | Excellent | Medium | High (custom CI build) |
| **5. Apptainer `.sif` / Native Binary** | **~50 MB – 5 GB** (no unpack) | **~50–300 MB** | Depends on engine | Depends on engine | Low | Medium (non-K8s) |

---

## Questions to Answer Before Building Our Implementation Plan

To narrow these 6 directions down to the single best architecture (or hybrid combination) for your environment, let's clarify:

1. **Your Hardware:** What exact GPUs live inside the air-gap (e.g., L40S, A100, H100, L4, RTX, CPU-only), and how many GPUs per server?
2. **Your Workload:** What models are you running (e.g., 8B, 32B, 70B, vision, embeddings), and roughly how many **concurrent** users/requests must you serve?
3. **Why vLLM Today?** Is your stack hard-coded to vLLM internals (e.g., Ray, Multi-LoRA, FP8, custom Python hooks), or do your apps simply call an **OpenAI-compatible HTTP endpoint**?
4. **Your Platform & Transfer Pipe:** Are you deploying to Kubernetes, Docker/Podman, or bare metal? How do artifacts cross the air-gap (physical media, data diode, size caps, internal registry like Harbor/Nexus)?
5. **Security & Compliance:** Do you have strict CVE scanning / SBOM / distroless / FIPS / image-size policies that containers must pass?
