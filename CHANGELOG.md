# Changelog

All notable changes to **TESSERA** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.6.0] - 2026-12-22

### Added
- **2×-Compact BF16-Packed KV Cache (`PTX 8.0` & `SPIR-V 1.3`):** Packed BF16 KV cache storage across both NVIDIA CUDA (`st.global.u16`) and AMD/Intel Vulkan SPIR-V (`u32`-packed BF16 pairs requiring zero `VK_KHR_shader_float16_int8`). Halves KV VRAM and memory bandwidth (`Qwen3-0.6B` `16×2048` drops `7.17 GiB` → `3.58 GiB`; `Gemma 4 E2B` `16×2048` drops `1.15 GiB` → `576 MiB`).
- **Dynamic Global Radix Prefix Cache (`kv_alloc.rs`, `MAX_BATCH_SIZE = 32`):** Global physical block pool (`KV_BLOCK_SIZE = 16`) with chained block hashing, Copy-on-Write prefix deduplication, reference counting, and LRU eviction.
- **Full OpenAI Sampling Engine & Token-Level JSON Schema FSM (`sampler.rs`):**
  - `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`, deterministic `xorshift64*` `seed`, and mid-token-safe custom `stop` strings.
  - Stack-based deterministic JSON Schema FSM supporting nested `object`, `string`, `integer`, `number`, `boolean`, `null`, `enum`, and `array` constraints with fast two-stage top-256 shortlist masking.
- **OpenAI API Completeness (`server.rs`):**
  - OpenAI `tools` / function calling (`tool_calls` structured output).
  - `POST /v1/completions` raw completion endpoint.
  - `enable_thinking` toggle returning structured `reasoning_content` (Qwen3 & Gemma 4).
  - SSE `stream_options.include_usage` chunk emission.
- **Production HTTP Server, Security & Observability:**
  - Bounded worker thread pool (`--http-workers 64`), HTTP/1.1 Keep-Alive, `30 s`/`180 s` socket timeouts, `4 MiB` body cap (`413`), and scheduler queue backpressure (`--max-queue 256` → `503`).
  - Constant-time Bearer API-key authentication (`--api-key` / `TESSERA_API_KEY`).
  - Split Kubernetes probes (`/health/live`, `/health/ready`) and graceful `SIGTERM`/`SIGINT` request draining.
  - Native Prometheus `/metrics` endpoint (`metrics.rs`) exposing request counters, token throughput, TTFT/TPOT histograms, KV pool utilization, and Radix prefix cache hit metrics.
- **Cryptographic Cartridge Integrity (`crypto.rs`, `tgraph.rs`, `export_tgraph.py`):**
  - Zero-dependency FIPS 180-4 SHA-256 (`ops_sha256`) tamper detection and optional RFC 2104 HMAC-SHA256 signature verification (`--signing-key` / `TESSERA_SIGNING_KEY`).
- **Zero-Copy `libc::mmap` Host PLE & Persistent `.tq4` Weight Cache (`engine.rs`):**
  - Maps Gemma 4's `4.48 GiB` PLE table directly from SafeTensors (`0` VRAM, `0` heap copy).
  - Saves/loads pre-quantized `Q4_G32` tensors to `/cache/tessera/*.tq4` for **`0.0 ms` re-quantization** on warm boot (`0.97 s` Gemma 4 E2B on AMD RX 7900 XT; `2.30 s` on RTX 4090; `0.44 s` Qwen2.5 in `kind`).
- **Production Kubernetes & Multi-Arch Release Engineering:**
  - Added `PodDisruptionBudget`, Prometheus Operator `ServiceMonitor`, `HorizontalPodAutoscaler`, `terminationGracePeriodSeconds: 45`, Secret-backed `TESSERA_API_KEY`/`TESSERA_SIGNING_KEY`, and hardened non-privileged `securityContext` (`readOnlyRootFilesystem`, `drop: [ALL]`) to `charts/universal-llm-serving/`.
  - Multi-arch `linux/amd64` + `linux/arm64` (NVIDIA DGX Spark) support in `Dockerfile`, `Dockerfile.universal`, `cuda_driver.rs`, `vulkan_driver.rs`, and `Makefile`.
  - Automated end-to-end CI test suite (`tools/audit/test_tessera_suite.py`) and GitHub Actions CI, security, and release pipelines.

### Fixed
- **`jit-cache-sync` (`v0.1.2`):** Excluded node-local `*.tq4` quantized weight caches and `*.tmp` files from lightweight OCI JIT kernel cache tarballs, preventing sidecar `OOMKilled` (`256Mi` limit) while preserving fast persistent RWO PVC `.tq4` warm boots.
- **SPIR-V Validation:** All `42/42` emitted SPIR-V 1.3 shaders pass `spirv-val --target-env vulkan1.2` cleanly.

## [0.5.0] - 2026-12-22

### Added
- **Universal Open-Source Model Architecture Support (`tessera.tgraph.v2`):**
  - Backwards-compatible upgrade supporting Llama 2/3, Qwen 2/2.5/3, Mistral/Mixtral, Phi-3/4, DeepSeek, Gemma 2/3, and **Google Gemma 4 (`E2B`/`E4B` PLE, `26B-A4B` MoE, `31B` Dense)**.
  - Added universal `PagedAttn` (`head_dim=64/128/256/512`, sliding window, cross-layer KV sharing), proportional p-RoPE, per-head QK-Norm & weightless V-Norm, `GeGLU`, `ElemScale`, `CopySlice`, `LogitSoftcap`, `MoERouter`, `MoEExperts`, and Metaspace BPE (`262K` vocab) tokenizer.
  - Automatic host-RAM offload for oversized PLE embedding tables (`4.48 GiB -> 0 VRAM`).
- Verified live across NVIDIA RTX 4090, AMD Radeon RX 7900 XT (zero ROCm), and Intel Raptor Lake UHD (zero oneAPI) with 100% character-for-character output parity.

## [0.4.0] - 2026-12-22

### Added
- **On-the-Fly Multi-Threaded `Q4_G32` INT4 Quantization:** Quantizes raw Hugging Face BF16/F16/F32 SafeTensors directly at boot with zero offline GGUF conversion (`3.2×` VRAM bandwidth reduction).
- **True Continuous Multi-Request Batching (`B=1..16`) & Chunked-Prefill GEMM:** Iteration-level scheduler, per-shape CUDA Graph & static Vulkan Command Buffer caching, pushing throughput to `2,674 tok/s` (AMD RX 7900 XT) and `1,606 tok/s` (NVIDIA RTX 4090).

## [0.3.0] - 2026-12-22

### Added
- 2-shape hardware-in-the-loop kernel autotuning (`0.00e0` parity verification), automatic Tile-IR op fusion (`FusedResidualRMSNorm` + `FusedGateUpAct`), 2-stage parallel GPU `argmax`, Vulkan subgroup reductions (`OpGroupNonUniformFAdd`), and exact PagedAttention KV prefix caching.

## [0.2.0] - 2026-12-22

### Added
- **Multi-Vendor Vulkan SPIR-V 1.3 Backend (`dlopen(libvulkan.so.1)`):** Pure-Rust binary SPIR-V synthesizer enabling a single `tessera-zero-sdk:universal` image across NVIDIA, AMD RDNA (RADV), and Intel Arc/UHD (ANV) with zero CUDA, ROCm, or oneAPI SDKs.

## [0.1.0] - 2026-12-22

### Added
- **Option 1 (Modular Air-Gap Best Practices):** Stratified `vllm-jit` (`6.21 GB` vs `26 GB` stock, `294 MiB` update delta), virtual-PTX `edge-llama-cuda-ptx`, `edge-llama-vulkan`, zero-dependency Go CLIs (`airgap-sync`, `jit-cache-sync`), Universal Helm Chart (RWO PVCs only, zero RWX), and local `kind` air-gap simulation lab.
- **Option 2 (TESSERA Zero-SDK Research Engine):** Initial `FROM scratch` pure-Rust PTX driver-direct engine (`5.97 MB`), declarative `.tgraph` cartridge exporter, and architecture whitepaper (`docs/whitepaper-tessera.md`).

[0.6.0]: https://github.com/jfelixfalcon/TESSERA/releases/tag/v0.6.0
[0.5.0]: https://github.com/jfelixfalcon/TESSERA/releases/tag/v0.5.0
[0.4.0]: https://github.com/jfelixfalcon/TESSERA/releases/tag/v0.4.0
[0.3.0]: https://github.com/jfelixfalcon/TESSERA/releases/tag/v0.3.0
[0.2.0]: https://github.com/jfelixfalcon/TESSERA/releases/tag/v0.2.0
[0.1.0]: https://github.com/jfelixfalcon/TESSERA/releases/tag/v0.1.0
