# Changelog

All notable changes to **Airlith** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.7.0] - 2026-12-24

### Added
- **Pure-Rust SIMD CPU Fallback Backend (`cpu_backend.rs`, `--backend cpu` / `--allow-cpu-fallback`):**
  - Runtime-dispatched x86_64 AVX-512F / AVX2+FMA and aarch64 NEON SIMD `Q4_G32` & `BF16` GEMV/GEMM kernels with `std::thread::scope` row parallelism and full `CompiledOp` parity (causal LLMs, MoE, and bidirectional encoders).
  - Fail-closed default on `--backend auto` (GPU pods never silently degrade to CPU unless `--allow-cpu-fallback` is explicitly set). Added `values-airlith-cpu.yaml` Helm preset.
- **Self-Contained, Page-Aligned, Signed `.airpack` Model Bundles (`airpack.rs`, `--pack`):**
  - Single-file `APAK0001` bundle containing `.airgraph` + `tokenizer.json` + pre-quantized `Q4_G32` linear weights + all non-Q4 BF16/F32 tensors (embeddings, tied `embed_tokens`, norms, biases, scalars, and 4096-byte aligned zero-copy `mmap` PLE tables) with per-section SHA-256 verification and Ed25519/HMAC manifest signatures.
  - Eliminates shipping raw BF16 SafeTensors across air gaps (~3–4× smaller transfer) with `0 ms` startup re-quantization; supported directly by `--model /models/foo.airpack` and `export_graph.py --pack-airpack`.
- **Asymmetric Ed25519 Multi-Key Cartridge Signing & Full Manifest Integrity (`crypto.rs`, `graph.rs`, `export_graph.py`):**
  - Offline Ed25519 signing (`--ed25519-keygen`, `--sign-cartridge`, `export_graph.py --ed25519-key`) and multi-key runtime trust (`--ed25519-pubkey`, `--ed25519-trust-dir`, `AIRLITH_ED25519_PUBKEYS`) for zero-downtime key rotation (dual-signing supported on both `.airgraph` and `.airpack`).
  - Full canonical `manifest_sha256` covering metadata, `dims`, `tokens`, `buffers`, all numeric op hyperparameters (bit-exact IEEE-754 f32), and optional `artifacts_sha256` file digests.
- **Authenticated `/v1/status`, GPU VRAM Reclamation, & Opt-In Model Hot-Swapping (`cuda_driver.rs`, `cuda_backend.rs`, `vulkan_driver.rs`, `engine.rs`, `server.rs`):**
  - Implemented full CUDA (`cuMemFree_v2`, `cuModuleUnload`, `cuStreamDestroy_v2`, `cuCtxDestroy_v2`, `cuMemGetInfo_v2`) and Vulkan (`vkDestroy*`, `vkFreeMemory`, `vkDeviceWaitIdle`) `Drop` teardown and VRAM telemetry (`airlith_vram_used_bytes`, `airlith_vram_total_bytes`).
  - Added authenticated `GET /v1/status` (backend, GPU/CPU memory, active model, `.airpack`/`.tq4` hit, Radix prefix hit ratio, pinned KV blocks, queue depth) and opt-in admin control plane (`--enable-admin-api --admin-key ... --models-root ...`) supporting `GET /v1/admin/models`, `POST /v1/admin/load` (drain → drop VRAM → load with automatic rollback & path-traversal confinement), and `POST /v1/admin/prefix/unpin`.
- **OpenAI `/v1/embeddings` Endpoint & Bidirectional Encoder Support (`engine.rs`, `tokenizer.rs`, `ptx_emitter.rs`, `spirv_emitter.rs`, `export_graph.py`):**
  - Added `POST /v1/embeddings` (`float` and `base64` encoding + Matryoshka `dimensions` truncation + L2 normalization).
  - Supports both causal decoder embedders (`Qwen3-Embedding`, last-token pooling) AND bidirectional encoders (`bge`/BERT, `nomic-embed`, `EmbeddingGemma`, mean/CLS pooling) via new `LayerNorm`, `PosEmbedAdd`, and `ElemAct` PTX/SPIR-V/CPU ops (`45/45` `spirv-val` clean shaders) plus a pure-Rust **WordPiece** tokenizer in `tokenizer.rs`.
- **W3C `traceparent` & Zero-Dependency OTLP/HTTP JSON Tracing (`tracing.rs`, `server.rs`, Helm chart):**
  - Extracts incoming W3C `traceparent`, echoes `X-Trace-ID` & `traceparent` (with CORS expose/allow headers), and optionally emits non-blocking OTLP/HTTP JSON spans (`--otlp-endpoint`) with queue wait, prefill vs. decode latency, Radix prefix reused tokens, and output token counts.
  - Added Helm chart values for `tracing.otlpEndpoint`, `security.ed25519PubkeysConfigMapName`, `auth.adminApiEnabled`, and `networkPolicy.allowOtlpCIDR`.
- **Capped Prefix Cache Pinning (`prompt_cache_key`) & Pure-Rust Regex DFA + EBNF/GBNF Grammar Decoding (`kv_alloc.rs`, `grammar.rs`, `sampler.rs`):**
  - Bounded prefix pinning (`--max-pinned-kv-ratio 0.35`, `prompt_cache_key`, `airlith_kv_cache_blocks_pinned`) protecting repeated system prompts under burst traffic without KV pool deadlock; fixed tool/JSON guidance insertion to append after leading system prompts rather than busting cached prefixes.
  - Added dead-state-pruned byte-level `RegexDfa` (`response_format: {"type": "regex"}`, `guided_regex`, and JSON Schema `"pattern"`) and first-byte-bitmask-pruned `EbnfGrammar` (`response_format: {"type": "grammar"}`, `guided_grammar`) for syntactically guaranteed SQL, YARA, and DSL outputs.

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
  - Constant-time Bearer API-key authentication (`--api-key` / `AIRLITH_API_KEY`).
  - Split Kubernetes probes (`/health/live`, `/health/ready`) and graceful `SIGTERM`/`SIGINT` request draining.
  - Native Prometheus `/metrics` endpoint (`metrics.rs`) exposing request counters, token throughput, TTFT/TPOT histograms, KV pool utilization, and Radix prefix cache hit metrics.
- **Cryptographic Cartridge Integrity (`crypto.rs`, `tgraph.rs`, `export_graph.py`):**
  - Zero-dependency FIPS 180-4 SHA-256 (`ops_sha256`) tamper detection and optional RFC 2104 HMAC-SHA256 signature verification (`--signing-key` / `AIRLITH_SIGNING_KEY`).
- **Zero-Copy `libc::mmap` Host PLE & Persistent `.tq4` Weight Cache (`engine.rs`):**
  - Maps Gemma 4's `4.48 GiB` PLE table directly from SafeTensors (`0` VRAM, `0` heap copy).
  - Saves/loads pre-quantized `Q4_G32` tensors to `/cache/airlith/*.tq4` for **`0.0 ms` re-quantization** on warm boot (`0.97 s` Gemma 4 E2B on AMD RX 7900 XT; `2.30 s` on RTX 4090; `0.44 s` Qwen2.5 in `kind`).
- **Production Kubernetes & Multi-Arch Release Engineering:**
  - Added `PodDisruptionBudget`, Prometheus Operator `ServiceMonitor`, `HorizontalPodAutoscaler`, `terminationGracePeriodSeconds: 45`, Secret-backed `AIRLITH_API_KEY`/`AIRLITH_SIGNING_KEY`, and hardened non-privileged `securityContext` (`readOnlyRootFilesystem`, `drop: [ALL]`) to `charts/universal-llm-serving/`.
  - Multi-arch `linux/amd64` + `linux/arm64` (NVIDIA DGX Spark) support in `Dockerfile`, `Dockerfile.universal`, `cuda_driver.rs`, `vulkan_driver.rs`, and `Makefile`.
  - Automated end-to-end CI test suite (`tools/audit/test_airlith_suite.py`) and GitHub Actions CI, security, and release pipelines.

### Fixed
- **`jit-cache-sync` (`v0.1.2`):** Excluded node-local `*.tq4` quantized weight caches and `*.tmp` files from lightweight OCI JIT kernel cache tarballs, preventing sidecar `OOMKilled` (`256Mi` limit) while preserving fast persistent RWO PVC `.tq4` warm boots.
- **SPIR-V Validation:** All `42/42` emitted SPIR-V 1.3 shaders pass `spirv-val --target-env vulkan1.2` cleanly.

## [0.5.0] - 2026-12-22

### Added
- **Universal Open-Source Model Architecture Support (`airlith.graph.v2`):**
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
- **Multi-Vendor Vulkan SPIR-V 1.3 Backend (`dlopen(libvulkan.so.1)`):** Pure-Rust binary SPIR-V synthesizer enabling a single `airlith-zero-sdk:universal` image across NVIDIA, AMD RDNA (RADV), and Intel Arc/UHD (ANV) with zero CUDA, ROCm, or oneAPI SDKs.

## [0.1.0] - 2026-12-22

### Added
- **Option 1 (Modular Air-Gap Best Practices):** Stratified `vllm-jit` (`6.21 GB` vs `26 GB` stock, `294 MiB` update delta), virtual-PTX `edge-llama-cuda-ptx`, `edge-llama-vulkan`, zero-dependency Go CLIs (`airgap-sync`, `jit-cache-sync`), Universal Helm Chart (RWO PVCs only, zero RWX), and local `kind` air-gap simulation lab.
- **Option 2 (Airlith Zero-SDK Research Engine):** Initial `FROM scratch` pure-Rust PTX driver-direct engine (`5.97 MB`), declarative `.airgraph` cartridge exporter, and architecture whitepaper (`docs/whitepaper-airlith.md`).

[0.6.0]: https://github.com/jfelixfalcon/Airlith/releases/tag/v0.6.0
[0.5.0]: https://github.com/jfelixfalcon/Airlith/releases/tag/v0.5.0
[0.4.0]: https://github.com/jfelixfalcon/Airlith/releases/tag/v0.4.0
[0.3.0]: https://github.com/jfelixfalcon/Airlith/releases/tag/v0.3.0
[0.2.0]: https://github.com/jfelixfalcon/Airlith/releases/tag/v0.2.0
[0.1.0]: https://github.com/jfelixfalcon/Airlith/releases/tag/v0.1.0
