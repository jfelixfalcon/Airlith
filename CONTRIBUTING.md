# Contributing to Airlith

Thank you for your interest in contributing to **Airlith**! We welcome bug reports, new model architecture support, GPU backend optimizations, Helm chart improvements, documentation, and security hardening.

---

## Architectural Guardrails

Before submitting a pull request, please keep these core repository contracts in mind:

1. **Option 1 and Option 2 Are Strictly Additive:**
   - **Option 1** (`docker/vllm-jit/`, `docker/edge-native/`, `values-nvidia-jit.yaml`, `values-edge-native.yaml`, etc.) and **Option 2** (`airlith/`, `values-airlith*.yaml`) coexist side-by-side in the same Universal Helm Chart. Never break or remove Option 1 profiles when evolving Airlith.
2. **Zero-SDK Runtime Discipline (`airlith/runtime/`):**
   - Keep external Rust crate dependencies minimal (currently only `libc`, `serde`, `serde_json`).
   - Never link against CUDA, ROCm, oneAPI, or LLVM libraries at build time — all GPU driver access must remain `dlopen`-based (`libcuda.so.1` / `libvulkan.so.1`).
   - Keep `.airgraph` declarative and **non-Turing-complete**; never introduce dynamic code execution inside the air-gapped runtime.
3. **Dual-Backend Parity:**
   - Every new Tile-IR op or KV-cache change must be implemented in **both** `ptx_emitter.rs` (NVIDIA PTX 8.0) and `spirv_emitter.rs` (AMD/Intel Vulkan SPIR-V 1.3), and all emitted SPIR-V shaders must pass `spirv-val --target-env vulkan1.2`.
4. **RWO-Only Kubernetes Compatibility:**
   - All Helm chart features must work on any Kubernetes 1.24+ cluster with standard `ReadWriteOnce` PVCs (never require `ReadWriteMany`).

---

## Development Setup & Local Verification

### Prerequisites
- Rust `1.88+` (or Docker with BuildKit)
- Go `1.22+`
- Python `3.10+`
- Helm `3.14+`
- Optional for shader & cluster tests: `spirv-val` (`spirv-tools`), `kind`, `kubectl`

### Local Verification Checklist

Run these checks before opening a PR:

```bash
# 1. Build Go air-gap CLIs & run static checks
make tools
(cd tools/airgap-sync && go vet ./... && go test ./...)
(cd tools/jit-cache-sync && go vet ./... && go test ./...)

# 2. Lint and render all 9 Universal Helm Chart presets (including hardened prod flags)
make lint-chart

# 3. Build Airlith Rust engine & validate 100% of emitted SPIR-V shaders
(cd airlith/runtime && cargo build --release && cargo test)
mkdir -p /tmp/spv-check
./airlith/runtime/target/release/airlith-server --dump-spv /tmp/spv-check
for f in /tmp/spv-check/*.spv; do spirv-val --target-env vulkan1.2 "$f"; done

# 4. Syntax-check Python exporter & audit tools
python3 -m py_compile airlith/exporter/export_graph.py tools/audit/*.py

# 5. (When a GPU is available) Run the automated end-to-end CI test suite
python3 tools/audit/test_airlith_suite.py \
  --base-url http://127.0.0.1:8090 \
  --model <your-model> \
  --api-key <key> --expect-auth
```

---

## Pull Request & Commit Conventions

- Follow [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `perf:`, `docs:`, `ci:`, `chore:`, `security:`).
- Keep PRs focused and include measured before/after numbers (VRAM, boot time, throughput, or image size) for performance or footprint changes.
- By contributing to Airlith, you agree that your contributions will be licensed under the **Apache License 2.0** (see [LICENSE](LICENSE)).
