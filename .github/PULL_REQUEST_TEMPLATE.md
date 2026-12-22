## Summary

<!-- Describe what this PR changes and why. Link any related issue(s). -->

Closes #

## Type of Change

- [ ] Bug fix (non-breaking change fixing an issue)
- [ ] New feature / model architecture support
- [ ] Performance optimization (PTX / SPIR-V / scheduler)
- [ ] Security or supply-chain hardening
- [ ] Kubernetes / Helm chart update
- [ ] Documentation / CI improvement

## Verification Checklist

- [ ] **Option 1 Preserved:** Verified Option 1 (`vllm-jit`, `edge-llama-*`) profiles remain intact and unaffected.
- [ ] **SPIR-V Validation:** All emitted SPIR-V 1.3 shaders pass `spirv-val --target-env vulkan1.2` (if runtime shaders changed).
- [ ] **Helm Chart:** `make lint-chart` passes across all presets.
- [ ] **Go & Rust Builds:** `make tools` and `cargo build --release` succeed without new warnings.
- [ ] **Testing & Benchmarks:** Attached test output (`test_tessera_suite.py` / `bench_openai.py`) or explained why hardware testing was not required.
- [ ] **Security:** No secrets, host-specific paths, or untrusted dynamic execution introduced.
