# Security Policy

## Supported Versions

Security fixes and supply-chain updates are actively maintained for the latest minor release of Airlith:

| Version | Supported |
| :--- | :--- |
| `0.7.x` | Yes |
| `< 0.7.0` | No (upgrade to `0.7.x`) |

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues.**

Instead, please report them privately using one of the following channels:
1. **GitHub Private Vulnerability Reporting** (preferred): Navigate to the repository's **Security → Advisories → Report a vulnerability** page at `https://github.com/jfelixfalcon/Airlith/security/advisories/new`.
2. **Email:** Contact the maintainer directly at `jfelixfalcon@gmail.com` with `[SECURITY] Airlith:` in the subject line.

Please include:
- A clear description of the vulnerability and potential impact.
- Exact steps to reproduce (or proof-of-concept payload / cartridge / request).
- Affected component (`airlith-server`, `export_graph.py`, `airgap-sync`, `jit-cache-sync`, Helm chart, or Option 1 Dockerfiles) and version tag.

We aim to acknowledge reports within **48 hours** and provide an initial remediation plan or coordinated disclosure timeline within **7 days**.

---

## Airlith Security Architecture & Air-Gap Hardening

Airlith is explicitly designed to shrink the attack surface of air-gapped and sovereign LLM deployments:

1. **Zero Python / Zero `--trust-remote-code` Execution:** Model architectures are exported on the connected side into declarative, **non-Turing-complete** `.airgraph` Tile-IR cartridges. No arbitrary Python code or pickle deserialization ever runs inside the air gap.
2. **Cryptographic Cartridge & Bundle Integrity (`SHA-256`, `Ed25519` Multi-Key & `HMAC-SHA256`):**
   - Every `airlith.graph.v2` cartridge carries both a canonical `ops_sha256` digest and a canonical `manifest_sha256` digest covering numeric hyperparameters, `dims`, `tokens`, `buffers`, `task`/`pooling`/`bidirectional`, and optional `artifacts_sha256` (`tokenizer.json`, `config.json`, weight shards) verified before any compute allocation.
   - Operators should prefer **asymmetric Ed25519 signing** (`--ed25519-pubkey` / `--ed25519-pubkeys-dir` / `AIRLITH_ED25519_PUBKEYS`, mounted via Kubernetes `ConfigMap` in `security.ed25519PubkeysConfigMapName`): private signing keys remain strictly offline on the connected side while runtime pods hold only public keys with multi-key rotation support. Legacy `--signing-key` / `HMAC-SHA256` remains supported for backwards compatibility.
   - Self-contained `.airpack` (`APAK0001`) bundles verify per-section SHA-256 checksums (including streaming verification of page-aligned `mmap` weights) and the outer Ed25519/HMAC signature before serving.
3. **Minimal Container CVE Surface:**
   - Slim image (`airlith-zero-sdk:<tag>`): **`FROM scratch` (`< 12 MB`)** containing only the stripped `~2.4 MB` Rust binary and minimal glibc ABI shims.
   - Zero bundled CUDA, ROCm, oneAPI, PyTorch, Python, Ray, or LLVM toolchains.
4. **Hardened Runtime & Kubernetes Controls:**
   - Constant-time Bearer API-key authentication (`--api-key` / `AIRLITH_API_KEY`) protecting `/v1/*` including `/v1/status` and `/v1/embeddings`.
   - Opt-in model hot-swap control plane (`/v1/admin/*`) is **disabled by default**, requires both `--enable-admin-api` and a dedicated `--admin-key` (`AIRLITH_ADMIN_KEY`), and enforces strict `canonicalize()` path confinement inside `--models-root`.
   - Bounded HTTP worker pool, `4 MiB` request body cap (`413`), queue backpressure (`503`), capped prefix cache pinning (`--max-pinned-kv-ratio`), and socket read/write timeouts.
   - Optional hardened Kubernetes `securityContext` (`readOnlyRootFilesystem: true`, `allowPrivilegeEscalation: false`, `capabilities.drop: [ALL]`) and air-gap `NetworkPolicy` (with optional scoped OTLP egress).
5. **Verifying Signed Release Artifacts:**
   Every GitHub Release includes:
   - `SHA256SUMS.txt` checksums for all tarballs and charts.
   - SPDX SBOMs (`sbom-spdx.json`) and SLSA Build Provenance attestations (`gh attestation verify`).
   - Keyless Sigstore Cosign signatures on all `ghcr.io/jfelixfalcon/airlith/*` OCI images:
     ```bash
     cosign verify \
       --certificate-identity-regexp "^https://github.com/jfelixfalcon/Airlith/" \
       --certificate-oidc-issuer "https://token.actions.githubusercontent.com" \
       ghcr.io/jfelixfalcon/airlith/airlith-zero-sdk:v0.6.0-universal
     ```
