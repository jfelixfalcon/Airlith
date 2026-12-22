# Security Policy

## Supported Versions

Security fixes and supply-chain updates are actively maintained for the latest minor release of TESSERA:

| Version | Supported |
| :--- | :--- |
| `0.6.x` | Yes |
| `< 0.6.0` | No (upgrade to `0.6.x`) |

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues.**

Instead, please report them privately using one of the following channels:
1. **GitHub Private Vulnerability Reporting** (preferred): Navigate to the repository's **Security → Advisories → Report a vulnerability** page at `https://github.com/jfelixfalcon/TESSERA/security/advisories/new`.
2. **Email:** Contact the maintainer directly at `jfelixfalcon@gmail.com` with `[SECURITY] TESSERA:` in the subject line.

Please include:
- A clear description of the vulnerability and potential impact.
- Exact steps to reproduce (or proof-of-concept payload / cartridge / request).
- Affected component (`tessera-server`, `export_tgraph.py`, `airgap-sync`, `jit-cache-sync`, Helm chart, or Option 1 Dockerfiles) and version tag.

We aim to acknowledge reports within **48 hours** and provide an initial remediation plan or coordinated disclosure timeline within **7 days**.

---

## TESSERA Security Architecture & Air-Gap Hardening

TESSERA is explicitly designed to shrink the attack surface of air-gapped and sovereign LLM deployments:

1. **Zero Python / Zero `--trust-remote-code` Execution:** Model architectures are exported on the connected side into declarative, **non-Turing-complete** `.tgraph` Tile-IR cartridges. No arbitrary Python code or pickle deserialization ever runs inside the air gap.
2. **Cryptographic Cartridge Integrity (`SHA-256` & `HMAC-SHA256`):**
   - Every `tessera.tgraph.v2` cartridge carries a canonical `ops_sha256` digest verified by the runtime before any GPU allocation.
   - Operators can enforce authenticated supply-chain signing by passing `--signing-key` / `TESSERA_SIGNING_KEY` (mounted via Kubernetes `Secret` in `security.signingKeySecretName`); unsigned or tampered cartridges fail closed with exit code `1`.
3. **Minimal Container CVE Surface:**
   - Slim image (`tessera-zero-sdk:<tag>`): **`FROM scratch` (`~7.4 MB`)** containing only the stripped `1.8 MB` Rust binary and minimal glibc ABI shims.
   - Zero bundled CUDA, ROCm, oneAPI, PyTorch, Python, Ray, or LLVM toolchains.
4. **Hardened Runtime & Kubernetes Controls:**
   - Constant-time Bearer API-key authentication (`--api-key` / `TESSERA_API_KEY`).
   - Bounded HTTP worker pool, `4 MiB` request body cap (`413`), queue backpressure (`503`), and socket read/write timeouts.
   - Optional hardened Kubernetes `securityContext` (`readOnlyRootFilesystem: true`, `allowPrivilegeEscalation: false`, `capabilities.drop: [ALL]`) and air-gap `NetworkPolicy`.
5. **Verifying Signed Release Artifacts:**
   Every GitHub Release includes:
   - `SHA256SUMS.txt` checksums for all tarballs and charts.
   - SPDX SBOMs (`sbom-spdx.json`) and SLSA Build Provenance attestations (`gh attestation verify`).
   - Keyless Sigstore Cosign signatures on all `ghcr.io/jfelixfalcon/tessera/*` OCI images:
     ```bash
     cosign verify \
       --certificate-identity-regexp "^https://github.com/jfelixfalcon/TESSERA/" \
       --certificate-oidc-issuer "https://token.actions.githubusercontent.com" \
       ghcr.io/jfelixfalcon/tessera/tessera-zero-sdk:v0.6.0-universal
     ```
