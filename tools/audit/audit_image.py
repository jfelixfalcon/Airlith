#!/usr/bin/env python3
"""Audit container image size, layer stratification, and ML runtime bloat."""

import argparse
import json
import re
import subprocess
import sys

IMAGE_REF_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._/:@-]{0,255}$")


def validate_image_ref(image: str) -> str:
    if not IMAGE_REF_RE.match(image) or ".." in image:
        raise ValueError(f"Invalid container image reference: {image!r}")
    return image


def run(cmd: list[str], check: bool = True) -> str:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}\n{res.stderr}")
    return res.stdout


def human_bytes(n: int) -> str:
    val = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(val) < 1024.0:
            return f"{val:.2f} {unit}"
        val /= 1024.0
    return f"{val:.2f} PiB"


def audit_image(image: str, max_uncompressed_mb: float | None, inspect_fs: bool) -> dict:
    image = validate_image_ref(image)
    inspect_raw = run(["docker", "image", "inspect", "--", image])
    info = json.loads(inspect_raw)[0]
    uncompressed = int(info.get("Size", 0))
    layers = info.get("RootFS", {}).get("Layers", [])

    history_raw = run([
        "docker", "history", "--no-trunc", "--format",
        "{{.Size}}\t{{.CreatedBy}}", image,
    ])
    layer_lines = [line.split("\t", 1) for line in history_raw.strip().splitlines() if "\t" in line]

    fs_findings: dict = {}
    if inspect_fs:
        probe = r"""
set -e
echo "=== TOP_DIRS ==="
du -sm /usr /opt /lib /var /root /app 2>/dev/null | sort -nr | head -n 10 || true
echo "=== CUDA_DUP ==="
CUDA_USR=$(find /usr/local/cuda* -name 'libcublas*.so*' -o -name 'libcudnn*.so*' -o -name 'libnccl*.so*' 2>/dev/null | wc -l || echo 0)
CUDA_PIP=$(find /usr /opt -path '*/site-packages/nvidia/*' -name '*.so*' 2>/dev/null | wc -l || echo 0)
echo "usr_cuda_libs=$CUDA_USR pip_nvidia_libs=$CUDA_PIP"
echo "=== STATIC_A ==="
find /usr /opt -name '*.a' 2>/dev/null | wc -l || echo 0
echo "=== NVCC ==="
which nvcc 2>/dev/null || echo "none"
"""
        out = run(["docker", "run", "--rm", "--entrypoint", "/bin/sh", image, "-c", probe], check=False)
        fs_findings["raw"] = out.strip()

    report = {
        "image": image,
        "uncompressed_bytes": uncompressed,
        "uncompressed_human": human_bytes(uncompressed),
        "layer_count": len(layers),
        "top_history": layer_lines[:12],
        "fs_findings": fs_findings,
    }

    print(f"=== Container Audit: {image} ===")
    print(f"Uncompressed Size: {report['uncompressed_human']} ({uncompressed:,} bytes)")
    print(f"Diff Layers:       {len(layers)}")
    print("Top History Entries:")
    for sz, cmd in report["top_history"][:8]:
        short_cmd = cmd.replace("\n", " ")[:90]
        print(f"  {sz:>10}  {short_cmd}")
    if fs_findings.get("raw"):
        print(fs_findings["raw"])

    if max_uncompressed_mb is not None:
        actual_mb = uncompressed / (1024 * 1024)
        status = "PASS" if actual_mb <= max_uncompressed_mb else "FAIL"
        print(f"Budget Check:      {status} ({actual_mb:.1f} MiB <= {max_uncompressed_mb:.1f} MiB)")
        report["budget_pass"] = status == "PASS"
        if status == "FAIL":
            sys.exit(1)

    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Audit container size and bloat.")
    p.add_argument("image", help="Docker image reference")
    p.add_argument("--max-mb", type=float, default=None, help="Fail if uncompressed MiB exceeds budget")
    p.add_argument("--inspect-fs", action="store_true", help="Inspect container filesystem for CUDA duplication/bloat")
    p.add_argument("--json-out", default=None, help="Optional JSON output path")
    args = p.parse_args()

    rep = audit_image(args.image, args.max_mb, args.inspect_fs)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2)


if __name__ == "__main__":
    main()
