#!/usr/bin/env python3
"""Zero-dependency OpenAI-compatible inference benchmark (TTFT, TPOT, throughput, JSON check)."""

import argparse
import concurrent.futures
import json
import statistics
import sys
import time
import urllib.parse
import urllib.request


def validate_http_url(raw_url: str) -> str:
    parsed = urllib.parse.urlparse(raw_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid HTTP(S) URL: {raw_url!r}")
    return raw_url


def run_single(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    json_mode: bool,
    api_key: str = "local",
) -> dict:
    base_url = validate_http_url(base_url)
    payload: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Be concise and accurate."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }
    if json_mode:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "summary",
                "schema": {
                    "type": "object",
                    "properties": {
                        "topic": {"type": "string"},
                        "summary": {"type": "string"},
                    },
                    "required": ["topic", "summary"],
                },
            },
        }

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    t0 = time.perf_counter()
    first_token_t = None
    chunks = 0
    content_parts: list[str] = []

    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            evt = json.loads(data)
            choices = evt.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            txt = delta.get("content") or ""
            if txt:
                if first_token_t is None:
                    first_token_t = time.perf_counter()
                chunks += 1
                content_parts.append(txt)

    t1 = time.perf_counter()
    full_text = "".join(content_parts)
    ttft = (first_token_t - t0) if first_token_t else (t1 - t0)
    decode_time = max(t1 - (first_token_t or t0), 1e-6)
    tpot = decode_time / max(chunks - 1, 1)

    valid_json = None
    if json_mode:
        try:
            parsed = json.loads(full_text)
            valid_json = isinstance(parsed, dict) and "topic" in parsed and "summary" in parsed
        except Exception:
            valid_json = False

    return {
        "ttft_s": ttft,
        "total_s": t1 - t0,
        "tpot_ms": tpot * 1000.0,
        "tokens": chunks,
        "valid_json": valid_json,
        "sample": full_text[:140].replace("\n", " "),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark any OpenAI-compatible LLM endpoint.")
    p.add_argument("--base-url", default="http://127.0.0.1:8080")
    p.add_argument("--model", required=True)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--requests", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--api-key", default="local", help="Bearer API key (optional)")
    p.add_argument("--json-mode", action="store_true")
    p.add_argument(
        "--prompt",
        default="Explain in two short sentences why separating CUDA runtimes from application containers reduces air-gap transfer time.",
    )
    args = p.parse_args()

    t_start = time.perf_counter()
    results: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = [
            pool.submit(
                run_single,
                args.base_url,
                args.model,
                args.prompt,
                args.max_tokens,
                args.json_mode,
                args.api_key,
            )
            for _ in range(args.requests)
        ]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())
    wall = time.perf_counter() - t_start

    total_tokens = sum(r["tokens"] for r in results)
    ttfts = [r["ttft_s"] for r in results]
    tpots = [r["tpot_ms"] for r in results]

    print(f"=== OpenAI Benchmark ({args.base_url}, model={args.model}) ===")
    print(f"Requests:        {len(results)} (concurrency={args.concurrency})")
    print(f"Wall Time:       {wall:.2f}s")
    print(f"Total Tokens:    {total_tokens} ({total_tokens / max(wall, 1e-6):.1f} tok/s aggregate)")
    print(f"TTFT median/max: {statistics.median(ttfts)*1000:.1f} ms / {max(ttfts)*1000:.1f} ms")
    print(f"TPOT median:     {statistics.median(tpots):.1f} ms/tok")
    if args.json_mode:
        passed = sum(1 for r in results if r["valid_json"])
        print(f"JSON Schema OK:  {passed}/{len(results)}")
    print(f"Sample Output:   {results[0]['sample']!r}")
    if args.json_mode and any(not r["valid_json"] for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
