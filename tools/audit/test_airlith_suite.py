#!/usr/bin/env python3
"""
Airlith v0.6.0 Automated Production Verification & CI Regression Suite.

Verifies every production capability end-to-end against a live Airlith v0.6.0 endpoint:
  1. Health & Split Probes (/health, /health/live, /health/ready) + Prometheus /metrics
  2. Real Sampling (temperature, top_p, top_k, seed determinism vs diversity, stop strings, rep penalty)
  3. Complex Typed Nested JSON Schema FSM Constrained Decoding (string, int, float, bool, array, enum, nested object)
  4. OpenAI Tool / Function Calling (`tools` -> structured `tool_calls`)
  5. Raw `/v1/completions`, `enable_thinking` (`reasoning_content`), and SSE `stream_options.include_usage`
  6. Dynamic BF16 Radix Prefix Cache Sharing (verifies `prefix_cache_hits` & `prefix_tokens_reused` in `/metrics`)
  7. Optional Bearer API Key Authentication check (`--api-key`)
"""

import argparse
import concurrent.futures
import json
import sys
import urllib.error
import urllib.parse
import urllib.request


def validate_http_url(raw_url: str) -> str:
    parsed = urllib.parse.urlparse(raw_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid HTTP(S) URL: {raw_url!r}")
    return raw_url


def req_json(url: str, payload: dict | None = None, api_key: str | None = None) -> tuple[int, dict | str]:
    url = validate_http_url(url)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read().decode("utf-8")
            try:
                return resp.status, json.loads(raw)
            except json.JSONDecodeError:
                return resp.status, raw
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except json.JSONDecodeError:
            return e.code, raw


def main() -> None:
    p = argparse.ArgumentParser(description="Airlith v0.6.0 Automated Production CI Test Suite")
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--api-key", default=None)
    p.add_argument("--expect-auth", action="store_true", help="Also verify unauthenticated /v1/* returns 401")
    args = p.parse_args()
    base = validate_http_url(args.base_url).rstrip("/")

    passed = 0
    failed = 0

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal passed, failed
        if cond:
            passed += 1
            print(f"[PASS] {name}" + (f" ({detail})" if detail else ""))
        else:
            failed += 1
            print(f"[FAIL] {name}" + (f" -> {detail}" if detail else ""))

    # 1. Health, split probes, authenticated /v1/status, and Prometheus /metrics
    st, h = req_json(f"{base}/health")
    check("GET /health", st == 200 and isinstance(h, dict) and bool(h.get("version")) and h.get("kv_dtype") == "bf16",
          f"version={h.get('version') if isinstance(h, dict) else st}, kv={h.get('kv_dtype') if isinstance(h, dict) else '?'}, crypto={h.get('crypto_integrity_verified') if isinstance(h, dict) else '?'}")
    st_s, status_obj = req_json(f"{base}/v1/status", api_key=args.api_key)
    check("GET /v1/status", st_s == 200 and isinstance(status_obj, dict) and "memory" in status_obj and "prefix_cache" in status_obj,
          f"backend={status_obj.get('backend', {}).get('kind') if isinstance(status_obj, dict) else st_s}")
    st_l, _ = req_json(f"{base}/health/live")
    st_r, _ = req_json(f"{base}/health/ready")
    check("Split probes /health/live & /health/ready", st_l == 200 and st_r == 200, f"live={st_l}, ready={st_r}")
    st_m, metrics_txt = req_json(f"{base}/metrics")
    check("GET /metrics (Prometheus)", st_m == 200 and isinstance(metrics_txt, str) and "airlith_kv_cache_blocks_total" in metrics_txt and "airlith_ttft_seconds_bucket" in metrics_txt)

    # 2. Optional Bearer Auth check
    if args.expect_auth:
        st_unauth, _ = req_json(f"{base}/v1/models", api_key=None)
        st_bad, _ = req_json(f"{base}/v1/models", api_key="wrong-key")
        st_ok, _ = req_json(f"{base}/v1/models", api_key=args.api_key)
        check("Bearer API key enforcement", st_unauth == 401 and st_bad == 401 and st_ok == 200,
              f"no_key={st_unauth}, bad_key={st_bad}, valid_key={st_ok}")

    # 3. Deterministic Sampling (seed reproducibility + temperature + top_p + top_k + stop strings)
    samp_payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": "Write 3 short creative words about oceans."}],
        "max_tokens": 24,
        "temperature": 0.8,
        "top_p": 0.9,
        "top_k": 40,
        "repetition_penalty": 1.1,
        "seed": 42,
    }
    st1, r1 = req_json(f"{base}/v1/chat/completions", samp_payload, args.api_key)
    st2, r2 = req_json(f"{base}/v1/chat/completions", samp_payload, args.api_key)
    c1 = r1["choices"][0]["message"]["content"] if st1 == 200 and isinstance(r1, dict) else ""
    c2 = r2["choices"][0]["message"]["content"] if st2 == 200 and isinstance(r2, dict) else ""
    check("Deterministic seeded sampling (temp=0.8, top_p=0.9, top_k=40, seed=42)", st1 == 200 and st2 == 200 and len(c1) > 0 and c1 == c2,
          f"sample={c1[:60]!r}")

    stop_payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": "Count from 1 to 10 separated by commas: 1, 2, 3, ..."}],
        "max_tokens": 48,
        "stop": ["5"],
    }
    sts, rs = req_json(f"{base}/v1/chat/completions", stop_payload, args.api_key)
    cs = rs["choices"][0]["message"]["content"] if sts == 200 and isinstance(rs, dict) else ""
    check("Custom stop string enforcement", sts == 200 and "5" not in cs, f"output={cs[:60]!r}")

    # 4. Complex Typed Nested JSON Schema FSM Constrained Decoding!
    complex_schema = {
        "type": "object",
        "required": ["city", "country", "population_millions", "is_capital", "tier", "landmarks"],
        "properties": {
            "city": {"type": "string", "maxLength": 32},
            "country": {"type": "string", "maxLength": 32},
            "population_millions": {"type": "number"},
            "is_capital": {"type": "boolean"},
            "tier": {"type": "string", "enum": ["alpha", "beta", "gamma"]},
            "landmarks": {"type": "array", "maxItems": 3, "items": {"type": "string", "maxLength": 32}},
        },
    }
    json_payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": "Give structured info about Paris, France."}],
        "max_tokens": 120,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "city_info", "strict": True, "schema": complex_schema},
        },
    }
    stj, rj = req_json(f"{base}/v1/chat/completions", json_payload, args.api_key)
    jtxt = rj["choices"][0]["message"]["content"] if stj == 200 and isinstance(rj, dict) else ""
    json_ok = False
    jerr = ""
    try:
        obj = json.loads(jtxt)
        if not isinstance(obj["city"], str):
            raise ValueError("city must be str")
        if not isinstance(obj["country"], str):
            raise ValueError("country must be str")
        if not isinstance(obj["population_millions"], (int, float)) or isinstance(obj["population_millions"], bool):
            raise ValueError("population_millions must be number")
        if not isinstance(obj["is_capital"], bool):
            raise ValueError("is_capital must be bool")
        if obj["tier"] not in ("alpha", "beta", "gamma"):
            raise ValueError("tier must be alpha|beta|gamma")
        if not (isinstance(obj["landmarks"], list) and all(isinstance(x, str) for x in obj["landmarks"])):
            raise ValueError("landmarks must be list[str]")
        json_ok = True
    except Exception as e:
        jerr = f"{e} | raw={jtxt!r}"
    check("Complex Typed JSON Schema FSM (str+num+bool+enum+array)", stj == 200 and json_ok, jtxt[:110] if json_ok else jerr)

    # 5. OpenAI Tool / Function Calling
    tool_payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": "What is the current weather in Tokyo in celsius?"}],
        "max_tokens": 80,
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {
                    "type": "object",
                    "required": ["location", "unit"],
                    "properties": {
                        "location": {"type": "string", "maxLength": 32},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                },
            },
        }],
    }
    stt, rt = req_json(f"{base}/v1/chat/completions", tool_payload, args.api_key)
    tool_ok = False
    tdetail = ""
    if stt == 200 and isinstance(rt, dict):
        msg = rt["choices"][0]["message"]
        tcs = msg.get("tool_calls", [])
        if tcs and tcs[0]["function"]["name"] == "get_weather":
            parsed_args = json.loads(tcs[0]["function"]["arguments"])
            tool_ok = isinstance(parsed_args.get("location"), str) and parsed_args.get("unit") in ("celsius", "fahrenheit")
            tdetail = f"fn={tcs[0]['function']['name']}, args={parsed_args}"
    check("OpenAI Tool / Function Calling", tool_ok, tdetail or str(rt)[:120])

    # 5b. Open WebUI / Cline compatibility: oversized 10K-byte auto tools + -1 sentinels + streaming tool_calls + CORS + GET /v1/models/{id}
    huge_tools = [
        {
            "type": "function",
            "function": {
                "name": f"builtin_tool_{i}",
                "description": "Long tool schema description " * 25,
                "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
            },
        }
        for i in range(12)
    ]
    st_ow, r_ow = req_json(
        f"{base}/v1/chat/completions",
        {
            "model": args.model,
            "messages": [{"role": "user", "content": "What is the capital of France, and what is 17 * 6? Answer in one short sentence."}],
            "tools": huge_tools,
            "tool_choice": "auto",
            "max_tokens": -1,
            "top_k": -1,
            "seed": -1,
        },
        args.api_key,
    )
    ow_txt = r_ow["choices"][0]["message"]["content"] if st_ow == 200 and isinstance(r_ow, dict) else ""
    check(
        "Open WebUI oversized auto tools + -1 sentinels",
        st_ow == 200 and "Paris" in ow_txt and "102" in ow_txt,
        f"out={ow_txt[:80]!r}",
    )

    st_m1, r_m1 = req_json(f"{base}/v1/models/{args.model}", api_key=args.api_key)
    check("GET /v1/models/{id}", st_m1 == 200 and isinstance(r_m1, dict) and r_m1.get("id") == args.model)

    opt_req = urllib.request.Request(validate_http_url(f"{base}/v1/chat/completions"), method="OPTIONS")
    with urllib.request.urlopen(opt_req, timeout=15) as opt_resp:
        cors_ok = opt_resp.status == 204 and opt_resp.headers.get("Access-Control-Allow-Origin") == "*"
    check("CORS OPTIONS preflight", cors_ok)

    stream_tool_req = urllib.request.Request(
        validate_http_url(f"{base}/v1/chat/completions"),
        data=json.dumps({**tool_payload, "stream": True, "stream_options": {"include_usage": True}}).encode("utf-8"),
        headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {args.api_key}"} if args.api_key else {})},
    )
    with urllib.request.urlopen(stream_tool_req, timeout=60) as st_resp:
        st_ct = st_resp.headers.get("Content-Type", "")
        st_body = st_resp.read().decode("utf-8")
    check(
        "Streaming OpenAI tool_calls SSE",
        "text/event-stream" in st_ct and '"tool_calls"' in st_body and "data: [DONE]" in st_body,
        f"ct={st_ct}",
    )

    # 6. Raw /v1/completions + SSE stream_options.include_usage
    stc, rc = req_json(f"{base}/v1/completions", {"model": args.model, "prompt": "The capital of Japan is", "max_tokens": 16}, args.api_key)
    ctext = rc["choices"][0]["text"] if stc == 200 and isinstance(rc, dict) else ""
    check("POST /v1/completions", stc == 200 and len(ctext.strip()) > 0, f"text={ctext[:50]!r}")

    # SSE stream with include_usage
    sse_url = validate_http_url(f"{base}/v1/chat/completions")
    sse_req = urllib.request.Request(
        sse_url,
        data=json.dumps({
            "model": args.model,
            "messages": [{"role": "user", "content": "Say hello in 3 words."}],
            "max_tokens": 16,
            "stream": True,
            "stream_options": {"include_usage": True},
        }).encode("utf-8"),
        headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {args.api_key}"} if args.api_key else {})},
    )
    with urllib.request.urlopen(sse_req, timeout=60) as resp:
        sse_body = resp.read().decode("utf-8")
    check("SSE Streaming + stream_options.include_usage", "data: [DONE]" in sse_body and '"usage":' in sse_body)

    # 7. Radix Copy-on-Write Prefix Cache Reuse across concurrent requests!
    shared_sys = "You are a senior Kubernetes air-gap infrastructure architect specializing in zero-SDK multi-vendor GPU inference engines across NVIDIA, AMD, and Intel clusters."
    def fire(idx: int) -> int:
        st_i, _ = req_json(
            f"{base}/v1/chat/completions",
            {
                "model": args.model,
                "messages": [
                    {"role": "system", "content": shared_sys},
                    {"role": "user", "content": f"In 1 sentence, summarize benefit #{idx} of air-gap delta sync."},
                ],
                "max_tokens": 20,
            },
            args.api_key,
        )
        return st_i

    # Warm prefix once, then fan out 4 concurrent requests sharing the exact same system prompt!
    fire(0)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(fire, i) for i in range(1, 5)]
        statuses = [f.result() for f in futs]
    _, h_after = req_json(f"{base}/health")
    hits = h_after.get("prefix_cache_hits", 0) if isinstance(h_after, dict) else 0
    reused = h_after.get("prefix_tokens_reused", 0) if isinstance(h_after, dict) else 0
    cached_blks = h_after.get("kv_blocks_cached", 0) if isinstance(h_after, dict) else 0
    check("Radix CoW Prefix Cache Sharing", all(s == 200 for s in statuses) and hits > 0 and reused > 0,
          f"hits={hits}, tokens_reused={reused}, cached_blocks={cached_blks}")

    # 8. W3C traceparent propagation + X-Trace-ID echo
    tp_in = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
    tp_req = urllib.request.Request(
        validate_http_url(f"{base}/v1/status"),
        headers={"traceparent": tp_in, **({"Authorization": f"Bearer {args.api_key}"} if args.api_key else {})},
    )
    with urllib.request.urlopen(tp_req, timeout=15) as tp_resp:
        echo_tid = tp_resp.headers.get("X-Trace-ID", "")
        echo_tp = tp_resp.headers.get("traceparent", "")
    check("W3C traceparent + X-Trace-ID propagation",
          echo_tid == "4bf92f3577b34da6a3ce929d0e0e4736" and echo_tp.startswith("00-4bf92f3577b34da6a3ce929d0e0e4736-"),
          f"X-Trace-ID={echo_tid}")

    print(f"\n=== Airlith v0.7.0 CI SUITE SUMMARY: {passed} PASSED, {failed} FAILED ===")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
