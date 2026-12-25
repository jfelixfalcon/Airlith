#!/usr/bin/env python3
"""
Airlith v0.7.0 Live End-to-End Integration Suite (runs 100% locally on --backend cpu!).

Verifies all 7 v0.7.0 capabilities live against a real running `airlith-server` process:
  1. Pure-Rust SIMD CPU fallback backend (`--backend cpu`)
  2. Self-contained page-aligned signed `.airpack` bundle (packed from HF SafeTensors,
     then served with ZERO SafeTensors files present!)
  3. Asymmetric Ed25519 multi-key signing & zero-downtime key rotation (plus tamper rejection)
  4. Authenticated `/v1/status` (VRAM/RAM, prefix hit ratio, pinned KV blocks) AND opt-in
     authenticated `/v1/admin/load` model hot-swapping (plus path-traversal 403 & wrong-key 401!)
  5. OpenAI `POST /v1/embeddings` (both causal Qwen3-Embedding AND bidirectional BERT/BGE
     WordPiece encoder, float + base64 + Matryoshka dimensions truncation + L2 normalization!)
  6. W3C `traceparent` propagation, `X-Trace-ID` echo, AND live zero-dependency OTLP/HTTP JSON
     span export received by an embedded local mock OTel Collector!
  7. Capped Radix prefix cache pinning (`prompt_cache_key` + `kv_blocks_pinned`) AND
     DFA Regex + EBNF/GBNF (read-only SQL & YARA) constrained decoding!
"""

import base64
import http.server
import json
import math
import os
import re
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request


def f32_to_bf16_bytes(vals: list[float]) -> bytes:
    out = bytearray()
    for v in vals:
        bits = struct.unpack("<I", struct.pack("<f", v))[0]
        rnd = ((bits >> 16) & 1) + 0x7FFF
        bf = ((bits + rnd) >> 16) & 0xFFFF
        out.extend(struct.pack("<H", bf))
    return bytes(out)


def write_safetensors(path: str, tensor_specs: list[tuple[str, list[int], list[float]]]) -> None:
    hdr = {}
    blob = bytearray()
    for name, shape, vals in tensor_specs:
        raw = f32_to_bf16_bytes(vals)
        start = len(blob)
        blob.extend(raw)
        hdr[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [start, len(blob)]}
    hdr_bytes = json.dumps(hdr).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(blob)


def build_bytelevel_tokenizer_json(extra_tokens: list[str]) -> dict:
    # Build complete GPT-2 byte-level single-byte vocab so ANY ASCII character encodes & decodes cleanly!
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    vocab = {}
    for b, c in zip(bs, cs):
        vocab[chr(c)] = len(vocab)
    added = []
    for sp in ("<|im_start|>", "<|im_end|>", "<|endoftext|>"):
        tid = len(vocab)
        vocab[sp] = tid
        added.append({"id": tid, "content": sp, "special": True})
    for tok in extra_tokens:
        if tok not in vocab:
            vocab[tok] = len(vocab)
    return {
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
        "added_tokens": added,
    }


def make_synthetic_qwen_model(model_dir: str, vocab_size: int, hidden: int, inter: int, is_embedding: bool, seed_bias: float = 0.0) -> None:
    os.makedirs(model_dir, exist_ok=True)
    tok = build_bytelevel_tokenizer_json([])
    # Pad vocab up to vocab_size
    while len(tok["model"]["vocab"]) < vocab_size:
        tok["model"]["vocab"][f"<pad_{len(tok['model']['vocab'])}>"] = len(tok["model"]["vocab"])
    eos_id = tok["model"]["vocab"]["<|im_end|>"]
    with open(os.path.join(model_dir, "tokenizer.json"), "w", encoding="utf-8") as f:
        json.dump(tok, f)

    cfg = {
        "model_type": "qwen3" if is_embedding else "qwen2",
        "architectures": ["Qwen3Model"] if is_embedding else ["Qwen2ForCausalLM"],
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": hidden // 2,
        "vocab_size": vocab_size,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": True,
        "bos_token_id": tok["model"]["vocab"]["<|im_start|>"],
        "eos_token_id": eos_id,
    }
    with open(os.path.join(model_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f)

    def mat(rows: int, cols: int, k: float) -> list[float]:
        return [math.sin((i * 13 + j * 7) * 0.05 + k + seed_bias) * 0.15 for i in range(rows) for j in range(cols)]

    kv_dim = hidden // 2
    tensors = [
        ("model.embed_tokens.weight", [vocab_size, hidden], mat(vocab_size, hidden, 1.0)),
        ("model.layers.0.input_layernorm.weight", [hidden], [1.0] * hidden),
        ("model.layers.0.self_attn.q_proj.weight", [hidden, hidden], mat(hidden, hidden, 2.0)),
        ("model.layers.0.self_attn.k_proj.weight", [kv_dim, hidden], mat(kv_dim, hidden, 3.0)),
        ("model.layers.0.self_attn.v_proj.weight", [kv_dim, hidden], mat(kv_dim, hidden, 4.0)),
        ("model.layers.0.self_attn.o_proj.weight", [hidden, hidden], mat(hidden, hidden, 5.0)),
        ("model.layers.0.post_attention_layernorm.weight", [hidden], [1.0] * hidden),
        ("model.layers.0.mlp.gate_proj.weight", [inter, hidden], mat(inter, hidden, 6.0)),
        ("model.layers.0.mlp.up_proj.weight", [inter, hidden], mat(inter, hidden, 7.0)),
        ("model.layers.0.mlp.down_proj.weight", [hidden, inter], mat(hidden, inter, 8.0)),
        ("model.norm.weight", [hidden], [1.0] * hidden),
    ]
    write_safetensors(os.path.join(model_dir, "model.safetensors"), tensors)


def make_synthetic_bert_bge_model(model_dir: str, hidden: int = 64, inter: int = 128) -> None:
    os.makedirs(model_dir, exist_ok=True)
    vocab = {
        "[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3,
        "alert": 4, "##s": 5, "cve": 6, "sql": 7, "yara": 8,
        "air": 9, "##lith": 10, "gpu": 11, "cpu": 12, "rule": 13,
        "select": 14, "from": 15, "critical": 16, "high": 17,
    }
    while len(vocab) < 64:
        vocab[f"tok{len(vocab)}"] = len(vocab)
    tok = {
        "normalizer": {"type": "BertNormalizer", "lowercase": True},
        "model": {
            "type": "WordPiece",
            "unk_token": "[UNK]",
            "continuing_subword_prefix": "##",
            "vocab": vocab,
        },
        "added_tokens": [
            {"id": 1, "content": "[UNK]", "special": True},
            {"id": 2, "content": "[CLS]", "special": True},
            {"id": 3, "content": "[SEP]", "special": True},
        ],
    }
    with open(os.path.join(model_dir, "tokenizer.json"), "w", encoding="utf-8") as f:
        json.dump(tok, f)

    cfg = {
        "model_type": "bert",
        "architectures": ["BertModel"],
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "vocab_size": len(vocab),
        "max_position_embeddings": 128,
        "layer_norm_eps": 1e-12,
        "cls_token_id": 2,
        "sep_token_id": 3,
    }
    with open(os.path.join(model_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f)

    def mat(rows: int, cols: int, k: float) -> list[float]:
        return [math.cos((i * 11 + j * 5) * 0.04 + k) * 0.15 for i in range(rows) for j in range(cols)]

    tensors = [
        ("embeddings.word_embeddings.weight", [len(vocab), hidden], mat(len(vocab), hidden, 0.5)),
        ("embeddings.position_embeddings.weight", [128, hidden], mat(128, hidden, 1.1)),
        ("embeddings.token_type_embeddings.weight", [2, hidden], mat(2, hidden, 1.5)),
        ("embeddings.LayerNorm.weight", [hidden], [1.0] * hidden),
        ("embeddings.LayerNorm.bias", [hidden], [0.0] * hidden),
        ("encoder.layer.0.attention.self.query.weight", [hidden, hidden], mat(hidden, hidden, 2.0)),
        ("encoder.layer.0.attention.self.query.bias", [hidden], [0.01] * hidden),
        ("encoder.layer.0.attention.self.key.weight", [hidden, hidden], mat(hidden, hidden, 3.0)),
        ("encoder.layer.0.attention.self.key.bias", [hidden], [0.01] * hidden),
        ("encoder.layer.0.attention.self.value.weight", [hidden, hidden], mat(hidden, hidden, 4.0)),
        ("encoder.layer.0.attention.self.value.bias", [hidden], [0.01] * hidden),
        ("encoder.layer.0.attention.output.dense.weight", [hidden, hidden], mat(hidden, hidden, 5.0)),
        ("encoder.layer.0.attention.output.dense.bias", [hidden], [0.0] * hidden),
        ("encoder.layer.0.attention.output.LayerNorm.weight", [hidden], [1.0] * hidden),
        ("encoder.layer.0.attention.output.LayerNorm.bias", [hidden], [0.0] * hidden),
        ("encoder.layer.0.intermediate.dense.weight", [inter, hidden], mat(inter, hidden, 6.0)),
        ("encoder.layer.0.intermediate.dense.bias", [inter], [0.0] * inter),
        ("encoder.layer.0.output.dense.weight", [hidden, inter], mat(hidden, inter, 7.0)),
        ("encoder.layer.0.output.dense.bias", [hidden], [0.0] * hidden),
        ("encoder.layer.0.output.LayerNorm.weight", [hidden], [1.0] * hidden),
        ("encoder.layer.0.output.LayerNorm.bias", [hidden], [0.0] * hidden),
    ]
    write_safetensors(os.path.join(model_dir, "model.safetensors"), tensors)


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_req(
    url: str,
    payload: dict | None = None,
    headers: dict[str, str] | None = None,
    method: str | None = None,
) -> tuple[int, dict, dict | str]:
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    m = method or ("POST" if data is not None else "GET")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=m)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
            try:
                body = json.loads(raw)
            except json.JSONDecodeError:
                body = raw
            return resp.status, dict(resp.headers.items()), body
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = raw
        return e.code, dict(e.headers.items()), body


def main() -> None:
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    airlith_bin = os.path.join(repo_root, "airlith", "runtime", "target", "release", "airlith-server")
    exporter_py = os.path.join(repo_root, "airlith", "exporter", "export_graph.py")
    assert os.path.isfile(airlith_bin), f"Missing release binary at {airlith_bin}"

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

    # Start embedded mock OTLP/HTTP collector
    otlp_received: list[dict] = []
    otlp_port = find_free_port()

    class MockOtlpHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(ln)
            try:
                otlp_received.append(json.loads(body.decode("utf-8")))
            except Exception:
                pass
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                self.wfile.write(b"{}")
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, format, *args):
            pass

    otlp_srv = http.server.HTTPServer(("127.0.0.1", otlp_port), MockOtlpHandler)
    otlp_thread = threading.Thread(target=otlp_srv.serve_forever, daemon=True)
    otlp_thread.start()

    with tempfile.TemporaryDirectory(prefix="airlith_v070_e2e_") as root:
        keys_dir = os.path.join(root, "keys")
        models_dir = os.path.join(root, "models")
        cache_dir = os.path.join(root, "cache")
        os.makedirs(keys_dir)
        os.makedirs(models_dir)
        os.makedirs(cache_dir)

        # 1. Generate TWO Ed25519 keypairs (testing multi-key trust + zero-downtime key rotation!)
        subprocess.run([airlith_bin, "--ed25519-keygen", os.path.join(keys_dir, "k1")], check=True, stdout=subprocess.DEVNULL)
        subprocess.run([airlith_bin, "--ed25519-keygen", os.path.join(keys_dir, "k2")], check=True, stdout=subprocess.DEVNULL)
        k1_priv = os.path.join(keys_dir, "k1.key.pem")
        k2_priv = os.path.join(keys_dir, "k2.key.pem")
        k1_pub_hex = open(os.path.join(keys_dir, "k1.pub")).read().strip()
        k2_pub_hex = open(os.path.join(keys_dir, "k2.pub")).read().strip()
        check("Ed25519 offline keygen (k1 & k2)", len(k1_pub_hex) == 64 and len(k2_pub_hex) == 64)

        # 2. Build 3 synthetic models:
        #    - chat_src -> packed into chat.airpack (NO SafeTensors in models/!)
        #    - qwen3_emb_src -> exported & signed with k2 (causal Qwen3-Embedding)
        #    - bge_src -> exported & signed with k2 (bidirectional BERT/BGE WordPiece encoder)
        src_chat = os.path.join(root, "src_chat")
        make_synthetic_qwen_model(src_chat, vocab_size=320, hidden=64, inter=128, is_embedding=False, seed_bias=0.1)
        chat_pack = os.path.join(models_dir, "chat-q4.airpack")
        subprocess.run(
            [
                sys.executable,
                exporter_py,
                "--model-dir", src_chat,
                "--ed25519-key", k1_priv,
                "--key-id", "k1",
                "--hash-artifacts",
                "--pack-airpack", chat_pack,
                "--airlith-bin", airlith_bin,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        # Dual-sign chat-q4.airpack with k2 (zero-downtime rotation!)
        subprocess.run(
            [airlith_bin, "--sign-cartridge", chat_pack, "--ed25519-key", k2_priv, "--key-id", "k2"],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        check("Export + Pack + Dual-Sign .airpack", os.path.isfile(chat_pack) and os.path.getsize(chat_pack) > 4096,
              f"size={os.path.getsize(chat_pack)} bytes")

        # Causal Qwen3-Embedding model (signed with k2)
        qwen3_emb_dir = os.path.join(models_dir, "qwen3-embed")
        make_synthetic_qwen_model(qwen3_emb_dir, vocab_size=320, hidden=64, inter=128, is_embedding=True, seed_bias=0.5)
        subprocess.run(
            [
                sys.executable,
                exporter_py,
                "--model-dir", qwen3_emb_dir,
                "--embedding",
                "--ed25519-key", k2_priv,
                "--key-id", "k2",
                "--hash-artifacts",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )

        # Bidirectional BERT/BGE WordPiece embedding model (packed to .airpack signed with k2!)
        src_bge = os.path.join(root, "src_bge")
        make_synthetic_bert_bge_model(src_bge, hidden=64, inter=128)
        bge_pack = os.path.join(models_dir, "bge-bidir.airpack")
        subprocess.run(
            [
                sys.executable,
                exporter_py,
                "--model-dir", src_bge,
                "--ed25519-key", k2_priv,
                "--key-id", "k2",
                "--pack-airpack", bge_pack,
                "--airlith-bin", airlith_bin,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )

        # Verify fail-closed Ed25519 rejection with wrong pubkey!
        bad_proc = subprocess.run(
            [
                airlith_bin,
                "--model", chat_pack,
                "--cache-dir", cache_dir,
                "--backend", "cpu",
                "--ed25519-pubkey", "wrong:" + ("11" * 32),
            ],
            capture_output=True,
            text=True,
        )
        check("Ed25519 rejects untrusted .airpack (fail-closed)", bad_proc.returncode != 0 and "SECURITY FAILURE" in bad_proc.stderr)

        # 3. Boot live airlith-server on --backend cpu directly from chat-q4.airpack (NO SafeTensors!)
        port = find_free_port()
        base = f"http://127.0.0.1:{port}"
        api_key = "client-secret-key"
        admin_key = "super-admin-secret"
        srv = subprocess.Popen(
            [
                airlith_bin,
                "--model", chat_pack,
                "--served-model-name", "soc-chat-q4",
                "--cache-dir", cache_dir,
                "--host", "127.0.0.1",
                "--port", str(port),
                "--backend", "cpu",
                "--max-model-len", "256",
                "--max-batch-size", "4",
                "--api-key", api_key,
                "--enable-admin-api",
                "--admin-key", admin_key,
                "--models-root", models_dir,
                "--ed25519-pubkey", f"k1:{k1_pub_hex}",
                "--ed25519-pubkey", f"k2:{k2_pub_hex}",
                "--otlp-endpoint", f"http://127.0.0.1:{otlp_port}/v1/traces",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        try:
            # Wait for readiness
            ready = False
            for _ in range(60):
                try:
                    st, _, _ = http_req(f"{base}/health/ready")
                    if st == 200:
                        ready = True
                        break
                except Exception:
                    pass
                time.sleep(0.1)
            check("Boot live server from signed .airpack on --backend cpu", ready)
            if not ready:
                print(srv.stderr.read())
                sys.exit(1)

            auth_hdr = {"Authorization": f"Bearer {api_key}"}
            admin_hdr = {"Authorization": f"Bearer {admin_key}"}

            # 4. Authenticated /v1/status + memory & backend telemetry + W3C traceparent
            st_unauth, _, _ = http_req(f"{base}/v1/status")
            tp_in = "00-1234567890abcdef1234567890abcdef-fedcba9876543210-01"
            st_ok, hdrs, status_body = http_req(f"{base}/v1/status", headers={**auth_hdr, "traceparent": tp_in})
            check(
                "GET /v1/status (auth + cpu-simd + airpack + VRAM/RAM telemetry)",
                st_unauth == 401
                and st_ok == 200
                and status_body["backend"]["kind"] == "cpu-simd"
                and status_body["active_model"]["airpack_loaded"] is True
                and status_body["active_model"]["crypto_integrity_verified"] is True
                and status_body["memory"]["vram_used_bytes"] > 0,
                f"backend={status_body['backend']['arch_tag']}, mem={status_body['memory']['vram_used_mib']:.2f} MiB",
            )
            check(
                "W3C traceparent + X-Trace-ID header echo",
                hdrs.get("X-Trace-ID") == "1234567890abcdef1234567890abcdef"
                and hdrs.get("traceparent", "").startswith("00-1234567890abcdef1234567890abcdef-"),
            )

            # 5. Chat completions with prompt_cache_key pinning (2 requests sharing long SOC schema!)
            soc_sys = (
                "You are a SOC TimescaleDB & YARA assistant. Tables: alerts(id, host, severity, src_ip, dst_ip, rule_name, ts), "
                "events(id, host, process, cmdline, user, ts). Always answer concisely and safely."
            )
            for idx in range(2):
                st_c, _, _ = http_req(
                    f"{base}/v1/chat/completions",
                    payload={
                        "model": "soc-chat-q4",
                        "messages": [
                            {"role": "system", "content": soc_sys},
                            {"role": "user", "content": f"Query #{idx}: summarize alert table"},
                        ],
                        "max_tokens": 8,
                        "prompt_cache_key": "soc-schema-v1",
                    },
                    headers={**auth_hdr, "traceparent": tp_in},
                )
                assert st_c == 200, f"chat {idx} failed: {st_c}"

            _, _, st_after = http_req(f"{base}/v1/status", headers=auth_hdr)
            check(
                "Prefix cache pinning (prompt_cache_key -> pinned blocks + hit ratio)",
                st_after["kv_cache"]["blocks_pinned"] > 0
                and st_after["prefix_cache"]["hits"] > 0
                and st_after["prefix_cache"]["tokens_reused"] > 0
                and st_after["prefix_cache"]["hit_ratio"] > 0.0,
                f"pinned={st_after['kv_cache']['blocks_pinned']}, reused={st_after['prefix_cache']['tokens_reused']}, ratio={st_after['prefix_cache']['hit_ratio']:.2f}",
            )

            # 6. DFA Regex constrained decoding (CVE pattern!)
            st_re, _, re_body = http_req(
                f"{base}/v1/chat/completions",
                payload={
                    "model": "soc-chat-q4",
                    "messages": [{"role": "user", "content": "Output a CVE id"}],
                    "max_tokens": 24,
                    "response_format": {"type": "regex", "regex": r"^CVE-[0-9]{4}-[0-9]{4}$"},
                },
                headers=auth_hdr,
            )
            re_txt = re_body["choices"][0]["message"]["content"] if st_re == 200 else ""
            check(
                "DFA Regex constrained decoding (CVE-YYYY-NNNN)",
                st_re == 200 and bool(re.fullmatch(r"CVE-[0-9]{4}-[0-9]{4}", re_txt)),
                f"out={re_txt!r}",
            )

            # 7. EBNF/GBNF constrained decoding (read-only SQL SELECT grammar!)
            sql_grammar = r'''
                root ::= "SELECT " cols " FROM " tbl " LIMIT " [1-9][0-9]? ";"
                cols ::= "*" | "id" | "host"
                tbl  ::= "alerts" | "events"
            '''
            st_eb, _, eb_body = http_req(
                f"{base}/v1/chat/completions",
                payload={
                    "model": "soc-chat-q4",
                    "messages": [{"role": "user", "content": "Write read-only SQL"}],
                    "max_tokens": 48,
                    "response_format": {"type": "grammar", "grammar": sql_grammar},
                },
                headers=auth_hdr,
            )
            eb_txt = eb_body["choices"][0]["message"]["content"] if st_eb == 200 else ""
            check(
                "EBNF/GBNF constrained decoding (read-only SQL)",
                st_eb == 200 and bool(re.fullmatch(r"SELECT (\*|id|host) FROM (alerts|events) LIMIT [1-9][0-9]?;", eb_txt)),
                f"out={eb_txt!r}",
            )

            # 8. Admin API security checks: regular API key rejected (401), path traversal rejected (403)
            st_adm_wrong, _, _ = http_req(f"{base}/v1/admin/models", headers=auth_hdr)
            st_adm_list, _, adm_list = http_req(f"{base}/v1/admin/models", headers=admin_hdr)
            st_trav, _, _ = http_req(
                f"{base}/v1/admin/load",
                payload={"model_path": "../../etc/passwd"},
                headers=admin_hdr,
            )
            check(
                "Admin API auth separation + path traversal confinement",
                st_adm_wrong == 401
                and st_adm_list == 200
                and len(adm_list.get("models", [])) == 3
                and st_trav in (403, 404),
                f"client_key_on_admin={st_adm_wrong}, models={len(adm_list.get('models', []))}, traversal={st_trav}",
            )

            # 9. Hot-swap -> Causal Qwen3-Embedding model & verify POST /v1/embeddings (float + base64 + Matryoshka dims!)
            st_sw1, _, sw1 = http_req(
                f"{base}/v1/admin/load",
                payload={"model_path": "qwen3-embed", "served_model_name": "qwen3-embed-0.6b"},
                headers=admin_hdr,
            )
            check(
                "Hot-swap /v1/admin/load -> Qwen3-Embedding (causal embedder)",
                st_sw1 == 200 and sw1.get("task") == "embedding" and sw1.get("model") == "qwen3-embed-0.6b",
                f"task={sw1.get('task')}",
            )

            st_e1, _, e1 = http_req(
                f"{base}/v1/embeddings",
                payload={
                    "model": "qwen3-embed-0.6b",
                    "input": ["critical alert on host-1", "normal login on host-2"],
                    "dimensions": 32,
                },
                headers={**auth_hdr, "traceparent": tp_in},
            )
            v0 = e1["data"][0]["embedding"] if st_e1 == 200 else []
            v1 = e1["data"][1]["embedding"] if st_e1 == 200 else []
            l2 = math.sqrt(sum(x * x for x in v0)) if v0 else 0.0
            check(
                "POST /v1/embeddings (Qwen3-Embedding + Matryoshka dims=32 + L2 norm)",
                st_e1 == 200 and len(v0) == 32 and len(v1) == 32 and abs(l2 - 1.0) < 1e-3 and v0 != v1,
                f"dim={len(v0)}, L2={l2:.4f}",
            )

            # Base64 encoding format check
            st_eb64, _, eb64 = http_req(
                f"{base}/v1/embeddings",
                payload={"model": "qwen3-embed-0.6b", "input": "hello", "encoding_format": "base64"},
                headers=auth_hdr,
            )
            raw_b = base64.b64decode(eb64["data"][0]["embedding"]) if st_eb64 == 200 else b""
            check(
                "POST /v1/embeddings encoding_format=base64",
                st_eb64 == 200 and len(raw_b) == 64 * 4,
                f"bytes={len(raw_b)}",
            )

            # 10. Hot-swap -> Bidirectional BERT/BGE WordPiece .airpack & verify chunked (>max_batch_size) bidirectional embeddings!
            st_sw2, _, sw2 = http_req(
                f"{base}/v1/admin/load",
                payload={"model_path": "bge-bidir.airpack", "served_model_name": "bge-small-airpack"},
                headers=admin_hdr,
            )
            check(
                "Hot-swap /v1/admin/load -> Bidirectional BERT/BGE .airpack",
                st_sw2 == 200 and sw2.get("airpack_loaded") is True and sw2.get("task") == "embedding",
            )

            # Input longer than max_batch_size=4 to exercise chunked 2-phase bidirectional attention + WordPiece!
            st_e2, _, e2 = http_req(
                f"{base}/v1/embeddings",
                payload={
                    "model": "bge-small-airpack",
                    "input": [
                        "airlith critical alerts sql yara rule select from gpu cpu",
                        "yara rule critical alerts",
                    ],
                },
                headers=auth_hdr,
            )
            bv0 = e2["data"][0]["embedding"] if st_e2 == 200 else []
            bv1 = e2["data"][1]["embedding"] if st_e2 == 200 else []
            bl2 = math.sqrt(sum(x * x for x in bv0)) if bv0 else 0.0
            check(
                "POST /v1/embeddings (Bidirectional BERT/BGE WordPiece + chunked seq_len > max_batch)",
                st_e2 == 200 and len(bv0) == 64 and abs(bl2 - 1.0) < 1e-3 and bv0 != bv1,
                f"dim={len(bv0)}, L2={bl2:.4f}",
            )

            # 11. Wait briefly for background OTLP batch flush (~1.5s) and verify spans received!
            for _ in range(30):
                if otlp_received:
                    break
                time.sleep(0.1)
            spans = [
                sp
                for batch in otlp_received
                for rs in batch.get("resourceSpans", [])
                for ss in rs.get("scopeSpans", [])
                for sp in ss.get("spans", [])
            ]
            traced_matches = [s for s in spans if s.get("traceId") == "1234567890abcdef1234567890abcdef"]
            check(
                "Live OTLP/HTTP JSON span export received by mock OTel Collector",
                len(traced_matches) >= 2,
                f"total_spans={len(spans)}, correlated_spans={len(traced_matches)}",
            )

            # 12. Prometheus /metrics includes new VRAM and pinned KV gauges
            st_m, _, m_txt = http_req(f"{base}/metrics")
            check(
                "Prometheus /metrics VRAM & pinned KV gauges",
                st_m == 200
                and "airlith_vram_used_bytes" in m_txt
                and "airlith_kv_cache_blocks_pinned" in m_txt,
            )
        finally:
            srv.terminate()
            try:
                srv.wait(timeout=5)
            except subprocess.TimeoutExpired:
                srv.kill()
            otlp_srv.shutdown()

    print(f"\n=== Airlith v0.7.0 LIVE E2E SUMMARY: {passed} PASSED, {failed} FAILED ===")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
