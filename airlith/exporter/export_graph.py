#!/usr/bin/env python3
"""
Airlith v0.6.0 Universal Connected-Side Model Cartridge Exporter (`airlith.graph.v2`)

Reads ANY HuggingFace Transformer checkpoint (config.json + single or multi-shard *.safetensors)
and emits a declarative, hardware-agnostic, non-Turing-complete `architecture.airgraph` bytecode
specification using Airlith's universal Tile-IR opset.

Supported open-source model families (zero runtime code changes per model!):
  - Llama 2 / 3 / 3.1 / 3.2 / 3.3, SmolLM, Yi, DeepSeek-V2/V3
  - Qwen 2 / 2.5 / Qwen 3 (with QK-Norm & head_dim=128)
  - Mistral / Mixtral
  - Phi-3 / Phi-4 (fused qkv_proj + gate_up_proj via CopySlice)
  - Google Gemma 2 / Gemma 3 (4-norm +1 offset, attn & final softcap, sliding window, QK-Norm)
  - Google Gemma 4 (`E2B`, `E4B` PLE, `26B-A4B` MoE, `31B` Dense: dual head_dim 256+512,
    proportional p-RoPE, cross-layer KV sharing, double-wide MLP, weightless V-norm,
    k_eq_v, Per-Layer Embeddings, layer_scalar, GeGLU, parallel MoE + dense MLP!)

Inside the air-gap, the <7 MB Airlith runtime executes `.airgraph` directly on
NVIDIA / AMD / Intel GPUs without Python, PyTorch, transformers, or --trust-remote-code.
"""

import argparse
import hashlib
import hmac
import json
import math
import os
import struct
from typing import Any


def compute_canonical_ops_sha256(
    schema: str, model_type: str, weights_file: str, ops: list[dict[str, Any]]
) -> str:
    """Deterministic cross-language SHA-256 over all structural Tile-IR ops (exact match with Rust runtime)."""
    lines = [f"{schema}|{model_type}|{weights_file}|{len(ops)}"]
    for op in ops:
        tag = op["op"]
        if tag == "EmbedLookup":
            lines.append(f"EmbedLookup|{op['out']}|{op['weight']}|{op.get('dim', 0)}")
        elif tag == "FusedRMSNorm":
            lines.append(
                f"FusedRMSNorm|{op['out']}|{op['in']}|{op.get('weight') or ''}|{op.get('dim', 0)}|{op.get('num_heads', 1)}"
            )
        elif tag == "TileGEMM":
            lines.append(
                f"TileGEMM|{op['out']}|{op['in']}|{op['weight']}|{op.get('bias') or ''}|{op['out_dim']}|{op['in_dim']}"
            )
        elif tag == "RoPE":
            lines.append(
                f"RoPE|{op['inout']}|{op['num_heads']}|{op['head_dim']}|{op.get('rotary_dim') or op['head_dim']}|{op.get('freq_dim') or op['head_dim']}"
            )
        elif tag == "KVCacheWritePaged":
            lines.append(f"KVCacheWritePaged|{op['layer']}|{op['k']}|{op['v']}|{op.get('kv_dim', 0)}")
        elif tag == "PagedAttn":
            lines.append(
                f"PagedAttn|{op['layer']}|{op['out']}|{op['q']}|{op['num_heads']}|{op['num_kv_heads']}|{op['head_dim']}|{op.get('sliding_window', 0)}"
            )
        elif tag == "SwiGLU":
            lines.append(f"SwiGLU|{op['out']}|{op['gate']}|{op['up']}|{op['size']}")
        elif tag == "GatedAct":
            lines.append(f"GatedAct|{op['out']}|{op['gate']}|{op['up']}|{op['size']}|{op['act']}")
        elif tag == "ResidualAdd":
            lines.append(f"ResidualAdd|{op['inout']}|{op['addend']}|{op.get('size', 0)}")
        elif tag == "ElemScale":
            lines.append(
                f"ElemScale|{op['inout']}|{op.get('weight') or ''}|{op.get('scalar_weight') or ''}|{op['size']}"
            )
        elif tag == "CopySlice":
            lines.append(
                f"CopySlice|{op['out']}|{op['src']}|{op['src_stride']}|{op['src_offset']}|{op['size']}"
            )
        elif tag == "LogitSoftcap":
            lines.append(f"LogitSoftcap|{op['inout']}|{op['size']}")
        elif tag == "MoERouter":
            lines.append(
                f"MoERouter|{op['scores']}|{op['topk_ids']}|{op['topk_weights']}|{op.get('per_expert_scale') or ''}|{op['num_experts']}|{op['top_k']}|{1 if op.get('norm_topk') else 0}"
            )
        elif tag == "MoEExperts":
            lines.append(
                f"MoEExperts|{op['out']}|{op['in']}|{op['topk_ids']}|{op['topk_weights']}|{op['gate_up_weight']}|{op['down_weight']}|{op['num_experts']}|{op['top_k']}|{op['hidden_size']}|{op['moe_intermediate']}|{op['act']}"
            )
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


MAX_SAFETENSORS_HEADER_BYTES = 256 * 1024 * 1024


def safe_join(base_dir: str, rel_path: str) -> str:
    if not rel_path or "\x00" in rel_path or os.path.isabs(rel_path):
        raise ValueError(f"Unsafe shard path in checkpoint index: {rel_path!r}")
    base_real = os.path.realpath(base_dir)
    target_real = os.path.realpath(os.path.join(base_real, rel_path))
    if target_real != base_real and not target_real.startswith(base_real + os.sep):
        raise ValueError(f"Shard path escapes model directory: {rel_path!r}")
    return target_real


def read_safetensors_header(path: str) -> dict[str, dict[str, Any]]:
    with open(path, "rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header in {path}")
        hdr_len = struct.unpack("<Q", raw_len)[0]
        if hdr_len > MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError(f"Safetensors header length {hdr_len} exceeds safety bound in {path}")
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    return {k: v for k, v in hdr.items() if k != "__metadata__"}


def load_all_tensors(model_dir: str) -> tuple[str, dict[str, dict[str, Any]]]:
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    single_path = os.path.join(model_dir, "model.safetensors")
    if os.path.exists(idx_path):
        with open(idx_path, "r", encoding="utf-8") as f:
            idx = json.load(f)
        shards = sorted(set(idx["weight_map"].values()))
        tensors: dict[str, dict[str, Any]] = {}
        for sh in shards:
            sh_path = safe_join(model_dir, sh)
            if os.path.exists(sh_path):
                tensors.update(read_safetensors_header(sh_path))
        return "model.safetensors.index.json", tensors
    if os.path.exists(single_path):
        return "model.safetensors", read_safetensors_header(single_path)
    # Fallback: pick first .safetensors file in directory
    for fn in sorted(os.listdir(model_dir)):
        if fn.endswith(".safetensors"):
            return fn, read_safetensors_header(os.path.join(model_dir, fn))
    raise FileNotFoundError(f"No .safetensors or .index.json found in {model_dir}")


def detect_chat_template_and_stops(
    model_dir: str,
    root_cfg: dict[str, Any],
    text_cfg: dict[str, Any],
    model_type: str,
) -> tuple[str, int, list[int], list[int], bool, int, int]:
    tok_json_path = os.path.join(model_dir, "tokenizer.json")
    vocab_map: dict[str, int] = {}
    if os.path.exists(tok_json_path):
        with open(tok_json_path, "r", encoding="utf-8") as f:
            tj = json.load(f)
        for item in tj.get("added_tokens", []):
            if "content" in item and "id" in item:
                vocab_map[item["content"]] = int(item["id"])
        mv = tj.get("model", {}).get("vocab", {})
        if isinstance(mv, dict):
            for k in ("<|im_start|>", "<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<turn|>", "<|end|>", "<bos>", "<eos>"):
                if k in mv and k not in vocab_map:
                    vocab_map[k] = int(mv[k])

    bos_id = text_cfg.get("bos_token_id", root_cfg.get("bos_token_id", 1))
    if isinstance(bos_id, list):
        bos_id = int(bos_id[0]) if bos_id else 1
    elif bos_id is None:
        bos_id = vocab_map.get("<bos>", 1)
    else:
        bos_id = int(bos_id)

    raw_eos = root_cfg.get("eos_token_id", text_cfg.get("eos_token_id", 2))
    eos_ids = [int(e) for e in raw_eos] if isinstance(raw_eos, list) else ([int(raw_eos)] if raw_eos is not None else [2])
    t_eos = text_cfg.get("eos_token_id")
    if isinstance(t_eos, list):
        for e in t_eos:
            if int(e) not in eos_ids:
                eos_ids.append(int(e))
    elif t_eos is not None and int(t_eos) not in eos_ids:
        eos_ids.append(int(t_eos))

    stop_ids = list(eos_ids)
    im_start_id = vocab_map.get("<|im_start|>", 0)
    im_end_id = vocab_map.get("<|im_end|>", 0)

    mt = model_type.lower()
    if mt in ("gemma4", "gemma4_text"):
        template = "gemma4"
        add_bos = True
        for tok in ("<eos>", "<turn|>"):
            if tok in vocab_map and vocab_map[tok] not in stop_ids:
                stop_ids.append(vocab_map[tok])
    elif mt in ("gemma", "gemma2", "gemma3", "gemma3_text"):
        template = "gemma"
        add_bos = True
        for tok in ("<eos>", "<end_of_turn>"):
            if tok in vocab_map and vocab_map[tok] not in stop_ids:
                stop_ids.append(vocab_map[tok])
    elif mt in ("qwen3", "qwen3_moe"):
        template = "qwen3"
        add_bos = False
        if im_end_id and im_end_id not in stop_ids:
            stop_ids.append(im_end_id)
    elif mt in ("qwen2", "qwen2_moe", "smollm", "smollm3") or "<|im_start|>" in vocab_map:
        template = "chatml"
        add_bos = False
        if im_end_id and im_end_id not in stop_ids:
            stop_ids.append(im_end_id)
    elif mt in ("llama", "llama4") and "<|start_header_id|>" in vocab_map:
        template = "llama3"
        add_bos = True
        if "<|eot_id|>" in vocab_map and vocab_map["<|eot_id|>"] not in stop_ids:
            stop_ids.append(vocab_map["<|eot_id|>"])
    elif mt in ("phi3", "phi4"):
        template = "phi3"
        add_bos = False
        if "<|end|>" in vocab_map and vocab_map["<|end|>"] not in stop_ids:
            stop_ids.append(vocab_map["<|end|>"])
    elif mt in ("mistral", "mixtral"):
        template = "mistral"
        add_bos = True
    else:
        template = "chatml" if "<|im_start|>" in vocab_map else "raw"
        add_bos = False

    return template, bos_id, eos_ids, stop_ids, add_bos, im_start_id, im_end_id


def parse_rope_for_layer(
    text_cfg: dict[str, Any],
    layer_type: str,
    head_dim: int,
    is_gemma4: bool,
    is_gemma3: bool,
) -> tuple[float, int, int, float]:
    """Returns (theta, rotary_dim, freq_dim, rope_factor)."""
    rp = text_cfg.get("rope_parameters")
    if isinstance(rp, dict):
        sub = rp.get(layer_type, rp) if layer_type in rp else rp
        if isinstance(sub, dict):
            theta = float(sub.get("rope_theta", text_cfg.get("rope_theta", 10000.0)))
            factor = float(sub.get("factor", 1.0))
            partial = float(sub.get("partial_rotary_factor", 1.0))
            rope_type = str(sub.get("rope_type", "default"))
            rotary_dim = int(round(head_dim * partial))
            rotary_dim = max(2, rotary_dim - (rotary_dim % 2))
            # Gemma 4 proportional RoPE: frequencies computed over full head_dim, applied to first rotary_dim pairs!
            freq_dim = head_dim if rope_type == "proportional" else rotary_dim
            return theta, rotary_dim, freq_dim, factor

    # Gemma 3 dual-theta fallback (rope_local_base_freq vs rope_theta)
    if is_gemma3 and layer_type == "sliding_attention":
        theta = float(text_cfg.get("rope_local_base_freq", 10000.0))
        return theta, head_dim, head_dim, 1.0

    theta = float(text_cfg.get("rope_theta", 10000.0))
    partial = float(text_cfg.get("partial_rotary_factor", 1.0))
    rotary_dim = int(round(head_dim * partial))
    rotary_dim = max(2, rotary_dim - (rotary_dim % 2))
    rs = text_cfg.get("rope_scaling")
    factor = 1.0
    if isinstance(rs, dict) and rs.get("rope_type", rs.get("type")) == "linear":
        factor = float(rs.get("factor", 1.0))
    return theta, rotary_dim, rotary_dim, factor


def export_cartridge(model_dir: str, out_path: str, signing_key: str | None = None) -> None:
    cfg_path = os.path.join(model_dir, "config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        root_cfg = json.load(f)

    text_cfg = root_cfg.get("text_config", root_cfg)
    weights_file, tensors = load_all_tensors(model_dir)

    root_type = str(root_cfg.get("model_type", "unknown")).lower()
    text_type = str(text_cfg.get("model_type", root_type)).lower()
    model_type = root_type if root_type in ("gemma4", "gemma3") else text_type

    is_gemma4 = model_type in ("gemma4", "gemma4_text")
    is_gemma3 = model_type in ("gemma3", "gemma3_text")
    is_gemma2 = model_type in ("gemma2",)
    is_gemma_family = is_gemma4 or is_gemma3 or is_gemma2 or model_type == "gemma"

    # Detect weight prefix (`model.language_model.` for multimodal Gemma 3/4 vs `model.`)
    if "model.language_model.embed_tokens.weight" in tensors:
        prefix = "model.language_model."
    elif "language_model.model.embed_tokens.weight" in tensors:
        prefix = "language_model.model."
    else:
        prefix = "model."

    hidden_size = int(text_cfg["hidden_size"])
    base_inter = int(text_cfg["intermediate_size"])
    num_layers = int(text_cfg["num_hidden_layers"])
    num_heads = int(text_cfg["num_attention_heads"])
    num_kv_heads = int(text_cfg.get("num_key_value_heads", num_heads))
    num_global_kv_heads = int(text_cfg.get("num_global_key_value_heads") or num_kv_heads)
    head_dim = int(text_cfg.get("head_dim", hidden_size // num_heads))
    global_head_dim = int(text_cfg.get("global_head_dim") or head_dim)
    vocab_size = int(text_cfg["vocab_size"])
    rms_eps = float(text_cfg.get("rms_norm_eps", 1e-6))
    tie_embeddings = bool(text_cfg.get("tie_word_embeddings", root_cfg.get("tie_word_embeddings", False)))

    # Norm offset: Gemma 1/2/3 use (1 + weight); Gemma 4, Llama, Qwen, Mistral, Phi use raw weight (0.0)!
    norm_offset = 1.0 if (is_gemma_family and not is_gemma4) else 0.0

    # Activation function
    raw_act = str(text_cfg.get("hidden_activation", text_cfg.get("hidden_act", "silu"))).lower()
    mlp_act = "gelu_tanh" if ("gelu" in raw_act) else "silu"

    # Embedding scale: all Gemma models scale embeddings by sqrt(hidden_size)
    embed_scale = math.sqrt(hidden_size) if is_gemma_family else 1.0

    # Layer types & sliding window
    sliding_window = int(text_cfg.get("sliding_window") or 0)
    layer_types = text_cfg.get("layer_types")
    if not layer_types:
        if is_gemma2 and sliding_window > 0:
            layer_types = ["sliding_attention" if (i % 2 == 0) else "full_attention" for i in range(num_layers)]
        elif is_gemma3 and sliding_window > 0:
            pat = int(text_cfg.get("sliding_window_pattern", 6))
            layer_types = ["full_attention" if ((i + 1) % pat == 0) else "sliding_attention" for i in range(num_layers)]
        else:
            layer_types = ["full_attention"] * num_layers

    # Gemma 4 cross-layer KV sharing & double-wide MLP
    num_kv_shared = int(text_cfg.get("num_kv_shared_layers") or 0)
    first_kv_shared = num_layers - num_kv_shared
    use_double_wide_mlp = bool(text_cfg.get("use_double_wide_mlp", False))
    attention_k_eq_v = bool(text_cfg.get("attention_k_eq_v", False))

    # Softcapping
    attn_softcap = float(text_cfg.get("attn_logit_softcapping") or 0.0)
    final_softcap = float(text_cfg.get("final_logit_softcapping") or 0.0)
    query_pre_attn_scalar = text_cfg.get("query_pre_attn_scalar")

    # Gemma 4 PLE (Per-Layer Embeddings)
    ple_dim = int(text_cfg.get("hidden_size_per_layer_input") or 0)
    has_ple = ple_dim > 0 and f"{prefix}embed_tokens_per_layer.weight" in tensors

    # MoE configuration (Gemma 4 26B-A4B parallel MoE)
    enable_moe = bool(text_cfg.get("enable_moe_block", False))
    num_experts = int(text_cfg.get("num_experts") or 0)
    top_k_experts = int(text_cfg.get("top_k_experts") or 0)
    expert_inter = int(text_cfg.get("expert_intermediate_size") or 0)

    def req(name: str) -> str:
        if name not in tensors:
            raise KeyError(f"Expected tensor {name!r} not found in checkpoint ({len(tensors)} tensors)")
        return name

    def opt(name: str) -> str | None:
        return name if name in tensors else None

    # Track scratch buffer requirements dynamically
    buffers: dict[str, int] = {}

    def need_buf(name: str, elems: int) -> None:
        buffers[name] = max(buffers.get(name, 0), int(elems))

    need_buf("x", hidden_size)
    need_buf("h_norm", hidden_size)
    need_buf("o_proj", hidden_size)
    need_buf("mlp_down", hidden_size)
    need_buf("logits", vocab_size)

    # Pre-plan physical KV layers (Gemma 4 KV-shared layers reuse the last non-shared layer of the same type!)
    kv_layers: list[dict[str, int]] = []
    last_kv_idx_by_type: dict[str, int] = {}
    layer_to_kv_idx: list[int] = []
    unique_head_dims_set: set[int] = set()

    for layer in range(num_layers):
        ltype = layer_types[layer]
        is_full = ltype == "full_attention"
        hd = global_head_dim if (is_gemma4 and is_full) else head_dim
        kvh = num_global_kv_heads if (is_gemma4 and is_full) else num_kv_heads
        unique_head_dims_set.add(hd)
        if layer < first_kv_shared:
            kv_idx = len(kv_layers)
            kv_layers.append({"kv_dim": kvh * hd, "head_dim": hd, "num_kv_heads": kvh})
            last_kv_idx_by_type[ltype] = kv_idx
            layer_to_kv_idx.append(kv_idx)
        else:
            layer_to_kv_idx.append(last_kv_idx_by_type[ltype])

    ops: list[dict[str, Any]] = []

    # 1. Token embedding (+ Gemma 4 PLE projection if present)
    embed_w = req(f"{prefix}embed_tokens.weight")
    ops.append({
        "op": "EmbedLookup",
        "out": "x",
        "weight": embed_w,
        "dim": hidden_size,
        "scale": embed_scale,
    })

    if has_ple:
        total_ple = num_layers * ple_dim
        need_buf("ple_emb", total_ple)
        need_buf("ple_proj", total_ple)
        need_buf("ple_proj_norm", total_ple)
        need_buf("ple_gate", ple_dim)
        need_buf("ple_slice", ple_dim)
        need_buf("ple_act", ple_dim)
        need_buf("ple_out", hidden_size)
        ops.extend([
            {
                "op": "EmbedLookup",
                "out": "ple_emb",
                "weight": req(f"{prefix}embed_tokens_per_layer.weight"),
                "dim": total_ple,
                "scale": math.sqrt(ple_dim),
            },
            {
                "op": "TileGEMM",
                "out": "ple_proj",
                "in": "x",
                "weight": req(f"{prefix}per_layer_model_projection.weight"),
                "bias": None,
                "out_dim": total_ple,
                "in_dim": hidden_size,
            },
            {
                "op": "ElemScale",
                "inout": "ple_proj",
                "scale": 1.0 / math.sqrt(hidden_size),
                "size": total_ple,
            },
            {
                "op": "FusedRMSNorm",
                "out": "ple_proj_norm",
                "in": "ple_proj",
                "weight": req(f"{prefix}per_layer_projection_norm.weight"),
                "eps": rms_eps,
                "weight_offset": 0.0,
                "dim": ple_dim,
                "num_heads": num_layers,
            },
            {
                "op": "ResidualAdd",
                "inout": "ple_emb",
                "addend": "ple_proj_norm",
                "size": total_ple,
                "alpha": 1.0 / math.sqrt(2.0),
                "beta": 1.0 / math.sqrt(2.0),
            },
        ])

    max_inter = base_inter

    # 2. Transformer Decoder Layers
    for layer in range(num_layers):
        p = f"{prefix}layers.{layer}"
        ltype = layer_types[layer]
        is_sliding = ltype == "sliding_attention"
        is_full = not is_sliding
        hd = global_head_dim if (is_gemma4 and is_full) else head_dim
        kvh = num_global_kv_heads if (is_gemma4 and is_full) else num_kv_heads
        q_dim = num_heads * hd
        kv_dim = kvh * hd
        is_kv_shared = layer >= first_kv_shared
        kv_idx = layer_to_kv_idx[layer]

        need_buf("q", q_dim)
        need_buf("k", kv_dim)
        need_buf("v", kv_dim)
        need_buf("attn_out", q_dim)

        layer_theta, rdim, fdim, rfactor = parse_rope_for_layer(text_cfg, ltype, hd, is_gemma4, is_gemma3)
        layer_sw = sliding_window if is_sliding else 0

        if is_gemma4:
            attn_scale = 1.0
        elif query_pre_attn_scalar is not None:
            attn_scale = 1.0 / math.sqrt(float(query_pre_attn_scalar))
        else:
            attn_scale = 1.0 / math.sqrt(float(hd))

        # Input LayerNorm
        ops.append({
            "op": "FusedRMSNorm",
            "out": "h_norm",
            "in": "x",
            "weight": req(f"{p}.input_layernorm.weight"),
            "eps": rms_eps,
            "weight_offset": norm_offset,
            "dim": hidden_size,
            "num_heads": 1,
        })

        # Q / K / V Projections (handles fused Phi-3/4 qkv_proj OR standard separate q/k/v + Gemma 4 KV sharing & k_eq_v)
        qkv_fused = opt(f"{p}.self_attn.qkv_proj.weight")
        if qkv_fused is not None:
            qkv_dim = q_dim + 2 * kv_dim
            need_buf("qkv", qkv_dim)
            ops.extend([
                {
                    "op": "TileGEMM",
                    "out": "qkv",
                    "in": "h_norm",
                    "weight": qkv_fused,
                    "bias": opt(f"{p}.self_attn.qkv_proj.bias"),
                    "out_dim": qkv_dim,
                    "in_dim": hidden_size,
                },
                {"op": "CopySlice", "out": "q", "src": "qkv", "src_stride": qkv_dim, "src_offset": 0, "size": q_dim},
                {"op": "CopySlice", "out": "k", "src": "qkv", "src_stride": qkv_dim, "src_offset": q_dim, "size": kv_dim},
                {"op": "CopySlice", "out": "v", "src": "qkv", "src_stride": qkv_dim, "src_offset": q_dim + kv_dim, "size": kv_dim},
            ])
        else:
            ops.append({
                "op": "TileGEMM",
                "out": "q",
                "in": "h_norm",
                "weight": req(f"{p}.self_attn.q_proj.weight"),
                "bias": opt(f"{p}.self_attn.q_proj.bias"),
                "out_dim": q_dim,
                "in_dim": hidden_size,
            })

        # Q-Norm (Qwen3, Gemma 3, Gemma 4)
        q_norm_w = opt(f"{p}.self_attn.q_norm.weight")
        if q_norm_w is not None:
            ops.append({
                "op": "FusedRMSNorm",
                "out": "q",
                "in": "q",
                "weight": q_norm_w,
                "eps": rms_eps,
                "weight_offset": norm_offset,
                "dim": hd,
                "num_heads": num_heads,
            })

        # RoPE on Q
        ops.append({
            "op": "RoPE",
            "inout": "q",
            "num_heads": num_heads,
            "head_dim": hd,
            "theta": layer_theta,
            "rotary_dim": rdim,
            "freq_dim": fdim,
            "rope_factor": rfactor,
        })

        # K, V, K-Norm, V-Norm, RoPE(K), KVCacheWritePaged (ONLY on non-KV-shared layers!)
        if not is_kv_shared:
            if qkv_fused is None:
                ops.append({
                    "op": "TileGEMM",
                    "out": "k",
                    "in": "h_norm",
                    "weight": req(f"{p}.self_attn.k_proj.weight"),
                    "bias": opt(f"{p}.self_attn.k_proj.bias"),
                    "out_dim": kv_dim,
                    "in_dim": hidden_size,
                })
                use_k_eq_v = is_gemma4 and attention_k_eq_v and is_full
                v_proj_w = None if use_k_eq_v else opt(f"{p}.self_attn.v_proj.weight")
                if v_proj_w is not None:
                    ops.append({
                        "op": "TileGEMM",
                        "out": "v",
                        "in": "h_norm",
                        "weight": v_proj_w,
                        "bias": opt(f"{p}.self_attn.v_proj.bias"),
                        "out_dim": kv_dim,
                        "in_dim": hidden_size,
                    })
                else:
                    # Gemma 4 attention_k_eq_v: copy raw K -> V BEFORE k_norm and RoPE!
                    ops.append({
                        "op": "CopySlice",
                        "out": "v",
                        "src": "k",
                        "src_stride": kv_dim,
                        "src_offset": 0,
                        "size": kv_dim,
                    })

            k_norm_w = opt(f"{p}.self_attn.k_norm.weight")
            if k_norm_w is not None:
                ops.append({
                    "op": "FusedRMSNorm",
                    "out": "k",
                    "in": "k",
                    "weight": k_norm_w,
                    "eps": rms_eps,
                    "weight_offset": norm_offset,
                    "dim": hd,
                    "num_heads": kvh,
                })

            ops.append({
                "op": "RoPE",
                "inout": "k",
                "num_heads": kvh,
                "head_dim": hd,
                "theta": layer_theta,
                "rotary_dim": rdim,
                "freq_dim": fdim,
                "rope_factor": rfactor,
            })

            if is_gemma4:
                # Gemma 4 weightless V-Norm (with_scale=False)
                ops.append({
                    "op": "FusedRMSNorm",
                    "out": "v",
                    "in": "v",
                    "weight": None,
                    "eps": rms_eps,
                    "weight_offset": 0.0,
                    "dim": hd,
                    "num_heads": kvh,
                })

            ops.append({
                "op": "KVCacheWritePaged",
                "layer": kv_idx,
                "k": "k",
                "v": "v",
                "kv_dim": kv_dim,
            })

        # PagedAttention
        ops.append({
            "op": "PagedAttn",
            "layer": kv_idx,
            "out": "attn_out",
            "q": "q",
            "num_heads": num_heads,
            "num_kv_heads": kvh,
            "head_dim": hd,
            "scale": attn_scale,
            "sliding_window": layer_sw,
            "logit_softcap": attn_softcap,
        })

        # O-Proj
        ops.append({
            "op": "TileGEMM",
            "out": "o_proj",
            "in": "attn_out",
            "weight": req(f"{p}.self_attn.o_proj.weight"),
            "bias": opt(f"{p}.self_attn.o_proj.bias"),
            "out_dim": hidden_size,
            "in_dim": q_dim,
        })

        # Post-Attention Norm & Residual (4-norm Gemma 2/3/4 vs 2-norm Llama/Qwen/Mistral/Phi)
        pre_ff_norm = opt(f"{p}.pre_feedforward_layernorm.weight")
        post_attn_norm = req(f"{p}.post_attention_layernorm.weight")
        if pre_ff_norm is not None:
            ops.extend([
                {
                    "op": "FusedRMSNorm",
                    "out": "o_proj",
                    "in": "o_proj",
                    "weight": post_attn_norm,
                    "eps": rms_eps,
                    "weight_offset": norm_offset,
                    "dim": hidden_size,
                    "num_heads": 1,
                },
                {"op": "ResidualAdd", "inout": "x", "addend": "o_proj", "size": hidden_size},
                {
                    "op": "FusedRMSNorm",
                    "out": "h_norm",
                    "in": "x",
                    "weight": pre_ff_norm,
                    "eps": rms_eps,
                    "weight_offset": norm_offset,
                    "dim": hidden_size,
                    "num_heads": 1,
                },
            ])
        else:
            ops.extend([
                {"op": "ResidualAdd", "inout": "x", "addend": "o_proj", "size": hidden_size},
                {
                    "op": "FusedRMSNorm",
                    "out": "h_norm",
                    "in": "x",
                    "weight": post_attn_norm,
                    "eps": rms_eps,
                    "weight_offset": norm_offset,
                    "dim": hidden_size,
                    "num_heads": 1,
                },
            ])

        # Dense MLP (handles Gemma 4 double-wide MLP on KV-shared layers AND fused Phi-3/4 gate_up_proj!)
        layer_inter = base_inter * (2 if (use_double_wide_mlp and is_kv_shared) else 1)
        gate_w = opt(f"{p}.mlp.gate_proj.weight")
        if gate_w is not None:
            layer_inter = int(tensors[gate_w]["shape"][0])
        elif opt(f"{p}.mlp.gate_up_proj.weight") is not None:
            layer_inter = int(tensors[f"{p}.mlp.gate_up_proj.weight"]["shape"][0]) // 2
        max_inter = max(max_inter, layer_inter)

        need_buf("mlp_gate", layer_inter)
        need_buf("mlp_up", layer_inter)
        need_buf("mlp_act", layer_inter)

        if gate_w is not None:
            ops.extend([
                {
                    "op": "TileGEMM",
                    "out": "mlp_gate",
                    "in": "h_norm",
                    "weight": gate_w,
                    "bias": opt(f"{p}.mlp.gate_proj.bias"),
                    "out_dim": layer_inter,
                    "in_dim": hidden_size,
                },
                {
                    "op": "TileGEMM",
                    "out": "mlp_up",
                    "in": "h_norm",
                    "weight": req(f"{p}.mlp.up_proj.weight"),
                    "bias": opt(f"{p}.mlp.up_proj.bias"),
                    "out_dim": layer_inter,
                    "in_dim": hidden_size,
                },
                {
                    "op": "GatedAct",
                    "out": "mlp_act",
                    "gate": "mlp_gate",
                    "up": "mlp_up",
                    "size": layer_inter,
                    "act": mlp_act,
                },
            ])
        else:
            gu_w = req(f"{p}.mlp.gate_up_proj.weight")
            need_buf("mlp_gate_up", 2 * layer_inter)
            ops.extend([
                {
                    "op": "TileGEMM",
                    "out": "mlp_gate_up",
                    "in": "h_norm",
                    "weight": gu_w,
                    "bias": opt(f"{p}.mlp.gate_up_proj.bias"),
                    "out_dim": 2 * layer_inter,
                    "in_dim": hidden_size,
                },
                {"op": "CopySlice", "out": "mlp_gate", "src": "mlp_gate_up", "src_stride": 2 * layer_inter, "src_offset": 0, "size": layer_inter},
                {"op": "CopySlice", "out": "mlp_up", "src": "mlp_gate_up", "src_stride": 2 * layer_inter, "src_offset": layer_inter, "size": layer_inter},
                {"op": "GatedAct", "out": "mlp_act", "gate": "mlp_gate", "up": "mlp_up", "size": layer_inter, "act": mlp_act},
            ])

        ops.append({
            "op": "TileGEMM",
            "out": "mlp_down",
            "in": "mlp_act",
            "weight": req(f"{p}.mlp.down_proj.weight"),
            "bias": opt(f"{p}.mlp.down_proj.bias"),
            "out_dim": hidden_size,
            "in_dim": layer_inter,
        })

        # Gemma 4 Parallel MoE Branch (26B-A4B)
        if enable_moe and f"{p}.router.proj.weight" in tensors:
            need_buf("moe_scores", num_experts)
            need_buf("moe_ids", top_k_experts)
            need_buf("moe_weights", top_k_experts)
            need_buf("moe_out", hidden_size)
            ops.extend([
                {
                    "op": "FusedRMSNorm",
                    "out": "mlp_down",
                    "in": "mlp_down",
                    "weight": req(f"{p}.post_feedforward_layernorm_1.weight"),
                    "eps": rms_eps,
                    "weight_offset": 0.0,
                    "dim": hidden_size,
                    "num_heads": 1,
                },
                {
                    "op": "FusedRMSNorm",
                    "out": "h_norm",
                    "in": "x",
                    "weight": None,
                    "eps": rms_eps,
                    "weight_offset": 0.0,
                    "dim": hidden_size,
                    "num_heads": 1,
                },
                {
                    "op": "ElemScale",
                    "inout": "h_norm",
                    "weight": req(f"{p}.router.scale"),
                    "scale": 1.0 / math.sqrt(hidden_size),
                    "size": hidden_size,
                },
                {
                    "op": "TileGEMM",
                    "out": "moe_scores",
                    "in": "h_norm",
                    "weight": req(f"{p}.router.proj.weight"),
                    "bias": None,
                    "out_dim": num_experts,
                    "in_dim": hidden_size,
                },
                {
                    "op": "MoERouter",
                    "scores": "moe_scores",
                    "topk_ids": "moe_ids",
                    "topk_weights": "moe_weights",
                    "per_expert_scale": opt(f"{p}.router.per_expert_scale"),
                    "num_experts": num_experts,
                    "top_k": top_k_experts,
                    "norm_topk": True,
                },
                {
                    "op": "FusedRMSNorm",
                    "out": "h_norm",
                    "in": "x",
                    "weight": req(f"{p}.pre_feedforward_layernorm_2.weight"),
                    "eps": rms_eps,
                    "weight_offset": 0.0,
                    "dim": hidden_size,
                    "num_heads": 1,
                },
                {
                    "op": "MoEExperts",
                    "out": "moe_out",
                    "in": "h_norm",
                    "topk_ids": "moe_ids",
                    "topk_weights": "moe_weights",
                    "gate_up_weight": req(f"{p}.experts.gate_up_proj"),
                    "down_weight": req(f"{p}.experts.down_proj"),
                    "num_experts": num_experts,
                    "top_k": top_k_experts,
                    "hidden_size": hidden_size,
                    "moe_intermediate": expert_inter,
                    "act": mlp_act,
                },
                {
                    "op": "FusedRMSNorm",
                    "out": "moe_out",
                    "in": "moe_out",
                    "weight": req(f"{p}.post_feedforward_layernorm_2.weight"),
                    "eps": rms_eps,
                    "weight_offset": 0.0,
                    "dim": hidden_size,
                    "num_heads": 1,
                },
                {"op": "ResidualAdd", "inout": "mlp_down", "addend": "moe_out", "size": hidden_size},
            ])

        post_ff_norm = opt(f"{p}.post_feedforward_layernorm.weight")
        if post_ff_norm is not None:
            ops.append({
                "op": "FusedRMSNorm",
                "out": "mlp_down",
                "in": "mlp_down",
                "weight": post_ff_norm,
                "eps": rms_eps,
                "weight_offset": norm_offset,
                "dim": hidden_size,
                "num_heads": 1,
            })

        ops.append({"op": "ResidualAdd", "inout": "x", "addend": "mlp_down", "size": hidden_size})

        # Gemma 4 Per-Layer Input Gate + Projection
        if has_ple:
            ops.extend([
                {
                    "op": "TileGEMM",
                    "out": "ple_gate",
                    "in": "x",
                    "weight": req(f"{p}.per_layer_input_gate.weight"),
                    "bias": None,
                    "out_dim": ple_dim,
                    "in_dim": hidden_size,
                },
                {
                    "op": "CopySlice",
                    "out": "ple_slice",
                    "src": "ple_emb",
                    "src_stride": num_layers * ple_dim,
                    "src_offset": layer * ple_dim,
                    "size": ple_dim,
                },
                {
                    "op": "GatedAct",
                    "out": "ple_act",
                    "gate": "ple_gate",
                    "up": "ple_slice",
                    "size": ple_dim,
                    "act": mlp_act,
                },
                {
                    "op": "TileGEMM",
                    "out": "ple_out",
                    "in": "ple_act",
                    "weight": req(f"{p}.per_layer_projection.weight"),
                    "bias": None,
                    "out_dim": hidden_size,
                    "in_dim": ple_dim,
                },
                {
                    "op": "FusedRMSNorm",
                    "out": "ple_out",
                    "in": "ple_out",
                    "weight": req(f"{p}.post_per_layer_input_norm.weight"),
                    "eps": rms_eps,
                    "weight_offset": 0.0,
                    "dim": hidden_size,
                    "num_heads": 1,
                },
                {"op": "ResidualAdd", "inout": "x", "addend": "ple_out", "size": hidden_size},
            ])

        # Gemma 4 per-layer scalar
        layer_scalar = opt(f"{p}.layer_scalar")
        if layer_scalar is not None:
            ops.append({
                "op": "ElemScale",
                "inout": "x",
                "scalar_weight": layer_scalar,
                "scale": 1.0,
                "size": hidden_size,
            })

    # 3. Final Norm + LM Head (+ optional Final Logit Softcap)
    lm_head_w = embed_w if (tie_embeddings or "lm_head.weight" not in tensors) else req("lm_head.weight")
    ops.extend([
        {
            "op": "FusedRMSNorm",
            "out": "h_norm",
            "in": "x",
            "weight": req(f"{prefix}norm.weight"),
            "eps": rms_eps,
            "weight_offset": norm_offset,
            "dim": hidden_size,
            "num_heads": 1,
        },
        {
            "op": "TileGEMM",
            "out": "logits",
            "in": "h_norm",
            "weight": lm_head_w,
            "bias": None,
            "out_dim": vocab_size,
            "in_dim": hidden_size,
        },
    ])
    if final_softcap > 0.0:
        ops.append({
            "op": "LogitSoftcap",
            "inout": "logits",
            "cap": final_softcap,
            "size": vocab_size,
        })

    template, bos_id, eos_ids, stop_ids, add_bos, im_start_id, im_end_id = detect_chat_template_and_stops(
        model_dir, root_cfg, text_cfg, model_type
    )

    cartridge = {
        "schema": "airlith.graph.v2",
        "model_type": model_type,
        "architectures": root_cfg.get("architectures", []),
        "weights_file": weights_file,
        "tokenizer_file": "tokenizer.json",
        "dims": {
            "hidden_size": hidden_size,
            "intermediate_size": max_inter,
            "num_layers": num_layers,
            "num_heads": num_heads,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "vocab_size": vocab_size,
            "max_position_embeddings": int(text_cfg.get("max_position_embeddings", 32768)),
            "unique_head_dims": sorted(unique_head_dims_set),
            "kv_layers": kv_layers,
        },
        "tokens": {
            "bos_id": bos_id,
            "eos_ids": eos_ids,
            "im_start_id": im_start_id,
            "im_end_id": im_end_id,
            "stop_ids": stop_ids,
            "chat_template": template,
            "add_bos": add_bos,
        },
        "buffers": buffers,
        "safety": {
            "turing_complete": False,
            "arbitrary_code_execution": False,
            "verified_tensor_count": len(tensors),
            "op_count": len(ops),
        },
        "ops": ops,
    }

    raw = json.dumps(cartridge, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    ops_sha = compute_canonical_ops_sha256("airlith.graph.v2", model_type, weights_file, ops)
    cartridge["graph_sha256"] = digest
    cartridge["ops_sha256"] = ops_sha
    sign_key = signing_key or os.environ.get("AIRLITH_SIGNING_KEY")
    if sign_key:
        sig = hmac.new(sign_key.encode("utf-8"), ops_sha.encode("utf-8"), hashlib.sha256).hexdigest()
        cartridge["signature_hmac_sha256"] = sig
    final_raw = json.dumps(cartridge, indent=2).encode("utf-8")

    with open(out_path, "wb") as f:
        f.write(final_raw)

    print(f"Exported Airlith v2 Executable Model Cartridge: {out_path}")
    print(f"  Model:        {model_type} ({root_cfg.get('architectures')})")
    print(f"  Template:     {template} (add_bos={add_bos}, bos={bos_id}, stops={stop_ids})")
    print(f"  Head Dims:    {sorted(unique_head_dims_set)} | KV Pools: {len(kv_layers)}/{num_layers} layers | PLE={has_ple} | MoE={enable_moe}")
    print(f"  Tile-IR Ops:  {len(ops)} declarative ops (non-Turing-complete)")
    print(f"  Size:         {len(final_raw):,} bytes ({len(final_raw)/1024:.1f} KiB)")
    print(f"  Graph SHA256: {digest[:16]} | Ops SHA256: {ops_sha[:16]}" + (" [HMAC-SIGNED]" if sign_key else ""))


def main() -> None:
    p = argparse.ArgumentParser(description="Export any HuggingFace checkpoint into a Airlith .airgraph v2 cartridge.")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--signing-key", default=None, help="Optional HMAC-SHA256 signing key for air-gap cartridge verification")
    args = p.parse_args()
    out = args.out or os.path.join(args.model_dir, "architecture.airgraph")
    export_cartridge(args.model_dir, out, args.signing_key)


if __name__ == "__main__":
    main()
