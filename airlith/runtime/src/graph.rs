use crate::crypto::{
    ct_eq_str, ed25519_verify_any, hmac_sha256_hex, sha256_file, sha256_hex, Ed25519SignatureEntry,
    TrustedEd25519Key,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

fn default_one_f32() -> f32 {
    1.0
}
fn default_one_usize() -> usize {
    1
}
fn default_chatml() -> String {
    "chatml".to_string()
}
fn default_causal() -> String {
    "causal".to_string()
}

#[inline]
fn f32_canonical_bits(v: f32) -> u32 {
    if v == 0.0 {
        0u32
    } else {
        v.to_bits()
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct KvLayerSpec {
    pub kv_dim: usize,
    pub head_dim: usize,
    pub num_kv_heads: usize,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AirGraphDims {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub unique_head_dims: Vec<usize>,
    #[serde(default)]
    pub kv_layers: Vec<KvLayerSpec>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AirGraphTokens {
    pub bos_id: u32,
    pub eos_ids: Vec<u32>,
    #[serde(default)]
    pub im_start_id: u32,
    #[serde(default)]
    pub im_end_id: u32,
    #[serde(default)]
    pub stop_ids: Vec<u32>,
    #[serde(default = "default_chatml")]
    pub chat_template: String,
    #[serde(default)]
    pub add_bos: bool,
}

impl AirGraphTokens {
    pub fn is_stop_token(&self, tok: u32) -> bool {
        if !self.stop_ids.is_empty() {
            return self.stop_ids.contains(&tok);
        }
        self.eos_ids.contains(&tok) || (self.im_end_id != 0 && tok == self.im_end_id)
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AirGraphSafety {
    pub turing_complete: bool,
    pub arbitrary_code_execution: bool,
    pub verified_tensor_count: usize,
    pub op_count: usize,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "op")]
pub enum TileOp {
    EmbedLookup {
        out: String,
        weight: String,
        #[serde(default)]
        dim: Option<usize>,
        #[serde(default = "default_one_f32")]
        scale: f32,
    },
    PosEmbedAdd {
        inout: String,
        pos_weight: String,
        #[serde(default)]
        type_weight: Option<String>,
        #[serde(default)]
        dim: Option<usize>,
    },
    FusedRMSNorm {
        out: String,
        #[serde(rename = "in")]
        input: String,
        #[serde(default)]
        weight: Option<String>,
        eps: f32,
        #[serde(default)]
        weight_offset: f32,
        #[serde(default)]
        dim: Option<usize>,
        #[serde(default = "default_one_usize")]
        num_heads: usize,
    },
    LayerNorm {
        out: String,
        #[serde(rename = "in")]
        input: String,
        weight: String,
        #[serde(default)]
        bias: Option<String>,
        eps: f32,
        #[serde(default)]
        dim: Option<usize>,
    },
    TileGEMM {
        out: String,
        #[serde(rename = "in")]
        input: String,
        weight: String,
        #[serde(default)]
        bias: Option<String>,
        out_dim: usize,
        in_dim: usize,
    },
    RoPE {
        inout: String,
        num_heads: usize,
        head_dim: usize,
        theta: f32,
        #[serde(default)]
        rotary_dim: Option<usize>,
        #[serde(default)]
        freq_dim: Option<usize>,
        #[serde(default = "default_one_f32")]
        rope_factor: f32,
    },
    KVCacheWritePaged {
        layer: usize,
        k: String,
        v: String,
        #[serde(default)]
        kv_dim: Option<usize>,
    },
    PagedAttn {
        layer: usize,
        out: String,
        q: String,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        #[serde(default)]
        scale: Option<f32>,
        #[serde(default)]
        sliding_window: usize,
        #[serde(default)]
        logit_softcap: f32,
    },
    SwiGLU {
        out: String,
        gate: String,
        up: String,
        size: usize,
    },
    GatedAct {
        out: String,
        gate: String,
        up: String,
        size: usize,
        act: String, // "silu" | "gelu_tanh"
    },
    ElemAct {
        inout: String,
        size: usize,
        act: String, // "silu" | "gelu_tanh"
    },
    ResidualAdd {
        inout: String,
        addend: String,
        #[serde(default)]
        size: Option<usize>,
        #[serde(default = "default_one_f32")]
        alpha: f32,
        #[serde(default = "default_one_f32")]
        beta: f32,
    },
    ElemScale {
        inout: String,
        #[serde(default)]
        weight: Option<String>,
        #[serde(default)]
        scalar_weight: Option<String>,
        #[serde(default = "default_one_f32")]
        scale: f32,
        size: usize,
    },
    CopySlice {
        out: String,
        src: String,
        src_stride: usize,
        src_offset: usize,
        size: usize,
    },
    LogitSoftcap {
        inout: String,
        cap: f32,
        size: usize,
    },
    MoERouter {
        scores: String,
        topk_ids: String,
        topk_weights: String,
        #[serde(default)]
        per_expert_scale: Option<String>,
        num_experts: usize,
        top_k: usize,
        #[serde(default)]
        norm_topk: bool,
    },
    MoEExperts {
        out: String,
        #[serde(rename = "in")]
        input: String,
        topk_ids: String,
        topk_weights: String,
        gate_up_weight: String,
        down_weight: String,
        num_experts: usize,
        top_k: usize,
        hidden_size: usize,
        moe_intermediate: usize,
        act: String,
    },
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AirGraphCartridge {
    pub schema: String,
    pub model_type: String,
    pub architectures: Vec<String>,
    pub weights_file: String,
    pub tokenizer_file: String,
    #[serde(default = "default_causal")]
    pub task: String, // "causal" | "embedding"
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pooling: Option<String>, // "last_token" | "mean" | "cls"
    #[serde(default)]
    pub bidirectional: bool,
    #[serde(default)]
    pub normalize_embeddings: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_buffer: Option<String>,
    pub dims: AirGraphDims,
    pub tokens: AirGraphTokens,
    pub safety: AirGraphSafety,
    pub graph_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ops_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub artifacts_sha256: HashMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signature_hmac_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signature_ed25519: Option<Ed25519SignatureEntry>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub signatures_ed25519: Vec<Ed25519SignatureEntry>,
    #[serde(default)]
    pub buffers: HashMap<String, usize>,
    pub ops: Vec<TileOp>,
}

#[derive(Debug, Clone, Default)]
pub struct TrustPolicy {
    pub hmac_key: Option<String>,
    pub ed25519_keys: Vec<TrustedEd25519Key>,
}

impl AirGraphCartridge {
    pub fn is_embedding(&self) -> bool {
        self.task.eq_ignore_ascii_case("embedding")
    }

    pub fn effective_pooling(&self) -> &'static str {
        match self.pooling.as_deref() {
            Some("cls") => "cls",
            Some("mean") => "mean",
            Some("last_token") => "last_token",
            _ if self.bidirectional => "mean",
            _ => "last_token",
        }
    }

    pub fn all_ed25519_signatures(&self) -> Vec<Ed25519SignatureEntry> {
        let mut out = self.signatures_ed25519.clone();
        if let Some(single) = &self.signature_ed25519 {
            if !out.contains(single) {
                out.push(single.clone());
            }
        }
        out
    }

    /// Legacy v2 structural ops hash (kept 100% identical for backwards compatibility).
    pub fn compute_canonical_ops_sha256(&self) -> String {
        let mut s = String::with_capacity(self.ops.len() * 64);
        s.push_str(&format!(
            "{}|{}|{}|{}\n",
            self.schema,
            self.model_type,
            self.weights_file,
            self.ops.len()
        ));
        for op in &self.ops {
            match op {
                TileOp::EmbedLookup { out, weight, dim, .. } => {
                    s.push_str(&format!("EmbedLookup|{out}|{weight}|{}\n", dim.unwrap_or(0)));
                }
                TileOp::PosEmbedAdd { inout, pos_weight, type_weight, dim } => {
                    s.push_str(&format!(
                        "PosEmbedAdd|{inout}|{pos_weight}|{}|{}\n",
                        type_weight.as_deref().unwrap_or(""),
                        dim.unwrap_or(0)
                    ));
                }
                TileOp::FusedRMSNorm { out, input, weight, dim, num_heads, .. } => {
                    s.push_str(&format!(
                        "FusedRMSNorm|{out}|{input}|{}|{}|{num_heads}\n",
                        weight.as_deref().unwrap_or(""),
                        dim.unwrap_or(0)
                    ));
                }
                TileOp::LayerNorm { out, input, weight, bias, dim, .. } => {
                    s.push_str(&format!(
                        "LayerNorm|{out}|{input}|{weight}|{}|{}\n",
                        bias.as_deref().unwrap_or(""),
                        dim.unwrap_or(0)
                    ));
                }
                TileOp::TileGEMM { out, input, weight, bias, out_dim, in_dim } => {
                    s.push_str(&format!(
                        "TileGEMM|{out}|{input}|{weight}|{}|{out_dim}|{in_dim}\n",
                        bias.as_deref().unwrap_or("")
                    ));
                }
                TileOp::RoPE { inout, num_heads, head_dim, rotary_dim, freq_dim, .. } => {
                    s.push_str(&format!(
                        "RoPE|{inout}|{num_heads}|{head_dim}|{}|{}\n",
                        rotary_dim.unwrap_or(*head_dim),
                        freq_dim.unwrap_or(*head_dim)
                    ));
                }
                TileOp::KVCacheWritePaged { layer, k, v, kv_dim } => {
                    s.push_str(&format!(
                        "KVCacheWritePaged|{layer}|{k}|{v}|{}\n",
                        kv_dim.unwrap_or(0)
                    ));
                }
                TileOp::PagedAttn { layer, out, q, num_heads, num_kv_heads, head_dim, sliding_window, .. } => {
                    s.push_str(&format!(
                        "PagedAttn|{layer}|{out}|{q}|{num_heads}|{num_kv_heads}|{head_dim}|{sliding_window}\n"
                    ));
                }
                TileOp::SwiGLU { out, gate, up, size } => {
                    s.push_str(&format!("SwiGLU|{out}|{gate}|{up}|{size}\n"));
                }
                TileOp::GatedAct { out, gate, up, size, act } => {
                    s.push_str(&format!("GatedAct|{out}|{gate}|{up}|{size}|{act}\n"));
                }
                TileOp::ElemAct { inout, size, act } => {
                    s.push_str(&format!("ElemAct|{inout}|{size}|{act}\n"));
                }
                TileOp::ResidualAdd { inout, addend, size, .. } => {
                    s.push_str(&format!("ResidualAdd|{inout}|{addend}|{}\n", size.unwrap_or(0)));
                }
                TileOp::ElemScale { inout, weight, scalar_weight, size, .. } => {
                    s.push_str(&format!(
                        "ElemScale|{inout}|{}|{}|{size}\n",
                        weight.as_deref().unwrap_or(""),
                        scalar_weight.as_deref().unwrap_or("")
                    ));
                }
                TileOp::CopySlice { out, src, src_stride, src_offset, size } => {
                    s.push_str(&format!("CopySlice|{out}|{src}|{src_stride}|{src_offset}|{size}\n"));
                }
                TileOp::LogitSoftcap { inout, size, .. } => {
                    s.push_str(&format!("LogitSoftcap|{inout}|{size}\n"));
                }
                TileOp::MoERouter { scores, topk_ids, topk_weights, per_expert_scale, num_experts, top_k, norm_topk } => {
                    s.push_str(&format!(
                        "MoERouter|{scores}|{topk_ids}|{topk_weights}|{}|{num_experts}|{top_k}|{}\n",
                        per_expert_scale.as_deref().unwrap_or(""),
                        if *norm_topk { 1 } else { 0 }
                    ));
                }
                TileOp::MoEExperts { out, input, topk_ids, topk_weights, gate_up_weight, down_weight, num_experts, top_k, hidden_size, moe_intermediate, act } => {
                    s.push_str(&format!(
                        "MoEExperts|{out}|{input}|{topk_ids}|{topk_weights}|{gate_up_weight}|{down_weight}|{num_experts}|{top_k}|{hidden_size}|{moe_intermediate}|{act}\n"
                    ));
                }
            }
        }
        sha256_hex(s.as_bytes())
    }

    /// Full canonical manifest SHA-256 (v0.7.0): covers metadata, dims, tokens, buffers,
    /// ALL op fields including bit-exact IEEE-754 f32 hyperparameters, AND artifact digests.
    pub fn compute_canonical_manifest_sha256(&self) -> String {
        let mut s = String::with_capacity(self.ops.len() * 96 + 512);
        s.push_str(&format!(
            "MANIFEST_V1|{}|{}|{}|{}|{}|{}|{}|{}|{}\n",
            self.schema,
            self.model_type,
            self.weights_file,
            self.tokenizer_file,
            self.task,
            self.pooling.as_deref().unwrap_or(""),
            if self.bidirectional { 1 } else { 0 },
            if self.normalize_embeddings { 1 } else { 0 },
            self.output_buffer.as_deref().unwrap_or(""),
        ));
        let d = &self.dims;
        s.push_str(&format!(
            "DIMS|{}|{}|{}|{}|{}|{}|{}|{}\n",
            d.hidden_size,
            d.intermediate_size,
            d.num_layers,
            d.num_heads,
            d.num_kv_heads,
            d.head_dim,
            d.vocab_size,
            d.max_position_embeddings
        ));
        let t = &self.tokens;
        let eos_s: Vec<String> = t.eos_ids.iter().map(|v| v.to_string()).collect();
        let stop_s: Vec<String> = t.stop_ids.iter().map(|v| v.to_string()).collect();
        s.push_str(&format!(
            "TOKENS|{}|{}|{}|{}|{}|{}|{}\n",
            t.bos_id,
            eos_s.join(","),
            t.im_start_id,
            t.im_end_id,
            stop_s.join(","),
            t.chat_template,
            if t.add_bos { 1 } else { 0 }
        ));
        let sorted_bufs: BTreeMap<&String, &usize> = self.buffers.iter().collect();
        for (k, v) in sorted_bufs {
            s.push_str(&format!("BUF|{k}|{v}\n"));
        }
        let sorted_arts: BTreeMap<&String, &String> = self.artifacts_sha256.iter().collect();
        for (k, v) in sorted_arts {
            s.push_str(&format!("ART|{k}|{v}\n"));
        }
        for op in &self.ops {
            match op {
                TileOp::EmbedLookup { out, weight, dim, scale } => {
                    s.push_str(&format!(
                        "EmbedLookup|{out}|{weight}|{}|{:08x}\n",
                        dim.unwrap_or(0),
                        f32_canonical_bits(*scale)
                    ));
                }
                TileOp::PosEmbedAdd { inout, pos_weight, type_weight, dim } => {
                    s.push_str(&format!(
                        "PosEmbedAdd|{inout}|{pos_weight}|{}|{}\n",
                        type_weight.as_deref().unwrap_or(""),
                        dim.unwrap_or(0)
                    ));
                }
                TileOp::FusedRMSNorm { out, input, weight, eps, weight_offset, dim, num_heads } => {
                    s.push_str(&format!(
                        "FusedRMSNorm|{out}|{input}|{}|{:08x}|{:08x}|{}|{num_heads}\n",
                        weight.as_deref().unwrap_or(""),
                        f32_canonical_bits(*eps),
                        f32_canonical_bits(*weight_offset),
                        dim.unwrap_or(0)
                    ));
                }
                TileOp::LayerNorm { out, input, weight, bias, eps, dim } => {
                    s.push_str(&format!(
                        "LayerNorm|{out}|{input}|{weight}|{}|{:08x}|{}\n",
                        bias.as_deref().unwrap_or(""),
                        f32_canonical_bits(*eps),
                        dim.unwrap_or(0)
                    ));
                }
                TileOp::TileGEMM { out, input, weight, bias, out_dim, in_dim } => {
                    s.push_str(&format!(
                        "TileGEMM|{out}|{input}|{weight}|{}|{out_dim}|{in_dim}\n",
                        bias.as_deref().unwrap_or("")
                    ));
                }
                TileOp::RoPE { inout, num_heads, head_dim, theta, rotary_dim, freq_dim, rope_factor } => {
                    s.push_str(&format!(
                        "RoPE|{inout}|{num_heads}|{head_dim}|{:08x}|{}|{}|{:08x}\n",
                        f32_canonical_bits(*theta),
                        rotary_dim.unwrap_or(*head_dim),
                        freq_dim.unwrap_or(*head_dim),
                        f32_canonical_bits(*rope_factor)
                    ));
                }
                TileOp::KVCacheWritePaged { layer, k, v, kv_dim } => {
                    s.push_str(&format!(
                        "KVCacheWritePaged|{layer}|{k}|{v}|{}\n",
                        kv_dim.unwrap_or(0)
                    ));
                }
                TileOp::PagedAttn { layer, out, q, num_heads, num_kv_heads, head_dim, scale, sliding_window, logit_softcap } => {
                    let scale_hex = scale
                        .map(|v| format!("{:08x}", f32_canonical_bits(v)))
                        .unwrap_or_default();
                    s.push_str(&format!(
                        "PagedAttn|{layer}|{out}|{q}|{num_heads}|{num_kv_heads}|{head_dim}|{scale_hex}|{sliding_window}|{:08x}\n",
                        f32_canonical_bits(*logit_softcap)
                    ));
                }
                TileOp::SwiGLU { out, gate, up, size } => {
                    s.push_str(&format!("SwiGLU|{out}|{gate}|{up}|{size}\n"));
                }
                TileOp::GatedAct { out, gate, up, size, act } => {
                    s.push_str(&format!("GatedAct|{out}|{gate}|{up}|{size}|{act}\n"));
                }
                TileOp::ElemAct { inout, size, act } => {
                    s.push_str(&format!("ElemAct|{inout}|{size}|{act}\n"));
                }
                TileOp::ResidualAdd { inout, addend, size, alpha, beta } => {
                    s.push_str(&format!(
                        "ResidualAdd|{inout}|{addend}|{}|{:08x}|{:08x}\n",
                        size.unwrap_or(0),
                        f32_canonical_bits(*alpha),
                        f32_canonical_bits(*beta)
                    ));
                }
                TileOp::ElemScale { inout, weight, scalar_weight, scale, size } => {
                    s.push_str(&format!(
                        "ElemScale|{inout}|{}|{}|{:08x}|{size}\n",
                        weight.as_deref().unwrap_or(""),
                        scalar_weight.as_deref().unwrap_or(""),
                        f32_canonical_bits(*scale)
                    ));
                }
                TileOp::CopySlice { out, src, src_stride, src_offset, size } => {
                    s.push_str(&format!("CopySlice|{out}|{src}|{src_stride}|{src_offset}|{size}\n"));
                }
                TileOp::LogitSoftcap { inout, cap, size } => {
                    s.push_str(&format!(
                        "LogitSoftcap|{inout}|{:08x}|{size}\n",
                        f32_canonical_bits(*cap)
                    ));
                }
                TileOp::MoERouter { scores, topk_ids, topk_weights, per_expert_scale, num_experts, top_k, norm_topk } => {
                    s.push_str(&format!(
                        "MoERouter|{scores}|{topk_ids}|{topk_weights}|{}|{num_experts}|{top_k}|{}\n",
                        per_expert_scale.as_deref().unwrap_or(""),
                        if *norm_topk { 1 } else { 0 }
                    ));
                }
                TileOp::MoEExperts { out, input, topk_ids, topk_weights, gate_up_weight, down_weight, num_experts, top_k, hidden_size, moe_intermediate, act } => {
                    s.push_str(&format!(
                        "MoEExperts|{out}|{input}|{topk_ids}|{topk_weights}|{gate_up_weight}|{down_weight}|{num_experts}|{top_k}|{hidden_size}|{moe_intermediate}|{act}\n"
                    ));
                }
            }
        }
        sha256_hex(s.as_bytes())
    }

    pub fn load_and_verify(path: &Path, trust: &TrustPolicy) -> Result<(Self, bool), String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read cartridge {}: {e}", path.display()))?;
        let base_dir = path.parent();
        Self::parse_and_verify(&raw, base_dir, trust)
    }

    pub fn parse_and_verify(
        raw: &str,
        artifact_base_dir: Option<&Path>,
        trust: &TrustPolicy,
    ) -> Result<(Self, bool), String> {
        let mut cart: Self =
            serde_json::from_str(raw).map_err(|e| format!("Invalid .airgraph/.tgraph JSON: {e}"))?;

        if cart.schema != "airlith.graph.v2"
            && cart.schema != "tessera.tgraph.v2"
            && cart.schema != "tessera.tgraph.v1"
        {
            return Err(format!("Unsupported cartridge schema: {}", cart.schema));
        }
        if cart.safety.turing_complete || cart.safety.arbitrary_code_execution {
            return Err("Security violation: cartridge is not declarative/non-Turing-complete".into());
        }
        if cart.ops.len() != cart.safety.op_count {
            return Err(format!(
                "Safety mismatch: ops.len()={} != safety.op_count={}",
                cart.ops.len(),
                cart.safety.op_count
            ));
        }
        if cart.graph_sha256.len() != 64 || !cart.graph_sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("Integrity violation: malformed graph_sha256 digest".into());
        }

        let computed_ops_sha = cart.compute_canonical_ops_sha256();
        let computed_manifest_sha = cart.compute_canonical_manifest_sha256();
        let mut crypto_verified = false;

        if let Some(expected_ops_sha) = &cart.ops_sha256 {
            if !ct_eq_str(&computed_ops_sha, expected_ops_sha) {
                return Err(format!(
                    "INTEGRITY FAILURE: cartridge ops_sha256 mismatch (computed={}, declared={}) — refusing tampered cartridge!",
                    &computed_ops_sha[..16],
                    &expected_ops_sha[..expected_ops_sha.len().min(16)]
                ));
            }
            crypto_verified = true;
        }
        if let Some(expected_manifest_sha) = &cart.manifest_sha256 {
            if !ct_eq_str(&computed_manifest_sha, expected_manifest_sha) {
                return Err(format!(
                    "INTEGRITY FAILURE: cartridge manifest_sha256 mismatch (computed={}, declared={}) — refusing tampered cartridge!",
                    &computed_manifest_sha[..16],
                    &expected_manifest_sha[..expected_manifest_sha.len().min(16)]
                ));
            }
            crypto_verified = true;
        }

        // Verify on-disk artifact hashes if declared and running from a model directory
        if let Some(base_dir) = artifact_base_dir {
            for (rel_file, expected_sha) in &cart.artifacts_sha256 {
                if rel_file.is_empty()
                    || rel_file.contains("..")
                    || rel_file.starts_with('/')
                    || rel_file.starts_with('\\')
                {
                    return Err(format!(
                        "SECURITY FAILURE: unsafe artifact path {rel_file:?} in artifacts_sha256"
                    ));
                }
                let full_path = base_dir.join(rel_file);
                if !full_path.exists() {
                    return Err(format!(
                        "INTEGRITY FAILURE: signed artifact {rel_file:?} missing at {}",
                        full_path.display()
                    ));
                }
                let actual_sha = sha256_file(&full_path)?;
                if !ct_eq_str(&actual_sha, expected_sha) {
                    return Err(format!(
                        "INTEGRITY FAILURE: artifact {rel_file:?} SHA-256 mismatch (computed={}, expected={})",
                        &actual_sha[..16],
                        &expected_sha[..expected_sha.len().min(16)]
                    ));
                }
            }
        }

        // Ed25519 asymmetric verification (preferred over HMAC when configured; supports multi-key trust)
        if !trust.ed25519_keys.is_empty() {
            let sigs = cart.all_ed25519_signatures();
            if sigs.is_empty() {
                return Err(
                    "SECURITY FAILURE: Ed25519 public keys configured but cartridge has no Ed25519 signature"
                        .into(),
                );
            }
            // Prefer manifest_sha256 (covers all hyperparameters + tokens + artifacts); fall back to ops_sha256 only if manifest_sha256 absent
            let signed_digest = if cart.manifest_sha256.is_some() {
                computed_manifest_sha.as_bytes()
            } else {
                computed_ops_sha.as_bytes()
            };
            let matched_kid = ed25519_verify_any(&trust.ed25519_keys, &sigs, signed_digest)
                .map_err(|e| format!("SECURITY FAILURE: cartridge {e}"))?;
            eprintln!(
                "[airlith-crypto] Ed25519 cartridge signature VERIFIED (kid={}, full_manifest={})",
                matched_kid.as_deref().unwrap_or("<default>"),
                cart.manifest_sha256.is_some()
            );
            crypto_verified = true;
        }

        // Optional HMAC-SHA256 verification (backwards-compatible symmetric signing)
        if let Some(key) = &trust.hmac_key {
            let sig = cart.signature_hmac_sha256.as_deref().ok_or(
                "SECURITY FAILURE: --signing-key configured but cartridge has no signature_hmac_sha256",
            )?;
            let expected_sig = hmac_sha256_hex(key.as_bytes(), computed_ops_sha.as_bytes());
            if !ct_eq_str(sig, &expected_sig) {
                return Err("SECURITY FAILURE: cartridge HMAC-SHA256 signature verification failed!".into());
            }
            crypto_verified = true;
        }

        // Populate defaults for v1 cartridges
        if cart.dims.unique_head_dims.is_empty() {
            let mut hds = vec![cart.dims.head_dim];
            for op in &cart.ops {
                if let TileOp::PagedAttn { head_dim, .. } = op {
                    if !hds.contains(head_dim) {
                        hds.push(*head_dim);
                    }
                }
            }
            hds.sort();
            cart.dims.unique_head_dims = hds;
        }
        if cart.dims.kv_layers.is_empty() {
            let (nl, nkvh, hd) = (cart.dims.num_layers, cart.dims.num_kv_heads, cart.dims.head_dim);
            for _ in 0..nl {
                cart.dims.kv_layers.push(KvLayerSpec {
                    kv_dim: nkvh * hd,
                    head_dim: hd,
                    num_kv_heads: nkvh,
                });
            }
        }
        if cart.buffers.is_empty() {
            let d = &cart.dims;
            for (name, elems) in [
                ("x", d.hidden_size),
                ("h_norm", d.hidden_size),
                ("q", d.num_heads * d.head_dim),
                ("k", d.num_kv_heads * d.head_dim),
                ("v", d.num_kv_heads * d.head_dim),
                ("attn_out", d.num_heads * d.head_dim),
                ("o_proj", d.hidden_size),
                ("mlp_gate", d.intermediate_size),
                ("mlp_up", d.intermediate_size),
                ("mlp_act", d.intermediate_size),
                ("mlp_down", d.hidden_size),
                ("logits", d.vocab_size),
            ] {
                cart.buffers.insert(name.to_string(), elems);
            }
        }
        Ok((cart, crypto_verified))
    }
}

/// Zero-copy read-only `mmap` backing for gigantic host-offloaded BF16 embedding tables
/// (e.g., Gemma 4 `embed_tokens_per_layer` = 4.48 GiB -> 0 heap copy, <1 ms startup!).
pub struct MmapTensor {
    map_ptr: *mut libc::c_void,
    map_len: usize,
    data_offset: usize,
    byte_len: usize,
}

unsafe impl Send for MmapTensor {}
unsafe impl Sync for MmapTensor {}

impl MmapTensor {
    pub fn from_fd(fd: std::os::unix::io::RawFd, file_len: usize, data_offset: usize, byte_len: usize) -> Result<Self, String> {
        if data_offset.saturating_add(byte_len) > file_len {
            return Err("MmapTensor range exceeds file length".into());
        }
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                file_len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                fd,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err("libc::mmap failed".into());
        }
        Ok(Self {
            map_ptr: ptr,
            map_len: file_len,
            data_offset,
            byte_len,
        })
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(
                (self.map_ptr as *const u8).add(self.data_offset),
                self.byte_len,
            )
        }
    }
}

impl Drop for MmapTensor {
    fn drop(&mut self) {
        if !self.map_ptr.is_null() && self.map_len > 0 {
            unsafe {
                libc::munmap(self.map_ptr, self.map_len);
            }
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub struct SafeTensorEntry {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [u64; 2],
}

struct ShardFile {
    file: File,
    data_start: u64,
    tensors: HashMap<String, SafeTensorEntry>,
}

impl ShardFile {
    fn open(path: &Path) -> Result<Self, String> {
        let mut file =
            File::open(path).map_err(|e| format!("Failed to open {}: {e}", path.display()))?;
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf)
            .map_err(|e| format!("Read safetensors header len: {e}"))?;
        let hdr_len = u64::from_le_bytes(len_buf);
        let mut hdr_buf = vec![0u8; hdr_len as usize];
        file.read_exact(&mut hdr_buf)
            .map_err(|e| format!("Read safetensors header: {e}"))?;
        let raw_map: HashMap<String, serde_json::Value> =
            serde_json::from_slice(&hdr_buf).map_err(|e| format!("Parse safetensors hdr: {e}"))?;
        let mut tensors = HashMap::new();
        for (k, v) in raw_map {
            if k == "__metadata__" {
                continue;
            }
            let entry: SafeTensorEntry =
                serde_json::from_value(v).map_err(|e| format!("Entry {k}: {e}"))?;
            tensors.insert(k, entry);
        }
        Ok(Self {
            file,
            data_start: 8 + hdr_len,
            tensors,
        })
    }

    fn read_raw(&mut self, name: &str) -> Result<(String, Vec<u8>), String> {
        let entry = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("Tensor {name:?} missing from shard"))?
            .clone();
        let start = self.data_start + entry.data_offsets[0];
        let len = (entry.data_offsets[1] - entry.data_offsets[0]) as usize;
        self.file
            .seek(SeekFrom::Start(start))
            .map_err(|e| format!("Seek {name}: {e}"))?;
        let mut buf = vec![0u8; len];
        self.file
            .read_exact(&mut buf)
            .map_err(|e| format!("Read {name}: {e}"))?;
        Ok((entry.dtype, buf))
    }
}

#[derive(Deserialize)]
struct SafeTensorsIndexJson {
    weight_map: HashMap<String, String>,
}

/// Multi-shard & multi-dtype (BF16 / F16 / F32) SafeTensors loader.
pub struct SafeTensorsStore {
    model_dir: PathBuf,
    weight_map: Option<HashMap<String, String>>,
    single_file: String,
    shards: HashMap<String, ShardFile>,
}

#[inline(always)]
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            f32::from_bits(sign | (e << 23) | (m << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | (0xff << 23) | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

#[inline(always)]
fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let round = ((bits >> 16) & 1).wrapping_add(0x7fff);
    (bits.wrapping_add(round) >> 16) as u16
}

impl SafeTensorsStore {
    pub fn open(model_dir: &Path, weights_file: &str) -> Result<Self, String> {
        let p = model_dir.join(weights_file);
        if weights_file.ends_with(".index.json") {
            let raw = std::fs::read_to_string(&p)
                .map_err(|e| format!("Failed to read index {}: {e}", p.display()))?;
            let idx: SafeTensorsIndexJson =
                serde_json::from_str(&raw).map_err(|e| format!("Parse index json: {e}"))?;
            Ok(Self {
                model_dir: model_dir.to_path_buf(),
                weight_map: Some(idx.weight_map),
                single_file: String::new(),
                shards: HashMap::new(),
            })
        } else {
            let shard = ShardFile::open(&p)?;
            let mut shards = HashMap::new();
            shards.insert(weights_file.to_string(), shard);
            Ok(Self {
                model_dir: model_dir.to_path_buf(),
                weight_map: None,
                single_file: weights_file.to_string(),
                shards,
            })
        }
    }

    fn read_raw(&mut self, name: &str) -> Result<(String, Vec<u8>), String> {
        let shard_name = if let Some(wm) = &self.weight_map {
            wm.get(name)
                .ok_or_else(|| format!("Tensor {name:?} missing from safetensors index"))?
                .clone()
        } else {
            self.single_file.clone()
        };
        if !self.shards.contains_key(&shard_name) {
            let sp = self.model_dir.join(&shard_name);
            let sf = ShardFile::open(&sp)?;
            self.shards.insert(shard_name.clone(), sf);
        }
        self.shards.get_mut(&shard_name).unwrap().read_raw(name)
    }

    /// Reads any BF16 / F16 / F32 tensor and returns raw BF16 bytes (zero-copy when already BF16!).
    pub fn read_tensor_bf16(&mut self, name: &str) -> Result<Vec<u8>, String> {
        let (dtype, raw) = self.read_raw(name)?;
        match dtype.as_str() {
            "BF16" => Ok(raw),
            "F16" => {
                let mut out = Vec::with_capacity(raw.len());
                for c in raw.chunks_exact(2) {
                    let h = u16::from_le_bytes([c[0], c[1]]);
                    let bf = f32_to_bf16_bits(f16_to_f32(h));
                    out.extend_from_slice(&bf.to_le_bytes());
                }
                Ok(out)
            }
            "F32" => {
                let mut out = Vec::with_capacity(raw.len() / 2);
                for c in raw.chunks_exact(4) {
                    let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    let bf = f32_to_bf16_bits(v);
                    out.extend_from_slice(&bf.to_le_bytes());
                }
                Ok(out)
            }
            other => Err(format!("Unsupported dtype {other} for tensor {name}")),
        }
    }

    /// Returns `(dtype, byte_len)` of a tensor from safetensors header without reading its payload!
    pub fn tensor_meta(&mut self, name: &str) -> Result<(String, usize), String> {
        let shard_name = if let Some(wm) = &self.weight_map {
            wm.get(name)
                .ok_or_else(|| format!("Tensor {name:?} missing from safetensors index"))?
                .clone()
        } else {
            self.single_file.clone()
        };
        if !self.shards.contains_key(&shard_name) {
            let sp = self.model_dir.join(&shard_name);
            let sf = ShardFile::open(&sp)?;
            self.shards.insert(shard_name.clone(), sf);
        }
        let sf = &self.shards[&shard_name];
        let entry = sf
            .tensors
            .get(name)
            .ok_or_else(|| format!("Tensor {name:?} missing from shard"))?;
        Ok((
            entry.dtype.clone(),
            (entry.data_offsets[1] - entry.data_offsets[0]) as usize,
        ))
    }

    /// Zero-copy `mmap` for large BF16 tensors (returns `Ok(None)` if dtype != BF16).
    pub fn mmap_tensor_bf16(&mut self, name: &str) -> Result<Option<MmapTensor>, String> {
        let shard_name = if let Some(wm) = &self.weight_map {
            wm.get(name)
                .ok_or_else(|| format!("Tensor {name:?} missing from safetensors index"))?
                .clone()
        } else {
            self.single_file.clone()
        };
        if !self.shards.contains_key(&shard_name) {
            let sp = self.model_dir.join(&shard_name);
            let sf = ShardFile::open(&sp)?;
            self.shards.insert(shard_name.clone(), sf);
        }
        let sf = &self.shards[&shard_name];
        let entry = sf
            .tensors
            .get(name)
            .ok_or_else(|| format!("Tensor {name:?} missing from shard"))?;
        if entry.dtype != "BF16" {
            return Ok(None);
        }
        let file_len = sf
            .file
            .metadata()
            .map_err(|e| format!("stat shard: {e}"))?
            .len() as usize;
        let data_offset = (sf.data_start + entry.data_offsets[0]) as usize;
        let byte_len = (entry.data_offsets[1] - entry.data_offsets[0]) as usize;
        let mm = MmapTensor::from_fd(sf.file.as_raw_fd(), file_len, data_offset, byte_len)?;
        Ok(Some(mm))
    }

    /// Reads a 1-element scalar tensor (e.g., Gemma 4 `layer_scalar`) as `f32`.
    pub fn read_scalar_f32(&mut self, name: &str) -> Result<f32, String> {
        let (dtype, raw) = self.read_raw(name)?;
        match dtype.as_str() {
            "BF16" if raw.len() >= 2 => {
                let bits = ((raw[1] as u32) << 24) | ((raw[0] as u32) << 16);
                Ok(f32::from_bits(bits))
            }
            "F16" if raw.len() >= 2 => Ok(f16_to_f32(u16::from_le_bytes([raw[0], raw[1]]))),
            "F32" if raw.len() >= 4 => Ok(f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])),
            other => Err(format!("Unsupported scalar dtype {other} for {name}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crypto::{ed25519_pubkey_from_seed, ed25519_sign_hex};

    fn sample_cartridge() -> AirGraphCartridge {
        let mut buffers = HashMap::new();
        buffers.insert("x".into(), 64);
        buffers.insert("h_norm".into(), 64);
        buffers.insert("logits".into(), 128);
        let ops = vec![
            TileOp::EmbedLookup {
                out: "x".into(),
                weight: "model.embed_tokens.weight".into(),
                dim: Some(64),
                scale: 1.0,
            },
            TileOp::FusedRMSNorm {
                out: "h_norm".into(),
                input: "x".into(),
                weight: Some("model.norm.weight".into()),
                eps: 1e-6,
                weight_offset: 0.0,
                dim: Some(64),
                num_heads: 1,
            },
            TileOp::TileGEMM {
                out: "logits".into(),
                input: "h_norm".into(),
                weight: "model.embed_tokens.weight".into(),
                bias: None,
                out_dim: 128,
                in_dim: 64,
            },
        ];
        let mut cart = AirGraphCartridge {
            schema: "airlith.graph.v2".into(),
            model_type: "qwen2".into(),
            architectures: vec!["Qwen2ForCausalLM".into()],
            weights_file: "model.safetensors".into(),
            tokenizer_file: "tokenizer.json".into(),
            task: "causal".into(),
            pooling: None,
            bidirectional: false,
            normalize_embeddings: false,
            output_buffer: None,
            dims: AirGraphDims {
                hidden_size: 64,
                intermediate_size: 128,
                num_layers: 1,
                num_heads: 2,
                num_kv_heads: 1,
                head_dim: 32,
                vocab_size: 128,
                max_position_embeddings: 512,
                unique_head_dims: vec![32],
                kv_layers: vec![KvLayerSpec {
                    kv_dim: 32,
                    head_dim: 32,
                    num_kv_heads: 1,
                }],
            },
            tokens: AirGraphTokens {
                bos_id: 1,
                eos_ids: vec![2],
                im_start_id: 0,
                im_end_id: 0,
                stop_ids: vec![2],
                chat_template: "chatml".into(),
                add_bos: false,
            },
            safety: AirGraphSafety {
                turing_complete: false,
                arbitrary_code_execution: false,
                verified_tensor_count: 2,
                op_count: ops.len(),
            },
            graph_sha256: "0".repeat(64),
            ops_sha256: None,
            manifest_sha256: None,
            artifacts_sha256: HashMap::new(),
            signature_hmac_sha256: None,
            signature_ed25519: None,
            signatures_ed25519: Vec::new(),
            buffers,
            ops,
        };
        cart.ops_sha256 = Some(cart.compute_canonical_ops_sha256());
        cart.manifest_sha256 = Some(cart.compute_canonical_manifest_sha256());
        cart
    }

    #[test]
    fn ed25519_verifies_full_manifest_and_detects_hyperparam_tampering() {
        let mut cart = sample_cartridge();
        let seed_a = [0x11u8; 32];
        let seed_b = [0x22u8; 32];
        let msha = cart.manifest_sha256.clone().unwrap();
        cart.signatures_ed25519 = vec![
            Ed25519SignatureEntry {
                kid: Some("k1".into()),
                sig: ed25519_sign_hex(&seed_a, msha.as_bytes()),
            },
            Ed25519SignatureEntry {
                kid: Some("k2".into()),
                sig: ed25519_sign_hex(&seed_b, msha.as_bytes()),
            },
        ];
        let raw = serde_json::to_string(&cart).unwrap();

        let trust_k2 = TrustPolicy {
            hmac_key: None,
            ed25519_keys: vec![TrustedEd25519Key {
                kid: Some("k2".into()),
                pubkey: ed25519_pubkey_from_seed(&seed_b),
            }],
        };
        let (_, verified) = AirGraphCartridge::parse_and_verify(&raw, None, &trust_k2).unwrap();
        assert!(verified);

        // Tamper numeric hyperparameter (eps: 1e-6 -> 1e-2) while keeping op structure unchanged!
        let mut tampered = cart.clone();
        if let TileOp::FusedRMSNorm { eps, .. } = &mut tampered.ops[1] {
            *eps = 1e-2;
        }
        let tampered_raw = serde_json::to_string(&tampered).unwrap();
        let err = AirGraphCartridge::parse_and_verify(&tampered_raw, None, &trust_k2).unwrap_err();
        assert!(err.contains("manifest_sha256 mismatch"), "unexpected err: {err}");
    }
}
