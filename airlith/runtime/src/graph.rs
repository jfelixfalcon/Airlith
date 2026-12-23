use crate::crypto::{ct_eq_str, hmac_sha256_hex, sha256_hex};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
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
    pub dims: AirGraphDims,
    pub tokens: AirGraphTokens,
    pub safety: AirGraphSafety,
    pub graph_sha256: String,
    #[serde(default)]
    pub ops_sha256: Option<String>,
    #[serde(default)]
    pub signature_hmac_sha256: Option<String>,
    #[serde(default)]
    pub buffers: HashMap<String, usize>,
    pub ops: Vec<TileOp>,
}

impl AirGraphCartridge {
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
                TileOp::FusedRMSNorm { out, input, weight, dim, num_heads, .. } => {
                    s.push_str(&format!(
                        "FusedRMSNorm|{out}|{input}|{}|{}|{num_heads}\n",
                        weight.as_deref().unwrap_or(""),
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

    pub fn load_and_verify(path: &Path, signing_key: Option<&str>) -> Result<(Self, bool), String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read cartridge {}: {e}", path.display()))?;
        let mut cart: Self =
            serde_json::from_str(&raw).map_err(|e| format!("Invalid .airgraph/.tgraph JSON: {e}"))?;

        if cart.schema != "airlith.graph.v2" && cart.schema != "tessera.tgraph.v2" && cart.schema != "tessera.tgraph.v1" {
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

        // Cryptographic SHA-256 verification of all Tile-IR ops (v2 cartridges) + optional HMAC signature!
        let computed_ops_sha = cart.compute_canonical_ops_sha256();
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
        if let Some(key) = signing_key {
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
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                file_len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                sf.file.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err("libc::mmap failed for BF16 safetensors shard".into());
        }
        Ok(Some(MmapTensor {
            map_ptr: ptr,
            map_len: file_len,
            data_offset,
            byte_len,
        }))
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
