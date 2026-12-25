use crate::airpack::AirPackStore;
use crate::backend::{
    ActKind, BackendInfo, BatchTokenMeta, CompiledOp, GemvConfig, GpuBackend, GpuBuf, QuantMode,
    WeightRef, MAX_BATCH_SIZE,
};
use crate::cpu_backend::CpuSimdBackend;
use crate::cuda_backend::CudaPtxBackend;
use crate::graph::{AirGraphCartridge, MmapTensor, SafeTensorsStore, TileOp, TrustPolicy};
use crate::kv_alloc::{RadixBlockAllocator, KV_BLOCK_SIZE};
use crate::metrics::PrometheusMetrics;
use crate::quant::quantize_bf16_to_q4_g32;
use crate::sampler::{sample_next_token, SamplingParams, TokenConstraint};
use crate::tokenizer::BpeTokenizer;
use crate::vulkan_driver::VulkanBackend;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, RwLock};
use std::thread;
use std::time::Instant;

const TQ4_MAGIC: &[u8; 8] = b"TQ4C0001";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutotuneResult {
    pub vendor: String,
    pub backend_kind: String,
    pub quant_mode: String,
    pub gpu_name: String,
    pub arch_tag: String,
    pub driver_info: String,
    pub graph_sha256: String,
    pub winner_id: usize,
    pub winner_name: String,
    pub narrow_winner_id: usize,
    pub narrow_winner_name: String,
    pub winner_ms: f32,
    pub baseline_ms: f32,
    pub speedup_x: f32,
    pub max_abs_err: f32,
    pub candidates_tested: usize,
}

#[derive(Debug, Clone)]
pub struct EngineStaticInfo {
    pub served_name: String,
    pub model_path: String,
    pub backend_info: BackendInfo,
    pub model_type: String,
    pub task: String, // "causal" | "embedding"
    pub pooling: Option<String>,
    pub bidirectional: bool,
    pub chat_template: String,
    pub unique_head_dims: Vec<usize>,
    pub kv_layers: usize,
    pub kv_dtype: String,
    pub kv_total_blocks: usize,
    pub host_offloaded_embeds: usize,
    pub host_embed_mmap: bool,
    pub weight_cache_hit: bool,
    pub airpack_loaded: bool,
    pub crypto_integrity_verified: bool,
    pub exec_mode: String,
    pub quant_mode: QuantMode,
    pub max_batch_size: usize,
    pub max_seq_len: usize,
    pub prefix_cache_enabled: bool,
    pub autotune: AutotuneResult,
    pub cartridge_ops: usize,
}

pub enum StreamEvent {
    Token(String),
    Reasoning(String),
    Done {
        prompt_tokens: usize,
        prefix_tokens_reused: usize,
        completion_tokens: usize,
        finish_reason: &'static str,
        queue_wait_ms: f64,
        prefill_ms: f64,
        decode_ms: f64,
    },
    Error(String),
}

pub struct InferRequest {
    pub messages: Vec<(String, String)>,
    pub raw_prompt: Option<String>,
    pub max_tokens: usize,
    pub sampling: SamplingParams,
    pub constraint: Option<TokenConstraint>,
    pub json_schema_guidance: Option<String>,
    pub prompt_cache_key: Option<String>,
    pub enable_thinking: bool,
    pub submitted_at: Instant,
    pub resp_tx: mpsc::Sender<StreamEvent>,
}

pub struct EmbedRequest {
    pub inputs: Vec<String>,
    pub dimensions: Option<usize>,
    pub submitted_at: Instant,
    pub resp_tx: mpsc::Sender<Result<EmbedResponseData, String>>,
}

pub struct EmbedResponseData {
    pub embeddings: Vec<Vec<f32>>,
    pub prompt_tokens: usize,
    pub queue_wait_ms: f64,
    pub compute_ms: f64,
}

pub struct HotSwapRequest {
    pub model_path: PathBuf,
    pub served_name: String,
    pub quant_mode: Option<QuantMode>,
    pub max_seq_len: Option<usize>,
    pub max_batch_size: Option<usize>,
    pub resp_tx: mpsc::Sender<Result<EngineStaticInfo, String>>,
}

pub enum SchedulerCmd {
    Infer(InferRequest),
    Embed(EmbedRequest),
    HotSwap(HotSwapRequest),
    UnpinPrefix {
        key: String,
        resp_tx: mpsc::Sender<usize>,
    },
}

#[derive(Clone)]
pub struct EngineHandle {
    pub info: Arc<RwLock<Arc<EngineStaticInfo>>>,
    pub metrics: Arc<PrometheusMetrics>,
    pub draining: Arc<AtomicBool>,
    pub swapping: Arc<AtomicBool>,
    pub max_queue: usize,
    tx: mpsc::Sender<SchedulerCmd>,
}

impl EngineHandle {
    pub fn snapshot_info(&self) -> Arc<EngineStaticInfo> {
        Arc::clone(&self.info.read().unwrap())
    }

    pub fn submit(&self, req: InferRequest) -> Result<(), (u16, String)> {
        if self.draining.load(Ordering::Relaxed) {
            self.metrics.requests_rejected.fetch_add(1, Ordering::Relaxed);
            return Err((503, "Server is draining for graceful shutdown".to_string()));
        }
        if self.swapping.load(Ordering::Relaxed) {
            self.metrics.requests_rejected.fetch_add(1, Ordering::Relaxed);
            return Err((503, "Server is hot-swapping models; retry shortly".to_string()));
        }
        let q = self.metrics.queued_requests.load(Ordering::Relaxed);
        if q >= self.max_queue {
            self.metrics.requests_rejected.fetch_add(1, Ordering::Relaxed);
            return Err((503, format!("Request queue full ({q}/{})", self.max_queue)));
        }
        self.metrics.queued_requests.fetch_add(1, Ordering::Relaxed);
        self.tx
            .send(SchedulerCmd::Infer(req))
            .map_err(|_| (503, "Airlith scheduler thread exited".to_string()))
    }

    pub fn submit_embed(&self, req: EmbedRequest) -> Result<(), (u16, String)> {
        if self.draining.load(Ordering::Relaxed) || self.swapping.load(Ordering::Relaxed) {
            self.metrics.requests_rejected.fetch_add(1, Ordering::Relaxed);
            return Err((503, "Server is draining or swapping models".to_string()));
        }
        self.tx
            .send(SchedulerCmd::Embed(req))
            .map_err(|_| (503, "Airlith scheduler thread exited".to_string()))
    }

    pub fn submit_hotswap(&self, req: HotSwapRequest) -> Result<(), (u16, String)> {
        if self.draining.load(Ordering::Relaxed) {
            return Err((503, "Server is draining for graceful shutdown".to_string()));
        }
        self.tx
            .send(SchedulerCmd::HotSwap(req))
            .map_err(|_| (503, "Airlith scheduler thread exited".to_string()))
    }

    pub fn unpin_prefix(&self, key: String) -> Result<usize, String> {
        let (tx, rx) = mpsc::channel();
        self.tx
            .send(SchedulerCmd::UnpinPrefix { key, resp_tx: tx })
            .map_err(|_| "Scheduler thread exited".to_string())?;
        rx.recv().map_err(|_| "Scheduler dropped unpin response".to_string())
    }
}

pub enum HostEmbedData {
    Mmap(MmapTensor),
    Owned(Vec<u8>),
}

impl HostEmbedData {
    fn as_slice(&self) -> &[u8] {
        match self {
            HostEmbedData::Mmap(m) => m.as_slice(),
            HostEmbedData::Owned(v) => v.as_slice(),
        }
    }
}

/// Zero-copy `mmap` (or owned fallback) host-RAM embedding table for huge PLE tables.
pub struct HostEmbedOp {
    pub out_buf: GpuBuf,
    pub dim: usize,
    pub scale: f32,
    pub data: HostEmbedData,
}

#[derive(Clone)]
pub struct LoadOptions {
    pub served_name: String,
    pub max_seq_len: usize,
    pub backend_pref: String,
    pub allow_cpu_fallback: bool,
    pub cpu_threads: Option<usize>,
    pub quant_mode: QuantMode,
    pub max_batch_size: usize,
    pub prefix_cache_enabled: bool,
    pub max_pinned_kv_ratio: f32,
    pub kv_cache_blocks: Option<usize>,
    pub weight_cache_enabled: bool,
    pub trust: TrustPolicy,
}

pub struct EmbeddingPlan {
    pub embed_ops: Vec<CompiledOp>,
    pub layers: Vec<(Vec<CompiledOp>, Vec<CompiledOp>)>, // (pre_attn incl. KVWrite, post_attn from PagedAttn)
    pub final_ops: Vec<CompiledOp>,
    pub x_buf: GpuBuf,
    pub q_buf: Option<GpuBuf>,
    pub q_dim: usize,
    pub out_buf: GpuBuf,
    pub out_dim: usize,
    pub pooling: &'static str,
    pub bidirectional: bool,
    pub normalize: bool,
}

pub struct AirlithEngine {
    pub served_name: String,
    pub model_path: PathBuf,
    pub backend: Box<dyn GpuBackend>,
    pub cartridge: AirGraphCartridge,
    pub tokenizer: BpeTokenizer,
    pub autotune: AutotuneResult,
    pub exec_mode: String,
    pub quant_mode: QuantMode,
    pub max_batch_size: usize,
    pub prefix_cache_enabled: bool,
    pub max_pinned_kv_ratio: f32,
    pub host_embeds: Vec<HostEmbedOp>,
    pub host_embed_mmap: bool,
    pub weight_cache_hit: bool,
    pub airpack_loaded: bool,
    pub crypto_integrity_verified: bool,
    pub logits_buf: Option<GpuBuf>,
    pub embed_plan: Option<EmbeddingPlan>,
    pub block_table_buf: GpuBuf,
    pub total_kv_blocks: usize,
    pub max_blocks_per_seq: usize,
    max_seq_len: usize,
}

fn init_backend(
    pref: &str,
    allow_cpu_fallback: bool,
    cpu_threads: Option<usize>,
) -> Result<Box<dyn GpuBackend>, String> {
    match pref {
        "cuda" => Ok(Box::new(CudaPtxBackend::init(0)?)),
        "vulkan" => Ok(Box::new(VulkanBackend::init()?)),
        "cpu" => Ok(Box::new(CpuSimdBackend::init(cpu_threads)?)),
        "auto" => match CudaPtxBackend::init(0) {
            Ok(b) => Ok(Box::new(b)),
            Err(cuda_err) => {
                eprintln!("[airlith] NVIDIA CUDA driver not active ({cuda_err}); probing multi-vendor Vulkan SPIR-V...");
                match VulkanBackend::init() {
                    Ok(v) => Ok(Box::new(v)),
                    Err(vk_err) => {
                        if allow_cpu_fallback {
                            eprintln!(
                                "[airlith] WARNING: No GPU backend active (cuda: {cuda_err}; vulkan: {vk_err}); --allow-cpu-fallback enabled -> initializing pure-Rust SIMD CPU backend!"
                            );
                            Ok(Box::new(CpuSimdBackend::init(cpu_threads)?))
                        } else {
                            Err(format!(
                                "No GPU backend available (cuda: {cuda_err}; vulkan: {vk_err}). Pass --backend cpu or --allow-cpu-fallback to run on CPU SIMD."
                            ))
                        }
                    }
                }
            }
        },
        other => Err(format!(
            "Unknown --backend {other:?} (expected auto|cuda|vulkan|cpu)"
        )),
    }
}

fn load_tq4_cache(path: &Path) -> Option<HashMap<String, (Vec<u8>, Vec<u8>)>> {
    let f = File::open(path).ok()?;
    let mut r = BufReader::new(f);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic).ok()?;
    if &magic != TQ4_MAGIC {
        return None;
    }
    let mut cnt_b = [0u8; 4];
    r.read_exact(&mut cnt_b).ok()?;
    let count = u32::from_le_bytes(cnt_b) as usize;
    let mut map = HashMap::with_capacity(count);
    for _ in 0..count {
        let mut nl_b = [0u8; 4];
        r.read_exact(&mut nl_b).ok()?;
        let nl = u32::from_le_bytes(nl_b) as usize;
        let mut name_b = vec![0u8; nl];
        r.read_exact(&mut name_b).ok()?;
        let name = String::from_utf8(name_b).ok()?;

        let mut ql_b = [0u8; 8];
        r.read_exact(&mut ql_b).ok()?;
        let ql = u64::from_le_bytes(ql_b) as usize;
        let mut qs = vec![0u8; ql];
        r.read_exact(&mut qs).ok()?;

        let mut sl_b = [0u8; 8];
        r.read_exact(&mut sl_b).ok()?;
        let sl = u64::from_le_bytes(sl_b) as usize;
        let mut sc = vec![0u8; sl];
        r.read_exact(&mut sc).ok()?;
        map.insert(name, (qs, sc));
    }
    Some(map)
}

fn save_tq4_cache(path: &Path, items: &[(String, Vec<u8>, Vec<u8>)]) -> Result<(), String> {
    let tmp = path.with_extension("tq4.tmp");
    let f = File::create(&tmp).map_err(|e| format!("create tq4 tmp: {e}"))?;
    let mut w = BufWriter::new(f);
    w.write_all(TQ4_MAGIC).map_err(|e| e.to_string())?;
    w.write_all(&(items.len() as u32).to_le_bytes())
        .map_err(|e| e.to_string())?;
    for (name, qs, sc) in items {
        let nb = name.as_bytes();
        w.write_all(&(nb.len() as u32).to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(nb).map_err(|e| e.to_string())?;
        w.write_all(&(qs.len() as u64).to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(qs).map_err(|e| e.to_string())?;
        w.write_all(&(sc.len() as u64).to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(sc).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())?;
    drop(w);
    std::fs::rename(&tmp, path).map_err(|e| format!("rename tq4: {e}"))
}

fn resolve_airpack_path(model_path: &Path) -> Option<PathBuf> {
    if model_path.is_file()
        && model_path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("airpack"))
            .unwrap_or(false)
    {
        return Some(model_path.to_path_buf());
    }
    if model_path.is_dir() {
        let p = model_path.join("model.airpack");
        if p.is_file() && !model_path.join("architecture.airgraph").exists() {
            return Some(p);
        }
    }
    None
}

/// Appends guidance (JSON Schema / Tool prompt) to an existing leading system/developer message
/// rather than prepending at index 0, so large static SOC system prompts keep 100% of their
/// leading Radix prefix cache blocks!
pub fn append_system_guidance(msgs: &mut Vec<(String, String)>, guidance: &str) {
    if let Some((role, content)) = msgs.first_mut() {
        if role == "system" || role == "developer" {
            if !content.is_empty() {
                content.push_str("\n\n");
            }
            content.push_str(guidance);
            return;
        }
    }
    msgs.insert(0, ("system".to_string(), guidance.to_string()));
}

impl AirlithEngine {
    pub fn load(model_path: &Path, cache_dir: &Path, opts: &LoadOptions) -> Result<Self, String> {
        let t0 = Instant::now();
        let mut backend = init_backend(&opts.backend_pref, opts.allow_cpu_fallback, opts.cpu_threads)?;
        let binfo = backend.info().clone();
        let is_cpu = binfo.backend_kind == "cpu-simd";
        let max_batch_size = if is_cpu {
            opts.max_batch_size.clamp(1, MAX_BATCH_SIZE)
        } else {
            opts.max_batch_size.clamp(1, MAX_BATCH_SIZE)
        };
        let max_seq_len = opts.max_seq_len;

        eprintln!(
            "[airlith] Driver-Direct backend init (ZERO SDK!): vendor={} backend={} device={} (arch={}, driver={})",
            binfo.vendor, binfo.backend_kind, binfo.device_name, binfo.arch_tag, binfo.driver_info
        );

        let airpack_opt = resolve_airpack_path(model_path);
        let mut airpack_store: Option<AirPackStore> = None;
        let (cartridge, tokenizer, crypto_integrity_verified, quant_mode, airpack_loaded) =
            if let Some(ref pack_path) = airpack_opt {
                let mut store = AirPackStore::open_and_verify(pack_path, &opts.trust)?;
                let cart_raw = store.read_entry_verified("airgraph", "__airgraph__")?;
                let cart_str = std::str::from_utf8(&cart_raw)
                    .map_err(|e| format!("Invalid UTF-8 in .airpack cartridge: {e}"))?;
                // Inner structural/safety verification (outer .airpack manifest already authenticated all sections)
                let (cart, _) =
                    AirGraphCartridge::parse_and_verify(cart_str, None, &TrustPolicy::default())?;
                let tok_raw = store.read_entry_verified("tokenizer", "__tokenizer__")?;
                let tok_str = std::str::from_utf8(&tok_raw)
                    .map_err(|e| format!("Invalid UTF-8 in .airpack tokenizer: {e}"))?;
                let tok = BpeTokenizer::from_str(tok_str)?;
                let pack_quant = if store.manifest.quant_mode == "bf16" {
                    QuantMode::Bf16
                } else {
                    QuantMode::Int4
                };
                let verified = store.crypto_verified;
                eprintln!(
                    "[airlith] Loaded self-contained signed .airpack `{}` (quant={}, entries={}, crypto_verified={})",
                    pack_path.display(),
                    pack_quant.as_str(),
                    store.manifest.entries.len(),
                    verified
                );
                airpack_store = Some(store);
                (cart, tok, verified, pack_quant, true)
            } else {
                let cart_path = {
                    let p = model_path.join("architecture.airgraph");
                    if p.exists() {
                        p
                    } else {
                        model_path.join("architecture.tgraph")
                    }
                };
                let (cart, verified) = AirGraphCartridge::load_and_verify(&cart_path, &opts.trust)?;
                let tok_path = model_path.join(&cart.tokenizer_file);
                let tok = BpeTokenizer::load(&tok_path)?;
                (cart, tok, verified, opts.quant_mode, false)
            };

        eprintln!(
            "[airlith] Verified non-Turing-complete cartridge ({}, task={}, bidir={}, crypto_verified={}): {} ({} ops, template={}, head_dims={:?}, kv_layers={}, sha256={})",
            cartridge.schema,
            cartridge.task,
            cartridge.bidirectional,
            crypto_integrity_verified,
            cartridge.model_type,
            cartridge.ops.len(),
            cartridge.tokens.chat_template,
            cartridge.dims.unique_head_dims,
            cartridge.dims.kv_layers.len(),
            &cartridge.graph_sha256[..16]
        );

        // 1. Synthesize native kernels (PTX 8.0, SPIR-V 1.3, or CPU SIMD)
        let head_dims_u32: Vec<u32> = cartridge
            .dims
            .unique_head_dims
            .iter()
            .map(|&h| h as u32)
            .collect();
        let (ir_bytes, ir_filename, compile_ms) =
            backend.synthesize_and_compile(&head_dims_u32)?;
        eprintln!(
            "[airlith] Synthesized {} bytes ({}) for head_dims={:?} in {:.1}ms",
            ir_bytes.len(),
            ir_filename,
            head_dims_u32,
            compile_ms
        );

        let airlith_cache = cache_dir.join("airlith");
        let _ = std::fs::create_dir_all(&airlith_cache);
        let _ = std::fs::write(airlith_cache.join(ir_filename), &ir_bytes);

        // 2. Collect all required tensors across ops
        let w_t0 = Instant::now();
        let host_embed_threshold: usize = std::env::var("AIRLITH_HOST_EMBED_MB")
            .or_else(|_| std::env::var("TESSERA_HOST_EMBED_MB"))
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1536)
            * 1024
            * 1024;

        let mut embed_only_candidates: HashSet<String> = HashSet::new();
        let mut gpu_bf16_required: HashSet<String> = HashSet::new();
        let mut q4_needed: HashMap<String, (usize, usize)> = HashMap::new();
        let mut scalar_names: HashSet<String> = HashSet::new();
        let mut all_names: Vec<String> = Vec::new();
        let mut max_moe_act_elems: usize = 0;

        for op in &cartridge.ops {
            match op {
                TileOp::EmbedLookup { weight, .. } => {
                    embed_only_candidates.insert(weight.clone());
                    all_names.push(weight.clone());
                }
                TileOp::PosEmbedAdd { pos_weight, type_weight, .. } => {
                    gpu_bf16_required.insert(pos_weight.clone());
                    all_names.push(pos_weight.clone());
                    if let Some(tw) = type_weight {
                        gpu_bf16_required.insert(tw.clone());
                        all_names.push(tw.clone());
                    }
                }
                TileOp::FusedRMSNorm { weight: Some(w), .. } => {
                    gpu_bf16_required.insert(w.clone());
                    all_names.push(w.clone());
                }
                TileOp::LayerNorm { weight, bias, .. } => {
                    gpu_bf16_required.insert(weight.clone());
                    all_names.push(weight.clone());
                    if let Some(b) = bias {
                        gpu_bf16_required.insert(b.clone());
                        all_names.push(b.clone());
                    }
                }
                TileOp::TileGEMM { weight, bias, out_dim, in_dim, .. } => {
                    if quant_mode == QuantMode::Int4 && (*in_dim % 32 == 0) {
                        q4_needed.insert(weight.clone(), (*out_dim, *in_dim));
                    } else {
                        gpu_bf16_required.insert(weight.clone());
                    }
                    all_names.push(weight.clone());
                    if let Some(b) = bias {
                        gpu_bf16_required.insert(b.clone());
                        all_names.push(b.clone());
                    }
                }
                TileOp::ElemScale { weight, scalar_weight, .. } => {
                    if let Some(w) = weight {
                        gpu_bf16_required.insert(w.clone());
                        all_names.push(w.clone());
                    }
                    if let Some(sw) = scalar_weight {
                        scalar_names.insert(sw.clone());
                    }
                }
                TileOp::MoERouter { per_expert_scale: Some(w), .. } => {
                    gpu_bf16_required.insert(w.clone());
                    all_names.push(w.clone());
                }
                TileOp::MoEExperts {
                    gate_up_weight,
                    down_weight,
                    num_experts,
                    top_k,
                    hidden_size,
                    moe_intermediate,
                    ..
                } => {
                    max_moe_act_elems = max_moe_act_elems.max(*top_k * *moe_intermediate);
                    if quant_mode == QuantMode::Int4 && (*hidden_size % 32 == 0) {
                        q4_needed.insert(
                            gate_up_weight.clone(),
                            (*num_experts * 2 * *moe_intermediate, *hidden_size),
                        );
                    } else {
                        gpu_bf16_required.insert(gate_up_weight.clone());
                    }
                    all_names.push(gate_up_weight.clone());
                    if quant_mode == QuantMode::Int4 && (*moe_intermediate % 32 == 0) {
                        q4_needed.insert(
                            down_weight.clone(),
                            (*num_experts * *hidden_size, *moe_intermediate),
                        );
                    } else {
                        gpu_bf16_required.insert(down_weight.clone());
                    }
                    all_names.push(down_weight.clone());
                }
                _ => {}
            }
        }
        all_names.sort();
        all_names.dedup();

        let mut scalar_weights: HashMap<String, f32> = HashMap::new();
        let mut bf16_weights: HashMap<String, GpuBuf> = HashMap::new();
        let mut host_bf16_tables: HashMap<String, HostEmbedData> = HashMap::new();
        let mut linear_weights: HashMap<String, WeightRef> = HashMap::new();
        let mut vram_linear_bytes = 0usize;
        let mut vram_other_bytes = 0usize;
        let mut host_offload_bytes = 0usize;
        let mut host_embed_mmap = false;
        let mut quant_ms = 0.0f64;
        let weight_cache_hit: bool;

        if let Some(ref mut pack) = airpack_store {
            // Fast self-contained `.airpack` loading path (ZERO SafeTensors required, 0 ms quantization!)
            weight_cache_hit = true;
            for sw in &scalar_names {
                scalar_weights.insert(sw.clone(), pack.read_scalar_f32(sw)?);
            }
            for name in all_names {
                let is_embed = embed_only_candidates.contains(&name);
                let must_gpu_bf16 = gpu_bf16_required.contains(&name);
                let is_q4 = q4_needed.contains_key(&name);

                if is_embed && !must_gpu_bf16 && !is_q4 {
                    if let Some(raw_len) = pack.entry_len("bf16", &name) {
                        if raw_len > host_embed_threshold {
                            let mm = pack.mmap_bf16_verified(&name)?;
                            host_offload_bytes += raw_len;
                            host_embed_mmap = true;
                            eprintln!(
                                "[airlith] Zero-copy .airpack mmap PLE table `{}` ({:.1} MiB BF16 -> 0 VRAM!)",
                                name,
                                raw_len as f64 / (1024.0 * 1024.0)
                            );
                            host_bf16_tables.insert(name, HostEmbedData::Mmap(mm));
                            continue;
                        }
                    }
                }

                if must_gpu_bf16 || is_embed {
                    let bytes = pack.read_entry_verified("bf16", &name)?;
                    let buf = backend.alloc(bytes.len())?;
                    backend.copy_htod(buf, &bytes)?;
                    bf16_weights.insert(name.clone(), buf);
                    if !is_q4 {
                        linear_weights.insert(name.clone(), WeightRef::Bf16(buf));
                    }
                    vram_other_bytes += bytes.len();
                }

                if is_q4 {
                    if pack.has_entry("q4_qs", &name) && pack.has_entry("q4_scales", &name) {
                        let qs = pack.read_entry_verified("q4_qs", &name)?;
                        let sc = pack.read_entry_verified("q4_scales", &name)?;
                        let qs_buf = backend.alloc(qs.len())?;
                        backend.copy_htod(qs_buf, &qs)?;
                        let sc_buf = backend.alloc(sc.len())?;
                        backend.copy_htod(sc_buf, &sc)?;
                        vram_linear_bytes += qs.len() + sc.len();
                        linear_weights.insert(name, WeightRef::Q4 { qs: qs_buf, scales: sc_buf });
                    } else {
                        // Fallback if .airpack was packed in BF16
                        let bytes = pack.read_entry_verified("bf16", &name)?;
                        let buf = backend.alloc(bytes.len())?;
                        backend.copy_htod(buf, &bytes)?;
                        vram_linear_bytes += bytes.len();
                        linear_weights.insert(name, WeightRef::Bf16(buf));
                    }
                }
            }
        } else {
            // Standard SafeTensors directory path (+ persistent .tq4 warm cache & zero-copy mmap PLE)
            let mut st = SafeTensorsStore::open(model_path, &cartridge.weights_file)?;
            for sw in &scalar_names {
                scalar_weights.insert(sw.clone(), st.read_scalar_f32(sw)?);
            }

            let tq4_path = airlith_cache.join(format!("weights-q4-{}.tq4", &cartridge.graph_sha256[..16]));
            let mut cached_tq4: Option<HashMap<String, (Vec<u8>, Vec<u8>)>> =
                if opts.weight_cache_enabled && quant_mode == QuantMode::Int4 && !q4_needed.is_empty() {
                    load_tq4_cache(&tq4_path).filter(|m| {
                        q4_needed.iter().all(|(k, &(od, id))| {
                            m.get(k)
                                .map(|(qs, sc)| qs.len() == od * (id / 2) && sc.len() == od * (id / 32) * 4)
                                .unwrap_or(false)
                        })
                    })
                } else {
                    None
                };
            weight_cache_hit = cached_tq4.is_some();
            if weight_cache_hit {
                eprintln!(
                    "[airlith] TQ4_WEIGHT_CACHE_HIT loading {} pre-quantized Q4 tensors from {}",
                    q4_needed.len(),
                    tq4_path.display()
                );
            }

            let mut tq4_to_save: Vec<(String, Vec<u8>, Vec<u8>)> = Vec::new();
            for name in all_names {
                let is_embed = embed_only_candidates.contains(&name);
                let must_gpu_bf16 = gpu_bf16_required.contains(&name);
                let is_q4 = q4_needed.contains_key(&name);

                if is_embed && !must_gpu_bf16 && !is_q4 {
                    let (_dt, raw_len) = st.tensor_meta(&name)?;
                    if raw_len > host_embed_threshold {
                        if let Some(mm) = st.mmap_tensor_bf16(&name)? {
                            host_offload_bytes += raw_len;
                            host_embed_mmap = true;
                            eprintln!(
                                "[airlith] Zero-copy mmap PLE table `{}` ({:.1} MiB BF16 -> 0 VRAM, 0 heap copy!)",
                                name,
                                raw_len as f64 / (1024.0 * 1024.0)
                            );
                            host_bf16_tables.insert(name, HostEmbedData::Mmap(mm));
                            continue;
                        } else {
                            let bytes = st.read_tensor_bf16(&name)?;
                            host_offload_bytes += bytes.len();
                            host_bf16_tables.insert(name, HostEmbedData::Owned(bytes));
                            continue;
                        }
                    }
                }

                if is_q4 && !must_gpu_bf16 && !is_embed {
                    if let Some(ref mut cmap) = cached_tq4 {
                        if let Some((qs, sc)) = cmap.remove(&name) {
                            let qs_buf = backend.alloc(qs.len())?;
                            backend.copy_htod(qs_buf, &qs)?;
                            let sc_buf = backend.alloc(sc.len())?;
                            backend.copy_htod(sc_buf, &sc)?;
                            vram_linear_bytes += qs.len() + sc.len();
                            linear_weights.insert(name, WeightRef::Q4 { qs: qs_buf, scales: sc_buf });
                            continue;
                        }
                    }
                }

                let bytes = st.read_tensor_bf16(&name)?;
                if must_gpu_bf16 || is_embed {
                    let buf = backend.alloc(bytes.len())?;
                    backend.copy_htod(buf, &bytes)?;
                    bf16_weights.insert(name.clone(), buf);
                    if !is_q4 {
                        linear_weights.insert(name.clone(), WeightRef::Bf16(buf));
                    }
                    vram_other_bytes += bytes.len();
                }

                if let Some(&(out_dim, in_dim)) = q4_needed.get(&name) {
                    let (qs_bytes, scales_bytes) = if let Some(ref mut cmap) = cached_tq4 {
                        if let Some(pair) = cmap.remove(&name) {
                            pair
                        } else {
                            let qt0 = Instant::now();
                            let q4 = quantize_bf16_to_q4_g32(&bytes, out_dim, in_dim);
                            quant_ms += qt0.elapsed().as_secs_f64() * 1000.0;
                            (q4.qs_bytes, q4.scales_bytes)
                        }
                    } else {
                        let qt0 = Instant::now();
                        let q4 = quantize_bf16_to_q4_g32(&bytes, out_dim, in_dim);
                        quant_ms += qt0.elapsed().as_secs_f64() * 1000.0;
                        (q4.qs_bytes, q4.scales_bytes)
                    };

                    let qs_buf = backend.alloc(qs_bytes.len())?;
                    backend.copy_htod(qs_buf, &qs_bytes)?;
                    let sc_buf = backend.alloc(scales_bytes.len())?;
                    backend.copy_htod(sc_buf, &scales_bytes)?;
                    vram_linear_bytes += qs_bytes.len() + scales_bytes.len();
                    if opts.weight_cache_enabled && !weight_cache_hit {
                        tq4_to_save.push((name.clone(), qs_bytes, scales_bytes));
                    }
                    linear_weights.insert(name, WeightRef::Q4 { qs: qs_buf, scales: sc_buf });
                }
            }

            if opts.weight_cache_enabled && !weight_cache_hit && !tq4_to_save.is_empty() {
                let st0 = Instant::now();
                match save_tq4_cache(&tq4_path, &tq4_to_save) {
                    Ok(()) => eprintln!(
                        "[airlith] Saved persistent .tq4 weight cache ({} tensors, {:.1} MiB) in {:.2}s",
                        tq4_to_save.len(),
                        vram_linear_bytes as f64 / (1024.0 * 1024.0),
                        st0.elapsed().as_secs_f64()
                    ),
                    Err(e) => eprintln!("[airlith] Note: skipping .tq4 weight cache write ({e})"),
                }
            }
        }

        eprintln!(
            "[airlith] Weights ready in {:.2}s (quant_ms={:.1}, cache_hit={}, airpack={}, q4={:.1} MiB, bf16={:.1} MiB, host_ple={:.1} MiB mmap={})",
            w_t0.elapsed().as_secs_f64(),
            quant_ms,
            weight_cache_hit,
            airpack_loaded,
            vram_linear_bytes as f64 / (1024.0 * 1024.0),
            vram_other_bytes as f64 / (1024.0 * 1024.0),
            host_offload_bytes as f64 / (1024.0 * 1024.0),
            host_embed_mmap
        );

        // 3. Allocate activation buffers + 2x-compact BF16 global PagedAttention KV pool!
        let d = &cartridge.dims;
        let mut bufs: HashMap<String, GpuBuf> = HashMap::new();
        for (name, &elems) in &cartridge.buffers {
            bufs.insert(name.clone(), backend.alloc(elems.max(1) * max_batch_size * 4)?);
        }
        let moe_act_buf = if max_moe_act_elems > 0 {
            Some(backend.alloc(max_moe_act_elems * max_batch_size * 4)?)
        } else {
            None
        };

        let max_blocks_per_seq = (max_seq_len + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE;
        let default_blocks = if cartridge.is_embedding() {
            max_blocks_per_seq.max(2)
        } else {
            max_batch_size * max_blocks_per_seq
        };
        let total_kv_blocks = opts
            .kv_cache_blocks
            .unwrap_or(default_blocks)
            .max(max_blocks_per_seq);
        let mut k_pools = Vec::with_capacity(d.kv_layers.len());
        let mut v_pools = Vec::with_capacity(d.kv_layers.len());
        let mut total_kv_bytes = 0usize;
        for spec in &d.kv_layers {
            let pool_bytes = total_kv_blocks * KV_BLOCK_SIZE * spec.kv_dim * 2;
            k_pools.push(backend.alloc(pool_bytes)?);
            v_pools.push(backend.alloc(pool_bytes)?);
            total_kv_bytes += pool_bytes * 2;
        }
        let bt_slots = max_batch_size * max_blocks_per_seq;
        let block_table_gpu = backend.alloc(bt_slots * 4)?;
        let argmax_out_gpu = backend.alloc(max_batch_size * 4)?;

        let init_bt = vec![0u32; bt_slots];
        let bt_bytes = unsafe {
            std::slice::from_raw_parts(init_bt.as_ptr() as *const u8, init_bt.len() * 4)
        };
        backend.copy_htod(block_table_gpu, bt_bytes)?;

        eprintln!(
            "[airlith] Dynamic BF16 Radix PagedAttention pool: {} physical blocks ({} tok capacity) x {} KV layers = {:.1} MiB (2x compact!)",
            total_kv_blocks,
            total_kv_blocks * KV_BLOCK_SIZE,
            d.kv_layers.len(),
            total_kv_bytes as f64 / (1024.0 * 1024.0)
        );

        // 4. Hardware-in-the-Loop 2-Shape Micro-Autotuner (instant on CPU backend!)
        let candidates = backend.gemv_candidates(quant_mode);
        let (wide_cfg, narrow_cfg, autotune) = if is_cpu || candidates.len() <= 1 {
            let c0 = candidates[0];
            let res = AutotuneResult {
                vendor: binfo.vendor.clone(),
                backend_kind: binfo.backend_kind.clone(),
                quant_mode: quant_mode.as_str().to_string(),
                gpu_name: binfo.device_name.clone(),
                arch_tag: binfo.arch_tag.clone(),
                driver_info: binfo.driver_info.clone(),
                graph_sha256: cartridge.graph_sha256.clone(),
                winner_id: c0.id,
                winner_name: c0.name.to_string(),
                narrow_winner_id: c0.id,
                narrow_winner_name: c0.name.to_string(),
                winner_ms: 0.0,
                baseline_ms: 0.0,
                speedup_x: 1.0,
                max_abs_err: 0.0,
                candidates_tested: candidates.len(),
            };
            (c0, c0, res)
        } else {
            let cache_file = airlith_cache.join(format!(
                "autotune-v6-{}-{}-{}-{}.json",
                quant_mode.as_str(),
                binfo.backend_kind,
                binfo.arch_tag,
                &cartridge.graph_sha256[..12]
            ));
            if let Ok(raw) = std::fs::read_to_string(&cache_file) {
                if let Ok(cached) = serde_json::from_str::<AutotuneResult>(&raw) {
                    let w_opt = candidates
                        .iter()
                        .find(|c| c.id == cached.winner_id && c.name == cached.winner_name)
                        .copied();
                    let n_opt = candidates
                        .iter()
                        .find(|c| c.id == cached.narrow_winner_id && c.name == cached.narrow_winner_name)
                        .copied();
                    if let (Some(w_cfg), Some(n_cfg)) = (w_opt, n_opt) {
                        eprintln!(
                            "[airlith] AUTOTUNE_CACHE_HIT wide={} narrow={} ({:.4} ms, {:.2}x)",
                            cached.winner_name,
                            cached.narrow_winner_name,
                            cached.winner_ms,
                            cached.speedup_x
                        );
                        (w_cfg, n_cfg, cached)
                    } else {
                        Self::run_autotuner(backend.as_ref(), quant_mode, &cartridge, &linear_weights, &bufs, &cache_file)?
                    }
                } else {
                    Self::run_autotuner(backend.as_ref(), quant_mode, &cartridge, &linear_weights, &bufs, &cache_file)?
                }
            } else {
                Self::run_autotuner(backend.as_ref(), quant_mode, &cartridge, &linear_weights, &bufs, &cache_file)?
            }
        };

        backend.set_active_gemv(wide_cfg, narrow_cfg)?;

        // 5. Lower Tile-IR ops + pattern fusion
        let blk_sz = KV_BLOCK_SIZE as u32;
        let max_blks_u32 = max_blocks_per_seq as u32;
        let mut host_embeds: Vec<HostEmbedOp> = Vec::new();
        let mut all_compiled: Vec<(CompiledOp, bool)> = Vec::with_capacity(cartridge.ops.len() + 1);

        for op in &cartridge.ops {
            match op {
                TileOp::EmbedLookup { out, weight, dim, scale } => {
                    let eff_dim = dim.unwrap_or(d.hidden_size);
                    if let Some(host_data) = host_bf16_tables.remove(weight) {
                        host_embeds.push(HostEmbedOp {
                            out_buf: bufs[out],
                            dim: eff_dim,
                            scale: *scale,
                            data: host_data,
                        });
                    } else {
                        all_compiled.push((
                            CompiledOp::EmbedLookup {
                                out: bufs[out],
                                weight: bf16_weights[weight],
                                dim: eff_dim as u32,
                                scale: *scale,
                            },
                            false,
                        ));
                    }
                }
                TileOp::PosEmbedAdd { inout, pos_weight, type_weight, dim } => {
                    all_compiled.push((
                        CompiledOp::PosEmbedAdd {
                            inout: bufs[inout],
                            pos_weight: bf16_weights[pos_weight],
                            type_weight: type_weight.as_ref().map(|w| bf16_weights[w]),
                            dim: dim.unwrap_or(d.hidden_size) as u32,
                        },
                        false,
                    ));
                }
                TileOp::FusedRMSNorm { out, input, weight, eps, weight_offset, dim, num_heads } => {
                    all_compiled.push((
                        CompiledOp::FusedRMSNorm {
                            out: bufs[out],
                            input: bufs[input],
                            weight: weight.as_ref().map(|w| bf16_weights[w]),
                            n: dim.unwrap_or(d.hidden_size) as u32,
                            eps: *eps,
                            weight_offset: *weight_offset,
                            num_heads: *num_heads as u32,
                        },
                        false,
                    ));
                }
                TileOp::LayerNorm { out, input, weight, bias, eps, dim } => {
                    all_compiled.push((
                        CompiledOp::LayerNorm {
                            out: bufs[out],
                            input: bufs[input],
                            weight: bf16_weights[weight],
                            bias: bias.as_ref().map(|b| bf16_weights[b]),
                            n: dim.unwrap_or(d.hidden_size) as u32,
                            eps: *eps,
                        },
                        false,
                    ));
                }
                TileOp::TileGEMM { out, input, weight, bias, out_dim, in_dim } => {
                    all_compiled.push((
                        CompiledOp::TileGEMM {
                            out: bufs[out],
                            input: bufs[input],
                            weight: linear_weights[weight],
                            bias: bias.as_ref().map(|b| bf16_weights[b]),
                            out_dim: *out_dim as u32,
                            in_dim: *in_dim as u32,
                        },
                        out == "logits",
                    ));
                }
                TileOp::RoPE { inout, num_heads, head_dim, theta, rotary_dim, freq_dim, rope_factor } => {
                    let rdim = rotary_dim.unwrap_or(*head_dim);
                    let fdim = freq_dim.unwrap_or(rdim);
                    all_compiled.push((
                        CompiledOp::RoPE {
                            inout: bufs[inout],
                            num_heads: *num_heads as u32,
                            head_dim: *head_dim as u32,
                            neg_log2_theta: -theta.log2(),
                            rotary_pairs: (rdim / 2) as u32,
                            freq_dim: fdim as u32,
                            inv_rope_factor: 1.0f32 / rope_factor.max(1e-6),
                        },
                        false,
                    ));
                }
                TileOp::KVCacheWritePaged { layer, k, v, kv_dim } => {
                    let eff_kv = kv_dim.unwrap_or(d.kv_layers[*layer].kv_dim) as u32;
                    all_compiled.push((
                        CompiledOp::KVCacheWritePaged {
                            k_pool: k_pools[*layer],
                            v_pool: v_pools[*layer],
                            k: bufs[k],
                            v: bufs[v],
                            block_table: block_table_gpu,
                            block_size: blk_sz,
                            max_blocks_per_seq: max_blks_u32,
                            kv_dim: eff_kv,
                        },
                        false,
                    ));
                }
                TileOp::PagedAttn { layer, out, q, num_heads, num_kv_heads, head_dim, scale, sliding_window, logit_softcap } => {
                    all_compiled.push((
                        CompiledOp::PagedAttn {
                            out: bufs[out],
                            q: bufs[q],
                            k_pool: k_pools[*layer],
                            v_pool: v_pools[*layer],
                            block_table: block_table_gpu,
                            block_size: blk_sz,
                            max_blocks_per_seq: max_blks_u32,
                            num_heads: *num_heads as u32,
                            num_kv_heads: *num_kv_heads as u32,
                            head_dim: *head_dim as u32,
                            scale: scale.unwrap_or_else(|| 1.0f32 / (*head_dim as f32).sqrt()),
                            sliding_window: *sliding_window as u32,
                            logit_softcap: *logit_softcap,
                        },
                        false,
                    ));
                }
                TileOp::SwiGLU { out, gate, up, size } => {
                    all_compiled.push((
                        CompiledOp::GatedAct {
                            out: bufs[out],
                            gate: bufs[gate],
                            up: bufs[up],
                            size: *size as u32,
                            act: ActKind::SiLU,
                        },
                        false,
                    ));
                }
                TileOp::GatedAct { out, gate, up, size, act } => {
                    all_compiled.push((
                        CompiledOp::GatedAct {
                            out: bufs[out],
                            gate: bufs[gate],
                            up: bufs[up],
                            size: *size as u32,
                            act: ActKind::from_str(act),
                        },
                        false,
                    ));
                }
                TileOp::ElemAct { inout, size, act } => {
                    all_compiled.push((
                        CompiledOp::ElemAct {
                            inout: bufs[inout],
                            size: *size as u32,
                            act: ActKind::from_str(act),
                        },
                        false,
                    ));
                }
                TileOp::ResidualAdd { inout, addend, size, alpha, beta } => {
                    all_compiled.push((
                        CompiledOp::ResidualAdd {
                            inout: bufs[inout],
                            addend: bufs[addend],
                            n: size.unwrap_or(d.hidden_size) as u32,
                            alpha: *alpha,
                            beta: *beta,
                        },
                        false,
                    ));
                }
                TileOp::ElemScale { inout, weight, scalar_weight, scale, size } => {
                    let eff_scale = if let Some(sw) = scalar_weight {
                        *scale * scalar_weights[sw]
                    } else {
                        *scale
                    };
                    all_compiled.push((
                        CompiledOp::ElemScale {
                            inout: bufs[inout],
                            weight: weight.as_ref().map(|w| bf16_weights[w]),
                            scale: eff_scale,
                            n: *size as u32,
                        },
                        false,
                    ));
                }
                TileOp::CopySlice { out, src, src_stride, src_offset, size } => {
                    all_compiled.push((
                        CompiledOp::CopySlice {
                            out: bufs[out],
                            src: bufs[src],
                            src_stride: *src_stride as u32,
                            src_offset: *src_offset as u32,
                            size: *size as u32,
                        },
                        false,
                    ));
                }
                TileOp::LogitSoftcap { inout, cap, size } => {
                    all_compiled.push((
                        CompiledOp::LogitSoftcap {
                            inout: bufs[inout],
                            cap: *cap,
                            n: *size as u32,
                        },
                        false,
                    ));
                }
                TileOp::MoERouter { scores, topk_ids, topk_weights, per_expert_scale, num_experts, top_k, norm_topk } => {
                    all_compiled.push((
                        CompiledOp::MoERouter {
                            scores: bufs[scores],
                            topk_ids: bufs[topk_ids],
                            topk_weights: bufs[topk_weights],
                            per_expert_scale: per_expert_scale.as_ref().map(|w| bf16_weights[w]),
                            num_experts: *num_experts as u32,
                            top_k: *top_k as u32,
                            norm_topk: *norm_topk,
                        },
                        false,
                    ));
                }
                TileOp::MoEExperts { out, input, topk_ids, topk_weights, gate_up_weight, down_weight, num_experts, top_k, hidden_size, moe_intermediate, act } => {
                    all_compiled.push((
                        CompiledOp::MoEExperts {
                            out: bufs[out],
                            input: bufs[input],
                            topk_ids: bufs[topk_ids],
                            topk_weights: bufs[topk_weights],
                            gate_up_weight: linear_weights[gate_up_weight],
                            down_weight: linear_weights[down_weight],
                            act_scratch: moe_act_buf.expect("moe_act_buf missing"),
                            num_experts: *num_experts as u32,
                            top_k: *top_k as u32,
                            hidden_size: *hidden_size as u32,
                            moe_intermediate: *moe_intermediate as u32,
                            act: ActKind::from_str(act),
                        },
                        false,
                    ));
                }
            }
        }

        let (exec_mode, logits_buf, embed_plan, fused_res_norm, fused_mlp) =
            if cartridge.is_embedding() {
                let raw_ops: Vec<CompiledOp> = all_compiled.into_iter().map(|(op, _)| op).collect();
                let out_name = cartridge
                    .output_buffer
                    .as_deref()
                    .unwrap_or_else(|| if bufs.contains_key("embed_out") { "embed_out" } else if bufs.contains_key("h_norm") { "h_norm" } else { "x" });
                let out_buf = *bufs
                    .get(out_name)
                    .ok_or_else(|| format!("Embedding output_buffer {out_name:?} not found in cartridge buffers"))?;
                let out_dim = cartridge
                    .buffers
                    .get(out_name)
                    .copied()
                    .unwrap_or(d.hidden_size);
                let x_buf = bufs["x"];
                let q_buf = bufs.get("q").copied();
                let q_dim = cartridge.buffers.get("q").copied().unwrap_or(d.num_heads * d.head_dim);

                // Partition ops into embed_ops, per-layer (pre_attn incl. KVWrite, post_attn), and final_ops!
                let embed_ops;
                let mut layers: Vec<(Vec<CompiledOp>, Vec<CompiledOp>)> = Vec::new();
                let mut final_ops = Vec::new();

                // Find indices of every KVCacheWritePaged and PagedAttn to cleanly bracket layers
                let kv_indices: Vec<usize> = raw_ops
                    .iter()
                    .enumerate()
                    .filter_map(|(i, op)| matches!(op, CompiledOp::KVCacheWritePaged { .. }).then_some(i))
                    .collect();

                if kv_indices.is_empty() {
                    embed_ops = raw_ops.clone();
                } else {
                    // Find start of first layer (first norm or TileGEMM after initial embed/pos/embed-norm)
                    let mut layer0_start = 0usize;
                    while layer0_start < kv_indices[0] {
                        match &raw_ops[layer0_start] {
                            CompiledOp::EmbedLookup { .. } | CompiledOp::PosEmbedAdd { .. } => {
                                layer0_start += 1;
                            }
                            // BERT has an embedding LayerNorm whose out == "x" and input == "x"
                            CompiledOp::LayerNorm { out, input, .. } if *out == x_buf && *input == x_buf => {
                                layer0_start += 1;
                            }
                            _ => break,
                        }
                    }
                    embed_ops = raw_ops[..layer0_start].to_vec();

                    // Split layers: each layer ends right after its last ResidualAdd/LayerNorm/ElemScale before the next layer's Q/K norm/proj
                    let mut layer_starts = vec![layer0_start];
                    for w in kv_indices.windows(2) {
                        let kv_prev = w[0];
                        let kv_next = w[1];
                        // Look backward from kv_next for the last ResidualAdd/LayerNorm(out=x) after kv_prev
                        let mut split = kv_next;
                        for j in (kv_prev + 1..kv_next).rev() {
                            match &raw_ops[j] {
                                CompiledOp::ResidualAdd { inout, .. } if *inout == x_buf => {
                                    split = j + 1;
                                    break;
                                }
                                CompiledOp::LayerNorm { out, .. } if *out == x_buf => {
                                    split = j + 1;
                                    break;
                                }
                                CompiledOp::ElemScale { inout, .. } if *inout == x_buf => {
                                    split = j + 1;
                                    break;
                                }
                                _ => {}
                            }
                        }
                        layer_starts.push(split);
                    }
                    // End of last layer: right after the last ResidualAdd/LayerNorm(out=x)/ElemScale(inout=x) after last kv_write
                    let last_kv = *kv_indices.last().unwrap();
                    let mut last_end = raw_ops.len();
                    for j in (last_kv + 1..raw_ops.len()).rev() {
                        match &raw_ops[j] {
                            CompiledOp::ResidualAdd { inout, .. } if *inout == x_buf => {
                                last_end = j + 1;
                                break;
                            }
                            CompiledOp::LayerNorm { out, .. } if *out == x_buf => {
                                last_end = j + 1;
                                break;
                            }
                            CompiledOp::ElemScale { inout, .. } if *inout == x_buf => {
                                last_end = j + 1;
                                break;
                            }
                            _ => {}
                        }
                    }

                    for li in 0..kv_indices.len() {
                        let ls = layer_starts[li];
                        let le = if li + 1 < layer_starts.len() {
                            layer_starts[li + 1]
                        } else {
                            last_end
                        };
                        let kv_pos = kv_indices[li];
                        let pre = raw_ops[ls..=kv_pos].to_vec();
                        let post = raw_ops[kv_pos + 1..le].to_vec();
                        layers.push((pre, post));
                    }
                    if last_end < raw_ops.len() {
                        final_ops = raw_ops[last_end..].to_vec();
                    }
                }

                // For causal embedders (e.g. Qwen3-Embedding), also compile fast batched plan!
                let (fused_ops, f_rn, f_mlp) = fuse_layer_ops(&raw_ops);
                let mode = backend.compile_execution_plan(&fused_ops, &[], argmax_out_gpu)?;
                let plan = EmbeddingPlan {
                    embed_ops,
                    layers,
                    final_ops,
                    x_buf,
                    q_buf,
                    q_dim,
                    out_buf,
                    out_dim,
                    pooling: cartridge.effective_pooling(),
                    bidirectional: cartridge.bidirectional,
                    normalize: cartridge.normalize_embeddings,
                };
                (format!("{mode}-embed"), None, Some(plan), f_rn, f_mlp)
            } else {
                let mut head_start = all_compiled.len();
                if let Some(lm_pos) = all_compiled.iter().rposition(|(_, is_log)| *is_log) {
                    head_start = lm_pos;
                    if lm_pos > 0
                        && matches!(
                            all_compiled[lm_pos - 1].0,
                            CompiledOp::FusedRMSNorm { .. } | CompiledOp::LayerNorm { .. }
                        )
                    {
                        head_start = lm_pos - 1;
                    }
                }
                let raw_layer_ops: Vec<CompiledOp> = all_compiled[..head_start]
                    .iter()
                    .map(|(op, _)| op.clone())
                    .collect();
                let (layer_ops, f_rn, f_mlp) = fuse_layer_ops(&raw_layer_ops);

                let logits_buf = bufs["logits"];
                let mut head_ops: Vec<CompiledOp> = all_compiled[head_start..]
                    .iter()
                    .map(|(op, _)| op.clone())
                    .collect();
                head_ops.push(CompiledOp::Argmax {
                    out_idx: argmax_out_gpu,
                    logits: logits_buf,
                    n: d.vocab_size as u32,
                });

                let mode = backend.compile_execution_plan(&layer_ops, &head_ops, argmax_out_gpu)?;
                (mode, Some(logits_buf), None, f_rn, f_mlp)
            };

        eprintln!(
            "[airlith] Ready in {:.2}s (model={}, task={}, vendor={}, backend={}, quant={}, kv=bf16, max_batch={}, exec={}, fused={} res+norm + {} gate+up+act)",
            t0.elapsed().as_secs_f64(),
            cartridge.model_type,
            cartridge.task,
            binfo.vendor,
            binfo.backend_kind,
            quant_mode.as_str(),
            max_batch_size,
            exec_mode,
            fused_res_norm,
            fused_mlp
        );

        Ok(Self {
            served_name: opts.served_name.clone(),
            model_path: model_path.to_path_buf(),
            backend,
            cartridge,
            tokenizer,
            autotune,
            exec_mode,
            quant_mode,
            max_batch_size,
            prefix_cache_enabled: opts.prefix_cache_enabled,
            max_pinned_kv_ratio: opts.max_pinned_kv_ratio.clamp(0.0, 0.8),
            host_embeds,
            host_embed_mmap,
            weight_cache_hit,
            airpack_loaded,
            crypto_integrity_verified,
            logits_buf,
            embed_plan,
            block_table_buf: block_table_gpu,
            total_kv_blocks,
            max_blocks_per_seq,
            max_seq_len,
        })
    }

    pub fn static_info(&self) -> EngineStaticInfo {
        EngineStaticInfo {
            served_name: self.served_name.clone(),
            model_path: self.model_path.display().to_string(),
            backend_info: self.backend.info().clone(),
            model_type: self.cartridge.model_type.clone(),
            task: self.cartridge.task.clone(),
            pooling: self.cartridge.pooling.clone(),
            bidirectional: self.cartridge.bidirectional,
            chat_template: self.cartridge.tokens.chat_template.clone(),
            unique_head_dims: self.cartridge.dims.unique_head_dims.clone(),
            kv_layers: self.cartridge.dims.kv_layers.len(),
            kv_dtype: "bf16".to_string(),
            kv_total_blocks: self.total_kv_blocks,
            host_offloaded_embeds: self.host_embeds.len(),
            host_embed_mmap: self.host_embed_mmap,
            weight_cache_hit: self.weight_cache_hit,
            airpack_loaded: self.airpack_loaded,
            crypto_integrity_verified: self.crypto_integrity_verified,
            exec_mode: self.exec_mode.clone(),
            quant_mode: self.quant_mode,
            max_batch_size: self.max_batch_size,
            max_seq_len: self.max_seq_len,
            prefix_cache_enabled: self.prefix_cache_enabled,
            autotune: self.autotune.clone(),
            cartridge_ops: self.cartridge.ops.len(),
        }
    }

    fn run_autotuner(
        backend: &dyn GpuBackend,
        quant_mode: QuantMode,
        cartridge: &AirGraphCartridge,
        weights: &HashMap<String, WeightRef>,
        bufs: &HashMap<String, GpuBuf>,
        cache_file: &Path,
    ) -> Result<(GemvConfig, GemvConfig, AutotuneResult), String> {
        let candidates = backend.gemv_candidates(quant_mode);
        let ref_cfg = candidates[0];

        let mut wide_spec: Option<(&str, &str, &str, usize, usize)> = None;
        let mut narrow_spec: Option<(&str, &str, &str, usize, usize)> = None;
        for op in &cartridge.ops {
            if let TileOp::TileGEMM { out, input, weight, out_dim, in_dim, .. } = op {
                if out == "logits" {
                    continue;
                }
                if wide_spec.is_none() && *out_dim >= 2048 && (*in_dim % 32 == 0) {
                    wide_spec = Some((weight.as_str(), out.as_str(), input.as_str(), *out_dim, *in_dim));
                }
                if narrow_spec.is_none() && *out_dim < 2048 && *in_dim >= 2048 && (*in_dim % 32 == 0) {
                    narrow_spec = Some((weight.as_str(), out.as_str(), input.as_str(), *out_dim, *in_dim));
                }
            }
        }
        if wide_spec.is_none() {
            for op in &cartridge.ops {
                if let TileOp::TileGEMM { out, input, weight, out_dim, in_dim, .. } = op {
                    if out != "logits" {
                        wide_spec = Some((weight.as_str(), out.as_str(), input.as_str(), *out_dim, *in_dim));
                        break;
                    }
                }
            }
        }
        let (w_name, w_out_name, w_in_name, wide_od_sz, wide_id_sz) =
            wide_spec.ok_or("No TileGEMM op found in cartridge for autotuning")?;
        let wide_w = weights[w_name];
        let wide_out = bufs[w_out_name];
        let wide_in = bufs[w_in_name];
        let wide_od = wide_od_sz as u32;
        let wide_id = wide_id_sz as u32;

        let x_wide: Vec<f32> = (0..wide_id_sz).map(|i| ((i as f32) * 0.0137).sin() * 0.25).collect();
        let xw_bytes = unsafe { std::slice::from_raw_parts(x_wide.as_ptr() as *const u8, x_wide.len() * 4) };
        backend.copy_htod(wide_in, xw_bytes)?;

        let _ = backend.run_and_time_gemv(ref_cfg, wide_out, wide_in, wide_w, None, wide_od, wide_id, 1)?;
        let mut ref_bytes = vec![0u8; wide_od_sz * 4];
        backend.copy_dtoh(&mut ref_bytes, wide_out)?;
        let ref_vals: Vec<f32> = ref_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let _ = backend.run_and_time_gemv(ref_cfg, wide_out, wide_in, wide_w, None, wide_od, wide_id, 5)?;
        let baseline_ms = backend.run_and_time_gemv(ref_cfg, wide_out, wide_in, wide_w, None, wide_od, wide_id, 40)?;

        let narrow_setup = narrow_spec.map(|(n_name, n_out_name, n_in_name, nod, nid)| {
            (weights[n_name], bufs[n_out_name], bufs[n_in_name], nod as u32, nid as u32)
        });
        if let Some((_, _, n_in, _, nid)) = narrow_setup {
            let x_narrow: Vec<f32> = (0..nid as usize).map(|i| ((i as f32) * 0.0073).cos() * 0.2).collect();
            let xn_bytes = unsafe { std::slice::from_raw_parts(x_narrow.as_ptr() as *const u8, x_narrow.len() * 4) };
            backend.copy_htod(n_in, xn_bytes)?;
        }

        let mut best_wide = ref_cfg;
        let mut best_wide_ms = baseline_ms;
        let mut best_err = 0.0f32;
        let mut best_narrow = ref_cfg;
        let mut best_narrow_ms = f32::MAX;

        for &cand in &candidates {
            if (wide_id % cand.vec_width) != 0 {
                continue;
            }
            let _ = backend.run_and_time_gemv(cand, wide_out, wide_in, wide_w, None, wide_od, wide_id, 1)?;
            let mut cand_bytes = vec![0u8; wide_od_sz * 4];
            backend.copy_dtoh(&mut cand_bytes, wide_out)?;
            let mut max_err = 0.0f32;
            for (idx, c) in cand_bytes.chunks_exact(4).enumerate() {
                let val = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let err = (val - ref_vals[idx]).abs();
                if err.is_nan() || err > max_err {
                    max_err = err;
                }
            }
            if max_err.is_nan() || max_err > 1e-3 {
                continue;
            }
            let _ = backend.run_and_time_gemv(cand, wide_out, wide_in, wide_w, None, wide_od, wide_id, 5)?;
            let ms_wide = backend.run_and_time_gemv(cand, wide_out, wide_in, wide_w, None, wide_od, wide_id, 40)?;
            let ms_narrow = if let Some((nw, n_out, n_in, nod, nid)) = narrow_setup {
                if (nid % cand.vec_width) == 0 {
                    let _ = backend.run_and_time_gemv(cand, n_out, n_in, nw, None, nod, nid, 5)?;
                    backend.run_and_time_gemv(cand, n_out, n_in, nw, None, nod, nid, 40)?
                } else {
                    f32::MAX
                }
            } else {
                ms_wide
            };
            if ms_wide < best_wide_ms {
                best_wide_ms = ms_wide;
                best_wide = cand;
                best_err = max_err;
            }
            if ms_narrow < best_narrow_ms {
                best_narrow_ms = ms_narrow;
                best_narrow = cand;
            }
        }

        let binfo = backend.info();
        let speedup = baseline_ms / best_wide_ms.max(1e-6);
        let result = AutotuneResult {
            vendor: binfo.vendor.clone(),
            backend_kind: binfo.backend_kind.clone(),
            quant_mode: quant_mode.as_str().to_string(),
            gpu_name: binfo.device_name.clone(),
            arch_tag: binfo.arch_tag.clone(),
            driver_info: binfo.driver_info.clone(),
            graph_sha256: cartridge.graph_sha256.clone(),
            winner_id: best_wide.id,
            winner_name: best_wide.name.to_string(),
            narrow_winner_id: best_narrow.id,
            narrow_winner_name: best_narrow.name.to_string(),
            winner_ms: best_wide_ms,
            baseline_ms,
            speedup_x: speedup,
            max_abs_err: best_err,
            candidates_tested: candidates.len(),
        };
        eprintln!(
            "[airlith-autotune] WINNER ({}, {}): wide={} ({:.4} ms, {:.2}x) | narrow={} ({:.4} ms) parity={:.2e}",
            binfo.vendor, quant_mode.as_str(), result.winner_name, result.winner_ms, result.speedup_x,
            result.narrow_winner_name, best_narrow_ms, result.max_abs_err
        );

        if let Ok(json) = serde_json::to_string_pretty(&result) {
            let _ = std::fs::write(cache_file, json);
        }
        Ok((best_wide, best_narrow, result))
    }

    fn upload_host_embeds(&self, metas: &[BatchTokenMeta]) -> Result<(), String> {
        if self.host_embeds.is_empty() {
            return Ok(());
        }
        for he in &self.host_embeds {
            let src = he.data.as_slice();
            let mut f32_buf = Vec::with_capacity(metas.len() * he.dim);
            let row_bytes = he.dim * 2;
            for m in metas {
                let off = (m.token_id as usize) * row_bytes;
                let end = off + row_bytes;
                if end > src.len() {
                    return Err(format!("Host embed token_id={} out of range", m.token_id));
                }
                for pair in src[off..end].chunks_exact(2) {
                    let bits = ((pair[1] as u32) << 24) | ((pair[0] as u32) << 16);
                    f32_buf.push(f32::from_bits(bits) * he.scale);
                }
            }
            let raw = unsafe {
                std::slice::from_raw_parts(f32_buf.as_ptr() as *const u8, f32_buf.len() * 4)
            };
            self.backend.copy_htod(he.out_buf, raw)?;
        }
        Ok(())
    }

    /// Computes embeddings for a single tokenized input (supports BOTH causal decoder embedders
    /// like `Qwen3-Embedding` AND bidirectional encoders like `bge`, `nomic-embed`, `EmbeddingGemma`).
    pub fn compute_embedding_for_tokens(
        &mut self,
        tokens: &[u32],
        dimensions: Option<usize>,
    ) -> Result<Vec<f32>, String> {
        let Some(ref plan) = self.embed_plan else {
            return Err("Loaded model is a causal language model (not an embedding cartridge); load an embedding model for /v1/embeddings".into());
        };
        if tokens.is_empty() {
            return Err("Empty token sequence for embedding".into());
        }
        let seq_len = tokens.len().min(self.max_seq_len);
        let toks = &tokens[..seq_len];
        let hidden = self.cartridge.dims.hidden_size;
        let max_b = self.max_batch_size;

        // Identity block table for slot 0: [0, 1, 2, ..., needed_blocks - 1]
        let needed_blocks = (seq_len + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE;
        let mut bt = vec![0u32; self.max_blocks_per_seq];
        for i in 0..needed_blocks.min(self.max_blocks_per_seq) {
            bt[i] = i as u32;
        }
        let bt_bytes = unsafe { std::slice::from_raw_parts(bt.as_ptr() as *const u8, bt.len() * 4) };
        self.backend.copy_htod(self.block_table_buf, bt_bytes)?;

        let out_dim = plan.out_dim;
        let out_buf = plan.out_buf;
        let pooling = plan.pooling;
        let normalize = plan.normalize;
        let bidirectional = plan.bidirectional;
        let x_buf = plan.x_buf;
        let q_buf = plan.q_buf;
        let q_dim = plan.q_dim;

        let mut all_out_rows: Vec<f32> = Vec::new();
        let mut last_row = vec![0.0f32; out_dim];

        if !bidirectional {
            // Fast causal path (Qwen3-Embedding): uses compiled run_batch in chunks of max_batch_size!
            let mut offset = 0usize;
            while offset < seq_len {
                let take = (seq_len - offset).min(max_b);
                let metas: Vec<BatchTokenMeta> = (0..take)
                    .map(|j| BatchTokenMeta {
                        token_id: toks[offset + j],
                        pos: (offset + j) as u32,
                        seq_len: (offset + j + 1) as u32,
                        slot_id: 0,
                    })
                    .collect();
                self.upload_host_embeds(&metas)?;
                let _ = self.backend.run_batch(&metas, 0, 0)?;

                let mut raw = vec![0u8; take * out_dim * 4];
                self.backend.copy_dtoh(&mut raw, out_buf)?;
                let vals: Vec<f32> = raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                if pooling == "mean" {
                    all_out_rows.extend_from_slice(&vals);
                } else if pooling == "cls" && offset == 0 {
                    last_row.copy_from_slice(&vals[..out_dim]);
                } else if offset + take == seq_len {
                    last_row.copy_from_slice(&vals[(take - 1) * out_dim..take * out_dim]);
                }
                offset += take;
            }
        } else {
            // Bidirectional encoder path (bge / nomic-embed / EmbeddingGemma):
            // Populates ALL K/V positions 0..seq_len for each layer before PagedAttn(seq_len = L)!
            let embed_ops = plan.embed_ops.clone();
            let layers = plan.layers.clone();
            let final_ops = plan.final_ops.clone();

            if seq_len <= max_b {
                // Single-pass zero-staging fast path!
                let metas: Vec<BatchTokenMeta> = (0..seq_len)
                    .map(|p| BatchTokenMeta {
                        token_id: toks[p],
                        pos: p as u32,
                        seq_len: seq_len as u32,
                        slot_id: 0,
                    })
                    .collect();
                self.upload_host_embeds(&metas)?;
                self.backend.run_ops_slice(&embed_ops, &metas)?;
                for (pre, post) in &layers {
                    self.backend.run_ops_slice(pre, &metas)?;
                    self.backend.run_ops_slice(post, &metas)?;
                }
                if !final_ops.is_empty() {
                    self.backend.run_ops_slice(&final_ops, &metas)?;
                }
                let mut raw = vec![0u8; seq_len * out_dim * 4];
                self.backend.copy_dtoh(&mut raw, out_buf)?;
                all_out_rows = raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
            } else {
                // Arbitrary-length chunked bidirectional encoder execution (seq_len > max_batch_size)
                let mut x_seq = vec![0u8; seq_len * hidden * 4];
                let mut q_seq = vec![0u8; seq_len * q_dim * 4];

                // Embed all chunks -> x_seq
                let mut off = 0usize;
                while off < seq_len {
                    let take = (seq_len - off).min(max_b);
                    let metas: Vec<BatchTokenMeta> = (0..take)
                        .map(|j| BatchTokenMeta {
                            token_id: toks[off + j],
                            pos: (off + j) as u32,
                            seq_len: seq_len as u32,
                            slot_id: 0,
                        })
                        .collect();
                    self.upload_host_embeds(&metas)?;
                    self.backend.run_ops_slice(&embed_ops, &metas)?;
                    self.backend.copy_dtoh(&mut x_seq[off * hidden * 4..(off + take) * hidden * 4], x_buf)?;
                    off += take;
                }

                // Layer-by-layer 2-phase bidirectional pass
                for (pre, post) in &layers {
                    // Phase 1: run pre_attn (computes Q and populates KV pool for all 0..seq_len)
                    let mut off = 0usize;
                    while off < seq_len {
                        let take = (seq_len - off).min(max_b);
                        let metas: Vec<BatchTokenMeta> = (0..take)
                            .map(|j| BatchTokenMeta {
                                token_id: toks[off + j],
                                pos: (off + j) as u32,
                                seq_len: seq_len as u32,
                                slot_id: 0,
                            })
                            .collect();
                        self.backend.copy_htod(x_buf, &x_seq[off * hidden * 4..(off + take) * hidden * 4])?;
                        self.backend.run_ops_slice(pre, &metas)?;
                        if let Some(qb) = q_buf {
                            self.backend.copy_dtoh(&mut q_seq[off * q_dim * 4..(off + take) * q_dim * 4], qb)?;
                        }
                        off += take;
                    }
                    // Phase 2: run post_attn (PagedAttn attends to full 0..seq_len KV pool + FFN)
                    let mut off = 0usize;
                    while off < seq_len {
                        let take = (seq_len - off).min(max_b);
                        let metas: Vec<BatchTokenMeta> = (0..take)
                            .map(|j| BatchTokenMeta {
                                token_id: toks[off + j],
                                pos: (off + j) as u32,
                                seq_len: seq_len as u32,
                                slot_id: 0,
                            })
                            .collect();
                        self.backend.copy_htod(x_buf, &x_seq[off * hidden * 4..(off + take) * hidden * 4])?;
                        if let Some(qb) = q_buf {
                            self.backend.copy_htod(qb, &q_seq[off * q_dim * 4..(off + take) * q_dim * 4])?;
                        }
                        self.backend.run_ops_slice(post, &metas)?;
                        self.backend.copy_dtoh(&mut x_seq[off * hidden * 4..(off + take) * hidden * 4], x_buf)?;
                        off += take;
                    }
                }

                // Final ops (e.g., final norm / projection head)
                if final_ops.is_empty() && out_buf == x_buf {
                    all_out_rows = x_seq
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                } else {
                    let mut off = 0usize;
                    while off < seq_len {
                        let take = (seq_len - off).min(max_b);
                        let metas: Vec<BatchTokenMeta> = (0..take)
                            .map(|j| BatchTokenMeta {
                                token_id: toks[off + j],
                                pos: (off + j) as u32,
                                seq_len: seq_len as u32,
                                slot_id: 0,
                            })
                            .collect();
                        self.backend.copy_htod(x_buf, &x_seq[off * hidden * 4..(off + take) * hidden * 4])?;
                        if !final_ops.is_empty() {
                            self.backend.run_ops_slice(&final_ops, &metas)?;
                        }
                        let mut raw = vec![0u8; take * out_dim * 4];
                        self.backend.copy_dtoh(&mut raw, out_buf)?;
                        all_out_rows.extend(
                            raw.chunks_exact(4)
                                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
                        );
                        off += take;
                    }
                }
            }
        }

        // Pool -> Matryoshka dimensions truncation -> L2 normalize
        let mut vec_out = match pooling {
            "cls" => {
                if !all_out_rows.is_empty() {
                    all_out_rows[..out_dim].to_vec()
                } else {
                    last_row
                }
            }
            "mean" => {
                let mut mean = vec![0.0f32; out_dim];
                let rows = (all_out_rows.len() / out_dim).max(1);
                for r in 0..rows {
                    let slice = &all_out_rows[r * out_dim..(r + 1) * out_dim];
                    for d_i in 0..out_dim {
                        mean[d_i] += slice[d_i];
                    }
                }
                let inv = 1.0f32 / (rows as f32);
                for v in &mut mean {
                    *v *= inv;
                }
                mean
            }
            _ => {
                // "last_token"
                if !all_out_rows.is_empty() {
                    let rows = all_out_rows.len() / out_dim;
                    all_out_rows[(rows - 1) * out_dim..rows * out_dim].to_vec()
                } else {
                    last_row
                }
            }
        };

        if let Some(dim) = dimensions {
            if dim > 0 && dim < vec_out.len() {
                vec_out.truncate(dim);
            }
        }
        if normalize {
            let norm = vec_out.iter().map(|&v| v * v).sum::<f32>().sqrt();
            if norm > 1e-12 {
                let inv = 1.0f32 / norm;
                for v in &mut vec_out {
                    *v *= inv;
                }
            }
        }
        Ok(vec_out)
    }
}

fn fuse_layer_ops(raw_layer_ops: &[CompiledOp]) -> (Vec<CompiledOp>, usize, usize) {
    let mut layer_ops: Vec<CompiledOp> = Vec::with_capacity(raw_layer_ops.len());
    let mut fused_res_norm = 0usize;
    let mut fused_mlp = 0usize;
    let mut idx = 0usize;
    while idx < raw_layer_ops.len() {
        if idx + 2 < raw_layer_ops.len() {
            if let (
                CompiledOp::TileGEMM { out: g_out, input: x1, weight: wg, bias: None, out_dim: od1, in_dim: id1 },
                CompiledOp::TileGEMM { out: u_out, input: x2, weight: wu, bias: None, out_dim: od2, in_dim: id2 },
                CompiledOp::GatedAct { out: s_out, gate: sg, up: su, size, act },
            ) = (&raw_layer_ops[idx], &raw_layer_ops[idx + 1], &raw_layer_ops[idx + 2]) {
                let quant_compat = match (wg, wu) {
                    (WeightRef::Q4 { .. }, WeightRef::Q4 { .. }) => *id1 % 32 == 0,
                    (WeightRef::Bf16(_), WeightRef::Bf16(_)) => *id1 % 8 == 0,
                    _ => false,
                };
                if quant_compat && x1 == x2 && od1 == od2 && id1 == id2 && sg == g_out && su == u_out && size == od1 {
                    layer_ops.push(CompiledOp::FusedGateUpAct {
                        out: *s_out,
                        input: *x1,
                        w_gate: *wg,
                        w_up: *wu,
                        out_dim: *od1,
                        in_dim: *id1,
                        act: *act,
                    });
                    fused_mlp += 1;
                    idx += 3;
                    continue;
                }
            }
        }
        if idx + 1 < raw_layer_ops.len() {
            if let (
                CompiledOp::ResidualAdd { inout, addend, n: n1, alpha, beta },
                CompiledOp::FusedRMSNorm { out, input, weight: Some(w), n: n2, eps, weight_offset, num_heads: 1 },
            ) = (&raw_layer_ops[idx], &raw_layer_ops[idx + 1]) {
                if inout == input && n1 == n2 && (*alpha - 1.0).abs() < 1e-6 && (*beta - 1.0).abs() < 1e-6 {
                    layer_ops.push(CompiledOp::FusedResidualRMSNorm {
                        inout_x: *inout,
                        addend: *addend,
                        out_norm: *out,
                        weight: *w,
                        n: *n1,
                        eps: *eps,
                        weight_offset: *weight_offset,
                    });
                    fused_res_norm += 1;
                    idx += 2;
                    continue;
                }
            }
        }
        layer_ops.push(raw_layer_ops[idx].clone());
        idx += 1;
    }
    (layer_ops, fused_res_norm, fused_mlp)
}

// =========================================================================
// Continuous Batching Scheduler + Hot-Swap + Embeddings + Prefix Pinning
// =========================================================================

enum SeqPhase {
    Prefill { pending: Vec<u32>, offset: usize },
    Decode { next_input_token: u32 },
}

struct ActiveSeq {
    slot_id: usize,
    pos: usize,
    blocks: Vec<u32>,
    sealed_blocks: usize,
    last_block_hash: u64,
    tokens: Vec<u32>,
    generated_tokens: Vec<u32>,
    prompt_tokens: usize,
    prefix_tokens_reused: usize,
    pin_key: Option<String>,
    pin_max_blocks: usize,
    generated: usize,
    max_tokens: usize,
    sampling: SamplingParams,
    constraint: Option<TokenConstraint>,
    emit_reasoning: bool,
    in_channel: bool,
    channel_open_id: Option<u32>,
    channel_close_id: Option<u32>,
    recent_text: String,
    submitted_at: Instant,
    admitted_at: Instant,
    first_token_at: Option<Instant>,
    last_token_at: Instant,
    phase: SeqPhase,
    resp_tx: mpsc::Sender<StreamEvent>,
    finished: bool,
}

impl ActiveSeq {
    fn non_final_prefill_avail(&self) -> usize {
        match &self.phase {
            SeqPhase::Prefill { pending, offset } => pending.len().saturating_sub(*offset + 1),
            SeqPhase::Decode { .. } => 0,
        }
    }

    fn is_ready_for_head(&self) -> bool {
        match &self.phase {
            SeqPhase::Decode { .. } => true,
            SeqPhase::Prefill { pending, offset } => *offset + 1 == pending.len(),
        }
    }

    fn needs_host_sample(&self) -> bool {
        self.constraint.is_some() || self.sampling.needs_host_sampling()
    }

    fn timing_ms(&self) -> (f64, f64, f64) {
        let queue_wait_ms = self
            .admitted_at
            .duration_since(self.submitted_at)
            .as_secs_f64()
            * 1000.0;
        let now = Instant::now();
        let (prefill_ms, decode_ms) = if let Some(ft) = self.first_token_at {
            (
                ft.duration_since(self.admitted_at).as_secs_f64() * 1000.0,
                now.duration_since(ft).as_secs_f64() * 1000.0,
            )
        } else {
            (
                now.duration_since(self.admitted_at).as_secs_f64() * 1000.0,
                0.0,
            )
        };
        (queue_wait_ms, prefill_ms, decode_ms)
    }
}

pub fn spawn_scheduler(
    engine: AirlithEngine,
    cache_dir: PathBuf,
    base_opts: LoadOptions,
    draining: Arc<AtomicBool>,
    max_queue: usize,
) -> EngineHandle {
    let info_shared = Arc::new(RwLock::new(Arc::new(engine.static_info())));
    let metrics = Arc::new(PrometheusMetrics::default());
    metrics
        .kv_blocks_total
        .store(engine.total_kv_blocks, Ordering::Relaxed);
    let (vram_used, vram_total) = engine.backend.memory_info();
    metrics.vram_used_bytes.store(vram_used, Ordering::Relaxed);
    metrics.vram_total_bytes.store(vram_total, Ordering::Relaxed);

    let swapping = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::channel::<SchedulerCmd>();

    let metrics_bg = Arc::clone(&metrics);
    let info_bg = Arc::clone(&info_shared);
    let swapping_bg = Arc::clone(&swapping);
    thread::Builder::new()
        .name("airlith-scheduler".to_string())
        .spawn(move || {
            if let Err(e) = engine.backend.bind_thread() {
                eprintln!("[airlith-sched] FATAL bind_thread failed: {e}");
                return;
            }
            run_scheduler_loop(engine, cache_dir, base_opts, rx, info_bg, metrics_bg, swapping_bg);
        })
        .expect("Failed to spawn airlith-scheduler thread");

    EngineHandle {
        info: info_shared,
        metrics,
        draining,
        swapping,
        max_queue,
        tx,
    }
}

pub(crate) fn truncate_prompt_preserving_tail(
    ids: &mut Vec<u32>,
    max_seq_len: usize,
    requested_max_tokens: usize,
    add_bos: bool,
    bos_id: u32,
) -> bool {
    if max_seq_len <= 1 {
        ids.truncate(1);
        return false;
    }
    let min_reply = requested_max_tokens
        .max(1)
        .min((max_seq_len / 4).max(16))
        .min(max_seq_len.saturating_sub(1));
    let max_prompt = max_seq_len.saturating_sub(min_reply).max(1);
    if ids.len() <= max_prompt {
        return false;
    }
    let keep_bos = add_bos && ids.first() == Some(&bos_id) && max_prompt > 1;
    let tail_len = if keep_bos { max_prompt - 1 } else { max_prompt };
    let start = ids.len() - tail_len;
    let mut trimmed = Vec::with_capacity(max_prompt);
    if keep_bos {
        trimmed.push(bos_id);
    }
    trimmed.extend_from_slice(&ids[start..]);
    *ids = trimmed;
    true
}

fn try_admit_request(
    engine: &AirlithEngine,
    req: InferRequest,
    slot_id: usize,
    kv_alloc: &mut RadixBlockAllocator,
    host_bt: &mut [u32],
    bt_dirty: &mut bool,
    metrics: &PrometheusMetrics,
) -> Result<ActiveSeq, (Option<InferRequest>, String)> {
    if engine.cartridge.is_embedding() {
        let _ = req.resp_tx.send(StreamEvent::Error(
            "Loaded model is an embedding model; use POST /v1/embeddings".into(),
        ));
        return Err((None, "Chat/completion requested on embedding model".into()));
    }
    let toks = &engine.cartridge.tokens;

    let mut init_ids = if let Some(raw) = &req.raw_prompt {
        let mut ids = Vec::new();
        if toks.add_bos {
            ids.push(toks.bos_id);
        }
        ids.extend(engine.tokenizer.encode(raw));
        ids
    } else if let Some(guidance) = &req.json_schema_guidance {
        let mut augmented = req.messages.clone();
        append_system_guidance(&mut augmented, guidance);
        let mut ids = engine.tokenizer.format_messages(
            &augmented,
            &toks.chat_template,
            toks.add_bos,
            toks.bos_id,
            false,
        );
        if toks.chat_template == "gemma4" {
            ids.extend(engine.tokenizer.encode("<|channel>thought\n<channel|>"));
        }
        ids
    } else {
        engine.tokenizer.format_messages(
            &req.messages,
            &toks.chat_template,
            toks.add_bos,
            toks.bos_id,
            req.enable_thinking,
        )
    };

    let orig_len = init_ids.len();
    if truncate_prompt_preserving_tail(
        &mut init_ids,
        engine.max_seq_len,
        req.max_tokens,
        toks.add_bos,
        toks.bos_id,
    ) {
        eprintln!(
            "[airlith] Left-truncated oversized prompt from {} -> {} tokens (max_seq_len={})",
            orig_len,
            init_ids.len(),
            engine.max_seq_len
        );
    }
    let prompt_tokens = init_ids.len();
    if prompt_tokens == 0 {
        let _ = req.resp_tx.send(StreamEvent::Error("Empty prompt".into()));
        return Err((None, "Empty prompt after tokenization".into()));
    }

    let (matched_blocks, reused_tokens, parent_hash) = kv_alloc.match_prefix(&init_ids);
    let rem_tokens = prompt_tokens - reused_tokens;
    let min_needed_blocks = ((rem_tokens + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE).max(1);
    if kv_alloc.available_blocks() < min_needed_blocks {
        kv_alloc.release_blocks(&matched_blocks);
        return Err((Some(req), "KV pool momentarily full; deferring".into()));
    }

    if let Some(ref pkey) = req.prompt_cache_key {
        if !matched_blocks.is_empty() {
            kv_alloc.pin_blocks(&matched_blocks, pkey);
        }
    }

    if reused_tokens > 0 {
        metrics.prefix_cache_hits.fetch_add(1, Ordering::Relaxed);
        metrics
            .prefix_tokens_reused
            .fetch_add(reused_tokens as u64, Ordering::Relaxed);
    }
    metrics
        .prompt_tokens_total
        .fetch_add(prompt_tokens as u64, Ordering::Relaxed);

    let stride = engine.max_blocks_per_seq;
    for (i, &pid) in matched_blocks.iter().enumerate() {
        host_bt[slot_id * stride + i] = pid;
    }
    if !matched_blocks.is_empty() {
        *bt_dirty = true;
    }

    let (channel_open_id, channel_close_id) = match toks.chat_template.as_str() {
        "gemma4" => (
            engine.tokenizer.token_id("<|channel>"),
            engine.tokenizer.token_id("<channel|>"),
        ),
        "qwen3" => (
            engine.tokenizer.token_id("<think>"),
            engine.tokenizer.token_id("</think>"),
        ),
        _ => (None, None),
    };

    let sealed_blocks = matched_blocks.len();
    let pin_max_blocks = prompt_tokens / KV_BLOCK_SIZE;
    let now = Instant::now();
    Ok(ActiveSeq {
        slot_id,
        pos: reused_tokens,
        blocks: matched_blocks,
        sealed_blocks,
        last_block_hash: parent_hash,
        tokens: init_ids[..reused_tokens].to_vec(),
        generated_tokens: Vec::with_capacity(req.max_tokens.min(256)),
        prompt_tokens,
        prefix_tokens_reused: reused_tokens,
        pin_key: req.prompt_cache_key,
        pin_max_blocks,
        generated: 0,
        max_tokens: req.max_tokens,
        sampling: req.sampling,
        constraint: req.constraint,
        emit_reasoning: req.enable_thinking,
        in_channel: false,
        channel_open_id,
        channel_close_id,
        recent_text: String::new(),
        submitted_at: req.submitted_at,
        admitted_at: now,
        first_token_at: None,
        last_token_at: now,
        phase: SeqPhase::Prefill {
            pending: init_ids[reused_tokens..].to_vec(),
            offset: 0,
        },
        resp_tx: req.resp_tx,
        finished: false,
    })
}

fn ensure_block_for_pos(
    seq: &mut ActiveSeq,
    pos: usize,
    kv_alloc: &mut RadixBlockAllocator,
    host_bt: &mut [u32],
    max_blocks_per_seq: usize,
    bt_dirty: &mut bool,
) -> bool {
    let log_blk = pos / KV_BLOCK_SIZE;
    if log_blk >= max_blocks_per_seq {
        return false;
    }
    while seq.blocks.len() <= log_blk {
        let Some(pid) = kv_alloc.alloc_block() else {
            return false;
        };
        let b_idx = seq.blocks.len();
        seq.blocks.push(pid);
        host_bt[seq.slot_id * max_blocks_per_seq + b_idx] = pid;
        *bt_dirty = true;
    }
    true
}

fn seal_completed_blocks(
    seq: &mut ActiveSeq,
    kv_alloc: &mut RadixBlockAllocator,
    host_bt: &mut [u32],
    max_blocks_per_seq: usize,
    bt_dirty: &mut bool,
) {
    let full_cnt = seq.tokens.len() / KV_BLOCK_SIZE;
    while seq.sealed_blocks < full_cnt && seq.sealed_blocks < seq.blocks.len() {
        let b_idx = seq.sealed_blocks;
        let chunk = &seq.tokens[b_idx * KV_BLOCK_SIZE..(b_idx + 1) * KV_BLOCK_SIZE];
        let old_pid = seq.blocks[b_idx];
        let (canon_pid, new_hash) = kv_alloc.seal_full_block(old_pid, seq.last_block_hash, chunk);
        if canon_pid != old_pid {
            seq.blocks[b_idx] = canon_pid;
            host_bt[seq.slot_id * max_blocks_per_seq + b_idx] = canon_pid;
            *bt_dirty = true;
        }
        if let Some(ref pkey) = seq.pin_key {
            if b_idx < seq.pin_max_blocks {
                kv_alloc.pin_blocks(&[canon_pid], pkey);
            }
        }
        seq.last_block_hash = new_hash;
        seq.sealed_blocks += 1;
    }
}

fn send_done(seq: &mut ActiveSeq, finish_reason: &'static str, metrics: &PrometheusMetrics) {
    let (queue_wait_ms, prefill_ms, decode_ms) = seq.timing_ms();
    metrics.requests_ok.fetch_add(1, Ordering::Relaxed);
    let _ = seq.resp_tx.send(StreamEvent::Done {
        prompt_tokens: seq.prompt_tokens,
        prefix_tokens_reused: seq.prefix_tokens_reused,
        completion_tokens: seq.generated,
        finish_reason,
        queue_wait_ms,
        prefill_ms,
        decode_ms,
    });
    seq.finished = true;
}

fn handle_predicted_token(
    engine: &AirlithEngine,
    seq: &mut ActiveSeq,
    next_tok: u32,
    metrics: &PrometheusMetrics,
) {
    let max_ctx = engine.max_seq_len.saturating_sub(1);
    let is_eos = engine.cartridge.tokens.is_stop_token(next_tok);
    let now = Instant::now();

    if seq.first_token_at.is_none() {
        metrics.observe_ttft(seq.submitted_at.elapsed().as_secs_f64());
        seq.first_token_at = Some(now);
    } else {
        metrics.observe_tpot(now.duration_since(seq.last_token_at).as_secs_f64());
    }
    seq.last_token_at = now;

    if let Some(con) = &mut seq.constraint {
        if is_eos && con.is_complete() {
            send_done(seq, "stop", metrics);
            return;
        }
        seq.generated_tokens.push(next_tok);
        let piece = engine.tokenizer.decode_token(next_tok);
        if !piece.is_empty() {
            con.advance(&piece);
            if seq.resp_tx.send(StreamEvent::Token(piece)).is_err() {
                seq.finished = true;
                return;
            }
            seq.generated += 1;
            metrics
                .generation_tokens_total
                .fetch_add(1, Ordering::Relaxed);
        }
        if con.is_terminal_complete() {
            send_done(seq, "stop", metrics);
            return;
        }
        if seq.generated >= seq.max_tokens || seq.pos + 1 >= max_ctx {
            send_done(seq, "length", metrics);
        } else {
            seq.phase = SeqPhase::Decode {
                next_input_token: next_tok,
            };
        }
        return;
    }

    if is_eos {
        send_done(seq, "stop", metrics);
        return;
    }

    seq.generated_tokens.push(next_tok);

    if seq.channel_open_id == Some(next_tok) {
        seq.in_channel = true;
    } else if seq.channel_close_id == Some(next_tok) {
        seq.in_channel = false;
    } else {
        let piece = engine.tokenizer.decode_token(next_tok);
        if !piece.is_empty() {
            if seq.in_channel {
                if seq.emit_reasoning {
                    if seq.resp_tx.send(StreamEvent::Reasoning(piece)).is_err() {
                        seq.finished = true;
                        return;
                    }
                    seq.generated += 1;
                    metrics
                        .generation_tokens_total
                        .fetch_add(1, Ordering::Relaxed);
                }
            } else {
                if !seq.sampling.stop_strings.is_empty() {
                    let prev_len = seq.recent_text.len();
                    seq.recent_text.push_str(&piece);
                    if let Some((stop_idx, _)) = seq
                        .sampling
                        .stop_strings
                        .iter()
                        .filter(|st| !st.is_empty())
                        .filter_map(|st| seq.recent_text.find(st.as_str()).map(|idx| (idx, st)))
                        .min_by_key(|(idx, _)| *idx)
                    {
                        if stop_idx > prev_len {
                            let prefix = &seq.recent_text[prev_len..stop_idx];
                            if !prefix.is_empty() {
                                let _ = seq.resp_tx.send(StreamEvent::Token(prefix.to_string()));
                                seq.generated += 1;
                                metrics
                                    .generation_tokens_total
                                    .fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        send_done(seq, "stop", metrics);
                        return;
                    }
                    if seq.recent_text.len() > 256 {
                        let mut safe = seq.recent_text.len() - 128;
                        while safe < seq.recent_text.len() && !seq.recent_text.is_char_boundary(safe) {
                            safe += 1;
                        }
                        seq.recent_text.drain(..safe);
                    }
                }
                if seq.resp_tx.send(StreamEvent::Token(piece)).is_err() {
                    seq.finished = true;
                    return;
                }
                seq.generated += 1;
                metrics
                    .generation_tokens_total
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    if seq.generated >= seq.max_tokens || seq.pos + 1 >= max_ctx {
        send_done(seq, "length", metrics);
    } else {
        seq.phase = SeqPhase::Decode {
            next_input_token: next_tok,
        };
    }
}

fn process_embed_request(
    engine: &mut AirlithEngine,
    req: EmbedRequest,
    metrics: &PrometheusMetrics,
) {
    let admitted = Instant::now();
    let queue_wait_ms = admitted.duration_since(req.submitted_at).as_secs_f64() * 1000.0;
    let eos_id = engine.cartridge.tokens.eos_ids.first().copied();
    let add_bos = engine.cartridge.tokens.add_bos;
    let bos_id = engine.cartridge.tokens.bos_id;
    let bidir = engine.cartridge.bidirectional;

    let mut embeddings = Vec::with_capacity(req.inputs.len());
    let mut total_tokens = 0usize;
    for text in &req.inputs {
        let ids = engine
            .tokenizer
            .encode_for_embedding(text, add_bos, bos_id, eos_id, bidir);
        total_tokens += ids.len();
        match engine.compute_embedding_for_tokens(&ids, req.dimensions) {
            Ok(vec_f32) => embeddings.push(vec_f32),
            Err(e) => {
                metrics.requests_err.fetch_add(1, Ordering::Relaxed);
                let _ = req.resp_tx.send(Err(e));
                return;
            }
        }
    }
    let compute_ms = admitted.elapsed().as_secs_f64() * 1000.0;
    metrics.requests_ok.fetch_add(1, Ordering::Relaxed);
    metrics
        .prompt_tokens_total
        .fetch_add(total_tokens as u64, Ordering::Relaxed);
    let _ = req.resp_tx.send(Ok(EmbedResponseData {
        embeddings,
        prompt_tokens: total_tokens,
        queue_wait_ms,
        compute_ms,
    }));
}

fn run_scheduler_loop(
    engine: AirlithEngine,
    cache_dir: PathBuf,
    base_opts: LoadOptions,
    rx: mpsc::Receiver<SchedulerCmd>,
    info_shared: Arc<RwLock<Arc<EngineStaticInfo>>>,
    metrics: Arc<PrometheusMetrics>,
    swapping: Arc<AtomicBool>,
) {
    let mut engine_opt = Some(engine);
    let make_alloc = |eng: &AirlithEngine| {
        let pin_cap = ((eng.total_kv_blocks as f32) * eng.max_pinned_kv_ratio).round() as usize;
        RadixBlockAllocator::with_pin_budget(eng.total_kv_blocks, eng.prefix_cache_enabled, pin_cap)
    };

    let mut kv_alloc = make_alloc(engine_opt.as_ref().unwrap());
    let mut max_b = engine_opt.as_ref().unwrap().max_batch_size;
    let mut max_blks = engine_opt.as_ref().unwrap().max_blocks_per_seq;
    let mut vocab_size = engine_opt.as_ref().unwrap().cartridge.dims.vocab_size;
    let mut host_bt = vec![0u32; max_b * max_blks];
    let mut bt_dirty = false;
    let mut free_slots: Vec<usize> = (0..max_b).rev().collect();
    let mut waiting: VecDeque<InferRequest> = VecDeque::new();
    let mut pending_embeds: VecDeque<EmbedRequest> = VecDeque::new();
    let mut pending_swap: Option<HotSwapRequest> = None;
    let mut active: Vec<ActiveSeq> = Vec::with_capacity(max_b);
    let mut consec_prefill_chunks = 0usize;
    let mut logits_raw_buf: Vec<u8> = Vec::new();

    loop {
        if active.is_empty() && waiting.is_empty() && pending_embeds.is_empty() && pending_swap.is_none() {
            metrics.active_requests.store(0, Ordering::Relaxed);
            metrics.queued_requests.store(0, Ordering::Relaxed);
            let kvs = kv_alloc.stats();
            metrics.kv_blocks_active.store(kvs.active_blocks, Ordering::Relaxed);
            metrics.kv_blocks_cached.store(kvs.cached_blocks, Ordering::Relaxed);
            metrics.kv_blocks_pinned.store(kvs.pinned_blocks, Ordering::Relaxed);
            metrics.kv_shared_refs.store(kvs.shared_refs, Ordering::Relaxed);
            match rx.recv() {
                Ok(cmd) => match cmd {
                    SchedulerCmd::Infer(r) => waiting.push_back(r),
                    SchedulerCmd::Embed(r) => pending_embeds.push_back(r),
                    SchedulerCmd::HotSwap(hs) => {
                        swapping.store(true, Ordering::Relaxed);
                        pending_swap = Some(hs);
                    }
                    SchedulerCmd::UnpinPrefix { key, resp_tx } => {
                        let n = kv_alloc.unpin_key(&key);
                        let _ = resp_tx.send(n);
                    }
                },
                Err(_) => break,
            }
        }
        while let Ok(cmd) = rx.try_recv() {
            match cmd {
                SchedulerCmd::Infer(r) => waiting.push_back(r),
                SchedulerCmd::Embed(r) => pending_embeds.push_back(r),
                SchedulerCmd::HotSwap(hs) => {
                    swapping.store(true, Ordering::Relaxed);
                    if let Some(old) = pending_swap.replace(hs) {
                        let _ = old.resp_tx.send(Err("Superseded by newer hot-swap request".into()));
                    }
                }
                SchedulerCmd::UnpinPrefix { key, resp_tx } => {
                    let n = kv_alloc.unpin_key(&key);
                    let _ = resp_tx.send(n);
                }
            }
        }

        // Execute hot-swap ONLY after all active requests finish draining!
        if active.is_empty() {
            if let Some(hs) = pending_swap.take() {
                // Reject any queued inference requests cleanly before dropping old model
                while let Some(w) = waiting.pop_front() {
                    let _ = w.resp_tx.send(StreamEvent::Error(
                        "Server hot-swapping model; please retry".into(),
                    ));
                }
                while let Some(em) = pending_embeds.pop_front() {
                    let _ = em.resp_tx.send(Err("Server hot-swapping model; please retry".into()));
                }

                let prev_path = engine_opt.as_ref().map(|e| e.model_path.clone());
                let prev_opts = base_opts.clone();
                // Drop old engine FIRST to reclaim 100% of GPU VRAM before allocating the new model!
                let old_served = engine_opt.as_ref().map(|e| e.served_name.clone()).unwrap_or_default();
                drop(engine_opt.take());
                eprintln!(
                    "[airlith-hotswap] Released previous model `{old_served}`; loading `{}` as `{}`...",
                    hs.model_path.display(),
                    hs.served_name
                );

                let mut new_opts = base_opts.clone();
                new_opts.served_name = hs.served_name.clone();
                if let Some(q) = hs.quant_mode {
                    new_opts.quant_mode = q;
                }
                if let Some(msl) = hs.max_seq_len {
                    new_opts.max_seq_len = msl;
                }
                if let Some(mbs) = hs.max_batch_size {
                    new_opts.max_batch_size = mbs;
                }

                match AirlithEngine::load(&hs.model_path, &cache_dir, &new_opts)
                    .and_then(|eng| {
                        eng.backend.bind_thread()?;
                        Ok(eng)
                    }) {
                    Ok(new_eng) => {
                        let new_info = new_eng.static_info();
                        kv_alloc = make_alloc(&new_eng);
                        max_b = new_eng.max_batch_size;
                        max_blks = new_eng.max_blocks_per_seq;
                        vocab_size = new_eng.cartridge.dims.vocab_size;
                        host_bt = vec![0u32; max_b * max_blks];
                        bt_dirty = false;
                        free_slots = (0..max_b).rev().collect();
                        metrics
                            .kv_blocks_total
                            .store(new_eng.total_kv_blocks, Ordering::Relaxed);
                        let (vu, vt) = new_eng.backend.memory_info();
                        metrics.vram_used_bytes.store(vu, Ordering::Relaxed);
                        metrics.vram_total_bytes.store(vt, Ordering::Relaxed);
                        *info_shared.write().unwrap() = Arc::new(new_info.clone());
                        engine_opt = Some(new_eng);
                        swapping.store(false, Ordering::Relaxed);
                        eprintln!("[airlith-hotswap] Hot-swap complete -> serving `{}`", new_info.served_name);
                        let _ = hs.resp_tx.send(Ok(new_info));
                    }
                    Err(load_err) => {
                        eprintln!("[airlith-hotswap] ERROR loading new model: {load_err}; attempting rollback...");
                        if let Some(ref pp) = prev_path {
                            let mut rb_opts = prev_opts;
                            rb_opts.served_name = old_served;
                            if let Ok(rb_eng) = AirlithEngine::load(pp, &cache_dir, &rb_opts) {
                                let _ = rb_eng.backend.bind_thread();
                                kv_alloc = make_alloc(&rb_eng);
                                max_b = rb_eng.max_batch_size;
                                max_blks = rb_eng.max_blocks_per_seq;
                                vocab_size = rb_eng.cartridge.dims.vocab_size;
                                host_bt = vec![0u32; max_b * max_blks];
                                free_slots = (0..max_b).rev().collect();
                                let (vu, vt) = rb_eng.backend.memory_info();
                                metrics.vram_used_bytes.store(vu, Ordering::Relaxed);
                                metrics.vram_total_bytes.store(vt, Ordering::Relaxed);
                                *info_shared.write().unwrap() = Arc::new(rb_eng.static_info());
                                engine_opt = Some(rb_eng);
                            }
                        }
                        swapping.store(false, Ordering::Relaxed);
                        let _ = hs.resp_tx.send(Err(load_err));
                    }
                }
                continue;
            }
        }

        let Some(ref mut engine) = engine_opt else {
            continue;
        };

        // Process pending embedding requests when no causal batch is mid-flight
        if active.is_empty() && !pending_embeds.is_empty() {
            while let Some(em) = pending_embeds.pop_front() {
                process_embed_request(engine, em, &metrics);
            }
            continue;
        }

        // Pause new admissions if a hot-swap is pending so active requests drain cleanly!
        if pending_swap.is_none() {
            while !waiting.is_empty() && !free_slots.is_empty() {
                let slot_id = free_slots.pop().unwrap();
                let req = waiting.pop_front().unwrap();
                match try_admit_request(engine, req, slot_id, &mut kv_alloc, &mut host_bt, &mut bt_dirty, &metrics) {
                    Ok(seq) => active.push(seq),
                    Err((Some(deferred_req), _reason)) => {
                        free_slots.push(slot_id);
                        waiting.push_front(deferred_req);
                        break;
                    }
                    Err((None, e)) => {
                        free_slots.push(slot_id);
                        eprintln!("[airlith-sched] Request rejected: {e}");
                    }
                }
            }
        }

        metrics.active_requests.store(active.len(), Ordering::Relaxed);
        metrics.queued_requests.store(waiting.len(), Ordering::Relaxed);
        if active.is_empty() {
            continue;
        }

        let non_final_seqs: Vec<usize> = active
            .iter()
            .enumerate()
            .filter_map(|(i, s)| (s.non_final_prefill_avail() > 0).then_some(i))
            .collect();
        let ready_head_seqs: Vec<usize> = active
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.is_ready_for_head().then_some(i))
            .collect();

        let do_prefill_chunk =
            !non_final_seqs.is_empty() && (ready_head_seqs.is_empty() || consec_prefill_chunks < 2);

        let mut metas: Vec<BatchTokenMeta> = Vec::with_capacity(max_b);
        let mut touched_seqs: Vec<usize> = Vec::new();
        let mut head_seq_indices: Vec<usize> = Vec::new();
        let head_src_row: u32;
        let head_count: u32;

        if do_prefill_chunk {
            consec_prefill_chunks += 1;
            if non_final_seqs.len() == 1 && ready_head_seqs.is_empty() {
                let si = non_final_seqs[0];
                let rem = match &active[si].phase {
                    SeqPhase::Prefill { pending, offset } => pending.len() - *offset,
                    _ => 0,
                };
                if rem <= max_b {
                    let seq = &mut active[si];
                    let mut pushed = 0usize;
                    let tokens_to_push: Vec<u32> = match &seq.phase {
                        SeqPhase::Prefill { pending, offset } => pending[*offset..].to_vec(),
                        _ => Vec::new(),
                    };
                    for tok in tokens_to_push {
                        if !ensure_block_for_pos(seq, seq.pos, &mut kv_alloc, &mut host_bt, max_blks, &mut bt_dirty) {
                            break;
                        }
                        metas.push(BatchTokenMeta {
                            token_id: tok,
                            pos: seq.pos as u32,
                            seq_len: (seq.pos + 1) as u32,
                            slot_id: seq.slot_id as u32,
                        });
                        seq.tokens.push(tok);
                        seq.pos += 1;
                        pushed += 1;
                    }
                    if let SeqPhase::Prefill { offset, .. } = &mut seq.phase {
                        *offset += pushed;
                    }
                    touched_seqs.push(si);
                    if pushed == rem && !metas.is_empty() {
                        head_src_row = (metas.len() - 1) as u32;
                        head_count = 1;
                        head_seq_indices.push(si);
                    } else {
                        head_src_row = 0;
                        head_count = 0;
                    }
                } else {
                    let seq = &mut active[si];
                    let take = max_b.min(seq.non_final_prefill_avail());
                    let mut pushed = 0usize;
                    let tokens_to_push: Vec<u32> = match &seq.phase {
                        SeqPhase::Prefill { pending, offset } => pending[*offset..*offset + take].to_vec(),
                        _ => Vec::new(),
                    };
                    for tok in tokens_to_push {
                        if !ensure_block_for_pos(seq, seq.pos, &mut kv_alloc, &mut host_bt, max_blks, &mut bt_dirty) {
                            break;
                        }
                        metas.push(BatchTokenMeta {
                            token_id: tok,
                            pos: seq.pos as u32,
                            seq_len: (seq.pos + 1) as u32,
                            slot_id: seq.slot_id as u32,
                        });
                        seq.tokens.push(tok);
                        seq.pos += 1;
                        pushed += 1;
                    }
                    if let SeqPhase::Prefill { offset, .. } = &mut seq.phase {
                        *offset += pushed;
                    }
                    touched_seqs.push(si);
                    head_src_row = 0;
                    head_count = 0;
                }
            } else {
                for &si in &non_final_seqs {
                    if metas.len() >= max_b {
                        break;
                    }
                    let seq = &mut active[si];
                    let take = (max_b - metas.len()).min(seq.non_final_prefill_avail());
                    let tokens_to_push: Vec<u32> = match &seq.phase {
                        SeqPhase::Prefill { pending, offset } => pending[*offset..*offset + take].to_vec(),
                        _ => Vec::new(),
                    };
                    let mut pushed = 0usize;
                    for tok in tokens_to_push {
                        if !ensure_block_for_pos(seq, seq.pos, &mut kv_alloc, &mut host_bt, max_blks, &mut bt_dirty) {
                            break;
                        }
                        metas.push(BatchTokenMeta {
                            token_id: tok,
                            pos: seq.pos as u32,
                            seq_len: (seq.pos + 1) as u32,
                            slot_id: seq.slot_id as u32,
                        });
                        seq.tokens.push(tok);
                        seq.pos += 1;
                        pushed += 1;
                    }
                    if let SeqPhase::Prefill { offset, .. } = &mut seq.phase {
                        *offset += pushed;
                    }
                    if pushed > 0 {
                        touched_seqs.push(si);
                    }
                }
                head_src_row = 0;
                head_count = 0;
            }
        } else {
            consec_prefill_chunks = 0;
            for &si in &ready_head_seqs {
                let seq = &mut active[si];
                if !ensure_block_for_pos(seq, seq.pos, &mut kv_alloc, &mut host_bt, max_blks, &mut bt_dirty) {
                    continue;
                }
                let tok = match &mut seq.phase {
                    SeqPhase::Decode { next_input_token } => *next_input_token,
                    SeqPhase::Prefill { pending, offset } => {
                        let t = pending[*offset];
                        *offset += 1;
                        t
                    }
                };
                metas.push(BatchTokenMeta {
                    token_id: tok,
                    pos: seq.pos as u32,
                    seq_len: (seq.pos + 1) as u32,
                    slot_id: seq.slot_id as u32,
                });
                seq.tokens.push(tok);
                seq.pos += 1;
                touched_seqs.push(si);
                head_seq_indices.push(si);
            }
            head_src_row = 0;
            head_count = metas.len() as u32;
        }

        if metas.is_empty() {
            continue;
        }

        if bt_dirty {
            let bt_bytes = unsafe {
                std::slice::from_raw_parts(host_bt.as_ptr() as *const u8, host_bt.len() * 4)
            };
            if let Err(e) = engine.backend.copy_htod(engine.block_table_buf, bt_bytes) {
                eprintln!("[airlith-sched] block_table upload error: {e}");
            }
            bt_dirty = false;
        }

        let b_len = metas.len();
        metrics.total_batches.fetch_add(1, Ordering::Relaxed);
        metrics
            .max_observed_batch
            .fetch_max(b_len, Ordering::Relaxed);

        let step_res = engine
            .upload_host_embeds(&metas)
            .and_then(|()| engine.backend.run_batch(&metas, head_src_row, head_count));

        match step_res {
            Ok(preds) => {
                for &si in &touched_seqs {
                    seal_completed_blocks(&mut active[si], &mut kv_alloc, &mut host_bt, max_blks, &mut bt_dirty);
                }

                let any_host_sample = head_count > 0
                    && head_seq_indices.iter().any(|&si| active[si].needs_host_sample());
                let host_logits: Option<Vec<f32>> = if any_host_sample {
                    if let Some(lbuf) = engine.logits_buf {
                        let bytes_needed = (head_count as usize) * vocab_size * 4;
                        logits_raw_buf.resize(bytes_needed, 0);
                        match engine.backend.copy_dtoh(&mut logits_raw_buf, lbuf) {
                            Ok(()) => Some(
                                logits_raw_buf
                                    .chunks_exact(4)
                                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                    .collect(),
                            ),
                            Err(e) => {
                                eprintln!("[airlith-sched] logits D2H failed: {e}");
                                None
                            }
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };

                let stop_ids: Vec<u32> = if !engine.cartridge.tokens.stop_ids.is_empty() {
                    engine.cartridge.tokens.stop_ids.clone()
                } else {
                    engine.cartridge.tokens.eos_ids.clone()
                };

                for (i, &si) in head_seq_indices.iter().enumerate() {
                    let next_tok = if active[si].needs_host_sample() {
                        if let Some(ref all_logits) = host_logits {
                            let row = &all_logits[i * vocab_size..(i + 1) * vocab_size];
                            let seq = &mut active[si];
                            sample_next_token(
                                row,
                                &mut seq.sampling,
                                &seq.generated_tokens,
                                seq.constraint.as_ref(),
                                &stop_ids,
                                &engine.tokenizer,
                            )
                        } else {
                            preds.get(i).copied().unwrap_or(0)
                        }
                    } else {
                        preds.get(i).copied().unwrap_or(0)
                    };
                    handle_predicted_token(engine, &mut active[si], next_tok, &metrics);
                }
            }
            Err(e) => {
                eprintln!("[airlith-sched] run_batch error: {e}");
                for seq in &mut active {
                    metrics.requests_err.fetch_add(1, Ordering::Relaxed);
                    let _ = seq.resp_tx.send(StreamEvent::Error(e.clone()));
                    seq.finished = true;
                }
            }
        }

        let mut i = 0;
        while i < active.len() {
            if active[i].finished {
                let seq = active.swap_remove(i);
                kv_alloc.release_blocks(&seq.blocks);
                free_slots.push(seq.slot_id);
            } else {
                i += 1;
            }
        }

        let kvs = kv_alloc.stats();
        metrics.kv_blocks_active.store(kvs.active_blocks, Ordering::Relaxed);
        metrics.kv_blocks_cached.store(kvs.cached_blocks, Ordering::Relaxed);
        metrics.kv_blocks_pinned.store(kvs.pinned_blocks, Ordering::Relaxed);
        metrics.kv_shared_refs.store(kvs.shared_refs, Ordering::Relaxed);
    }
}
