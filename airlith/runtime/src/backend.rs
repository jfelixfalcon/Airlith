//! Clean hardware-agnostic execution backend abstraction for Airlith v0.7.0.
//!
//! Universal Model Architecture & Hardware Support:
//!   - NVIDIA CUDA PTX 8.0, AMD/Intel Vulkan SPIR-V 1.3, and Pure-Rust SIMD CPU (AVX-512 / AVX2 / NEON)
//!   - Supports BF16 + On-the-Fly/Pre-Quantized Group-32 INT4 (`Q4_G32`) weights
//!   - Continuous multi-request batching (`B = 1..max_batch_size`) + chunked prefill GEMM
//!   - Causal LLMs (Llama, Qwen2/3, Mistral/Mixtral, Phi-3/4, DeepSeek, Gemma 2/3/4 PLE + MoE)
//!     AND Embedding / Bidirectional Encoder models (Qwen3-Embedding, EmbeddingGemma, Nomic, BGE/BERT)

pub const MAX_BATCH_SIZE: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantMode {
    Bf16,
    Int4,
}

impl QuantMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            QuantMode::Bf16 => "bf16",
            QuantMode::Int4 => "q4_g32",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ActKind {
    SiLU = 0,
    GeLUTanh = 1,
}

impl ActKind {
    pub fn from_str(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "gelu" | "gelu_tanh" | "gelu_pytorch_tanh" | "geglu" => ActKind::GeLUTanh,
            _ => ActKind::SiLU,
        }
    }
}

#[derive(Debug, Clone)]
pub struct BackendInfo {
    pub vendor: String,       // "nvidia" | "amd" | "intel" | "vulkan" | "cpu"
    pub backend_kind: String, // "cuda-ptx" | "vulkan-spirv" | "cpu-simd"
    pub device_name: String,
    pub arch_tag: String,     // e.g. "sm89", "amd-744c", "x86_64-avx2", "aarch64-neon"
    pub driver_info: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GemvConfig {
    pub id: usize,
    pub name: &'static str,
    pub param_a: u32,        // CUDA: warps_per_block | Vulkan: groups_per_wg | CPU: threads
    pub param_b: u32,        // CUDA: 32              | Vulkan: threads_per_group
    pub vec_width: u32,      // BF16: 1, 2, 4, 8      | Q4: 8 (u32) or 32 (v4.u32)
    pub rows_per_group: u32, // 1, 2, or 4
    pub use_subgroup: bool,
    pub is_q4: bool,
}

impl GemvConfig {
    pub fn rows_per_wg(&self) -> u32 {
        self.param_a * self.rows_per_group
    }
}

pub type GpuBuf = usize;

/// Weight handle for linear projections (either raw BF16 or Group-32 INT4 `qs` + `scales`).
#[derive(Debug, Clone, Copy)]
pub enum WeightRef {
    Bf16(GpuBuf),
    Q4 { qs: GpuBuf, scales: GpuBuf },
}

/// Per-token runtime metadata uploaded to backend before each batched step.
/// Layout matches GPU `[u32; 4]` per token: `[token_id, pos, seq_len, slot_id]`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct BatchTokenMeta {
    pub token_id: u32,
    pub pos: u32,
    pub seq_len: u32,
    pub slot_id: u32,
}

/// Pre-resolved universal execution operations (zero HashMap lookups on the hot path).
#[derive(Debug, Clone)]
pub enum CompiledOp {
    EmbedLookup {
        out: GpuBuf,
        weight: GpuBuf,
        dim: u32,
        scale: f32,
    },
    PosEmbedAdd {
        inout: GpuBuf,
        pos_weight: GpuBuf,
        type_weight: Option<GpuBuf>,
        dim: u32,
    },
    FusedRMSNorm {
        out: GpuBuf,
        input: GpuBuf,
        weight: Option<GpuBuf>,
        n: u32,
        eps: f32,
        weight_offset: f32,
        num_heads: u32,
    },
    LayerNorm {
        out: GpuBuf,
        input: GpuBuf,
        weight: GpuBuf,
        bias: Option<GpuBuf>,
        n: u32,
        eps: f32,
    },
    TileGEMM {
        out: GpuBuf,
        input: GpuBuf,
        weight: WeightRef,
        bias: Option<GpuBuf>,
        out_dim: u32,
        in_dim: u32,
    },
    RoPE {
        inout: GpuBuf,
        num_heads: u32,
        head_dim: u32,
        neg_log2_theta: f32,
        rotary_pairs: u32,
        freq_dim: u32,
        inv_rope_factor: f32,
    },
    KVCacheWritePaged {
        k_pool: GpuBuf,
        v_pool: GpuBuf,
        k: GpuBuf,
        v: GpuBuf,
        block_table: GpuBuf,
        block_size: u32,
        max_blocks_per_seq: u32,
        kv_dim: u32,
    },
    PagedAttn {
        out: GpuBuf,
        q: GpuBuf,
        k_pool: GpuBuf,
        v_pool: GpuBuf,
        block_table: GpuBuf,
        block_size: u32,
        max_blocks_per_seq: u32,
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        scale: f32,
        sliding_window: u32,
        logit_softcap: f32,
    },
    GatedAct {
        out: GpuBuf,
        gate: GpuBuf,
        up: GpuBuf,
        size: u32,
        act: ActKind,
    },
    ElemAct {
        inout: GpuBuf,
        size: u32,
        act: ActKind,
    },
    ResidualAdd {
        inout: GpuBuf,
        addend: GpuBuf,
        n: u32,
        alpha: f32,
        beta: f32,
    },
    ElemScale {
        inout: GpuBuf,
        weight: Option<GpuBuf>,
        scale: f32,
        n: u32,
    },
    CopySlice {
        out: GpuBuf,
        src: GpuBuf,
        src_stride: u32,
        src_offset: u32,
        size: u32,
    },
    LogitSoftcap {
        inout: GpuBuf,
        cap: f32,
        n: u32,
    },
    FusedResidualRMSNorm {
        inout_x: GpuBuf,
        addend: GpuBuf,
        out_norm: GpuBuf,
        weight: GpuBuf,
        n: u32,
        eps: f32,
        weight_offset: f32,
    },
    FusedGateUpAct {
        out: GpuBuf,
        input: GpuBuf,
        w_gate: WeightRef,
        w_up: WeightRef,
        out_dim: u32,
        in_dim: u32,
        act: ActKind,
    },
    MoERouter {
        scores: GpuBuf,
        topk_ids: GpuBuf,
        topk_weights: GpuBuf,
        per_expert_scale: Option<GpuBuf>,
        num_experts: u32,
        top_k: u32,
        norm_topk: bool,
    },
    MoEExperts {
        out: GpuBuf,
        input: GpuBuf,
        topk_ids: GpuBuf,
        topk_weights: GpuBuf,
        gate_up_weight: WeightRef,
        down_weight: WeightRef,
        act_scratch: GpuBuf,
        #[allow(dead_code)]
        num_experts: u32,
        top_k: u32,
        hidden_size: u32,
        moe_intermediate: u32,
        act: ActKind,
    },
    Argmax {
        out_idx: GpuBuf,
        logits: GpuBuf,
        n: u32,
    },
}

pub trait GpuBackend: Send + Sync {
    fn info(&self) -> &BackendInfo;
    fn bind_thread(&self) -> Result<(), String>;

    /// Returns `(used_bytes, total_bytes)` for device VRAM (or host RAM on CPU backend).
    fn memory_info(&self) -> (u64, u64);

    fn alloc(&mut self, bytes: usize) -> Result<GpuBuf, String>;
    fn copy_htod(&self, dst: GpuBuf, src: &[u8]) -> Result<(), String>;
    fn copy_dtoh(&self, dst: &mut [u8], src: GpuBuf) -> Result<(), String>;

    fn synthesize_and_compile(&mut self, head_dims: &[u32]) -> Result<(Vec<u8>, &'static str, f64), String>;

    fn gemv_candidates(&self, quant: QuantMode) -> Vec<GemvConfig>;
    fn set_active_gemv(&mut self, wide_cfg: GemvConfig, narrow_cfg: GemvConfig) -> Result<(), String>;

    fn run_and_time_gemv(
        &self,
        cfg: GemvConfig,
        out: GpuBuf,
        x: GpuBuf,
        w: WeightRef,
        bias: Option<GpuBuf>,
        out_dim: u32,
        in_dim: u32,
        iters: usize,
    ) -> Result<f32, String>;

    fn compile_execution_plan(
        &mut self,
        layer_ops: &[CompiledOp],
        head_ops: &[CompiledOp],
        argmax_buf: GpuBuf,
    ) -> Result<String, String>;

    fn run_batch(
        &mut self,
        meta: &[BatchTokenMeta],
        head_src_row: u32,
        head_count: u32,
    ) -> Result<Vec<u32>, String>;

    /// Executes an arbitrary slice of `CompiledOp`s for the given batch tokens (used by
    /// bidirectional encoder layers and custom embedding heads).
    fn run_ops_slice(&mut self, ops: &[CompiledOp], meta: &[BatchTokenMeta]) -> Result<(), String>;
}
