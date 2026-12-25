//! GpuBackend adapter wrapping our Zero-SDK NVIDIA Driver-Direct PTX engine (v0.5.0)
//! Universal Model Architecture Support: Llama, Qwen2/3, Mistral/Mixtral, Phi-3/4, DeepSeek,
//! Gemma 2/3/4 (E2B/E4B PLE, 26B-A4B MoE, 31B Dense) with Q4_G32 INT4 + Continuous Batching + CUDA Graphs!

use crate::backend::{
    BackendInfo, BatchTokenMeta, CompiledOp, GemvConfig, GpuBackend, GpuBuf, QuantMode, WeightRef,
    MAX_BATCH_SIZE,
};
use crate::cuda_driver::{CUdeviceptr, CUfunction, CUgraphExec, CUmodule, CudaDriver};
use crate::ptx_emitter::{cuda_gemv_candidates, emit_core_ptx_module};
use std::collections::HashMap;
use std::ffi::c_void;
use std::time::Instant;

const ARGMAX_PARTS: u32 = 64;
const MAX_CACHED_GRAPHS: usize = 64;

struct CudaKernels {
    module: CUmodule,
    embed: CUfunction,
    pos_embed_add: CUfunction,
    rmsnorm: CUfunction,
    layernorm: CUfunction,
    rope: CUfunction,
    kv_write: CUfunction,
    paged_attn: HashMap<u32, CUfunction>,
    gated_act: CUfunction,
    elem_act: CUfunction,
    residual_add: CUfunction,
    elem_scale: CUfunction,
    copy_slice: CUfunction,
    logit_softcap: CUfunction,
    fused_res_rmsnorm: CUfunction,
    fused_gus_q4_bt1: CUfunction,
    fused_gus_q4_bt4: CUfunction,
    fused_gus_bf16_bt1: CUfunction,
    fused_gus_bf16_bt4: CUfunction,
    gemm_q4_bt4: CUfunction,
    gemm_q4_bt8: CUfunction,
    gemm_bf16_bt4: CUfunction,
    gemm_bf16_bt8: CUfunction,
    moe_router: CUfunction,
    moe_gu_q4: CUfunction,
    moe_down_q4: CUfunction,
    moe_gu_bf16: CUfunction,
    moe_down_bf16: CUfunction,
    argmax_stage1: CUfunction,
    argmax_stage2: CUfunction,
    bf16_gemv: Vec<(GemvConfig, CUfunction)>,
    q4_gemv: Vec<(GemvConfig, CUfunction)>,
}

unsafe impl Send for CudaKernels {}
unsafe impl Sync for CudaKernels {}

struct GraphHandle(CUgraphExec);
unsafe impl Send for GraphHandle {}
unsafe impl Sync for GraphHandle {}

pub struct CudaPtxBackend {
    driver: CudaDriver,
    info: BackendInfo,
    allocated_bytes: usize,
    ptrs: Vec<CUdeviceptr>,
    kernels: Option<CudaKernels>,
    wide_gemv: Option<GemvConfig>,
    narrow_gemv: Option<GemvConfig>,
    meta_ptr: CUdeviceptr,
    argmax_vals_ptr: CUdeviceptr,
    argmax_idxs_ptr: CUdeviceptr,
    argmax_out_ptr: CUdeviceptr,
    layer_ops: Vec<CompiledOp>,
    head_ops: Vec<CompiledOp>,
    graph_cache: HashMap<(u32, u32, u32), GraphHandle>,
}

impl CudaPtxBackend {
    pub fn init(ordinal: i32) -> Result<Self, String> {
        let driver = CudaDriver::init(ordinal)?;
        let arch_tag = format!("sm{}{}", driver.info.cc_major, driver.info.cc_minor);
        let info = BackendInfo {
            vendor: "nvidia".to_string(),
            backend_kind: "cuda-ptx".to_string(),
            device_name: driver.info.name.clone(),
            arch_tag,
            driver_info: format!("cuda-drv{}", driver.info.driver_version),
        };
        let meta_ptr = driver.alloc(MAX_BATCH_SIZE * 16)?;
        let argmax_vals_ptr = driver.alloc(MAX_BATCH_SIZE * (ARGMAX_PARTS as usize) * 4)?;
        let argmax_idxs_ptr = driver.alloc(MAX_BATCH_SIZE * (ARGMAX_PARTS as usize) * 4)?;
        Ok(Self {
            driver,
            info,
            allocated_bytes: 0,
            ptrs: Vec::new(),
            kernels: None,
            wide_gemv: None,
            narrow_gemv: None,
            meta_ptr,
            argmax_vals_ptr,
            argmax_idxs_ptr,
            argmax_out_ptr: 0,
            layer_ops: Vec::new(),
            head_ops: Vec::new(),
            graph_cache: HashMap::new(),
        })
    }

    fn launch_gemv_b1(
        &self,
        cfg: GemvConfig,
        out: GpuBuf,
        x: GpuBuf,
        w: WeightRef,
        bias: Option<GpuBuf>,
        out_dim: u32,
        in_dim: u32,
    ) -> Result<(), String> {
        let k = self.kernels.as_ref().ok_or("Kernels not loaded")?;
        let mut p_out = self.ptrs[out];
        let mut p_in = self.ptrs[x];
        let mut p_bias = bias.map(|b| self.ptrs[b]).unwrap_or(0);
        let mut p_od = out_dim;
        let mut p_id = in_dim;
        let rpw = cfg.rows_per_wg();
        let grid_x = (out_dim + rpw - 1) / rpw;

        match w {
            WeightRef::Bf16(wb) => {
                let (_, func) = k.bf16_gemv[cfg.id];
                let mut p_w = self.ptrs[wb];
                let mut args: [*mut c_void; 6] = [
                    &mut p_out as *mut _ as *mut c_void,
                    &mut p_in as *mut _ as *mut c_void,
                    &mut p_w as *mut _ as *mut c_void,
                    &mut p_bias as *mut _ as *mut c_void,
                    &mut p_od as *mut _ as *mut c_void,
                    &mut p_id as *mut _ as *mut c_void,
                ];
                self.driver
                    .launch(func, (grid_x, 1, 1), (cfg.param_a * 32, 1, 1), 0, &mut args)
            }
            WeightRef::Q4 { qs, scales } => {
                let (_, func) = k.q4_gemv[cfg.id];
                let mut p_qs = self.ptrs[qs];
                let mut p_sc = self.ptrs[scales];
                let mut args: [*mut c_void; 7] = [
                    &mut p_out as *mut _ as *mut c_void,
                    &mut p_in as *mut _ as *mut c_void,
                    &mut p_qs as *mut _ as *mut c_void,
                    &mut p_sc as *mut _ as *mut c_void,
                    &mut p_bias as *mut _ as *mut c_void,
                    &mut p_od as *mut _ as *mut c_void,
                    &mut p_id as *mut _ as *mut c_void,
                ];
                self.driver
                    .launch(func, (grid_x, 1, 1), (cfg.param_a * 32, 1, 1), 0, &mut args)
            }
        }
    }

    fn launch_op(&self, op: &CompiledOp, batch: u32, rms_src_row_off: u32) -> Result<(), String> {
        let k = self.kernels.as_ref().ok_or("CUDA kernels not loaded")?;
        match *op {
            CompiledOp::EmbedLookup { out, weight, dim, scale } => {
                let mut p_out = self.ptrs[out];
                let mut p_tab = self.ptrs[weight];
                let mut p_meta = self.meta_ptr;
                let mut p_d = dim;
                let mut p_sc = scale;
                let mut args: [*mut c_void; 5] = [
                    &mut p_out as *mut _ as *mut c_void,
                    &mut p_tab as *mut _ as *mut c_void,
                    &mut p_meta as *mut _ as *mut c_void,
                    &mut p_d as *mut _ as *mut c_void,
                    &mut p_sc as *mut _ as *mut c_void,
                ];
                self.driver
                    .launch(k.embed, ((dim + 255) / 256, batch, 1), (256, 1, 1), 0, &mut args)
            }
            CompiledOp::PosEmbedAdd { inout, pos_weight, type_weight, dim } => {
                let mut p_io = self.ptrs[inout];
                let mut p_pw = self.ptrs[pos_weight];
                let mut p_tw = type_weight.map(|w| self.ptrs[w]).unwrap_or(0);
                let mut p_meta = self.meta_ptr;
                let mut p_d = dim;
                let mut args: [*mut c_void; 5] = [
                    &mut p_io as *mut _ as *mut c_void,
                    &mut p_pw as *mut _ as *mut c_void,
                    &mut p_tw as *mut _ as *mut c_void,
                    &mut p_meta as *mut _ as *mut c_void,
                    &mut p_d as *mut _ as *mut c_void,
                ];
                self.driver
                    .launch(k.pos_embed_add, ((dim + 255) / 256, batch, 1), (256, 1, 1), 0, &mut args)
            }
            CompiledOp::FusedRMSNorm { out, input, weight, n, eps, weight_offset, num_heads } => {
                let mut p_out = self.ptrs[out];
                let mut p_in = self.ptrs[input];
                let mut p_w = weight.map(|w| self.ptrs[w]).unwrap_or(0);
                let mut p_n = n;
                let mut p_eps = eps;
                let mut p_off = rms_src_row_off * num_heads;
                let mut p_woff = weight_offset;
                let mut args: [*mut c_void; 7] = [
                    &mut p_out as *mut _ as *mut c_void,
                    &mut p_in as *mut _ as *mut c_void,
                    &mut p_w as *mut _ as *mut c_void,
                    &mut p_n as *mut _ as *mut c_void,
                    &mut p_eps as *mut _ as *mut c_void,
                    &mut p_off as *mut _ as *mut c_void,
                    &mut p_woff as *mut _ as *mut c_void,
                ];
                self.driver
                    .launch(k.rmsnorm, (batch * num_heads, 1, 1), (256, 1, 1), 0, &mut args)
            }
            CompiledOp::LayerNorm { out, input, weight, bias, n, eps } => {
                let mut p_out = self.ptrs[out];
                let mut p_in = self.ptrs[input];
                let mut p_w = self.ptrs[weight];
                let mut p_b = bias.map(|b| self.ptrs[b]).unwrap_or(0);
                let mut p_n = n;
                let mut p_eps = eps;
                let mut p_off = rms_src_row_off;
                let mut args: [*mut c_void; 7] = [
                    &mut p_out as *mut _ as *mut c_void,
                    &mut p_in as *mut _ as *mut c_void,
                    &mut p_w as *mut _ as *mut c_void,
                    &mut p_b as *mut _ as *mut c_void,
                    &mut p_n as *mut _ as *mut c_void,
                    &mut p_eps as *mut _ as *mut c_void,
                    &mut p_off as *mut _ as *mut c_void,
                ];
                self.driver
                    .launch(k.layernorm, (batch, 1, 1), (256, 1, 1), 0, &mut args)
            }
            CompiledOp::TileGEMM { out, input, weight, bias, out_dim, in_dim } => {
                if batch == 1 {
                    let chosen = if out_dim >= 2048 { self.wide_gemv } else { self.narrow_gemv };
                    let cfg = match weight {
                        WeightRef::Bf16(_) => chosen
                            .filter(|c| !c.is_q4 && (in_dim % c.vec_width) == 0)
                            .unwrap_or(k.bf16_gemv[0].0),
                        WeightRef::Q4 { .. } => chosen
                            .filter(|c| c.is_q4 && (in_dim % c.vec_width) == 0)
                            .unwrap_or(k.q4_gemv[0].0),
                    };
                    self.launch_gemv_b1(cfg, out, input, weight, bias, out_dim, in_dim)
                } else {
                    let bt: u32 = if batch <= 4 { 4 } else { 8 };
                    let grid_x = (out_dim + 3) / 4;
                    let grid_y = (batch + bt - 1) / bt;
                    let mut p_out = self.ptrs[out];
                    let mut p_in = self.ptrs[input];
                    let mut p_bias = bias.map(|b| self.ptrs[b]).unwrap_or(0);
                    let mut p_od = out_dim;
                    let mut p_id = in_dim;
                    let mut p_b = batch;
                    match weight {
                        WeightRef::Q4 { qs, scales } => {
                            let func = if bt == 4 { k.gemm_q4_bt4 } else { k.gemm_q4_bt8 };
                            let mut p_qs = self.ptrs[qs];
                            let mut p_sc = self.ptrs[scales];
                            let mut args: [*mut c_void; 8] = [
                                &mut p_out as *mut _ as *mut c_void,
                                &mut p_in as *mut _ as *mut c_void,
                                &mut p_qs as *mut _ as *mut c_void,
                                &mut p_sc as *mut _ as *mut c_void,
                                &mut p_bias as *mut _ as *mut c_void,
                                &mut p_od as *mut _ as *mut c_void,
                                &mut p_id as *mut _ as *mut c_void,
                                &mut p_b as *mut _ as *mut c_void,
                            ];
                            self.driver.launch(func, (grid_x, grid_y, 1), (128, 1, 1), 0, &mut args)
                        }
                        WeightRef::Bf16(wb) => {
                            let func = if bt == 4 { k.gemm_bf16_bt4 } else { k.gemm_bf16_bt8 };
                            let mut p_w = self.ptrs[wb];
                            let mut args: [*mut c_void; 7] = [
                                &mut p_out as *mut _ as *mut c_void,
                                &mut p_in as *mut _ as *mut c_void,
                                &mut p_w as *mut _ as *mut c_void,
                                &mut p_bias as *mut _ as *mut c_void,
                                &mut p_od as *mut _ as *mut c_void,
                                &mut p_id as *mut _ as *mut c_void,
                                &mut p_b as *mut _ as *mut c_void,
                            ];
                            self.driver.launch(func, (grid_x, grid_y, 1), (128, 1, 1), 0, &mut args)
                        }
                    }
                }
            }
            CompiledOp::RoPE {
                inout,
                num_heads,
                head_dim,
                neg_log2_theta,
                rotary_pairs,
                freq_dim,
                inv_rope_factor,
            } => {
                let mut p_vec = self.ptrs[inout];
                let mut p_nh = num_heads;
                let mut p_hd = head_dim;
                let mut p_meta = self.meta_ptr;
                let mut p_nlt = neg_log2_theta;
                let mut p_rp = rotary_pairs;
                let mut p_fd = freq_dim;
                let mut p_if = inv_rope_factor;
                let mut args: [*mut c_void; 8] = [
                    &mut p_vec as *mut _ as *mut c_void,
                    &mut p_nh as *mut _ as *mut c_void,
                    &mut p_hd as *mut _ as *mut c_void,
                    &mut p_meta as *mut _ as *mut c_void,
                    &mut p_nlt as *mut _ as *mut c_void,
                    &mut p_rp as *mut _ as *mut c_void,
                    &mut p_fd as *mut _ as *mut c_void,
                    &mut p_if as *mut _ as *mut c_void,
                ];
                self.driver
                    .launch(k.rope, (num_heads, batch, 1), (256, 1, 1), 0, &mut args)
            }
            CompiledOp::KVCacheWritePaged {
                k_pool,
                v_pool,
                k: k_in,
                v: v_in,
                block_table,
                block_size,
                max_blocks_per_seq,
                kv_dim,
            } => {
                let mut p_kp = self.ptrs[k_pool];
                let mut p_vp = self.ptrs[v_pool];
                let mut p_ki = self.ptrs[k_in];
                let mut p_vi = self.ptrs[v_in];
                let mut p_bt = self.ptrs[block_table];
                let mut p_meta = self.meta_ptr;
                let mut p_bs = block_size;
                let mut p_mb = max_blocks_per_seq;
                let mut p_kvd = kv_dim;
                let mut args: [*mut c_void; 9] = [
                    &mut p_kp as *mut _ as *mut c_void,
                    &mut p_vp as *mut _ as *mut c_void,
                    &mut p_ki as *mut _ as *mut c_void,
                    &mut p_vi as *mut _ as *mut c_void,
                    &mut p_bt as *mut _ as *mut c_void,
                    &mut p_meta as *mut _ as *mut c_void,
                    &mut p_bs as *mut _ as *mut c_void,
                    &mut p_mb as *mut _ as *mut c_void,
                    &mut p_kvd as *mut _ as *mut c_void,
                ];
                self.driver.launch(
                    k.kv_write,
                    ((kv_dim + 127) / 128, batch, 1),
                    (128, 1, 1),
                    0,
                    &mut args,
                )
            }
            CompiledOp::PagedAttn {
                out,
                q,
                k_pool,
                v_pool,
                block_table,
                block_size,
                max_blocks_per_seq,
                num_heads,
                num_kv_heads,
                head_dim,
                scale,
                sliding_window,
                logit_softcap,
            } => {
                let func = *k
                    .paged_attn
                    .get(&head_dim)
                    .ok_or_else(|| format!("No PagedAttn kernel for head_dim={head_dim}"))?;
                let hd_pow2 = head_dim.next_power_of_two().min(1024);
                let mut p_out = self.ptrs[out];
                let mut p_q = self.ptrs[q];
                let mut p_kp = self.ptrs[k_pool];
                let mut p_vp = self.ptrs[v_pool];
                let mut p_bt = self.ptrs[block_table];
                let mut p_meta = self.meta_ptr;
                let mut p_bs = block_size;
                let mut p_mb = max_blocks_per_seq;
                let mut p_nh = num_heads;
                let mut p_nkvh = num_kv_heads;
                let mut p_grp = num_heads / num_kv_heads;
                let mut p_scale = scale;
                let mut p_sw = sliding_window;
                let mut p_cap = logit_softcap;
                let mut args: [*mut c_void; 14] = [
                    &mut p_out as *mut _ as *mut c_void,
                    &mut p_q as *mut _ as *mut c_void,
                    &mut p_kp as *mut _ as *mut c_void,
                    &mut p_vp as *mut _ as *mut c_void,
                    &mut p_bt as *mut _ as *mut c_void,
                    &mut p_meta as *mut _ as *mut c_void,
                    &mut p_bs as *mut _ as *mut c_void,
                    &mut p_mb as *mut _ as *mut c_void,
                    &mut p_nh as *mut _ as *mut c_void,
                    &mut p_nkvh as *mut _ as *mut c_void,
                    &mut p_grp as *mut _ as *mut c_void,
                    &mut p_scale as *mut _ as *mut c_void,
                    &mut p_sw as *mut _ as *mut c_void,
                    &mut p_cap as *mut _ as *mut c_void,
                ];
                self.driver
                    .launch(func, (num_heads, batch, 1), (hd_pow2, 1, 1), 0, &mut args)
            }
            CompiledOp::GatedAct { out, gate, up, size, act } => {
                let mut p_out = self.ptrs[out];
                let mut p_g = self.ptrs[gate];
                let mut p_u = self.ptrs[up];
                let mut p_n = size;
                let mut p_a = act as u32;
                let mut args: [*mut c_void; 5] = [
                    &mut p_out as *mut _ as *mut c_void,
                    &mut p_g as *mut _ as *mut c_void,
                    &mut p_u as *mut _ as *mut c_void,
                    &mut p_n as *mut _ as *mut c_void,
                    &mut p_a as *mut _ as *mut c_void,
                ];
                self.driver
                    .launch(k.gated_act, ((size + 255) / 256, batch, 1), (256, 1, 1), 0, &mut args)
            }
            CompiledOp::ElemAct { inout, size, act } => {
                let mut p_io = self.ptrs[inout];
                let mut p_n = size;
                let mut p_a = act as u32;
                let mut args: [*mut c_void; 3] = [
                    &mut p_io as *mut _ as *mut c_void,
                    &mut p_n as *mut _ as *mut c_void,
                    &mut p_a as *mut _ as *mut c_void,
                ];
                self.driver
                    .launch(k.elem_act, ((size + 255) / 256, batch, 1), (256, 1, 1), 0, &mut args)
            }
            CompiledOp::ResidualAdd { inout, addend, n, alpha, beta } => {
                let mut p_io = self.ptrs[inout];
                let mut p_add = self.ptrs[addend];
                let mut p_n = n;
                let mut p_al = alpha;
                let mut p_be = beta;
                let mut args: [*mut c_void; 5] = [
                    &mut p_io as *mut _ as *mut c_void,
                    &mut p_add as *mut _ as *mut c_void,
                    &mut p_n as *mut _ as *mut c_void,
                    &mut p_al as *mut _ as *mut c_void,
                    &mut p_be as *mut _ as *mut c_void,
                ];
                self.driver
                    .launch(k.residual_add, ((n + 255) / 256, batch, 1), (256, 1, 1), 0, &mut args)
            }
            CompiledOp::ElemScale { inout, weight, scale, n } => {
                let mut p_io = self.ptrs[inout];
                let mut p_w = weight.map(|w| self.ptrs[w]).unwrap_or(0);
                let mut p_n = n;
                let mut p_sc = scale;
                let mut args: [*mut c_void; 4] = [
                    &mut p_io as *mut _ as *mut c_void,
                    &mut p_w as *mut _ as *mut c_void,
                    &mut p_n as *mut _ as *mut c_void,
                    &mut p_sc as *mut _ as *mut c_void,
                ];
                self.driver
                    .launch(k.elem_scale, ((n + 255) / 256, batch, 1), (256, 1, 1), 0, &mut args)
            }
            CompiledOp::CopySlice { out, src, src_stride, src_offset, size } => {
                let mut p_o = self.ptrs[out];
                let mut p_s = self.ptrs[src];
                let mut p_sz = size;
                let mut p_st = src_stride;
                let mut p_of = src_offset;
                let mut args: [*mut c_void; 5] = [
                    &mut p_o as *mut _ as *mut c_void,
                    &mut p_s as *mut _ as *mut c_void,
                    &mut p_sz as *mut _ as *mut c_void,
                    &mut p_st as *mut _ as *mut c_void,
                    &mut p_of as *mut _ as *mut c_void,
                ];
                self.driver
                    .launch(k.copy_slice, ((size + 255) / 256, batch, 1), (256, 1, 1), 0, &mut args)
            }
            CompiledOp::LogitSoftcap { inout, cap, n } => {
                let mut p_io = self.ptrs[inout];
                let mut p_n = n;
                let mut p_c = cap;
                let mut args: [*mut c_void; 3] = [
                    &mut p_io as *mut _ as *mut c_void,
                    &mut p_n as *mut _ as *mut c_void,
                    &mut p_c as *mut _ as *mut c_void,
                ];
                self.driver
                    .launch(k.logit_softcap, ((n + 255) / 256, batch, 1), (256, 1, 1), 0, &mut args)
            }
            CompiledOp::FusedResidualRMSNorm { inout_x, addend, out_norm, weight, n, eps, weight_offset } => {
                let mut p_x = self.ptrs[inout_x];
                let mut p_add = self.ptrs[addend];
                let mut p_out = self.ptrs[out_norm];
                let mut p_w = self.ptrs[weight];
                let mut p_n = n;
                let mut p_eps = eps;
                let mut p_wo = weight_offset;
                let mut args: [*mut c_void; 7] = [
                    &mut p_x as *mut _ as *mut c_void,
                    &mut p_add as *mut _ as *mut c_void,
                    &mut p_out as *mut _ as *mut c_void,
                    &mut p_w as *mut _ as *mut c_void,
                    &mut p_n as *mut _ as *mut c_void,
                    &mut p_eps as *mut _ as *mut c_void,
                    &mut p_wo as *mut _ as *mut c_void,
                ];
                self.driver
                    .launch(k.fused_res_rmsnorm, (batch, 1, 1), (256, 1, 1), 0, &mut args)
            }
            CompiledOp::FusedGateUpAct { out, input, w_gate, w_up, out_dim, in_dim, act } => {
                let bt: u32 = if batch == 1 { 1 } else { 4 };
                let grid_x = (out_dim + 3) / 4;
                let grid_y = (batch + bt - 1) / bt;
                let mut p_out = self.ptrs[out];
                let mut p_in = self.ptrs[input];
                let mut p_od = out_dim;
                let mut p_id = in_dim;
                let mut p_b = batch;
                let mut p_a = act as u32;
                match (w_gate, w_up) {
                    (
                        WeightRef::Q4 { qs: gqs, scales: gsc },
                        WeightRef::Q4 { qs: uqs, scales: usc },
                    ) => {
                        let func = if bt == 1 { k.fused_gus_q4_bt1 } else { k.fused_gus_q4_bt4 };
                        let mut p_gq = self.ptrs[gqs];
                        let mut p_gs = self.ptrs[gsc];
                        let mut p_uq = self.ptrs[uqs];
                        let mut p_us = self.ptrs[usc];
                        let mut args: [*mut c_void; 10] = [
                            &mut p_out as *mut _ as *mut c_void,
                            &mut p_in as *mut _ as *mut c_void,
                            &mut p_gq as *mut _ as *mut c_void,
                            &mut p_gs as *mut _ as *mut c_void,
                            &mut p_uq as *mut _ as *mut c_void,
                            &mut p_us as *mut _ as *mut c_void,
                            &mut p_od as *mut _ as *mut c_void,
                            &mut p_id as *mut _ as *mut c_void,
                            &mut p_b as *mut _ as *mut c_void,
                            &mut p_a as *mut _ as *mut c_void,
                        ];
                        self.driver.launch(func, (grid_x, grid_y, 1), (128, 1, 1), 0, &mut args)
                    }
                    (WeightRef::Bf16(wg), WeightRef::Bf16(wu)) => {
                        let func = if bt == 1 { k.fused_gus_bf16_bt1 } else { k.fused_gus_bf16_bt4 };
                        let mut p_wg = self.ptrs[wg];
                        let mut p_wu = self.ptrs[wu];
                        let mut args: [*mut c_void; 8] = [
                            &mut p_out as *mut _ as *mut c_void,
                            &mut p_in as *mut _ as *mut c_void,
                            &mut p_wg as *mut _ as *mut c_void,
                            &mut p_wu as *mut _ as *mut c_void,
                            &mut p_od as *mut _ as *mut c_void,
                            &mut p_id as *mut _ as *mut c_void,
                            &mut p_b as *mut _ as *mut c_void,
                            &mut p_a as *mut _ as *mut c_void,
                        ];
                        self.driver.launch(func, (grid_x, grid_y, 1), (128, 1, 1), 0, &mut args)
                    }
                    _ => Err("Mismatched weight quantization in FusedGateUpAct".into()),
                }
            }
            CompiledOp::MoERouter {
                scores,
                topk_ids,
                topk_weights,
                per_expert_scale,
                num_experts,
                top_k,
                norm_topk,
            } => {
                let mut p_ids = self.ptrs[topk_ids];
                let mut p_w = self.ptrs[topk_weights];
                let mut p_sc = self.ptrs[scores];
                let mut p_es = per_expert_scale.map(|e| self.ptrs[e]).unwrap_or(0);
                let mut p_ne = num_experts;
                let mut p_tk = top_k;
                let mut p_nt = if norm_topk { 1u32 } else { 0u32 };
                let mut args: [*mut c_void; 7] = [
                    &mut p_ids as *mut _ as *mut c_void,
                    &mut p_w as *mut _ as *mut c_void,
                    &mut p_sc as *mut _ as *mut c_void,
                    &mut p_es as *mut _ as *mut c_void,
                    &mut p_ne as *mut _ as *mut c_void,
                    &mut p_tk as *mut _ as *mut c_void,
                    &mut p_nt as *mut _ as *mut c_void,
                ];
                self.driver
                    .launch(k.moe_router, (batch, 1, 1), (256, 1, 1), 0, &mut args)
            }
            CompiledOp::MoEExperts {
                out,
                input,
                topk_ids,
                topk_weights,
                gate_up_weight,
                down_weight,
                act_scratch,
                num_experts: _,
                top_k,
                hidden_size,
                moe_intermediate,
                act,
            } => {
                let mut p_act_out = self.ptrs[act_scratch];
                let mut p_x = self.ptrs[input];
                let mut p_ids = self.ptrs[topk_ids];
                let mut p_w = self.ptrs[topk_weights];
                let mut p_m = moe_intermediate;
                let mut p_h = hidden_size;
                let mut p_tk = top_k;
                let mut p_a = act as u32;
                let mut p_out = self.ptrs[out];

                match gate_up_weight {
                    WeightRef::Q4 { qs, scales } => {
                        let mut p_qs = self.ptrs[qs];
                        let mut p_sc = self.ptrs[scales];
                        let mut args1: [*mut c_void; 9] = [
                            &mut p_act_out as *mut _ as *mut c_void,
                            &mut p_x as *mut _ as *mut c_void,
                            &mut p_qs as *mut _ as *mut c_void,
                            &mut p_sc as *mut _ as *mut c_void,
                            &mut p_ids as *mut _ as *mut c_void,
                            &mut p_m as *mut _ as *mut c_void,
                            &mut p_h as *mut _ as *mut c_void,
                            &mut p_tk as *mut _ as *mut c_void,
                            &mut p_a as *mut _ as *mut c_void,
                        ];
                        self.driver.launch(
                            k.moe_gu_q4,
                            ((moe_intermediate + 3) / 4, top_k, batch),
                            (128, 1, 1),
                            0,
                            &mut args1,
                        )?;
                    }
                    WeightRef::Bf16(wb) => {
                        let mut p_wb = self.ptrs[wb];
                        let mut args1: [*mut c_void; 8] = [
                            &mut p_act_out as *mut _ as *mut c_void,
                            &mut p_x as *mut _ as *mut c_void,
                            &mut p_wb as *mut _ as *mut c_void,
                            &mut p_ids as *mut _ as *mut c_void,
                            &mut p_m as *mut _ as *mut c_void,
                            &mut p_h as *mut _ as *mut c_void,
                            &mut p_tk as *mut _ as *mut c_void,
                            &mut p_a as *mut _ as *mut c_void,
                        ];
                        self.driver.launch(
                            k.moe_gu_bf16,
                            ((moe_intermediate + 3) / 4, top_k, batch),
                            (128, 1, 1),
                            0,
                            &mut args1,
                        )?;
                    }
                }

                match down_weight {
                    WeightRef::Q4 { qs, scales } => {
                        let mut p_qs = self.ptrs[qs];
                        let mut p_sc = self.ptrs[scales];
                        let mut args2: [*mut c_void; 9] = [
                            &mut p_out as *mut _ as *mut c_void,
                            &mut p_act_out as *mut _ as *mut c_void,
                            &mut p_qs as *mut _ as *mut c_void,
                            &mut p_sc as *mut _ as *mut c_void,
                            &mut p_ids as *mut _ as *mut c_void,
                            &mut p_w as *mut _ as *mut c_void,
                            &mut p_h as *mut _ as *mut c_void,
                            &mut p_m as *mut _ as *mut c_void,
                            &mut p_tk as *mut _ as *mut c_void,
                        ];
                        self.driver.launch(
                            k.moe_down_q4,
                            ((hidden_size + 3) / 4, batch, 1),
                            (128, 1, 1),
                            0,
                            &mut args2,
                        )
                    }
                    WeightRef::Bf16(wb) => {
                        let mut p_wb = self.ptrs[wb];
                        let mut args2: [*mut c_void; 8] = [
                            &mut p_out as *mut _ as *mut c_void,
                            &mut p_act_out as *mut _ as *mut c_void,
                            &mut p_wb as *mut _ as *mut c_void,
                            &mut p_ids as *mut _ as *mut c_void,
                            &mut p_w as *mut _ as *mut c_void,
                            &mut p_h as *mut _ as *mut c_void,
                            &mut p_m as *mut _ as *mut c_void,
                            &mut p_tk as *mut _ as *mut c_void,
                        ];
                        self.driver.launch(
                            k.moe_down_bf16,
                            ((hidden_size + 3) / 4, batch, 1),
                            (128, 1, 1),
                            0,
                            &mut args2,
                        )
                    }
                }
            }
            CompiledOp::Argmax { out_idx, logits, n } => {
                let mut p_pv = self.argmax_vals_ptr;
                let mut p_pi = self.argmax_idxs_ptr;
                let mut p_log = self.ptrs[logits];
                let mut p_n = n;
                let mut args1: [*mut c_void; 4] = [
                    &mut p_pv as *mut _ as *mut c_void,
                    &mut p_pi as *mut _ as *mut c_void,
                    &mut p_log as *mut _ as *mut c_void,
                    &mut p_n as *mut _ as *mut c_void,
                ];
                self.driver
                    .launch(k.argmax_stage1, (ARGMAX_PARTS, batch, 1), (256, 1, 1), 0, &mut args1)?;

                let mut p_out = self.ptrs[out_idx];
                let mut p_parts = ARGMAX_PARTS;
                let mut args2: [*mut c_void; 4] = [
                    &mut p_out as *mut _ as *mut c_void,
                    &mut p_pv as *mut _ as *mut c_void,
                    &mut p_pi as *mut _ as *mut c_void,
                    &mut p_parts as *mut _ as *mut c_void,
                ];
                self.driver
                    .launch(k.argmax_stage2, (1, batch, 1), (ARGMAX_PARTS, 1, 1), 0, &mut args2)
            }
        }
    }

    fn record_plan_raw(&self, batch: u32, head_src_row: u32, head_count: u32) -> Result<(), String> {
        for op in &self.layer_ops {
            self.launch_op(op, batch, 0)?;
        }
        if head_count > 0 {
            for op in &self.head_ops {
                self.launch_op(op, head_count, head_src_row)?;
            }
        }
        Ok(())
    }

    fn clear_graphs(&mut self) {
        for (_, gh) in self.graph_cache.drain() {
            self.driver.destroy_graph_exec(gh.0);
        }
    }
}

impl Drop for CudaPtxBackend {
    fn drop(&mut self) {
        let _ = self.driver.bind_current_thread();
        let _ = self.driver.sync_stream();
        self.clear_graphs();
        if let Some(k) = self.kernels.take() {
            self.driver.unload_module(k.module);
        }
        for ptr in self.ptrs.drain(..) {
            self.driver.mem_free(ptr);
        }
        self.driver.mem_free(self.meta_ptr);
        self.driver.mem_free(self.argmax_vals_ptr);
        self.driver.mem_free(self.argmax_idxs_ptr);
    }
}

impl GpuBackend for CudaPtxBackend {
    fn info(&self) -> &BackendInfo {
        &self.info
    }

    fn bind_thread(&self) -> Result<(), String> {
        self.driver.bind_current_thread()
    }

    fn memory_info(&self) -> (u64, u64) {
        self.driver
            .mem_info()
            .unwrap_or((self.allocated_bytes as u64, 0))
    }

    fn alloc(&mut self, bytes: usize) -> Result<GpuBuf, String> {
        let sz = bytes.max(16);
        let ptr = self.driver.alloc(sz)?;
        let id = self.ptrs.len();
        self.ptrs.push(ptr);
        self.allocated_bytes = self.allocated_bytes.saturating_add(sz);
        Ok(id)
    }

    fn copy_htod(&self, dst: GpuBuf, src: &[u8]) -> Result<(), String> {
        self.driver.copy_htod(self.ptrs[dst], src)
    }

    fn copy_dtoh(&self, dst: &mut [u8], src: GpuBuf) -> Result<(), String> {
        self.driver.copy_dtoh(dst, self.ptrs[src])
    }

    fn synthesize_and_compile(&mut self, head_dims: &[u32]) -> Result<(Vec<u8>, &'static str, f64), String> {
        let t0 = Instant::now();
        let ptx = emit_core_ptx_module(head_dims);
        let module = self.driver.load_ptx(&ptx)?;
        let mut bf16_gemv = Vec::new();
        for cfg in cuda_gemv_candidates(QuantMode::Bf16) {
            bf16_gemv.push((cfg, self.driver.get_function(module, cfg.name)?));
        }
        let mut q4_gemv = Vec::new();
        for cfg in cuda_gemv_candidates(QuantMode::Int4) {
            q4_gemv.push((cfg, self.driver.get_function(module, cfg.name)?));
        }
        let mut paged_attn = HashMap::new();
        for &hd in head_dims {
            let fn_name = format!("paged_attention_gqa_f32_{hd}");
            paged_attn.insert(hd, self.driver.get_function(module, &fn_name)?);
        }
        self.kernels = Some(CudaKernels {
            module,
            embed: self.driver.get_function(module, "embed_bf16_to_f32")?,
            pos_embed_add: self.driver.get_function(module, "pos_embed_add_bf16_to_f32")?,
            rmsnorm: self.driver.get_function(module, "rmsnorm_f32_bf16w")?,
            layernorm: self.driver.get_function(module, "layernorm_f32_bf16w")?,
            rope: self.driver.get_function(module, "rope_neox_inplace_f32")?,
            kv_write: self.driver.get_function(module, "kv_cache_write_paged")?,
            paged_attn,
            gated_act: self.driver.get_function(module, "gated_act_f32")?,
            elem_act: self.driver.get_function(module, "elem_act_f32")?,
            residual_add: self.driver.get_function(module, "residual_add_f32")?,
            elem_scale: self.driver.get_function(module, "elem_scale_f32")?,
            copy_slice: self.driver.get_function(module, "copy_slice_f32")?,
            logit_softcap: self.driver.get_function(module, "logit_softcap_f32")?,
            fused_res_rmsnorm: self.driver.get_function(module, "fused_residual_rmsnorm_f32_bf16w")?,
            fused_gus_q4_bt1: self.driver.get_function(module, "fused_gate_up_swiglu_q4_bt1")?,
            fused_gus_q4_bt4: self.driver.get_function(module, "fused_gate_up_swiglu_q4_bt4")?,
            fused_gus_bf16_bt1: self.driver.get_function(module, "fused_gate_up_swiglu_bf16_bt1")?,
            fused_gus_bf16_bt4: self.driver.get_function(module, "fused_gate_up_swiglu_bf16_bt4")?,
            gemm_q4_bt4: self.driver.get_function(module, "gemm_q4_bt4")?,
            gemm_q4_bt8: self.driver.get_function(module, "gemm_q4_bt8")?,
            gemm_bf16_bt4: self.driver.get_function(module, "gemm_bf16_bt4")?,
            gemm_bf16_bt8: self.driver.get_function(module, "gemm_bf16_bt8")?,
            moe_router: self.driver.get_function(module, "moe_router_f32")?,
            moe_gu_q4: self.driver.get_function(module, "moe_gate_up_act_q4")?,
            moe_down_q4: self.driver.get_function(module, "moe_down_reduce_q4")?,
            moe_gu_bf16: self.driver.get_function(module, "moe_gate_up_act_bf16")?,
            moe_down_bf16: self.driver.get_function(module, "moe_down_reduce_bf16")?,
            argmax_stage1: self.driver.get_function(module, "argmax_stage1_f32")?,
            argmax_stage2: self.driver.get_function(module, "argmax_stage2_f32")?,
            bf16_gemv,
            q4_gemv,
        });
        Ok((ptx.into_bytes(), "synthesized_core.ptx", t0.elapsed().as_secs_f64() * 1000.0))
    }

    fn gemv_candidates(&self, quant: QuantMode) -> Vec<GemvConfig> {
        cuda_gemv_candidates(quant)
    }

    fn set_active_gemv(&mut self, wide_cfg: GemvConfig, narrow_cfg: GemvConfig) -> Result<(), String> {
        self.wide_gemv = Some(wide_cfg);
        self.narrow_gemv = Some(narrow_cfg);
        Ok(())
    }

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
    ) -> Result<f32, String> {
        self.driver
            .time_ms(iters, || self.launch_gemv_b1(cfg, out, x, w, bias, out_dim, in_dim))
    }

    fn compile_execution_plan(
        &mut self,
        layer_ops: &[CompiledOp],
        head_ops: &[CompiledOp],
        argmax_buf: GpuBuf,
    ) -> Result<String, String> {
        self.clear_graphs();
        self.layer_ops = layer_ops.to_vec();
        self.head_ops = head_ops.to_vec();
        self.argmax_out_ptr = self.ptrs[argmax_buf];

        if self.driver.supports_graphs() {
            let g1 = self.driver.capture_graph(|| self.record_plan_raw(1, 0, 1))?;
            self.graph_cache.insert((1, 0, 1), GraphHandle(g1));
            return Ok("cuda-graph-batched".to_string());
        }
        Ok("cuda-stream-batched".to_string())
    }

    fn run_batch(
        &mut self,
        meta: &[BatchTokenMeta],
        head_src_row: u32,
        head_count: u32,
    ) -> Result<Vec<u32>, String> {
        let b = meta.len() as u32;
        if b == 0 {
            return Ok(Vec::new());
        }
        let key = (b, head_src_row, head_count);
        if self.driver.supports_graphs()
            && !self.graph_cache.contains_key(&key)
            && self.graph_cache.len() < MAX_CACHED_GRAPHS
        {
            let exec = self
                .driver
                .capture_graph(|| self.record_plan_raw(b, head_src_row, head_count))?;
            self.graph_cache.insert(key, GraphHandle(exec));
        }

        let m_bytes = unsafe {
            std::slice::from_raw_parts(meta.as_ptr() as *const u8, meta.len() * 16)
        };
        self.driver.copy_htod_async(self.meta_ptr, m_bytes)?;

        if self.driver.supports_graphs() {
            if let Some(gh) = self.graph_cache.get(&key) {
                self.driver.launch_graph(gh.0)?;
            } else {
                self.record_plan_raw(b, head_src_row, head_count)?;
            }
        } else {
            self.record_plan_raw(b, head_src_row, head_count)?;
        }

        if head_count > 0 {
            let mut out_bytes = vec![0u8; (head_count as usize) * 4];
            self.driver.copy_dtoh_async(&mut out_bytes, self.argmax_out_ptr)?;
            self.driver.sync_stream()?;
            Ok(out_bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        } else {
            self.driver.sync_stream()?;
            Ok(Vec::new())
        }
    }

    fn run_ops_slice(&mut self, ops: &[CompiledOp], meta: &[BatchTokenMeta]) -> Result<(), String> {
        let b = meta.len() as u32;
        if b == 0 {
            return Ok(());
        }
        let m_bytes = unsafe {
            std::slice::from_raw_parts(meta.as_ptr() as *const u8, meta.len() * 16)
        };
        self.driver.copy_htod_async(self.meta_ptr, m_bytes)?;
        for op in ops {
            self.launch_op(op, b, 0)?;
        }
        self.driver.sync_stream()
    }
}
