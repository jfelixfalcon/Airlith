//! Pure-Rust SIMD CPU Fallback Backend (`--backend cpu`, v0.7.0).
//!
//! Zero external BLAS/OpenMP/C++ dependencies — keeps the slim `FROM scratch` binary < 2.2 MB!
//! Executes the EXACT same `CompiledOp` Tile-IR plan as CUDA PTX and Vulkan SPIR-V using:
//!   - Runtime-dispatched x86_64 AVX-512F / AVX2+FMA and compile-time aarch64 NEON SIMD kernels
//!     for `Q4_G32` INT4 and `BF16` GEMV/GEMM dot products
//!   - Multi-threaded output-row parallelism via `std::thread::scope`
//!   - Full support for BF16-packed PagedAttention KV pools, RoPE (NeoX/Proportional/Partial),
//!     RMSNorm, LayerNorm, MoE, GeGLU/SwiGLU, and bidirectional encoder embedding models!

use crate::backend::{
    ActKind, BackendInfo, BatchTokenMeta, CompiledOp, GemvConfig, GpuBackend, GpuBuf, QuantMode,
    WeightRef,
};
use std::cell::UnsafeCell;
use std::time::Instant;

struct CpuBuf {
    data: UnsafeCell<Vec<u8>>,
}

unsafe impl Send for CpuBuf {}
unsafe impl Sync for CpuBuf {}

impl CpuBuf {
    fn new(bytes: usize) -> Self {
        Self {
            data: UnsafeCell::new(vec![0u8; bytes.max(16)]),
        }
    }

    #[inline]
    fn as_bytes(&self) -> &[u8] {
        unsafe { &*self.data.get() }
    }

    #[inline]
    #[allow(clippy::mut_from_ref)]
    fn as_bytes_mut(&self) -> &mut [u8] {
        unsafe { &mut *self.data.get() }
    }

    #[inline]
    fn as_f32(&self) -> &[f32] {
        let b = self.as_bytes();
        unsafe { std::slice::from_raw_parts(b.as_ptr() as *const f32, b.len() / 4) }
    }

    #[inline]
    #[allow(clippy::mut_from_ref)]
    fn as_f32_mut(&self) -> &mut [f32] {
        let b = self.as_bytes_mut();
        unsafe { std::slice::from_raw_parts_mut(b.as_mut_ptr() as *mut f32, b.len() / 4) }
    }

    #[inline]
    fn as_u16(&self) -> &[u16] {
        let b = self.as_bytes();
        unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u16, b.len() / 2) }
    }

    #[inline]
    #[allow(clippy::mut_from_ref)]
    fn as_u16_mut(&self) -> &mut [u16] {
        let b = self.as_bytes_mut();
        unsafe { std::slice::from_raw_parts_mut(b.as_mut_ptr() as *mut u16, b.len() / 2) }
    }

    #[inline]
    fn as_u32(&self) -> &[u32] {
        let b = self.as_bytes();
        unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u32, b.len() / 4) }
    }

    #[inline]
    #[allow(clippy::mut_from_ref)]
    fn as_u32_mut(&self) -> &mut [u32] {
        let b = self.as_bytes_mut();
        unsafe { std::slice::from_raw_parts_mut(b.as_mut_ptr() as *mut u32, b.len() / 4) }
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SimdLevel {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2Fma,
    #[cfg(target_arch = "x86_64")]
    Avx512F,
    #[cfg(target_arch = "aarch64")]
    Neon,
}

fn detect_simd_level() -> (SimdLevel, &'static str) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") {
            return (SimdLevel::Avx512F, "x86_64-avx512f");
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return (SimdLevel::Avx2Fma, "x86_64-avx2-fma");
        }
        (SimdLevel::Scalar, "x86_64-scalar")
    }
    #[cfg(target_arch = "aarch64")]
    {
        (SimdLevel::Neon, "aarch64-neon")
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        (SimdLevel::Scalar, "generic-scalar")
    }
}

fn read_cpu_model_name() -> String {
    if let Ok(raw) = std::fs::read_to_string("/proc/cpuinfo") {
        for line in raw.lines() {
            if let Some((_, rhs)) = line.split_once(':') {
                let k = line.split(':').next().unwrap_or("").trim();
                if k == "model name" || k == "Model" || k == "Hardware" {
                    let v = rhs.trim();
                    if !v.is_empty() {
                        return v.to_string();
                    }
                }
            }
        }
    }
    format!("{} CPU", std::env::consts::ARCH)
}

fn read_system_total_ram_bytes() -> u64 {
    if let Ok(raw) = std::fs::read_to_string("/proc/meminfo") {
        for line in raw.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                if let Some(kb_str) = rest.split_whitespace().next() {
                    if let Ok(kb) = kb_str.parse::<u64>() {
                        return kb * 1024;
                    }
                }
            }
        }
    }
    0
}

#[inline(always)]
fn bf16_bits_to_f32(u: u16) -> f32 {
    f32::from_bits((u as u32) << 16)
}

#[inline(always)]
fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let round = ((bits >> 16) & 1).wrapping_add(0x7fff);
    (bits.wrapping_add(round) >> 16) as u16
}

#[inline(always)]
fn apply_act(x: f32, act: ActKind) -> f32 {
    match act {
        ActKind::SiLU => x / (1.0 + (-x).exp()),
        ActKind::GeLUTanh => {
            // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
            const SQRT_2_OVER_PI: f32 = 0.7978845608;
            let inner = SQRT_2_OVER_PI * (x + 0.044715 * x * x * x);
            0.5 * x * (1.0 + inner.tanh())
        }
    }
}

// =========================================================================
// Dot-product Microkernels: Q4_G32 & BF16 (Scalar, AVX2+FMA, AVX-512F, NEON)
// =========================================================================

#[allow(dead_code)]
#[inline]
fn dot_q4_g32_scalar(qs_row: &[u32], sc_row: &[f32], x: &[f32], num_groups: usize) -> f32 {
    let mut sum = 0.0f32;
    for g in 0..num_groups {
        let scale = sc_row[g];
        let x_base = g * 32;
        let q_base = g * 4;
        let mut gsum = 0.0f32;
        for w_i in 0..4 {
            let word = qs_row[q_base + w_i];
            let xb = x_base + w_i * 8;
            for n in 0..8 {
                let u = ((word >> (n * 4)) & 0xF) as i32 - 8;
                gsum += (u as f32) * x[xb + n];
            }
        }
        sum += gsum * scale;
    }
    sum
}

#[allow(dead_code)]
#[inline]
fn dot_bf16_scalar(w_row: &[u16], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (&wb, &xv) in w_row.iter().zip(x.iter()) {
        sum += bf16_bits_to_f32(wb) * xv;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let s128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s128);
    let s64 = _mm_add_ps(s128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, s64);
    let s32 = _mm_add_ss(s64, shuf2);
    _mm_cvtss_f32(s32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_g32_avx2(qs_row: &[u32], sc_row: &[f32], x: &[f32], num_groups: usize) -> f32 {
    use std::arch::x86_64::*;
    let shifts = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    let mask_f = _mm256_set1_epi32(0x0F);
    let bias8 = _mm256_set1_epi32(8);
    let mut acc = _mm256_setzero_ps();

    let x_ptr = x.as_ptr();
    let q_ptr = qs_row.as_ptr();
    let s_ptr = sc_row.as_ptr();

    for g in 0..num_groups {
        let scale_v = _mm256_set1_ps(*s_ptr.add(g));
        let xb = x_ptr.add(g * 32);
        let qb = q_ptr.add(g * 4);

        let w0 = _mm256_set1_epi32(*qb as i32);
        let q0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(_mm256_srlv_epi32(w0, shifts), mask_f), bias8));
        let mut gacc = _mm256_mul_ps(q0, _mm256_loadu_ps(xb));

        let w1 = _mm256_set1_epi32(*qb.add(1) as i32);
        let q1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(_mm256_srlv_epi32(w1, shifts), mask_f), bias8));
        gacc = _mm256_fmadd_ps(q1, _mm256_loadu_ps(xb.add(8)), gacc);

        let w2 = _mm256_set1_epi32(*qb.add(2) as i32);
        let q2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(_mm256_srlv_epi32(w2, shifts), mask_f), bias8));
        gacc = _mm256_fmadd_ps(q2, _mm256_loadu_ps(xb.add(16)), gacc);

        let w3 = _mm256_set1_epi32(*qb.add(3) as i32);
        let q3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(_mm256_srlv_epi32(w3, shifts), mask_f), bias8));
        gacc = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xb.add(24)), gacc);

        acc = _mm256_fmadd_ps(gacc, scale_v, acc);
    }
    hsum256_ps(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_q4_g32_avx512(qs_row: &[u32], sc_row: &[f32], x: &[f32], num_groups: usize) -> f32 {
    use std::arch::x86_64::*;
    // Unpack 16 nibbles (two u32 words) at a time into 16 f32 lanes!
    let shifts = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 0, 4, 8, 12, 16, 20, 24, 28);
    let mask_f = _mm512_set1_epi32(0x0F);
    let bias8 = _mm512_set1_epi32(8);
    let mut acc = _mm512_setzero_ps();

    let x_ptr = x.as_ptr();
    let q_ptr = qs_row.as_ptr();
    let s_ptr = sc_row.as_ptr();

    for g in 0..num_groups {
        let scale_v = _mm512_set1_ps(*s_ptr.add(g));
        let xb = x_ptr.add(g * 32);
        let qb = q_ptr.add(g * 4);

        let w0 = *qb as i32;
        let w1 = *qb.add(1) as i32;
        let w01 = _mm512_setr_epi32(
            w0, w0, w0, w0, w0, w0, w0, w0, w1, w1, w1, w1, w1, w1, w1, w1,
        );
        let q01 = _mm512_cvtepi32_ps(_mm512_sub_epi32(
            _mm512_and_si512(_mm512_srlv_epi32(w01, shifts), mask_f),
            bias8,
        ));
        let mut gacc = _mm512_mul_ps(q01, _mm512_loadu_ps(xb));

        let w2 = *qb.add(2) as i32;
        let w3 = *qb.add(3) as i32;
        let w23 = _mm512_setr_epi32(
            w2, w2, w2, w2, w2, w2, w2, w2, w3, w3, w3, w3, w3, w3, w3, w3,
        );
        let q23 = _mm512_cvtepi32_ps(_mm512_sub_epi32(
            _mm512_and_si512(_mm512_srlv_epi32(w23, shifts), mask_f),
            bias8,
        ));
        gacc = _mm512_fmadd_ps(q23, _mm512_loadu_ps(xb.add(16)), gacc);

        acc = _mm512_fmadd_ps(gacc, scale_v, acc);
    }
    _mm512_reduce_add_ps(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_bf16_avx2(w_row: &[u16], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = w_row.len().min(x.len());
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    let w_ptr = w_row.as_ptr();
    let x_ptr = x.as_ptr();
    while i + 8 <= n {
        let w16 = _mm_loadu_si128(w_ptr.add(i) as *const __m128i);
        let w32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(w16), 16);
        let wf = _mm256_castsi256_ps(w32);
        let xf = _mm256_loadu_ps(x_ptr.add(i));
        acc = _mm256_fmadd_ps(wf, xf, acc);
        i += 8;
    }
    let mut sum = hsum256_ps(acc);
    while i < n {
        sum += bf16_bits_to_f32(*w_ptr.add(i)) * *x_ptr.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
unsafe fn dot_q4_g32_neon(qs_row: &[u32], sc_row: &[f32], x: &[f32], num_groups: usize) -> f32 {
    use std::arch::aarch64::*;
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let x_ptr = x.as_ptr();
    for g in 0..num_groups {
        let scale = vdupq_n_f32(sc_row[g]);
        let xb = x_ptr.add(g * 32);
        let q_base = g * 4;
        let mut g0 = vdupq_n_f32(0.0);
        let mut g1 = vdupq_n_f32(0.0);
        for w_i in 0..4 {
            let word = qs_row[q_base + w_i];
            let lo_vals: [f32; 4] = [
                ((word & 0xF) as i32 - 8) as f32,
                (((word >> 4) & 0xF) as i32 - 8) as f32,
                (((word >> 8) & 0xF) as i32 - 8) as f32,
                (((word >> 12) & 0xF) as i32 - 8) as f32,
            ];
            let hi_vals: [f32; 4] = [
                (((word >> 16) & 0xF) as i32 - 8) as f32,
                (((word >> 20) & 0xF) as i32 - 8) as f32,
                (((word >> 24) & 0xF) as i32 - 8) as f32,
                (((word >> 28) & 0xF) as i32 - 8) as f32,
            ];
            let qlo = vld1q_f32(lo_vals.as_ptr());
            let qhi = vld1q_f32(hi_vals.as_ptr());
            let xlo = vld1q_f32(xb.add(w_i * 8));
            let xhi = vld1q_f32(xb.add(w_i * 8 + 4));
            g0 = vfmaq_f32(g0, qlo, xlo);
            g1 = vfmaq_f32(g1, qhi, xhi);
        }
        acc0 = vfmaq_f32(acc0, g0, scale);
        acc1 = vfmaq_f32(acc1, g1, scale);
    }
    vaddvq_f32(vaddq_f32(acc0, acc1))
}

#[cfg(target_arch = "aarch64")]
unsafe fn dot_bf16_neon(w_row: &[u16], x: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = w_row.len().min(x.len());
    let mut acc = vdupq_n_f32(0.0);
    let mut i = 0usize;
    let w_ptr = w_row.as_ptr();
    let x_ptr = x.as_ptr();
    while i + 4 <= n {
        let w16 = vld1_u16(w_ptr.add(i));
        let w32 = vshlq_n_u32::<16>(vmovl_u16(w16));
        let wf = vreinterpretq_f32_u32(w32);
        let xf = vld1q_f32(x_ptr.add(i));
        acc = vfmaq_f32(acc, wf, xf);
        i += 4;
    }
    let mut sum = vaddvq_f32(acc);
    while i < n {
        sum += bf16_bits_to_f32(*w_ptr.add(i)) * *x_ptr.add(i);
        i += 1;
    }
    sum
}

#[inline]
fn dot_q4_g32(simd: SimdLevel, qs_row: &[u32], sc_row: &[f32], x: &[f32], num_groups: usize) -> f32 {
    match simd {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512F => unsafe { dot_q4_g32_avx512(qs_row, sc_row, x, num_groups) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2Fma => unsafe { dot_q4_g32_avx2(qs_row, sc_row, x, num_groups) },
        #[cfg(target_arch = "aarch64")]
        SimdLevel::Neon => unsafe { dot_q4_g32_neon(qs_row, sc_row, x, num_groups) },
        SimdLevel::Scalar => dot_q4_g32_scalar(qs_row, sc_row, x, num_groups),
    }
}

#[inline]
fn dot_bf16(simd: SimdLevel, w_row: &[u16], x: &[f32]) -> f32 {
    match simd {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512F | SimdLevel::Avx2Fma => unsafe { dot_bf16_avx2(w_row, x) },
        #[cfg(target_arch = "aarch64")]
        SimdLevel::Neon => unsafe { dot_bf16_neon(w_row, x) },
        SimdLevel::Scalar => dot_bf16_scalar(w_row, x),
    }
}

pub struct CpuSimdBackend {
    info: BackendInfo,
    simd: SimdLevel,
    threads: usize,
    total_ram_bytes: u64,
    allocated_bytes: usize,
    bufs: Vec<CpuBuf>,
    layer_ops: Vec<CompiledOp>,
    head_ops: Vec<CompiledOp>,
    argmax_out_buf: GpuBuf,
}

impl CpuSimdBackend {
    pub fn init(threads_opt: Option<usize>) -> Result<Self, String> {
        let (simd, arch_tag) = detect_simd_level();
        let avail = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let threads = threads_opt.unwrap_or_else(|| avail.min(16)).max(1);
        let cpu_name = read_cpu_model_name();
        let total_ram_bytes = read_system_total_ram_bytes();
        let info = BackendInfo {
            vendor: "cpu".to_string(),
            backend_kind: "cpu-simd".to_string(),
            device_name: format!("{cpu_name} ({threads}T)"),
            arch_tag: arch_tag.to_string(),
            driver_info: format!("rust-simd-{arch_tag}-{threads}t"),
        };
        Ok(Self {
            info,
            simd,
            threads,
            total_ram_bytes,
            allocated_bytes: 0,
            bufs: Vec::new(),
            layer_ops: Vec::new(),
            head_ops: Vec::new(),
            argmax_out_buf: 0,
        })
    }

    fn exec_gemm_rows(
        &self,
        out_f32: &mut [f32],
        in_f32: &[f32],
        weight: WeightRef,
        bias: Option<&[u16]>,
        out_dim: usize,
        in_dim: usize,
        batch: usize,
    ) {
        let simd = self.simd;
        let threads = self.threads.min(out_dim.max(1));

        match weight {
            WeightRef::Q4 { qs, scales } => {
                let qs_slice = self.bufs[qs].as_u32();
                let sc_slice = self.bufs[scales].as_f32();
                let groups = in_dim / 32;
                let u32s_per_row = in_dim / 8;

                if threads <= 1 || out_dim * batch < 256 {
                    for b in 0..batch {
                        let x_row = &in_f32[b * in_dim..(b + 1) * in_dim];
                        let o_row = &mut out_f32[b * out_dim..(b + 1) * out_dim];
                        for r in 0..out_dim {
                            let mut v = dot_q4_g32(
                                simd,
                                &qs_slice[r * u32s_per_row..(r + 1) * u32s_per_row],
                                &sc_slice[r * groups..(r + 1) * groups],
                                x_row,
                                groups,
                            );
                            if let Some(bs) = bias {
                                v += bf16_bits_to_f32(bs[r]);
                            }
                            o_row[r] = v;
                        }
                    }
                    return;
                }

                // Parallelize across output rows; compute all batch elements per row while weight row stays hot in L1/L2!
                let rows_per_chunk = (out_dim + threads - 1) / threads;
                let out_ptr = out_f32.as_mut_ptr() as usize;
                std::thread::scope(|s| {
                    let mut r0 = 0usize;
                    while r0 < out_dim {
                        let r1 = (r0 + rows_per_chunk).min(out_dim);
                        s.spawn(move || {
                            let out_raw = out_ptr as *mut f32;
                            for r in r0..r1 {
                                let q_row = &qs_slice[r * u32s_per_row..(r + 1) * u32s_per_row];
                                let s_row = &sc_slice[r * groups..(r + 1) * groups];
                                let bv = bias.map(|bs| bf16_bits_to_f32(bs[r])).unwrap_or(0.0);
                                for b in 0..batch {
                                    let x_row = &in_f32[b * in_dim..(b + 1) * in_dim];
                                    let v = dot_q4_g32(simd, q_row, s_row, x_row, groups) + bv;
                                    unsafe {
                                        *out_raw.add(b * out_dim + r) = v;
                                    }
                                }
                            }
                        });
                        r0 = r1;
                    }
                });
            }
            WeightRef::Bf16(wb) => {
                let w_slice = self.bufs[wb].as_u16();
                if threads <= 1 || out_dim * batch < 256 {
                    for b in 0..batch {
                        let x_row = &in_f32[b * in_dim..(b + 1) * in_dim];
                        let o_row = &mut out_f32[b * out_dim..(b + 1) * out_dim];
                        for r in 0..out_dim {
                            let mut v = dot_bf16(simd, &w_slice[r * in_dim..(r + 1) * in_dim], x_row);
                            if let Some(bs) = bias {
                                v += bf16_bits_to_f32(bs[r]);
                            }
                            o_row[r] = v;
                        }
                    }
                    return;
                }

                let rows_per_chunk = (out_dim + threads - 1) / threads;
                let out_ptr = out_f32.as_mut_ptr() as usize;
                std::thread::scope(|s| {
                    let mut r0 = 0usize;
                    while r0 < out_dim {
                        let r1 = (r0 + rows_per_chunk).min(out_dim);
                        s.spawn(move || {
                            let out_raw = out_ptr as *mut f32;
                            for r in r0..r1 {
                                let w_row = &w_slice[r * in_dim..(r + 1) * in_dim];
                                let bv = bias.map(|bs| bf16_bits_to_f32(bs[r])).unwrap_or(0.0);
                                for b in 0..batch {
                                    let x_row = &in_f32[b * in_dim..(b + 1) * in_dim];
                                    let v = dot_bf16(simd, w_row, x_row) + bv;
                                    unsafe {
                                        *out_raw.add(b * out_dim + r) = v;
                                    }
                                }
                            }
                        });
                        r0 = r1;
                    }
                });
            }
        }
    }

    fn exec_op(
        &self,
        op: &CompiledOp,
        meta: &[BatchTokenMeta],
        batch: usize,
        rms_src_row_off: usize,
    ) -> Result<(), String> {
        match *op {
            CompiledOp::EmbedLookup { out, weight, dim, scale } => {
                let d = dim as usize;
                let w = self.bufs[weight].as_u16();
                let o = self.bufs[out].as_f32_mut();
                for (b, m) in meta.iter().take(batch).enumerate() {
                    let tid = m.token_id as usize;
                    let src_off = tid * d;
                    if src_off + d > w.len() {
                        return Err(format!("CPU EmbedLookup token_id={tid} out of range"));
                    }
                    let dst = &mut o[b * d..(b + 1) * d];
                    for i in 0..d {
                        dst[i] = bf16_bits_to_f32(w[src_off + i]) * scale;
                    }
                }
            }
            CompiledOp::PosEmbedAdd { inout, pos_weight, type_weight, dim } => {
                let d = dim as usize;
                let pw = self.bufs[pos_weight].as_u16();
                let tw = type_weight.map(|b| self.bufs[b].as_u16());
                let io = self.bufs[inout].as_f32_mut();
                for (b, m) in meta.iter().take(batch).enumerate() {
                    let pos = m.pos as usize;
                    let po = pos * d;
                    if po + d > pw.len() {
                        return Err(format!("CPU PosEmbedAdd pos={pos} out of range"));
                    }
                    let row = &mut io[b * d..(b + 1) * d];
                    for i in 0..d {
                        let mut add = bf16_bits_to_f32(pw[po + i]);
                        if let Some(t) = tw {
                            add += bf16_bits_to_f32(t[i]);
                        }
                        row[i] += add;
                    }
                }
            }
            CompiledOp::FusedRMSNorm { out, input, weight, n, eps, weight_offset, num_heads } => {
                let dim = n as usize;
                let nh = num_heads as usize;
                let w = weight.map(|wb| self.bufs[wb].as_u16());
                let total_rows = batch * nh;
                let src_row_base = rms_src_row_off * nh;

                if out == input {
                    let io = self.bufs[out].as_f32_mut();
                    for r in 0..total_rows {
                        let src_i = (src_row_base + r) * dim;
                        let dst_i = r * dim;
                        let mut ss = 0.0f32;
                        for j in 0..dim {
                            let v = io[src_i + j];
                            ss += v * v;
                        }
                        let inv = 1.0f32 / ((ss / (dim as f32)) + eps).sqrt();
                        for j in 0..dim {
                            let sc = match w {
                                Some(ws) => bf16_bits_to_f32(ws[j]) + weight_offset,
                                None => 1.0,
                            };
                            io[dst_i + j] = io[src_i + j] * inv * sc;
                        }
                    }
                } else {
                    let inp = self.bufs[input].as_f32();
                    let o = self.bufs[out].as_f32_mut();
                    for r in 0..total_rows {
                        let src = &inp[(src_row_base + r) * dim..(src_row_base + r + 1) * dim];
                        let dst = &mut o[r * dim..(r + 1) * dim];
                        let mut ss = 0.0f32;
                        for &v in src {
                            ss += v * v;
                        }
                        let inv = 1.0f32 / ((ss / (dim as f32)) + eps).sqrt();
                        match w {
                            Some(ws) => {
                                for j in 0..dim {
                                    dst[j] = src[j] * inv * (bf16_bits_to_f32(ws[j]) + weight_offset);
                                }
                            }
                            None => {
                                for j in 0..dim {
                                    dst[j] = src[j] * inv;
                                }
                            }
                        }
                    }
                }
            }
            CompiledOp::LayerNorm { out, input, weight, bias, n, eps } => {
                let dim = n as usize;
                let w = self.bufs[weight].as_u16();
                let b_w = bias.map(|bb| self.bufs[bb].as_u16());
                let src_base = rms_src_row_off;
                if out == input {
                    let io = self.bufs[out].as_f32_mut();
                    for r in 0..batch {
                        let s_off = (src_base + r) * dim;
                        let d_off = r * dim;
                        let mut mean = 0.0f32;
                        for j in 0..dim {
                            mean += io[s_off + j];
                        }
                        mean /= dim as f32;
                        let mut var = 0.0f32;
                        for j in 0..dim {
                            let d = io[s_off + j] - mean;
                            var += d * d;
                        }
                        let inv = 1.0f32 / ((var / (dim as f32)) + eps).sqrt();
                        for j in 0..dim {
                            let mut val = (io[s_off + j] - mean) * inv * bf16_bits_to_f32(w[j]);
                            if let Some(bs) = b_w {
                                val += bf16_bits_to_f32(bs[j]);
                            }
                            io[d_off + j] = val;
                        }
                    }
                } else {
                    let inp = self.bufs[input].as_f32();
                    let o = self.bufs[out].as_f32_mut();
                    for r in 0..batch {
                        let src = &inp[(src_base + r) * dim..(src_base + r + 1) * dim];
                        let dst = &mut o[r * dim..(r + 1) * dim];
                        let mut mean = 0.0f32;
                        for &v in src {
                            mean += v;
                        }
                        mean /= dim as f32;
                        let mut var = 0.0f32;
                        for &v in src {
                            let d = v - mean;
                            var += d * d;
                        }
                        let inv = 1.0f32 / ((var / (dim as f32)) + eps).sqrt();
                        for j in 0..dim {
                            let mut val = (src[j] - mean) * inv * bf16_bits_to_f32(w[j]);
                            if let Some(bs) = b_w {
                                val += bf16_bits_to_f32(bs[j]);
                            }
                            dst[j] = val;
                        }
                    }
                }
            }
            CompiledOp::TileGEMM { out, input, weight, bias, out_dim, in_dim } => {
                let od = out_dim as usize;
                let id = in_dim as usize;
                let inp = self.bufs[input].as_f32();
                let o = self.bufs[out].as_f32_mut();
                let b_w = bias.map(|bb| self.bufs[bb].as_u16());
                self.exec_gemm_rows(o, inp, weight, b_w, od, id, batch);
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
                let nh = num_heads as usize;
                let hd = head_dim as usize;
                let rp = rotary_pairs as usize;
                let fd = freq_dim as f32;
                let io = self.bufs[inout].as_f32_mut();
                for (b, m) in meta.iter().take(batch).enumerate() {
                    let pos = (m.pos as f32) * inv_rope_factor;
                    for h in 0..nh {
                        let base = (b * nh + h) * hd;
                        for p in 0..rp {
                            let exp = (2.0 * (p as f32) / fd) * neg_log2_theta;
                            let inv_freq = exp.exp2();
                            let angle = pos * inv_freq;
                            let (sin_a, cos_a) = angle.sin_cos();
                            let x0 = io[base + p];
                            let x1 = io[base + p + rp];
                            io[base + p] = x0 * cos_a - x1 * sin_a;
                            io[base + p + rp] = x0 * sin_a + x1 * cos_a;
                        }
                    }
                }
            }
            CompiledOp::KVCacheWritePaged {
                k_pool,
                v_pool,
                k,
                v,
                block_table,
                block_size,
                max_blocks_per_seq,
                kv_dim,
            } => {
                let bs = block_size as usize;
                let mb = max_blocks_per_seq as usize;
                let kvd = kv_dim as usize;
                let bt = self.bufs[block_table].as_u32();
                let k_in = self.bufs[k].as_f32();
                let v_in = self.bufs[v].as_f32();
                let kp = self.bufs[k_pool].as_u16_mut();
                let vp = self.bufs[v_pool].as_u16_mut();

                for (b, m) in meta.iter().take(batch).enumerate() {
                    let pos = m.pos as usize;
                    let slot = m.slot_id as usize;
                    let log_blk = pos / bs;
                    let blk_off = pos % bs;
                    let phys_blk = bt[slot * mb + log_blk] as usize;
                    let dst_base = (phys_blk * bs + blk_off) * kvd;
                    let src_base = b * kvd;
                    for i in 0..kvd {
                        kp[dst_base + i] = f32_to_bf16_bits(k_in[src_base + i]);
                        vp[dst_base + i] = f32_to_bf16_bits(v_in[src_base + i]);
                    }
                }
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
                let bs = block_size as usize;
                let mb = max_blocks_per_seq as usize;
                let nh = num_heads as usize;
                let nkvh = num_kv_heads as usize;
                let hd = head_dim as usize;
                let gqa = nh / nkvh;
                let kvd = nkvh * hd;
                let sw = sliding_window as usize;

                let q_buf = self.bufs[q].as_f32();
                let kp = self.bufs[k_pool].as_u16();
                let vp = self.bufs[v_pool].as_u16();
                let bt = self.bufs[block_table].as_u32();
                let o_buf = self.bufs[out].as_f32_mut();

                let mut acc = vec![0.0f32; hd];
                for (b, m) in meta.iter().take(batch).enumerate() {
                    let seq_len = m.seq_len as usize;
                    let slot = m.slot_id as usize;
                    let t_start = if sw > 0 && seq_len > sw { seq_len - sw } else { 0 };
                    for h in 0..nh {
                        let kvh = h / gqa;
                        let q_off = (b * nh + h) * hd;
                        let q_vec = &q_buf[q_off..q_off + hd];
                        acc.fill(0.0);
                        let mut m_max = f32::NEG_INFINITY;
                        let mut l_sum = 0.0f32;

                        for t in t_start..seq_len {
                            let phys_blk = bt[slot * mb + (t / bs)] as usize;
                            let kv_off = (phys_blk * bs + (t % bs)) * kvd + kvh * hd;
                            let mut score = dot_bf16(self.simd, &kp[kv_off..kv_off + hd], q_vec) * scale;
                            if logit_softcap > 0.0 {
                                score = logit_softcap * (score / logit_softcap).tanh();
                            }
                            let new_m = m_max.max(score);
                            let alpha = if m_max.is_finite() { (m_max - new_m).exp() } else { 0.0 };
                            let p = (score - new_m).exp();
                            l_sum = l_sum * alpha + p;
                            for d in 0..hd {
                                acc[d] = acc[d] * alpha + p * bf16_bits_to_f32(vp[kv_off + d]);
                            }
                            m_max = new_m;
                        }
                        let inv_l = if l_sum > 0.0 { 1.0 / l_sum } else { 0.0 };
                        let out_off = (b * nh + h) * hd;
                        for d in 0..hd {
                            o_buf[out_off + d] = acc[d] * inv_l;
                        }
                    }
                }
            }
            CompiledOp::GatedAct { out, gate, up, size, act } => {
                let n = (size as usize) * batch;
                let g = self.bufs[gate].as_f32();
                let u = self.bufs[up].as_f32();
                let o = self.bufs[out].as_f32_mut();
                for i in 0..n {
                    o[i] = apply_act(g[i], act) * u[i];
                }
            }
            CompiledOp::ElemAct { inout, size, act } => {
                let n = (size as usize) * batch;
                let io = self.bufs[inout].as_f32_mut();
                for v in io.iter_mut().take(n) {
                    *v = apply_act(*v, act);
                }
            }
            CompiledOp::ResidualAdd { inout, addend, n, alpha, beta } => {
                let total = (n as usize) * batch;
                let add = self.bufs[addend].as_f32();
                let io = self.bufs[inout].as_f32_mut();
                for i in 0..total {
                    io[i] = alpha * io[i] + beta * add[i];
                }
            }
            CompiledOp::ElemScale { inout, weight, scale, n } => {
                let dim = n as usize;
                let w = weight.map(|wb| self.bufs[wb].as_u16());
                let io = self.bufs[inout].as_f32_mut();
                for b in 0..batch {
                    let row = &mut io[b * dim..(b + 1) * dim];
                    match w {
                        Some(ws) => {
                            for j in 0..dim {
                                row[j] *= scale * bf16_bits_to_f32(ws[j]);
                            }
                        }
                        None => {
                            for v in row.iter_mut() {
                                *v *= scale;
                            }
                        }
                    }
                }
            }
            CompiledOp::CopySlice { out, src, src_stride, src_offset, size } => {
                let st = src_stride as usize;
                let off = src_offset as usize;
                let sz = size as usize;
                let s = self.bufs[src].as_f32();
                let o = self.bufs[out].as_f32_mut();
                for b in 0..batch {
                    o[b * sz..(b + 1) * sz].copy_from_slice(&s[b * st + off..b * st + off + sz]);
                }
            }
            CompiledOp::LogitSoftcap { inout, cap, n } => {
                let total = (n as usize) * batch;
                let io = self.bufs[inout].as_f32_mut();
                let inv_cap = 1.0 / cap;
                for v in io.iter_mut().take(total) {
                    *v = cap * (*v * inv_cap).tanh();
                }
            }
            CompiledOp::FusedResidualRMSNorm { inout_x, addend, out_norm, weight, n, eps, weight_offset } => {
                let dim = n as usize;
                let add = self.bufs[addend].as_f32();
                let w = self.bufs[weight].as_u16();
                let io = self.bufs[inout_x].as_f32_mut();
                let o = self.bufs[out_norm].as_f32_mut();
                for b in 0..batch {
                    let base = b * dim;
                    let mut ss = 0.0f32;
                    for j in 0..dim {
                        let v = io[base + j] + add[base + j];
                        io[base + j] = v;
                        ss += v * v;
                    }
                    let inv = 1.0f32 / ((ss / (dim as f32)) + eps).sqrt();
                    for j in 0..dim {
                        o[base + j] = io[base + j] * inv * (bf16_bits_to_f32(w[j]) + weight_offset);
                    }
                }
            }
            CompiledOp::FusedGateUpAct { out, input, w_gate, w_up, out_dim, in_dim, act } => {
                let od = out_dim as usize;
                let id = in_dim as usize;
                let inp = self.bufs[input].as_f32();
                let o = self.bufs[out].as_f32_mut();
                let simd = self.simd;
                let threads = self.threads.min(od.max(1));

                let run_range = |r0: usize, r1: usize, out_raw: *mut f32| {
                    match (w_gate, w_up) {
                        (WeightRef::Q4 { qs: gqs, scales: gsc }, WeightRef::Q4 { qs: uqs, scales: usc }) => {
                            let gq = self.bufs[gqs].as_u32();
                            let gs = self.bufs[gsc].as_f32();
                            let uq = self.bufs[uqs].as_u32();
                            let us = self.bufs[usc].as_f32();
                            let groups = id / 32;
                            let u32s = id / 8;
                            for r in r0..r1 {
                                let gq_r = &gq[r * u32s..(r + 1) * u32s];
                                let gs_r = &gs[r * groups..(r + 1) * groups];
                                let uq_r = &uq[r * u32s..(r + 1) * u32s];
                                let us_r = &us[r * groups..(r + 1) * groups];
                                for b in 0..batch {
                                    let xr = &inp[b * id..(b + 1) * id];
                                    let gv = dot_q4_g32(simd, gq_r, gs_r, xr, groups);
                                    let uv = dot_q4_g32(simd, uq_r, us_r, xr, groups);
                                    unsafe {
                                        *out_raw.add(b * od + r) = apply_act(gv, act) * uv;
                                    }
                                }
                            }
                        }
                        (WeightRef::Bf16(gw), WeightRef::Bf16(uw)) => {
                            let g_buf = self.bufs[gw].as_u16();
                            let u_buf = self.bufs[uw].as_u16();
                            for r in r0..r1 {
                                let gr = &g_buf[r * id..(r + 1) * id];
                                let ur = &u_buf[r * id..(r + 1) * id];
                                for b in 0..batch {
                                    let xr = &inp[b * id..(b + 1) * id];
                                    let gv = dot_bf16(simd, gr, xr);
                                    let uv = dot_bf16(simd, ur, xr);
                                    unsafe {
                                        *out_raw.add(b * od + r) = apply_act(gv, act) * uv;
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                };

                if threads <= 1 || od * batch < 256 {
                    run_range(0, od, o.as_mut_ptr());
                } else {
                    let rows_per_chunk = (od + threads - 1) / threads;
                    let out_ptr = o.as_mut_ptr() as usize;
                    std::thread::scope(|s| {
                        let mut r0 = 0usize;
                        while r0 < od {
                            let r1 = (r0 + rows_per_chunk).min(od);
                            let rr = &run_range;
                            s.spawn(move || rr(r0, r1, out_ptr as *mut f32));
                            r0 = r1;
                        }
                    });
                }
            }
            CompiledOp::MoERouter { scores, topk_ids, topk_weights, per_expert_scale, num_experts, top_k, norm_topk } => {
                let ne = num_experts as usize;
                let tk = top_k as usize;
                let sc = self.bufs[scores].as_f32();
                let ids = self.bufs[topk_ids].as_u32_mut();
                let wts = self.bufs[topk_weights].as_f32_mut();
                let pes = per_expert_scale.map(|b| self.bufs[b].as_u16());

                for b in 0..batch {
                    let row = &sc[b * ne..(b + 1) * ne];
                    let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut probs: Vec<(usize, f32)> = row
                        .iter()
                        .enumerate()
                        .map(|(i, &v)| (i, (v - max_v).exp()))
                        .collect();
                    let denom: f32 = probs.iter().map(|x| x.1).sum::<f32>().max(1e-12);
                    for p in &mut probs {
                        p.1 /= denom;
                    }
                    probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                    probs.truncate(tk);
                    let top_sum: f32 = if norm_topk {
                        probs.iter().map(|x| x.1).sum::<f32>().max(1e-12)
                    } else {
                        1.0
                    };
                    for (k_i, &(eid, p)) in probs.iter().enumerate() {
                        ids[b * tk + k_i] = eid as u32;
                        let ex_s = pes.map(|ps| bf16_bits_to_f32(ps[eid])).unwrap_or(1.0);
                        wts[b * tk + k_i] = (p / top_sum) * ex_s;
                    }
                }
            }
            CompiledOp::MoEExperts {
                out,
                input,
                topk_ids,
                topk_weights,
                gate_up_weight,
                down_weight,
                act_scratch: _,
                num_experts: _,
                top_k,
                hidden_size,
                moe_intermediate,
                act,
            } => {
                let tk = top_k as usize;
                let hs = hidden_size as usize;
                let mi = moe_intermediate as usize;
                let inp = self.bufs[input].as_f32();
                let ids = self.bufs[topk_ids].as_u32();
                let wts = self.bufs[topk_weights].as_f32();
                let o = self.bufs[out].as_f32_mut();
                let simd = self.simd;
                let mut act_buf = vec![0.0f32; mi];

                for b in 0..batch {
                    let xr = &inp[b * hs..(b + 1) * hs];
                    let or = &mut o[b * hs..(b + 1) * hs];
                    or.fill(0.0);
                    for k_i in 0..tk {
                        let eid = ids[b * tk + k_i] as usize;
                        let wt = wts[b * tk + k_i];
                        match gate_up_weight {
                            WeightRef::Q4 { qs, scales } => {
                                let q = self.bufs[qs].as_u32();
                                let s = self.bufs[scales].as_f32();
                                let groups = hs / 32;
                                let u32s = hs / 8;
                                let e_row_base = eid * 2 * mi;
                                for r in 0..mi {
                                    let gr = e_row_base + r;
                                    let ur = e_row_base + mi + r;
                                    let gv = dot_q4_g32(simd, &q[gr * u32s..(gr + 1) * u32s], &s[gr * groups..(gr + 1) * groups], xr, groups);
                                    let uv = dot_q4_g32(simd, &q[ur * u32s..(ur + 1) * u32s], &s[ur * groups..(ur + 1) * groups], xr, groups);
                                    act_buf[r] = apply_act(gv, act) * uv;
                                }
                            }
                            WeightRef::Bf16(wb) => {
                                let w = self.bufs[wb].as_u16();
                                let e_row_base = eid * 2 * mi;
                                for r in 0..mi {
                                    let gr = e_row_base + r;
                                    let ur = e_row_base + mi + r;
                                    let gv = dot_bf16(simd, &w[gr * hs..(gr + 1) * hs], xr);
                                    let uv = dot_bf16(simd, &w[ur * hs..(ur + 1) * hs], xr);
                                    act_buf[r] = apply_act(gv, act) * uv;
                                }
                            }
                        }
                        match down_weight {
                            WeightRef::Q4 { qs, scales } => {
                                let q = self.bufs[qs].as_u32();
                                let s = self.bufs[scales].as_f32();
                                let groups = mi / 32;
                                let u32s = mi / 8;
                                let e_row_base = eid * hs;
                                for r in 0..hs {
                                    let dr = e_row_base + r;
                                    let dv = dot_q4_g32(simd, &q[dr * u32s..(dr + 1) * u32s], &s[dr * groups..(dr + 1) * groups], &act_buf, groups);
                                    or[r] += dv * wt;
                                }
                            }
                            WeightRef::Bf16(wb) => {
                                let w = self.bufs[wb].as_u16();
                                let e_row_base = eid * hs;
                                for r in 0..hs {
                                    let dr = e_row_base + r;
                                    let dv = dot_bf16(simd, &w[dr * mi..(dr + 1) * mi], &act_buf);
                                    or[r] += dv * wt;
                                }
                            }
                        }
                    }
                }
            }
            CompiledOp::Argmax { out_idx, logits, n } => {
                let vocab = n as usize;
                let lg = self.bufs[logits].as_f32();
                let o = self.bufs[out_idx].as_u32_mut();
                for b in 0..batch {
                    let row = &lg[b * vocab..(b + 1) * vocab];
                    let mut best_i = 0u32;
                    let mut best_v = f32::NEG_INFINITY;
                    for (i, &v) in row.iter().enumerate() {
                        if v > best_v {
                            best_v = v;
                            best_i = i as u32;
                        }
                    }
                    o[b] = best_i;
                }
            }
        }
        Ok(())
    }
}

impl GpuBackend for CpuSimdBackend {
    fn info(&self) -> &BackendInfo {
        &self.info
    }

    fn bind_thread(&self) -> Result<(), String> {
        Ok(())
    }

    fn memory_info(&self) -> (u64, u64) {
        (self.allocated_bytes as u64, self.total_ram_bytes)
    }

    fn alloc(&mut self, bytes: usize) -> Result<GpuBuf, String> {
        let id = self.bufs.len();
        let sz = bytes.max(16);
        self.bufs.push(CpuBuf::new(sz));
        self.allocated_bytes = self.allocated_bytes.saturating_add(sz);
        Ok(id)
    }

    fn copy_htod(&self, dst: GpuBuf, src: &[u8]) -> Result<(), String> {
        let buf = self.bufs[dst].as_bytes_mut();
        if src.len() > buf.len() {
            return Err(format!("CPU copy_htod overflow: {} > {}", src.len(), buf.len()));
        }
        buf[..src.len()].copy_from_slice(src);
        Ok(())
    }

    fn copy_dtoh(&self, dst: &mut [u8], src: GpuBuf) -> Result<(), String> {
        let buf = self.bufs[src].as_bytes();
        if dst.len() > buf.len() {
            return Err(format!("CPU copy_dtoh overflow: {} > {}", dst.len(), buf.len()));
        }
        dst.copy_from_slice(&buf[..dst.len()]);
        Ok(())
    }

    fn synthesize_and_compile(&mut self, _head_dims: &[u32]) -> Result<(Vec<u8>, &'static str, f64), String> {
        Ok((
            format!("airlith-cpu-simd:{}", self.info.arch_tag).into_bytes(),
            "cpu_simd_plan.txt",
            0.0,
        ))
    }

    fn gemv_candidates(&self, quant: QuantMode) -> Vec<GemvConfig> {
        match quant {
            QuantMode::Int4 => vec![GemvConfig {
                id: 0,
                name: "cpu_simd_q4_g32",
                param_a: self.threads as u32,
                param_b: 32,
                vec_width: 32,
                rows_per_group: 1,
                use_subgroup: false,
                is_q4: true,
            }],
            QuantMode::Bf16 => vec![GemvConfig {
                id: 0,
                name: "cpu_simd_bf16",
                param_a: self.threads as u32,
                param_b: 1,
                vec_width: 1,
                rows_per_group: 1,
                use_subgroup: false,
                is_q4: false,
            }],
        }
    }

    fn set_active_gemv(&mut self, _wide_cfg: GemvConfig, _narrow_cfg: GemvConfig) -> Result<(), String> {
        Ok(())
    }

    fn run_and_time_gemv(
        &self,
        _cfg: GemvConfig,
        out: GpuBuf,
        x: GpuBuf,
        w: WeightRef,
        bias: Option<GpuBuf>,
        out_dim: u32,
        in_dim: u32,
        iters: usize,
    ) -> Result<f32, String> {
        let op = CompiledOp::TileGEMM {
            out,
            input: x,
            weight: w,
            bias,
            out_dim,
            in_dim,
        };
        let t0 = Instant::now();
        for _ in 0..iters.max(1) {
            self.exec_op(&op, &[], 1, 0)?;
        }
        Ok((t0.elapsed().as_secs_f64() * 1000.0) as f32 / (iters.max(1) as f32))
    }

    fn compile_execution_plan(
        &mut self,
        layer_ops: &[CompiledOp],
        head_ops: &[CompiledOp],
        argmax_buf: GpuBuf,
    ) -> Result<String, String> {
        self.layer_ops = layer_ops.to_vec();
        self.head_ops = head_ops.to_vec();
        self.argmax_out_buf = argmax_buf;
        Ok(format!("cpu-simd({})", self.info.arch_tag))
    }

    fn run_batch(
        &mut self,
        meta: &[BatchTokenMeta],
        head_src_row: u32,
        head_count: u32,
    ) -> Result<Vec<u32>, String> {
        let batch = meta.len();
        if batch == 0 {
            return Ok(Vec::new());
        }
        for op in &self.layer_ops {
            self.exec_op(op, meta, batch, 0)?;
        }
        if head_count > 0 {
            let hc = head_count as usize;
            let src_row = head_src_row as usize;
            let head_meta = &meta[src_row..(src_row + hc).min(meta.len())];
            for op in &self.head_ops {
                let row_off = match op {
                    CompiledOp::FusedRMSNorm { .. } | CompiledOp::LayerNorm { .. } => src_row,
                    _ => 0,
                };
                self.exec_op(op, head_meta, hc, row_off)?;
            }
            let out_u32 = self.bufs[self.argmax_out_buf].as_u32();
            Ok(out_u32[..hc].to_vec())
        } else {
            Ok(Vec::new())
        }
    }

    fn run_ops_slice(&mut self, ops: &[CompiledOp], meta: &[BatchTokenMeta]) -> Result<(), String> {
        let batch = meta.len();
        if batch == 0 {
            return Ok(());
        }
        for op in ops {
            self.exec_op(op, meta, batch, 0)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::quantize_bf16_to_q4_g32;

    #[test]
    fn simd_q4_g32_and_bf16_match_scalar_exactly() {
        let (simd, _tag) = detect_simd_level();
        let out_dim = 16usize;
        let in_dim = 128usize;

        let mut bf16_bytes = Vec::with_capacity(out_dim * in_dim * 2);
        for r in 0..out_dim {
            for k in 0..in_dim {
                let v = (((r * 131 + k * 17) as f32) * 0.031).sin() * 0.75;
                bf16_bytes.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
        }
        let x: Vec<f32> = (0..in_dim).map(|k| ((k as f32) * 0.073).cos() * 0.5).collect();

        // BF16 SIMD vs scalar
        let w_u16: Vec<u16> = bf16_bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        for r in 0..out_dim {
            let w_row = &w_u16[r * in_dim..(r + 1) * in_dim];
            let s_ref = dot_bf16_scalar(w_row, &x);
            let s_simd = dot_bf16(simd, w_row, &x);
            assert!(
                (s_ref - s_simd).abs() < 1e-4,
                "BF16 mismatch row={r}: scalar={s_ref} simd={s_simd}"
            );
        }

        // Q4_G32 SIMD vs scalar
        let q4 = quantize_bf16_to_q4_g32(&bf16_bytes, out_dim, in_dim);
        let qs_u32: Vec<u32> = q4
            .qs_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let sc_f32: Vec<f32> = q4
            .scales_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let groups = in_dim / 32;
        let u32s = in_dim / 8;
        for r in 0..out_dim {
            let qr = &qs_u32[r * u32s..(r + 1) * u32s];
            let sr = &sc_f32[r * groups..(r + 1) * groups];
            let s_ref = dot_q4_g32_scalar(qr, sr, &x, groups);
            let s_simd = dot_q4_g32(simd, qr, sr, &x, groups);
            assert!(
                (s_ref - s_simd).abs() < 1e-4,
                "Q4_G32 mismatch row={r}: scalar={s_ref} simd={s_simd}"
            );
        }
    }
}
