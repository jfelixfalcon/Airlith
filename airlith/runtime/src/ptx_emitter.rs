//! Pure-Rust Direct PTX Virtual Assembly Synthesizer (v0.4.0 — Q4_G32 INT4 + Continuous Batching).
//!
//! ZERO nvcc, ZERO LLVM, ZERO cuBLAS!
//! Supports BOTH raw BF16 AND on-the-fly Group-32 INT4 (`Q4_G32`) weights with:
//!   - 128-bit `ld.global.v4.u32` Q4 (32 weights/thread = 1 full group per instruction!)
//!   - Batched GEMM tiles (`BT=1, 4, 8` via `grid.y = ceil(B / BT)`) for chunked prefill AND continuous batching
//!   - Fused `ResidualAdd + RMSNorm` and Fused `Gate + Up + SwiGLU` (both BF16 & Q4_G32, batched!)
//!   - Batched `Embed`, `RoPE`, `KVWritePaged`, `PagedAttn` (multi-slot block tables!), and 2-stage parallel `Argmax`

use crate::backend::{GemvConfig, QuantMode};

pub fn cuda_gemv_candidates(quant: QuantMode) -> Vec<GemvConfig> {
    match quant {
        QuantMode::Bf16 => vec![
            GemvConfig { id: 0, name: "gemv_bf16_w4_scalar",   param_a: 4, param_b: 32, vec_width: 1, rows_per_group: 1, use_subgroup: true, is_q4: false },
            GemvConfig { id: 1, name: "gemv_bf16_w4_vec2",     param_a: 4, param_b: 32, vec_width: 2, rows_per_group: 1, use_subgroup: true, is_q4: false },
            GemvConfig { id: 2, name: "gemv_bf16_w4_vec4",     param_a: 4, param_b: 32, vec_width: 4, rows_per_group: 1, use_subgroup: true, is_q4: false },
            GemvConfig { id: 3, name: "gemv_bf16_w4_vec4_mr2", param_a: 4, param_b: 32, vec_width: 4, rows_per_group: 2, use_subgroup: true, is_q4: false },
            GemvConfig { id: 4, name: "gemv_bf16_w2_vec8",     param_a: 2, param_b: 32, vec_width: 8, rows_per_group: 1, use_subgroup: true, is_q4: false },
            GemvConfig { id: 5, name: "gemv_bf16_w4_vec8_mr2", param_a: 4, param_b: 32, vec_width: 8, rows_per_group: 2, use_subgroup: true, is_q4: false },
            GemvConfig { id: 6, name: "gemv_bf16_w8_vec8_mr2", param_a: 8, param_b: 32, vec_width: 8, rows_per_group: 2, use_subgroup: true, is_q4: false },
        ],
        QuantMode::Int4 => vec![
            GemvConfig { id: 0, name: "gemv_q4_w4_u32",     param_a: 4, param_b: 32, vec_width: 8,  rows_per_group: 1, use_subgroup: true, is_q4: true },
            GemvConfig { id: 1, name: "gemv_q4_w2_u32",     param_a: 2, param_b: 32, vec_width: 8,  rows_per_group: 1, use_subgroup: true, is_q4: true },
            GemvConfig { id: 2, name: "gemv_q4_w8_u32",     param_a: 8, param_b: 32, vec_width: 8,  rows_per_group: 1, use_subgroup: true, is_q4: true },
            GemvConfig { id: 3, name: "gemv_q4_w4_v4u32",   param_a: 4, param_b: 32, vec_width: 32, rows_per_group: 1, use_subgroup: true, is_q4: true },
            GemvConfig { id: 4, name: "gemv_q4_w2_v4u32",   param_a: 2, param_b: 32, vec_width: 32, rows_per_group: 1, use_subgroup: true, is_q4: true },
            GemvConfig { id: 5, name: "gemv_q4_w8_v4u32",   param_a: 8, param_b: 32, vec_width: 32, rows_per_group: 1, use_subgroup: true, is_q4: true },
            GemvConfig { id: 6, name: "gemv_q4_w4_u32_mr2", param_a: 4, param_b: 32, vec_width: 8,  rows_per_group: 2, use_subgroup: true, is_q4: true },
        ],
    }
}

fn emit_bf16_gemv_scalar_or_vec2(cfg: GemvConfig) -> String {
    let fname = cfg.name;
    let wpb = cfg.param_a;
    if cfg.vec_width == 1 {
        format!(
            r#"
.visible .entry {fname}(
    .param .u64 p_out, .param .u64 p_x, .param .u64 p_w, .param .u64 p_bias,
    .param .u32 p_out_dim, .param .u32 p_in_dim
) {{
    .reg .u32 %r<16>; .reg .u16 %rs<4>; .reg .u64 %rd<12>; .reg .f32 %f<10>; .reg .pred %p<6>;
    ld.param.u64 %rd0, [p_out]; ld.param.u64 %rd1, [p_x]; ld.param.u64 %rd2, [p_w]; ld.param.u64 %rd3, [p_bias];
    ld.param.u32 %r0, [p_out_dim]; ld.param.u32 %r1, [p_in_dim];
    mov.u32 %r2, %tid.x; shr.u32 %r3, %r2, 5; and.b32 %r4, %r2, 31; mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r6, %r5, {wpb}, %r3; setp.ge.u32 %p0, %r6, %r0; @%p0 bra DONE;
    mul.wide.u32 %rd4, %r6, %r1; shl.b64 %rd4, %rd4, 1; add.u64 %rd5, %rd2, %rd4;
    mov.f32 %f0, 0f00000000; mov.u32 %r7, %r4;
LOOP:
    setp.ge.u32 %p1, %r7, %r1; @%p1 bra REDUCE;
    cvt.u64.u32 %rd6, %r7; shl.b64 %rd7, %rd6, 1; add.u64 %rd8, %rd5, %rd7;
    ld.global.u16 %rs0, [%rd8]; cvt.u32.u16 %r8, %rs0; shl.b32 %r8, %r8, 16; mov.b32 %f1, %r8;
    shl.b64 %rd9, %rd6, 2; add.u64 %rd10, %rd1, %rd9; ld.global.f32 %f2, [%rd10];
    fma.rn.f32 %f0, %f1, %f2, %f0; add.u32 %r7, %r7, 32; bra LOOP;
REDUCE:
    mov.b32 %r9, %f0; shfl.sync.bfly.b32 %r10, %r9, 16, 31, 0xffffffff; mov.b32 %f3, %r10; add.f32 %f0, %f0, %f3;
    mov.b32 %r9, %f0; shfl.sync.bfly.b32 %r10, %r9,  8, 31, 0xffffffff; mov.b32 %f3, %r10; add.f32 %f0, %f0, %f3;
    mov.b32 %r9, %f0; shfl.sync.bfly.b32 %r10, %r9,  4, 31, 0xffffffff; mov.b32 %f3, %r10; add.f32 %f0, %f0, %f3;
    mov.b32 %r9, %f0; shfl.sync.bfly.b32 %r10, %r9,  2, 31, 0xffffffff; mov.b32 %f3, %r10; add.f32 %f0, %f0, %f3;
    mov.b32 %r9, %f0; shfl.sync.bfly.b32 %r10, %r9,  1, 31, 0xffffffff; mov.b32 %f3, %r10; add.f32 %f0, %f0, %f3;
    setp.ne.u32 %p2, %r4, 0; @%p2 bra DONE;
    setp.eq.u64 %p3, %rd3, 0; @%p3 bra STORE;
    cvt.u64.u32 %rd6, %r6; shl.b64 %rd7, %rd6, 1; add.u64 %rd8, %rd3, %rd7;
    ld.global.u16 %rs1, [%rd8]; cvt.u32.u16 %r11, %rs1; shl.b32 %r11, %r11, 16; mov.b32 %f4, %r11; add.f32 %f0, %f0, %f4;
STORE:
    cvt.u64.u32 %rd6, %r6; shl.b64 %rd7, %rd6, 2; add.u64 %rd8, %rd0, %rd7; st.global.f32 [%rd8], %f0;
DONE: ret;
}}
"#
        )
    } else {
        format!(
            r#"
.visible .entry {fname}(
    .param .u64 p_out, .param .u64 p_x, .param .u64 p_w, .param .u64 p_bias,
    .param .u32 p_out_dim, .param .u32 p_in_dim
) {{
    .reg .u32 %r<18>; .reg .u16 %rs<4>; .reg .u64 %rd<12>; .reg .f32 %f<12>; .reg .pred %p<6>;
    ld.param.u64 %rd0, [p_out]; ld.param.u64 %rd1, [p_x]; ld.param.u64 %rd2, [p_w]; ld.param.u64 %rd3, [p_bias];
    ld.param.u32 %r0, [p_out_dim]; ld.param.u32 %r1, [p_in_dim];
    mov.u32 %r2, %tid.x; shr.u32 %r3, %r2, 5; and.b32 %r4, %r2, 31; mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r6, %r5, {wpb}, %r3; setp.ge.u32 %p0, %r6, %r0; @%p0 bra DONE;
    mul.wide.u32 %rd4, %r6, %r1; shl.b64 %rd4, %rd4, 1; add.u64 %rd5, %rd2, %rd4;
    mov.f32 %f0, 0f00000000; shl.b32 %r7, %r4, 1;
LOOP:
    setp.ge.u32 %p1, %r7, %r1; @%p1 bra REDUCE;
    cvt.u64.u32 %rd6, %r7; shl.b64 %rd7, %rd6, 1; add.u64 %rd8, %rd5, %rd7;
    ld.global.u32 %r8, [%rd8]; shl.b32 %r12, %r8, 16; and.b32 %r13, %r8, 0xffff0000;
    mov.b32 %f1, %r12; mov.b32 %f2, %r13;
    shl.b64 %rd9, %rd6, 2; add.u64 %rd10, %rd1, %rd9; ld.global.v2.f32 {{%f3, %f4}}, [%rd10];
    fma.rn.f32 %f0, %f1, %f3, %f0; fma.rn.f32 %f0, %f2, %f4, %f0; add.u32 %r7, %r7, 64; bra LOOP;
REDUCE:
    mov.b32 %r9, %f0; shfl.sync.bfly.b32 %r10, %r9, 16, 31, 0xffffffff; mov.b32 %f5, %r10; add.f32 %f0, %f0, %f5;
    mov.b32 %r9, %f0; shfl.sync.bfly.b32 %r10, %r9,  8, 31, 0xffffffff; mov.b32 %f5, %r10; add.f32 %f0, %f0, %f5;
    mov.b32 %r9, %f0; shfl.sync.bfly.b32 %r10, %r9,  4, 31, 0xffffffff; mov.b32 %f5, %r10; add.f32 %f0, %f0, %f5;
    mov.b32 %r9, %f0; shfl.sync.bfly.b32 %r10, %r9,  2, 31, 0xffffffff; mov.b32 %f5, %r10; add.f32 %f0, %f0, %f5;
    mov.b32 %r9, %f0; shfl.sync.bfly.b32 %r10, %r9,  1, 31, 0xffffffff; mov.b32 %f5, %r10; add.f32 %f0, %f0, %f5;
    setp.ne.u32 %p2, %r4, 0; @%p2 bra DONE;
    setp.eq.u64 %p3, %rd3, 0; @%p3 bra STORE;
    cvt.u64.u32 %rd6, %r6; shl.b64 %rd7, %rd6, 1; add.u64 %rd8, %rd3, %rd7;
    ld.global.u16 %rs1, [%rd8]; cvt.u32.u16 %r11, %rs1; shl.b32 %r11, %r11, 16; mov.b32 %f6, %r11; add.f32 %f0, %f0, %f6;
STORE:
    cvt.u64.u32 %rd6, %r6; shl.b64 %rd7, %rd6, 2; add.u64 %rd8, %rd0, %rd7; st.global.f32 [%rd8], %f0;
DONE: ret;
}}
"#
        )
    }
}

fn emit_bf16_gemv_vec(cfg: GemvConfig) -> String {
    let fname = cfg.name;
    let wpb = cfg.param_a;
    let mr = cfg.rows_per_group;
    let rows_per_cta = wpb * mr;
    let is_v8 = cfg.vec_width == 8;
    let k_shift = if is_v8 { 3 } else { 2 };
    let k_step = if is_v8 { 256 } else { 128 };
    let w_step_bytes = k_step * 2;
    let x_step_bytes = k_step * 4;

    let mut s = format!(
        r#"
.visible .entry {fname}(
    .param .u64 p_out, .param .u64 p_x, .param .u64 p_w, .param .u64 p_bias,
    .param .u32 p_out_dim, .param .u32 p_in_dim
) {{
    .reg .u32 %r<32>; .reg .u16 %rs<4>; .reg .u64 %rd<16>;
    .reg .f32 %fx<8>; .reg .f32 %fw<8>; .reg .f32 %fa<4>; .reg .f32 %fb<4>; .reg .f32 %ft<4>;
    .reg .pred %p<10>;
    ld.param.u64 %rd0, [p_out]; ld.param.u64 %rd1, [p_x]; ld.param.u64 %rd2, [p_w]; ld.param.u64 %rd3, [p_bias];
    ld.param.u32 %r0, [p_out_dim]; ld.param.u32 %r1, [p_in_dim];
    mov.u32 %r2, %tid.x; shr.u32 %r3, %r2, 5; and.b32 %r4, %r2, 31; mov.u32 %r5, %ctaid.x;
    mul.lo.u32 %r6, %r5, {rows_per_cta}; mad.lo.u32 %r6, %r3, {mr}, %r6;
    setp.ge.u32 %p0, %r6, %r0; @%p0 bra DONE;
    cvt.u64.u32 %rd4, %r1; shl.b64 %rd4, %rd4, 1;
    shl.b32 %r7, %r4, {k_shift}; cvt.u64.u32 %rd5, %r7;
    shl.b64 %rd6, %rd5, 1; shl.b64 %rd7, %rd5, 2; add.u64 %rd8, %rd1, %rd7;
    mul.wide.u32 %rd9, %r6, %r1; shl.b64 %rd9, %rd9, 1; add.u64 %rd9, %rd9, %rd6; add.u64 %rd10, %rd2, %rd9;
"#
    );
    for r in 0..mr {
        let p_idx = 2 + r;
        let rd_idx = 10 + r;
        if r > 0 {
            s.push_str(&format!(
                "    add.u32 %r{}, %r6, {r}; setp.lt.u32 %p{p_idx}, %r{}, %r0; add.u64 %rd{rd_idx}, %rd{}, %rd4;\n",
                20 + r, 20 + r, rd_idx - 1
            ));
        } else {
            s.push_str(&format!("    setp.lt.u32 %p{p_idx}, %r6, %r0;\n"));
        }
        s.push_str(&format!("    mov.f32 %fa{r}, 0f00000000; mov.f32 %fb{r}, 0f00000000;\n"));
    }
    s.push_str("LOOP:\n    setp.ge.u32 %p1, %r7, %r1; @%p1 bra REDUCE;\n");
    s.push_str("    ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd8];\n");
    if is_v8 {
        s.push_str("    ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd8 + 16];\n");
    }
    for r in 0..mr {
        let p_idx = 2 + r;
        let rd_idx = 10 + r;
        if is_v8 {
            s.push_str(&format!(
                r#"    @%p{p_idx} ld.global.v4.u32 {{%r10, %r11, %r12, %r13}}, [%rd{rd_idx}];
    @%p{p_idx} shl.b32 %r14, %r10, 16; @%p{p_idx} and.b32 %r15, %r10, 0xffff0000; @%p{p_idx} mov.b32 %fw0, %r14; @%p{p_idx} mov.b32 %fw1, %r15;
    @%p{p_idx} shl.b32 %r14, %r11, 16; @%p{p_idx} and.b32 %r15, %r11, 0xffff0000; @%p{p_idx} mov.b32 %fw2, %r14; @%p{p_idx} mov.b32 %fw3, %r15;
    @%p{p_idx} shl.b32 %r14, %r12, 16; @%p{p_idx} and.b32 %r15, %r12, 0xffff0000; @%p{p_idx} mov.b32 %fw4, %r14; @%p{p_idx} mov.b32 %fw5, %r15;
    @%p{p_idx} shl.b32 %r14, %r13, 16; @%p{p_idx} and.b32 %r15, %r13, 0xffff0000; @%p{p_idx} mov.b32 %fw6, %r14; @%p{p_idx} mov.b32 %fw7, %r15;
    @%p{p_idx} fma.rn.f32 %fa{r}, %fw0, %fx0, %fa{r}; @%p{p_idx} fma.rn.f32 %fb{r}, %fw1, %fx1, %fb{r};
    @%p{p_idx} fma.rn.f32 %fa{r}, %fw2, %fx2, %fa{r}; @%p{p_idx} fma.rn.f32 %fb{r}, %fw3, %fx3, %fb{r};
    @%p{p_idx} fma.rn.f32 %fa{r}, %fw4, %fx4, %fa{r}; @%p{p_idx} fma.rn.f32 %fb{r}, %fw5, %fx5, %fb{r};
    @%p{p_idx} fma.rn.f32 %fa{r}, %fw6, %fx6, %fa{r}; @%p{p_idx} fma.rn.f32 %fb{r}, %fw7, %fx7, %fb{r};
    add.u64 %rd{rd_idx}, %rd{rd_idx}, {w_step_bytes};
"#
            ));
        } else {
            s.push_str(&format!(
                r#"    @%p{p_idx} ld.global.v2.u32 {{%r10, %r11}}, [%rd{rd_idx}];
    @%p{p_idx} shl.b32 %r14, %r10, 16; @%p{p_idx} and.b32 %r15, %r10, 0xffff0000; @%p{p_idx} mov.b32 %fw0, %r14; @%p{p_idx} mov.b32 %fw1, %r15;
    @%p{p_idx} shl.b32 %r14, %r11, 16; @%p{p_idx} and.b32 %r15, %r11, 0xffff0000; @%p{p_idx} mov.b32 %fw2, %r14; @%p{p_idx} mov.b32 %fw3, %r15;
    @%p{p_idx} fma.rn.f32 %fa{r}, %fw0, %fx0, %fa{r}; @%p{p_idx} fma.rn.f32 %fb{r}, %fw1, %fx1, %fb{r};
    @%p{p_idx} fma.rn.f32 %fa{r}, %fw2, %fx2, %fa{r}; @%p{p_idx} fma.rn.f32 %fb{r}, %fw3, %fx3, %fb{r};
    add.u64 %rd{rd_idx}, %rd{rd_idx}, {w_step_bytes};
"#
            ));
        }
    }
    s.push_str(&format!(
        "    add.u64 %rd8, %rd8, {x_step_bytes}; add.u32 %r7, %r7, {k_step}; bra LOOP;\nREDUCE:\n"
    ));
    for r in 0..mr {
        s.push_str(&format!(
            r#"    add.f32 %fa{r}, %fa{r}, %fb{r};
    mov.b32 %r16, %fa{r}; shfl.sync.bfly.b32 %r17, %r16, 16, 31, 0xffffffff; mov.b32 %ft0, %r17; add.f32 %fa{r}, %fa{r}, %ft0;
    mov.b32 %r16, %fa{r}; shfl.sync.bfly.b32 %r17, %r16,  8, 31, 0xffffffff; mov.b32 %ft0, %r17; add.f32 %fa{r}, %fa{r}, %ft0;
    mov.b32 %r16, %fa{r}; shfl.sync.bfly.b32 %r17, %r16,  4, 31, 0xffffffff; mov.b32 %ft0, %r17; add.f32 %fa{r}, %fa{r}, %ft0;
    mov.b32 %r16, %fa{r}; shfl.sync.bfly.b32 %r17, %r16,  2, 31, 0xffffffff; mov.b32 %ft0, %r17; add.f32 %fa{r}, %fa{r}, %ft0;
    mov.b32 %r16, %fa{r}; shfl.sync.bfly.b32 %r17, %r16,  1, 31, 0xffffffff; mov.b32 %ft0, %r17; add.f32 %fa{r}, %fa{r}, %ft0;
"#
        ));
    }
    s.push_str("    setp.ne.u32 %p7, %r4, 0; @%p7 bra DONE; setp.ne.u64 %p8, %rd3, 0;\n");
    for r in 0..mr {
        let p_idx = 2 + r;
        s.push_str(&format!(
            r#"    @!%p{p_idx} bra SKIP_S_{r}; add.u32 %r18, %r6, {r};
    @!%p8 bra DO_S_{r}; cvt.u64.u32 %rd5, %r18; shl.b64 %rd6, %rd5, 1; add.u64 %rd7, %rd3, %rd6;
    ld.global.u16 %rs0, [%rd7]; cvt.u32.u16 %r19, %rs0; shl.b32 %r19, %r19, 16; mov.b32 %ft1, %r19; add.f32 %fa{r}, %fa{r}, %ft1;
DO_S_{r}: cvt.u64.u32 %rd5, %r18; shl.b64 %rd6, %rd5, 2; add.u64 %rd7, %rd0, %rd6; st.global.f32 [%rd7], %fa{r};
SKIP_S_{r}:
"#
        ));
    }
    s.push_str("DONE: ret;\n}\n");
    s
}

/// Helper: PTX code to unpack 1 u32 (8 INT4 nibbles) * scale and FMA against %fx0..%fx7 into (%fa, %fb)
fn ptx_q4_dot8(word_reg: &str, scale_reg: &str, neg8s_reg: &str, fa: &str, fb: &str) -> String {
    // w_k = fma(f32(nibble_k), scale, -8.0*scale) -> dot += w_k * x_k
    let mut s = String::new();
    for n in 0..8u32 {
        let shift = n * 4;
        let acc = if n % 2 == 0 { fa } else { fb };
        if shift == 0 {
            s.push_str(&format!("    and.b32 %r28, {word_reg}, 15;\n"));
        } else {
            s.push_str(&format!("    shr.u32 %r28, {word_reg}, {shift}; and.b32 %r28, %r28, 15;\n"));
        }
        s.push_str(&format!(
            "    cvt.rn.f32.u32 %fw0, %r28; fma.rn.f32 %fw0, %fw0, {scale_reg}, {neg8s_reg}; fma.rn.f32 {acc}, %fw0, %fx{n}, {acc};\n"
        ));
    }
    s
}

/// Group-32 INT4 (`Q4_G32`) GEMV for B=1 (`u32` = 8 nibbles/thread OR `v4.u32` = 32 nibbles = 1 full group/thread!).
fn emit_q4_gemv(cfg: GemvConfig) -> String {
    let fname = cfg.name;
    let wpb = cfg.param_a;
    let mr = cfg.rows_per_group;
    let rows_per_cta = wpb * mr;

    if cfg.vec_width == 32 {
        // 128-bit ld.global.v4.u32: 1 thread = 1 full group of 32 weights!
        // For in_dim = 896 (28 groups), ONE 32-thread warp finishes the entire row in 1 step!
        let dot_w0 = ptx_q4_dot8("%r10", "%fs0", "%fs1", "%fa0", "%fb0");
        let dot_w1 = ptx_q4_dot8("%r11", "%fs0", "%fs1", "%fa0", "%fb0");
        let dot_w2 = ptx_q4_dot8("%r12", "%fs0", "%fs1", "%fa0", "%fb0");
        let dot_w3 = ptx_q4_dot8("%r13", "%fs0", "%fs1", "%fa0", "%fb0");
        return format!(
            r#"
.visible .entry {fname}(
    .param .u64 p_out, .param .u64 p_x, .param .u64 p_qs, .param .u64 p_scales, .param .u64 p_bias,
    .param .u32 p_out_dim, .param .u32 p_in_dim
) {{
    .reg .u32 %r<32>; .reg .u16 %rs<4>; .reg .u64 %rd<14>;
    .reg .f32 %fx<8>; .reg .f32 %fw<2>; .reg .f32 %fa<2>; .reg .f32 %fb<2>; .reg .f32 %fs<2>; .reg .f32 %ft<2>;
    .reg .pred %p<6>;
    ld.param.u64 %rd0, [p_out]; ld.param.u64 %rd1, [p_x]; ld.param.u64 %rd2, [p_qs];
    ld.param.u64 %rd3, [p_scales]; ld.param.u64 %rd4, [p_bias];
    ld.param.u32 %r0, [p_out_dim]; ld.param.u32 %r1, [p_in_dim];
    mov.u32 %r2, %tid.x; shr.u32 %r3, %r2, 5; and.b32 %r4, %r2, 31; mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r6, %r5, {wpb}, %r3; setp.ge.u32 %p0, %r6, %r0; @%p0 bra DONE;
    shr.u32 %r7, %r1, 5;              // num_groups = in_dim / 32
    mul.wide.u32 %rd5, %r6, %r7;      // row * num_groups
    shl.b64 %rd6, %rd5, 4; add.u64 %rd7, %rd2, %rd6; // qs_row (16 bytes/group)
    shl.b64 %rd8, %rd5, 2; add.u64 %rd9, %rd3, %rd8; // scales_row (4 bytes/group)
    mov.f32 %fa0, 0f00000000; mov.f32 %fb0, 0f00000000;
    mov.u32 %r8, %r4;                 // g = lane
LOOP:
    setp.ge.u32 %p1, %r8, %r7; @%p1 bra REDUCE;
    cvt.u64.u32 %rd10, %r8;
    shl.b64 %rd11, %rd10, 2; add.u64 %rd11, %rd9, %rd11;
    ld.global.f32 %fs0, [%rd11];      // scale
    mul.f32 %fs1, %fs0, 0fc1000000;   // -8.0 * scale
    shl.b64 %rd11, %rd10, 4; add.u64 %rd11, %rd7, %rd11;
    ld.global.v4.u32 {{%r10, %r11, %r12, %r13}}, [%rd11]; // 32 nibbles in ONE 128-bit load!
    shl.b64 %rd12, %rd10, 7; add.u64 %rd12, %rd1, %rd12;  // x + g * 128 bytes (32 f32)
    ld.global.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd12];
    ld.global.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd12 + 16];
{dot_w0}
    ld.global.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd12 + 32];
    ld.global.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd12 + 48];
{dot_w1}
    ld.global.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd12 + 64];
    ld.global.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd12 + 80];
{dot_w2}
    ld.global.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd12 + 96];
    ld.global.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd12 + 112];
{dot_w3}
    add.u32 %r8, %r8, 32; bra LOOP;
REDUCE:
    add.f32 %fa0, %fa0, %fb0;
    mov.b32 %r14, %fa0; shfl.sync.bfly.b32 %r15, %r14, 16, 31, 0xffffffff; mov.b32 %ft0, %r15; add.f32 %fa0, %fa0, %ft0;
    mov.b32 %r14, %fa0; shfl.sync.bfly.b32 %r15, %r14,  8, 31, 0xffffffff; mov.b32 %ft0, %r15; add.f32 %fa0, %fa0, %ft0;
    mov.b32 %r14, %fa0; shfl.sync.bfly.b32 %r15, %r14,  4, 31, 0xffffffff; mov.b32 %ft0, %r15; add.f32 %fa0, %fa0, %ft0;
    mov.b32 %r14, %fa0; shfl.sync.bfly.b32 %r15, %r14,  2, 31, 0xffffffff; mov.b32 %ft0, %r15; add.f32 %fa0, %fa0, %ft0;
    mov.b32 %r14, %fa0; shfl.sync.bfly.b32 %r15, %r14,  1, 31, 0xffffffff; mov.b32 %ft0, %r15; add.f32 %fa0, %fa0, %ft0;
    setp.ne.u32 %p2, %r4, 0; @%p2 bra DONE;
    setp.eq.u64 %p3, %rd4, 0; @%p3 bra STORE;
    cvt.u64.u32 %rd10, %r6; shl.b64 %rd11, %rd10, 1; add.u64 %rd11, %rd4, %rd11;
    ld.global.u16 %rs0, [%rd11]; cvt.u32.u16 %r16, %rs0; shl.b32 %r16, %r16, 16; mov.b32 %ft1, %r16; add.f32 %fa0, %fa0, %ft1;
STORE:
    cvt.u64.u32 %rd10, %r6; shl.b64 %rd11, %rd10, 2; add.u64 %rd11, %rd0, %rd11; st.global.f32 [%rd11], %fa0;
DONE: ret;
}}
"#
        );
    }

    // u32 (8 nibbles/thread, mr = 1 or 2)
    let mut s = format!(
        r#"
.visible .entry {fname}(
    .param .u64 p_out, .param .u64 p_x, .param .u64 p_qs, .param .u64 p_scales, .param .u64 p_bias,
    .param .u32 p_out_dim, .param .u32 p_in_dim
) {{
    .reg .u32 %r<32>; .reg .u16 %rs<4>; .reg .u64 %rd<16>;
    .reg .f32 %fx<8>; .reg .f32 %fw<2>; .reg .f32 %fa<4>; .reg .f32 %fb<4>; .reg .f32 %fs<2>; .reg .f32 %ft<4>;
    .reg .pred %p<10>;
    ld.param.u64 %rd0, [p_out]; ld.param.u64 %rd1, [p_x]; ld.param.u64 %rd2, [p_qs];
    ld.param.u64 %rd3, [p_scales]; ld.param.u64 %rd4, [p_bias];
    ld.param.u32 %r0, [p_out_dim]; ld.param.u32 %r1, [p_in_dim];
    mov.u32 %r2, %tid.x; shr.u32 %r3, %r2, 5; and.b32 %r4, %r2, 31; mov.u32 %r5, %ctaid.x;
    mul.lo.u32 %r6, %r5, {rows_per_cta}; mad.lo.u32 %r6, %r3, {mr}, %r6;
    setp.ge.u32 %p0, %r6, %r0; @%p0 bra DONE;
    shr.u32 %r7, %r1, 3;              // in_u32 = in_dim / 8
    shr.u32 %r8, %r1, 5;              // num_groups = in_dim / 32
    cvt.u64.u32 %rd5, %r7; shl.b64 %rd5, %rd5, 2; // qs_row_bytes
    cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 2; // sc_row_bytes
    mul.wide.u32 %rd7, %r6, %r7; shl.b64 %rd7, %rd7, 2; add.u64 %rd10, %rd2, %rd7;
    mul.wide.u32 %rd8, %r6, %r8; shl.b64 %rd8, %rd8, 2; add.u64 %rd12, %rd3, %rd8;
"#
    );
    for r in 0..mr {
        let p_idx = 2 + r;
        let q_rd = 10 + r;
        let s_rd = 12 + r;
        if r > 0 {
            s.push_str(&format!(
                "    add.u32 %r{}, %r6, {r}; setp.lt.u32 %p{p_idx}, %r{}, %r0; add.u64 %rd{q_rd}, %rd{}, %rd5; add.u64 %rd{s_rd}, %rd{}, %rd6;\n",
                20 + r, 20 + r, q_rd - 1, s_rd - 1
            ));
        } else {
            s.push_str(&format!("    setp.lt.u32 %p{p_idx}, %r6, %r0;\n"));
        }
        s.push_str(&format!("    mov.f32 %fa{r}, 0f00000000; mov.f32 %fb{r}, 0f00000000;\n"));
    }
    s.push_str("    mov.u32 %r9, %r4;\nLOOP:\n    setp.ge.u32 %p1, %r9, %r7; @%p1 bra REDUCE;\n");
    s.push_str("    cvt.u64.u32 %rd9, %r9; shl.b64 %rd14, %rd9, 5; add.u64 %rd14, %rd1, %rd14;\n");
    s.push_str("    ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd14];\n");
    s.push_str("    ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd14 + 16];\n");
    s.push_str("    shl.b64 %rd14, %rd9, 2;\n    shr.u32 %r14, %r9, 2; cvt.u64.u32 %rd15, %r14; shl.b64 %rd15, %rd15, 2;\n");
    for r in 0..mr {
        let p_idx = 2 + r;
        let q_rd = 10 + r;
        let s_rd = 12 + r;
        let lbl = format!("SKIP_R_{r}");
        let dot = ptx_q4_dot8("%r10", "%fs0", "%fs1", &format!("%fa{r}"), &format!("%fb{r}"));
        s.push_str(&format!(
            r#"    @!%p{p_idx} bra {lbl};
    add.u64 %rd7, %rd{q_rd}, %rd14; ld.global.u32 %r10, [%rd7];
    add.u64 %rd8, %rd{s_rd}, %rd15; ld.global.f32 %fs0, [%rd8]; mul.f32 %fs1, %fs0, 0fc1000000;
{dot}{lbl}:
"#
        ));
    }
    s.push_str("    add.u32 %r9, %r9, 32; bra LOOP;\nREDUCE:\n");
    for r in 0..mr {
        s.push_str(&format!(
            r#"    add.f32 %fa{r}, %fa{r}, %fb{r};
    mov.b32 %r16, %fa{r}; shfl.sync.bfly.b32 %r17, %r16, 16, 31, 0xffffffff; mov.b32 %ft0, %r17; add.f32 %fa{r}, %fa{r}, %ft0;
    mov.b32 %r16, %fa{r}; shfl.sync.bfly.b32 %r17, %r16,  8, 31, 0xffffffff; mov.b32 %ft0, %r17; add.f32 %fa{r}, %fa{r}, %ft0;
    mov.b32 %r16, %fa{r}; shfl.sync.bfly.b32 %r17, %r16,  4, 31, 0xffffffff; mov.b32 %ft0, %r17; add.f32 %fa{r}, %fa{r}, %ft0;
    mov.b32 %r16, %fa{r}; shfl.sync.bfly.b32 %r17, %r16,  2, 31, 0xffffffff; mov.b32 %ft0, %r17; add.f32 %fa{r}, %fa{r}, %ft0;
    mov.b32 %r16, %fa{r}; shfl.sync.bfly.b32 %r17, %r16,  1, 31, 0xffffffff; mov.b32 %ft0, %r17; add.f32 %fa{r}, %fa{r}, %ft0;
"#
        ));
    }
    s.push_str("    setp.ne.u32 %p7, %r4, 0; @%p7 bra DONE; setp.ne.u64 %p8, %rd4, 0;\n");
    for r in 0..mr {
        let p_idx = 2 + r;
        s.push_str(&format!(
            r#"    @!%p{p_idx} bra SKIP_ST_{r}; add.u32 %r18, %r6, {r};
    @!%p8 bra DO_ST_{r}; cvt.u64.u32 %rd7, %r18; shl.b64 %rd7, %rd7, 1; add.u64 %rd7, %rd4, %rd7;
    ld.global.u16 %rs0, [%rd7]; cvt.u32.u16 %r19, %rs0; shl.b32 %r19, %r19, 16; mov.b32 %ft1, %r19; add.f32 %fa{r}, %fa{r}, %ft1;
DO_ST_{r}: cvt.u64.u32 %rd7, %r18; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7; st.global.f32 [%rd7], %fa{r};
SKIP_ST_{r}:
"#
        ));
    }
    s.push_str("DONE: ret;\n}\n");
    s
}

/// Batched Q4_G32 GEMM (`bt = 4` or `8`): reads each Q4 weight word ONCE across `bt` tokens!
/// Grid: `(ceil(out_dim / 4), ceil(B / bt), 1)`, Block: `(128, 1, 1)` (4 warps/CTA).
fn emit_q4_gemm_batched(bt: u32) -> String {
    let fname = format!("gemm_q4_bt{bt}");
    let mut s = format!(
        r#"
.visible .entry {fname}(
    .param .u64 p_out, .param .u64 p_x, .param .u64 p_qs, .param .u64 p_scales, .param .u64 p_bias,
    .param .u32 p_out_dim, .param .u32 p_in_dim, .param .u32 p_batch
) {{
    .reg .u32 %r<32>; .reg .u16 %rs<4>; .reg .u64 %rd<16>;
    .reg .f32 %fx<8>; .reg .f32 %fw<8>; .reg .f32 %fa<{bt}>; .reg .f32 %fs<2>; .reg .f32 %ft<4>;
    .reg .pred %p<14>;
    ld.param.u64 %rd0, [p_out]; ld.param.u64 %rd1, [p_x]; ld.param.u64 %rd2, [p_qs];
    ld.param.u64 %rd3, [p_scales]; ld.param.u64 %rd4, [p_bias];
    ld.param.u32 %r0, [p_out_dim]; ld.param.u32 %r1, [p_in_dim]; ld.param.u32 %r20, [p_batch];
    mov.u32 %r2, %tid.x; shr.u32 %r3, %r2, 5; and.b32 %r4, %r2, 31; mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r6, %r5, 4, %r3; setp.ge.u32 %p0, %r6, %r0; @%p0 bra DONE;
    mov.u32 %r21, %ctaid.y; mul.lo.u32 %r21, %r21, {bt}; // b_base
    shr.u32 %r7, %r1, 3;              // in_u32
    shr.u32 %r8, %r1, 5;              // num_groups
    mul.wide.u32 %rd5, %r6, %r7; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd2, %rd5; // qs_row
    mul.wide.u32 %rd6, %r6, %r8; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd3, %rd6; // sc_row
    cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 2; // x_stride_bytes = in_dim * 4
    cvt.u64.u32 %rd8, %r0; shl.b64 %rd8, %rd8, 2; // out_stride_bytes = out_dim * 4
    mul.wide.u32 %rd9, %r21, %r1; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd1, %rd9; // x_base_b0
"#
    );
    for t in 0..bt {
        s.push_str(&format!(
            "    add.u32 %r22, %r21, {t}; setp.lt.u32 %p{}, %r22, %r20; mov.f32 %fa{t}, 0f00000000;\n",
            2 + t
        ));
    }
    s.push_str("    mov.u32 %r9, %r4;\nLOOP:\n    setp.ge.u32 %p1, %r9, %r7; @%p1 bra REDUCE;\n");
    s.push_str("    cvt.u64.u32 %rd10, %r9; shl.b64 %rd11, %rd10, 2; add.u64 %rd11, %rd5, %rd11; ld.global.u32 %r10, [%rd11];\n");
    s.push_str("    shr.u32 %r11, %r9, 2; cvt.u64.u32 %rd11, %r11; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd6, %rd11;\n");
    s.push_str("    ld.global.f32 %fs0, [%rd11]; mul.f32 %fs1, %fs0, 0fc1000000;\n");
    // Unpack 8 weights ONCE for ALL `bt` tokens!
    for n in 0..8u32 {
        let shift = n * 4;
        if shift == 0 {
            s.push_str("    and.b32 %r12, %r10, 15;\n");
        } else {
            s.push_str(&format!("    shr.u32 %r12, %r10, {shift}; and.b32 %r12, %r12, 15;\n"));
        }
        s.push_str(&format!("    cvt.rn.f32.u32 %fw{n}, %r12; fma.rn.f32 %fw{n}, %fw{n}, %fs0, %fs1;\n"));
    }
    s.push_str("    shl.b64 %rd12, %rd10, 5; add.u64 %rd12, %rd9, %rd12; // x_ptr for t=0\n");
    for t in 0..bt {
        let pt = 2 + t;
        let lbl = format!("SKIP_BT_{t}");
        s.push_str(&format!(
            r#"    @!%p{pt} bra {lbl};
    ld.global.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd12];
    ld.global.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd12 + 16];
    fma.rn.f32 %fa{t}, %fw0, %fx0, %fa{t}; fma.rn.f32 %fa{t}, %fw1, %fx1, %fa{t};
    fma.rn.f32 %fa{t}, %fw2, %fx2, %fa{t}; fma.rn.f32 %fa{t}, %fw3, %fx3, %fa{t};
    fma.rn.f32 %fa{t}, %fw4, %fx4, %fa{t}; fma.rn.f32 %fa{t}, %fw5, %fx5, %fa{t};
    fma.rn.f32 %fa{t}, %fw6, %fx6, %fa{t}; fma.rn.f32 %fa{t}, %fw7, %fx7, %fa{t};
{lbl}: add.u64 %rd12, %rd12, %rd7;
"#
        ));
    }
    s.push_str("    add.u32 %r9, %r9, 32; bra LOOP;\nREDUCE:\n");
    for t in 0..bt {
        s.push_str(&format!(
            r#"    mov.b32 %r14, %fa{t}; shfl.sync.bfly.b32 %r15, %r14, 16, 31, 0xffffffff; mov.b32 %ft0, %r15; add.f32 %fa{t}, %fa{t}, %ft0;
    mov.b32 %r14, %fa{t}; shfl.sync.bfly.b32 %r15, %r14,  8, 31, 0xffffffff; mov.b32 %ft0, %r15; add.f32 %fa{t}, %fa{t}, %ft0;
    mov.b32 %r14, %fa{t}; shfl.sync.bfly.b32 %r15, %r14,  4, 31, 0xffffffff; mov.b32 %ft0, %r15; add.f32 %fa{t}, %fa{t}, %ft0;
    mov.b32 %r14, %fa{t}; shfl.sync.bfly.b32 %r15, %r14,  2, 31, 0xffffffff; mov.b32 %ft0, %r15; add.f32 %fa{t}, %fa{t}, %ft0;
    mov.b32 %r14, %fa{t}; shfl.sync.bfly.b32 %r15, %r14,  1, 31, 0xffffffff; mov.b32 %ft0, %r15; add.f32 %fa{t}, %fa{t}, %ft0;
"#
        ));
    }
    s.push_str(
        r#"    setp.ne.u32 %p11, %r4, 0; @%p11 bra DONE;
    mov.f32 %ft1, 0f00000000;
    setp.eq.u64 %p12, %rd4, 0; @%p12 bra NO_BIAS;
    cvt.u64.u32 %rd10, %r6; shl.b64 %rd10, %rd10, 1; add.u64 %rd10, %rd4, %rd10;
    ld.global.u16 %rs0, [%rd10]; cvt.u32.u16 %r16, %rs0; shl.b32 %r16, %r16, 16; mov.b32 %ft1, %r16;
NO_BIAS:
    mul.wide.u32 %rd13, %r21, %r0; cvt.u64.u32 %rd14, %r6; add.u64 %rd13, %rd13, %rd14;
    shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;
"#,
    );
    for t in 0..bt {
        let pt = 2 + t;
        s.push_str(&format!(
            "    @%p{pt} add.f32 %fa{t}, %fa{t}, %ft1; @%p{pt} st.global.f32 [%rd13], %fa{t}; add.u64 %rd13, %rd13, %rd8;\n"
        ));
    }
    s.push_str("DONE: ret;\n}\n");
    s
}

/// Batched BF16 GEMM (`bt = 4` or `8`): reads each BF16 weight ONCE across `bt` tokens!
fn emit_bf16_gemm_batched(bt: u32) -> String {
    let fname = format!("gemm_bf16_bt{bt}");
    let mut s = format!(
        r#"
.visible .entry {fname}(
    .param .u64 p_out, .param .u64 p_x, .param .u64 p_w, .param .u64 p_bias,
    .param .u32 p_out_dim, .param .u32 p_in_dim, .param .u32 p_batch
) {{
    .reg .u32 %r<32>; .reg .u16 %rs<4>; .reg .u64 %rd<16>;
    .reg .f32 %fx<4>; .reg .f32 %fw<4>; .reg .f32 %fa<{bt}>; .reg .f32 %ft<4>;
    .reg .pred %p<14>;
    ld.param.u64 %rd0, [p_out]; ld.param.u64 %rd1, [p_x]; ld.param.u64 %rd2, [p_w]; ld.param.u64 %rd3, [p_bias];
    ld.param.u32 %r0, [p_out_dim]; ld.param.u32 %r1, [p_in_dim]; ld.param.u32 %r20, [p_batch];
    mov.u32 %r2, %tid.x; shr.u32 %r3, %r2, 5; and.b32 %r4, %r2, 31; mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r6, %r5, 4, %r3; setp.ge.u32 %p0, %r6, %r0; @%p0 bra DONE;
    mov.u32 %r21, %ctaid.y; mul.lo.u32 %r21, %r21, {bt};
    mul.wide.u32 %rd5, %r6, %r1; shl.b64 %rd5, %rd5, 1; add.u64 %rd5, %rd2, %rd5;
    cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 2;
    cvt.u64.u32 %rd8, %r0; shl.b64 %rd8, %rd8, 2;
    mul.wide.u32 %rd9, %r21, %r1; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd1, %rd9;
"#
    );
    for t in 0..bt {
        s.push_str(&format!(
            "    add.u32 %r22, %r21, {t}; setp.lt.u32 %p{}, %r22, %r20; mov.f32 %fa{t}, 0f00000000;\n",
            2 + t
        ));
    }
    s.push_str("    shl.b32 %r7, %r4, 2;\nLOOP:\n    setp.ge.u32 %p1, %r7, %r1; @%p1 bra REDUCE;\n");
    s.push_str("    cvt.u64.u32 %rd10, %r7; shl.b64 %rd11, %rd10, 1; add.u64 %rd11, %rd5, %rd11;\n");
    s.push_str("    ld.global.v2.u32 {%r10, %r11}, [%rd11];\n");
    s.push_str("    shl.b32 %r12, %r10, 16; and.b32 %r13, %r10, 0xffff0000; mov.b32 %fw0, %r12; mov.b32 %fw1, %r13;\n");
    s.push_str("    shl.b32 %r12, %r11, 16; and.b32 %r13, %r11, 0xffff0000; mov.b32 %fw2, %r12; mov.b32 %fw3, %r13;\n");
    s.push_str("    shl.b64 %rd12, %rd10, 2; add.u64 %rd12, %rd9, %rd12;\n");
    for t in 0..bt {
        let pt = 2 + t;
        let lbl = format!("SKIP_B_{t}");
        s.push_str(&format!(
            r#"    @!%p{pt} bra {lbl};
    ld.global.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd12];
    fma.rn.f32 %fa{t}, %fw0, %fx0, %fa{t}; fma.rn.f32 %fa{t}, %fw1, %fx1, %fa{t};
    fma.rn.f32 %fa{t}, %fw2, %fx2, %fa{t}; fma.rn.f32 %fa{t}, %fw3, %fx3, %fa{t};
{lbl}: add.u64 %rd12, %rd12, %rd7;
"#
        ));
    }
    s.push_str("    add.u32 %r7, %r7, 128; bra LOOP;\nREDUCE:\n");
    for t in 0..bt {
        s.push_str(&format!(
            r#"    mov.b32 %r14, %fa{t}; shfl.sync.bfly.b32 %r15, %r14, 16, 31, 0xffffffff; mov.b32 %ft0, %r15; add.f32 %fa{t}, %fa{t}, %ft0;
    mov.b32 %r14, %fa{t}; shfl.sync.bfly.b32 %r15, %r14,  8, 31, 0xffffffff; mov.b32 %ft0, %r15; add.f32 %fa{t}, %fa{t}, %ft0;
    mov.b32 %r14, %fa{t}; shfl.sync.bfly.b32 %r15, %r14,  4, 31, 0xffffffff; mov.b32 %ft0, %r15; add.f32 %fa{t}, %fa{t}, %ft0;
    mov.b32 %r14, %fa{t}; shfl.sync.bfly.b32 %r15, %r14,  2, 31, 0xffffffff; mov.b32 %ft0, %r15; add.f32 %fa{t}, %fa{t}, %ft0;
    mov.b32 %r14, %fa{t}; shfl.sync.bfly.b32 %r15, %r14,  1, 31, 0xffffffff; mov.b32 %ft0, %r15; add.f32 %fa{t}, %fa{t}, %ft0;
"#
        ));
    }
    s.push_str(
        r#"    setp.ne.u32 %p11, %r4, 0; @%p11 bra DONE;
    mov.f32 %ft1, 0f00000000;
    setp.eq.u64 %p12, %rd3, 0; @%p12 bra NO_BIAS;
    cvt.u64.u32 %rd10, %r6; shl.b64 %rd10, %rd10, 1; add.u64 %rd10, %rd3, %rd10;
    ld.global.u16 %rs0, [%rd10]; cvt.u32.u16 %r16, %rs0; shl.b32 %r16, %r16, 16; mov.b32 %ft1, %r16;
NO_BIAS:
    mul.wide.u32 %rd13, %r21, %r0; cvt.u64.u32 %rd14, %r6; add.u64 %rd13, %rd13, %rd14;
    shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;
"#,
    );
    for t in 0..bt {
        let pt = 2 + t;
        s.push_str(&format!(
            "    @%p{pt} add.f32 %fa{t}, %fa{t}, %ft1; @%p{pt} st.global.f32 [%rd13], %fa{t}; add.u64 %rd13, %rd13, %rd8;\n"
        ));
    }
    s.push_str("DONE: ret;\n}\n");
    s
}

/// Batched Fused Gate + Up + Act (SiLU or GeLU_tanh) for Q4_G32 (`bt = 1` or `4`)!
fn emit_fused_gate_up_swiglu_q4(bt: u32) -> String {
    let fname = format!("fused_gate_up_swiglu_q4_bt{bt}");
    let mut s = format!(
        r#"
.visible .entry {fname}(
    .param .u64 p_out, .param .u64 p_x,
    .param .u64 p_wg_qs, .param .u64 p_wg_sc,
    .param .u64 p_wu_qs, .param .u64 p_wu_sc,
    .param .u32 p_out_dim, .param .u32 p_in_dim, .param .u32 p_batch, .param .u32 p_act
) {{
    .reg .u32 %r<32>; .reg .u64 %rd<18>;
    .reg .f32 %fx<8>; .reg .f32 %fw<8>; .reg .f32 %fg<{bt}>; .reg .f32 %fu<{bt}>; .reg .f32 %fs<4>; .reg .f32 %ft<8>;
    .reg .pred %p<14>;
    ld.param.u64 %rd0, [p_out]; ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_wg_qs]; ld.param.u64 %rd3, [p_wg_sc];
    ld.param.u64 %rd4, [p_wu_qs]; ld.param.u64 %rd5, [p_wu_sc];
    ld.param.u32 %r0, [p_out_dim]; ld.param.u32 %r1, [p_in_dim]; ld.param.u32 %r20, [p_batch]; ld.param.u32 %r23, [p_act];
    mov.u32 %r2, %tid.x; shr.u32 %r3, %r2, 5; and.b32 %r4, %r2, 31; mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r6, %r5, 4, %r3; setp.ge.u32 %p0, %r6, %r0; @%p0 bra DONE;
    mov.u32 %r21, %ctaid.y; mul.lo.u32 %r21, %r21, {bt};
    shr.u32 %r7, %r1, 3; shr.u32 %r8, %r1, 5;
    mul.wide.u32 %rd6, %r6, %r7; shl.b64 %rd6, %rd6, 2;
    add.u64 %rd10, %rd2, %rd6; add.u64 %rd11, %rd4, %rd6;
    mul.wide.u32 %rd6, %r6, %r8; shl.b64 %rd6, %rd6, 2;
    add.u64 %rd12, %rd3, %rd6; add.u64 %rd13, %rd5, %rd6;
    cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 2;
    cvt.u64.u32 %rd8, %r0; shl.b64 %rd8, %rd8, 2;
    mul.wide.u32 %rd9, %r21, %r1; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd1, %rd9;
"#
    );
    for t in 0..bt {
        s.push_str(&format!(
            "    add.u32 %r22, %r21, {t}; setp.lt.u32 %p{}, %r22, %r20; mov.f32 %fg{t}, 0f00000000; mov.f32 %fu{t}, 0f00000000;\n",
            2 + t
        ));
    }
    s.push_str("    mov.u32 %r9, %r4;\nLOOP:\n    setp.ge.u32 %p1, %r9, %r7; @%p1 bra REDUCE;\n");
    s.push_str("    cvt.u64.u32 %rd14, %r9; shl.b64 %rd15, %rd14, 2;\n");
    s.push_str("    shr.u32 %r11, %r9, 2; cvt.u64.u32 %rd16, %r11; shl.b64 %rd16, %rd16, 2;\n");
    // Gate weights + scale
    s.push_str("    add.u64 %rd6, %rd10, %rd15; ld.global.u32 %r10, [%rd6];\n");
    s.push_str("    add.u64 %rd6, %rd12, %rd16; ld.global.f32 %fs0, [%rd6]; mul.f32 %fs1, %fs0, 0fc1000000;\n");
    for n in 0..8u32 {
        let sh = n * 4;
        if sh == 0 { s.push_str("    and.b32 %r12, %r10, 15;\n"); }
        else { s.push_str(&format!("    shr.u32 %r12, %r10, {sh}; and.b32 %r12, %r12, 15;\n")); }
        s.push_str(&format!("    cvt.rn.f32.u32 %fw{n}, %r12; fma.rn.f32 %fw{n}, %fw{n}, %fs0, %fs1;\n"));
    }
    s.push_str("    shl.b64 %rd17, %rd14, 5; add.u64 %rd17, %rd9, %rd17;\n");
    for t in 0..bt {
        let pt = 2 + t;
        s.push_str(&format!(
            r#"    @!%p{pt} bra SG_{t};
    ld.global.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd17];
    ld.global.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd17 + 16];
    fma.rn.f32 %fg{t}, %fw0, %fx0, %fg{t}; fma.rn.f32 %fg{t}, %fw1, %fx1, %fg{t};
    fma.rn.f32 %fg{t}, %fw2, %fx2, %fg{t}; fma.rn.f32 %fg{t}, %fw3, %fx3, %fg{t};
    fma.rn.f32 %fg{t}, %fw4, %fx4, %fg{t}; fma.rn.f32 %fg{t}, %fw5, %fx5, %fg{t};
    fma.rn.f32 %fg{t}, %fw6, %fx6, %fg{t}; fma.rn.f32 %fg{t}, %fw7, %fx7, %fg{t};
SG_{t}: add.u64 %rd17, %rd17, %rd7;
"#
        ));
    }
    // Up weights + scale (x is hot in L1!)
    s.push_str("    add.u64 %rd6, %rd11, %rd15; ld.global.u32 %r10, [%rd6];\n");
    s.push_str("    add.u64 %rd6, %rd13, %rd16; ld.global.f32 %fs2, [%rd6]; mul.f32 %fs3, %fs2, 0fc1000000;\n");
    for n in 0..8u32 {
        let sh = n * 4;
        if sh == 0 { s.push_str("    and.b32 %r12, %r10, 15;\n"); }
        else { s.push_str(&format!("    shr.u32 %r12, %r10, {sh}; and.b32 %r12, %r12, 15;\n")); }
        s.push_str(&format!("    cvt.rn.f32.u32 %fw{n}, %r12; fma.rn.f32 %fw{n}, %fw{n}, %fs2, %fs3;\n"));
    }
    s.push_str("    shl.b64 %rd17, %rd14, 5; add.u64 %rd17, %rd9, %rd17;\n");
    for t in 0..bt {
        let pt = 2 + t;
        s.push_str(&format!(
            r#"    @!%p{pt} bra SU_{t};
    ld.global.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd17];
    ld.global.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd17 + 16];
    fma.rn.f32 %fu{t}, %fw0, %fx0, %fu{t}; fma.rn.f32 %fu{t}, %fw1, %fx1, %fu{t};
    fma.rn.f32 %fu{t}, %fw2, %fx2, %fu{t}; fma.rn.f32 %fu{t}, %fw3, %fx3, %fu{t};
    fma.rn.f32 %fu{t}, %fw4, %fx4, %fu{t}; fma.rn.f32 %fu{t}, %fw5, %fx5, %fu{t};
    fma.rn.f32 %fu{t}, %fw6, %fx6, %fu{t}; fma.rn.f32 %fu{t}, %fw7, %fx7, %fu{t};
SU_{t}: add.u64 %rd17, %rd17, %rd7;
"#
        ));
    }
    s.push_str("    add.u32 %r9, %r9, 32; bra LOOP;\nREDUCE:\n");
    for t in 0..bt {
        s.push_str(&format!(
            r#"    mov.b32 %r14, %fg{t}; shfl.sync.bfly.b32 %r15, %r14, 16, 31, 0xffffffff; mov.b32 %ft0, %r15; add.f32 %fg{t}, %fg{t}, %ft0;
    mov.b32 %r14, %fg{t}; shfl.sync.bfly.b32 %r15, %r14,  8, 31, 0xffffffff; mov.b32 %ft0, %r15; add.f32 %fg{t}, %fg{t}, %ft0;
    mov.b32 %r14, %fg{t}; shfl.sync.bfly.b32 %r15, %r14,  4, 31, 0xffffffff; mov.b32 %ft0, %r15; add.f32 %fg{t}, %fg{t}, %ft0;
    mov.b32 %r14, %fg{t}; shfl.sync.bfly.b32 %r15, %r14,  2, 31, 0xffffffff; mov.b32 %ft0, %r15; add.f32 %fg{t}, %fg{t}, %ft0;
    mov.b32 %r14, %fg{t}; shfl.sync.bfly.b32 %r15, %r14,  1, 31, 0xffffffff; mov.b32 %ft0, %r15; add.f32 %fg{t}, %fg{t}, %ft0;
    mov.b32 %r14, %fu{t}; shfl.sync.bfly.b32 %r15, %r14, 16, 31, 0xffffffff; mov.b32 %ft0, %r15; add.f32 %fu{t}, %fu{t}, %ft0;
    mov.b32 %r14, %fu{t}; shfl.sync.bfly.b32 %r15, %r14,  8, 31, 0xffffffff; mov.b32 %ft0, %r15; add.f32 %fu{t}, %fu{t}, %ft0;
    mov.b32 %r14, %fu{t}; shfl.sync.bfly.b32 %r15, %r14,  4, 31, 0xffffffff; mov.b32 %ft0, %r15; add.f32 %fu{t}, %fu{t}, %ft0;
    mov.b32 %r14, %fu{t}; shfl.sync.bfly.b32 %r15, %r14,  2, 31, 0xffffffff; mov.b32 %ft0, %r15; add.f32 %fu{t}, %fu{t}, %ft0;
    mov.b32 %r14, %fu{t}; shfl.sync.bfly.b32 %r15, %r14,  1, 31, 0xffffffff; mov.b32 %ft0, %r15; add.f32 %fu{t}, %fu{t}, %ft0;
"#
        ));
    }
    s.push_str(
        r#"    setp.ne.u32 %p10, %r4, 0; @%p10 bra DONE;
    mul.wide.u32 %rd14, %r21, %r0; cvt.u64.u32 %rd15, %r6; add.u64 %rd14, %rd14, %rd15;
    shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd0, %rd14;
"#,
    );
    for t in 0..bt {
        let pt = 2 + t;
        s.push_str(&format!(
            r#"    @!%p{pt} bra SKIP_SW_{t};
    setp.eq.u32 %p11, %r23, 0; @%p11 bra DO_SILU_Q_{t};
    mul.f32 %ft6, %fg{t}, %fg{t}; mul.f32 %ft6, %ft6, %fg{t};
    fma.rn.f32 %ft6, %ft6, 0f3d372713, %fg{t};
    mul.f32 %ft6, %ft6, 0f3f4c422a;
    min.f32 %ft6, %ft6, 0f41200000; max.f32 %ft6, %ft6, 0fc1200000;
    mul.f32 %ft1, %ft6, 0fc038aa3b; bra DO_SIG_Q_{t};
DO_SILU_Q_{t}:
    mul.f32 %ft1, %fg{t}, 0fbfb8aa3b;
DO_SIG_Q_{t}:
    ex2.approx.f32 %ft2, %ft1; add.f32 %ft3, %ft2, 0f3f800000;
    div.rn.f32 %ft4, %fg{t}, %ft3; mul.f32 %ft5, %ft4, %fu{t};
    st.global.f32 [%rd14], %ft5;
SKIP_SW_{t}: add.u64 %rd14, %rd14, %rd8;
"#
        ));
    }
    s.push_str("DONE: ret;\n}\n");
    s
}

/// Batched Fused Gate + Up + Act (SiLU or GeLU_tanh) for BF16 (`bt = 1` or `4`)!
fn emit_fused_gate_up_swiglu_bf16(bt: u32) -> String {
    let fname = format!("fused_gate_up_swiglu_bf16_bt{bt}");
    let mut s = format!(
        r#"
.visible .entry {fname}(
    .param .u64 p_out, .param .u64 p_x, .param .u64 p_wg, .param .u64 p_wu,
    .param .u32 p_out_dim, .param .u32 p_in_dim, .param .u32 p_batch, .param .u32 p_act
) {{
    .reg .u32 %r<28>; .reg .u64 %rd<16>;
    .reg .f32 %fx<4>; .reg .f32 %fw<4>; .reg .f32 %fg<{bt}>; .reg .f32 %fu<{bt}>; .reg .f32 %ft<8>;
    .reg .pred %p<14>;
    ld.param.u64 %rd0, [p_out]; ld.param.u64 %rd1, [p_x]; ld.param.u64 %rd2, [p_wg]; ld.param.u64 %rd3, [p_wu];
    ld.param.u32 %r0, [p_out_dim]; ld.param.u32 %r1, [p_in_dim]; ld.param.u32 %r20, [p_batch]; ld.param.u32 %r23, [p_act];
    mov.u32 %r2, %tid.x; shr.u32 %r3, %r2, 5; and.b32 %r4, %r2, 31; mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r6, %r5, 4, %r3; setp.ge.u32 %p0, %r6, %r0; @%p0 bra DONE;
    mov.u32 %r21, %ctaid.y; mul.lo.u32 %r21, %r21, {bt};
    mul.wide.u32 %rd5, %r6, %r1; shl.b64 %rd5, %rd5, 1;
    add.u64 %rd10, %rd2, %rd5; add.u64 %rd11, %rd3, %rd5;
    cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 2;
    cvt.u64.u32 %rd8, %r0; shl.b64 %rd8, %rd8, 2;
    mul.wide.u32 %rd9, %r21, %r1; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd1, %rd9;
"#
    );
    for t in 0..bt {
        s.push_str(&format!(
            "    add.u32 %r22, %r21, {t}; setp.lt.u32 %p{}, %r22, %r20; mov.f32 %fg{t}, 0f00000000; mov.f32 %fu{t}, 0f00000000;\n",
            2 + t
        ));
    }
    s.push_str("    shl.b32 %r7, %r4, 2;\nLOOP:\n    setp.ge.u32 %p1, %r7, %r1; @%p1 bra REDUCE;\n");
    s.push_str("    cvt.u64.u32 %rd12, %r7; shl.b64 %rd13, %rd12, 1;\n");
    s.push_str("    add.u64 %rd6, %rd10, %rd13; ld.global.v2.u32 {%r10, %r11}, [%rd6];\n");
    s.push_str("    shl.b32 %r12, %r10, 16; and.b32 %r13, %r10, 0xffff0000; mov.b32 %fw0, %r12; mov.b32 %fw1, %r13;\n");
    s.push_str("    shl.b32 %r12, %r11, 16; and.b32 %r13, %r11, 0xffff0000; mov.b32 %fw2, %r12; mov.b32 %fw3, %r13;\n");
    s.push_str("    shl.b64 %rd14, %rd12, 2; add.u64 %rd14, %rd9, %rd14;\n");
    for t in 0..bt {
        let pt = 2 + t;
        s.push_str(&format!(
            r#"    @!%p{pt} bra SBG_{t}; ld.global.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd14];
    fma.rn.f32 %fg{t}, %fw0, %fx0, %fg{t}; fma.rn.f32 %fg{t}, %fw1, %fx1, %fg{t};
    fma.rn.f32 %fg{t}, %fw2, %fx2, %fg{t}; fma.rn.f32 %fg{t}, %fw3, %fx3, %fg{t};
SBG_{t}: add.u64 %rd14, %rd14, %rd7;
"#
        ));
    }
    s.push_str("    add.u64 %rd6, %rd11, %rd13; ld.global.v2.u32 {%r10, %r11}, [%rd6];\n");
    s.push_str("    shl.b32 %r12, %r10, 16; and.b32 %r13, %r10, 0xffff0000; mov.b32 %fw0, %r12; mov.b32 %fw1, %r13;\n");
    s.push_str("    shl.b32 %r12, %r11, 16; and.b32 %r13, %r11, 0xffff0000; mov.b32 %fw2, %r12; mov.b32 %fw3, %r13;\n");
    s.push_str("    shl.b64 %rd14, %rd12, 2; add.u64 %rd14, %rd9, %rd14;\n");
    for t in 0..bt {
        let pt = 2 + t;
        s.push_str(&format!(
            r#"    @!%p{pt} bra SBU_{t}; ld.global.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd14];
    fma.rn.f32 %fu{t}, %fw0, %fx0, %fu{t}; fma.rn.f32 %fu{t}, %fw1, %fx1, %fu{t};
    fma.rn.f32 %fu{t}, %fw2, %fx2, %fu{t}; fma.rn.f32 %fu{t}, %fw3, %fx3, %fu{t};
SBU_{t}: add.u64 %rd14, %rd14, %rd7;
"#
        ));
    }
    s.push_str("    add.u32 %r7, %r7, 128; bra LOOP;\nREDUCE:\n");
    for t in 0..bt {
        s.push_str(&format!(
            r#"    mov.b32 %r14, %fg{t}; shfl.sync.bfly.b32 %r15, %r14, 16, 31, 0xffffffff; mov.b32 %ft0, %r15; add.f32 %fg{t}, %fg{t}, %ft0;
    mov.b32 %r14, %fg{t}; shfl.sync.bfly.b32 %r15, %r14,  8, 31, 0xffffffff; mov.b32 %ft0, %r15; add.f32 %fg{t}, %fg{t}, %ft0;
    mov.b32 %r14, %fg{t}; shfl.sync.bfly.b32 %r15, %r14,  4, 31, 0xffffffff; mov.b32 %ft0, %r15; add.f32 %fg{t}, %fg{t}, %ft0;
    mov.b32 %r14, %fg{t}; shfl.sync.bfly.b32 %r15, %r14,  2, 31, 0xffffffff; mov.b32 %ft0, %r15; add.f32 %fg{t}, %fg{t}, %ft0;
    mov.b32 %r14, %fg{t}; shfl.sync.bfly.b32 %r15, %r14,  1, 31, 0xffffffff; mov.b32 %ft0, %r15; add.f32 %fg{t}, %fg{t}, %ft0;
    mov.b32 %r14, %fu{t}; shfl.sync.bfly.b32 %r15, %r14, 16, 31, 0xffffffff; mov.b32 %ft0, %r15; add.f32 %fu{t}, %fu{t}, %ft0;
    mov.b32 %r14, %fu{t}; shfl.sync.bfly.b32 %r15, %r14,  8, 31, 0xffffffff; mov.b32 %ft0, %r15; add.f32 %fu{t}, %fu{t}, %ft0;
    mov.b32 %r14, %fu{t}; shfl.sync.bfly.b32 %r15, %r14,  4, 31, 0xffffffff; mov.b32 %ft0, %r15; add.f32 %fu{t}, %fu{t}, %ft0;
    mov.b32 %r14, %fu{t}; shfl.sync.bfly.b32 %r15, %r14,  2, 31, 0xffffffff; mov.b32 %ft0, %r15; add.f32 %fu{t}, %fu{t}, %ft0;
    mov.b32 %r14, %fu{t}; shfl.sync.bfly.b32 %r15, %r14,  1, 31, 0xffffffff; mov.b32 %ft0, %r15; add.f32 %fu{t}, %fu{t}, %ft0;
"#
        ));
    }
    s.push_str(
        r#"    setp.ne.u32 %p10, %r4, 0; @%p10 bra DONE;
    mul.wide.u32 %rd14, %r21, %r0; cvt.u64.u32 %rd15, %r6; add.u64 %rd14, %rd14, %rd15;
    shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd0, %rd14;
"#,
    );
    for t in 0..bt {
        let pt = 2 + t;
        s.push_str(&format!(
            r#"    @!%p{pt} bra SKIP_BSW_{t};
    setp.eq.u32 %p11, %r23, 0; @%p11 bra DO_SILU_B_{t};
    mul.f32 %ft6, %fg{t}, %fg{t}; mul.f32 %ft6, %ft6, %fg{t};
    fma.rn.f32 %ft6, %ft6, 0f3d372713, %fg{t};
    mul.f32 %ft6, %ft6, 0f3f4c422a;
    min.f32 %ft6, %ft6, 0f41200000; max.f32 %ft6, %ft6, 0fc1200000;
    mul.f32 %ft1, %ft6, 0fc038aa3b; bra DO_SIG_B_{t};
DO_SILU_B_{t}:
    mul.f32 %ft1, %fg{t}, 0fbfb8aa3b;
DO_SIG_B_{t}:
    ex2.approx.f32 %ft2, %ft1; add.f32 %ft3, %ft2, 0f3f800000;
    div.rn.f32 %ft4, %fg{t}, %ft3; mul.f32 %ft5, %ft4, %fu{t};
    st.global.f32 [%rd14], %ft5;
SKIP_BSW_{t}: add.u64 %rd14, %rd14, %rd8;
"#
        ));
    }
    s.push_str("DONE: ret;\n}\n");
    s
}

pub fn emit_core_ptx_module(head_dims: &[u32]) -> String {
    let mut ptx = String::with_capacity(140 * 1024);
    ptx.push_str(
        r#".version 8.0
.target sm_80
.address_size 64

// 1. Batched EmbedLookup (with optional scale for Gemma 2/3/4 & PLE): grid (ceil(dim/256), B, 1)
.visible .entry embed_bf16_to_f32(
    .param .u64 p_out, .param .u64 p_table, .param .u64 p_meta, .param .u32 p_dim, .param .f32 p_scale
) {
    .reg .u32 %r<10>; .reg .u16 %rs<2>; .reg .u64 %rd<10>; .reg .f32 %f<4>; .reg .pred %p<2>;
    ld.param.u64 %rd0, [p_out]; ld.param.u64 %rd1, [p_table]; ld.param.u64 %rd8, [p_meta];
    ld.param.u32 %r1, [p_dim]; ld.param.f32 %f1, [p_scale];
    mov.u32 %r7, %ctaid.y;            // b
    cvt.u64.u32 %rd9, %r7; shl.b64 %rd9, %rd9, 4; add.u64 %rd9, %rd8, %rd9;
    ld.global.u32 %r0, [%rd9];        // token_id
    mov.u32 %r2, %ctaid.x; mov.u32 %r3, %ntid.x; mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4; setp.ge.u32 %p0, %r5, %r1; @%p0 bra DONE;
    mul.wide.u32 %rd2, %r0, %r1; cvt.u64.u32 %rd3, %r5; add.u64 %rd4, %rd2, %rd3;
    shl.b64 %rd4, %rd4, 1; add.u64 %rd5, %rd1, %rd4;
    ld.global.u16 %rs0, [%rd5]; cvt.u32.u16 %r6, %rs0; shl.b32 %r6, %r6, 16; mov.b32 %f0, %r6;
    mul.f32 %f0, %f0, %f1;
    mul.wide.u32 %rd6, %r7, %r1; add.u64 %rd6, %rd6, %rd3; shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd0, %rd6; st.global.f32 [%rd7], %f0;
DONE: ret;
}

// 2. Universal Batched RMSNorm (standard, Gemma +1 offset, weightless v_norm, AND per-head QK-norm!):
//    grid (B * num_heads, 1, 1); p_w == 0 => weightless (scale=1.0)
.visible .entry rmsnorm_f32_bf16w(
    .param .u64 p_out, .param .u64 p_x, .param .u64 p_w, .param .u32 p_n,
    .param .f32 p_eps, .param .u32 p_src_row_off, .param .f32 p_w_offset
) {
    .shared .align 4 .f32 smem[8];
    .reg .u32 %r<14>; .reg .u16 %rs<2>; .reg .u64 %rd<12>; .reg .f32 %f<14>; .reg .pred %p<7>;
    ld.param.u64 %rd0, [p_out]; ld.param.u64 %rd1, [p_x]; ld.param.u64 %rd2, [p_w];
    ld.param.u32 %r0, [p_n]; ld.param.f32 %f0, [p_eps]; ld.param.u32 %r10, [p_src_row_off]; ld.param.f32 %f11, [p_w_offset];
    mov.u32 %r11, %ctaid.x; add.u32 %r12, %r11, %r10;
    mul.wide.u32 %rd10, %r11, %r0; shl.b64 %rd10, %rd10, 2; add.u64 %rd0, %rd0, %rd10;
    mul.wide.u32 %rd11, %r12, %r0; shl.b64 %rd11, %rd11, 2; add.u64 %rd1, %rd1, %rd11;
    mov.u32 %r1, %tid.x; shr.u32 %r6, %r1, 5; and.b32 %r7, %r1, 31;
    mov.f32 %f1, 0f00000000; mov.u32 %r2, %r1;
SUM_LOOP:
    setp.ge.u32 %p0, %r2, %r0; @%p0 bra SUM_DONE;
    cvt.u64.u32 %rd3, %r2; shl.b64 %rd4, %rd3, 2; add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f2, [%rd5]; fma.rn.f32 %f1, %f2, %f2, %f1; add.u32 %r2, %r2, 256; bra SUM_LOOP;
SUM_DONE:
    mov.b32 %r8, %f1; shfl.sync.bfly.b32 %r9, %r8, 16, 31, 0xffffffff; mov.b32 %f3, %r9; add.f32 %f1, %f1, %f3;
    mov.b32 %r8, %f1; shfl.sync.bfly.b32 %r9, %r8,  8, 31, 0xffffffff; mov.b32 %f3, %r9; add.f32 %f1, %f1, %f3;
    mov.b32 %r8, %f1; shfl.sync.bfly.b32 %r9, %r8,  4, 31, 0xffffffff; mov.b32 %f3, %r9; add.f32 %f1, %f1, %f3;
    mov.b32 %r8, %f1; shfl.sync.bfly.b32 %r9, %r8,  2, 31, 0xffffffff; mov.b32 %f3, %r9; add.f32 %f1, %f1, %f3;
    mov.b32 %r8, %f1; shfl.sync.bfly.b32 %r9, %r8,  1, 31, 0xffffffff; mov.b32 %f3, %r9; add.f32 %f1, %f1, %f3;
    mov.u64 %rd6, smem; setp.ne.u32 %p1, %r7, 0; @%p1 bra WAIT_W;
    cvt.u64.u32 %rd3, %r6; shl.b64 %rd4, %rd3, 2; add.u64 %rd7, %rd6, %rd4; st.shared.f32 [%rd7], %f1;
WAIT_W: bar.sync 0;
    ld.shared.f32 %f5, [%rd6];
    ld.shared.f32 %f4, [%rd6 + 4];  add.f32 %f5, %f5, %f4;
    ld.shared.f32 %f4, [%rd6 + 8];  add.f32 %f5, %f5, %f4;
    ld.shared.f32 %f4, [%rd6 + 12]; add.f32 %f5, %f5, %f4;
    ld.shared.f32 %f4, [%rd6 + 16]; add.f32 %f5, %f5, %f4;
    ld.shared.f32 %f4, [%rd6 + 20]; add.f32 %f5, %f5, %f4;
    ld.shared.f32 %f4, [%rd6 + 24]; add.f32 %f5, %f5, %f4;
    ld.shared.f32 %f4, [%rd6 + 28]; add.f32 %f5, %f5, %f4;
    cvt.rn.f32.u32 %f6, %r0; div.rn.f32 %f5, %f5, %f6; add.f32 %f5, %f5, %f0; sqrt.rn.f32 %f5, %f5; rcp.rn.f32 %f7, %f5;
    setp.eq.u64 %p5, %rd2, 0;
    mov.u32 %r2, %r1;
SCALE_LOOP:
    setp.ge.u32 %p3, %r2, %r0; @%p3 bra DONE;
    cvt.u64.u32 %rd3, %r2; shl.b64 %rd4, %rd3, 2; add.u64 %rd5, %rd1, %rd4; ld.global.f32 %f2, [%rd5];
    mul.f32 %f9, %f2, %f7;
    @%p5 bra STORE_RMS;
    shl.b64 %rd8, %rd3, 1; add.u64 %rd9, %rd2, %rd8; ld.global.u16 %rs0, [%rd9];
    cvt.u32.u16 %r5, %rs0; shl.b32 %r5, %r5, 16; mov.b32 %f8, %r5;
    add.f32 %f8, %f8, %f11; mul.f32 %f9, %f9, %f8;
STORE_RMS:
    add.u64 %rd5, %rd0, %rd4; st.global.f32 [%rd5], %f9;
    add.u32 %r2, %r2, 256; bra SCALE_LOOP;
DONE: ret;
}

// 2b. Batched FusedResidualRMSNorm: grid (B, 1, 1)
.visible .entry fused_residual_rmsnorm_f32_bf16w(
    .param .u64 p_inout_x, .param .u64 p_addend, .param .u64 p_out_norm, .param .u64 p_w,
    .param .u32 p_n, .param .f32 p_eps, .param .f32 p_w_offset
) {
    .shared .align 4 .f32 smem[8];
    .reg .u32 %r<13>; .reg .u16 %rs<2>; .reg .u64 %rd<13>; .reg .f32 %f<14>; .reg .pred %p<6>;
    ld.param.u64 %rd0, [p_inout_x]; ld.param.u64 %rd1, [p_addend]; ld.param.u64 %rd2, [p_out_norm]; ld.param.u64 %rd10, [p_w];
    ld.param.u32 %r0, [p_n]; ld.param.f32 %f0, [p_eps]; ld.param.f32 %f11, [p_w_offset];
    mov.u32 %r11, %ctaid.x; mul.wide.u32 %rd12, %r11, %r0; shl.b64 %rd12, %rd12, 2;
    add.u64 %rd0, %rd0, %rd12; add.u64 %rd1, %rd1, %rd12; add.u64 %rd2, %rd2, %rd12;
    mov.u32 %r1, %tid.x; shr.u32 %r6, %r1, 5; and.b32 %r7, %r1, 31;
    mov.f32 %f1, 0f00000000; mov.u32 %r2, %r1;
ADD_SUM_LOOP:
    setp.ge.u32 %p0, %r2, %r0; @%p0 bra SUM_DONE;
    cvt.u64.u32 %rd3, %r2; shl.b64 %rd4, %rd3, 2; add.u64 %rd5, %rd0, %rd4; add.u64 %rd11, %rd1, %rd4;
    ld.global.f32 %f2, [%rd5]; ld.global.f32 %f10, [%rd11]; add.f32 %f2, %f2, %f10; st.global.f32 [%rd5], %f2;
    fma.rn.f32 %f1, %f2, %f2, %f1; add.u32 %r2, %r2, 256; bra ADD_SUM_LOOP;
SUM_DONE:
    mov.b32 %r8, %f1; shfl.sync.bfly.b32 %r9, %r8, 16, 31, 0xffffffff; mov.b32 %f3, %r9; add.f32 %f1, %f1, %f3;
    mov.b32 %r8, %f1; shfl.sync.bfly.b32 %r9, %r8,  8, 31, 0xffffffff; mov.b32 %f3, %r9; add.f32 %f1, %f1, %f3;
    mov.b32 %r8, %f1; shfl.sync.bfly.b32 %r9, %r8,  4, 31, 0xffffffff; mov.b32 %f3, %r9; add.f32 %f1, %f1, %f3;
    mov.b32 %r8, %f1; shfl.sync.bfly.b32 %r9, %r8,  2, 31, 0xffffffff; mov.b32 %f3, %r9; add.f32 %f1, %f1, %f3;
    mov.b32 %r8, %f1; shfl.sync.bfly.b32 %r9, %r8,  1, 31, 0xffffffff; mov.b32 %f3, %r9; add.f32 %f1, %f1, %f3;
    mov.u64 %rd6, smem; setp.ne.u32 %p1, %r7, 0; @%p1 bra WAIT_W;
    cvt.u64.u32 %rd3, %r6; shl.b64 %rd4, %rd3, 2; add.u64 %rd7, %rd6, %rd4; st.shared.f32 [%rd7], %f1;
WAIT_W: bar.sync 0;
    ld.shared.f32 %f5, [%rd6];
    ld.shared.f32 %f4, [%rd6 + 4];  add.f32 %f5, %f5, %f4;
    ld.shared.f32 %f4, [%rd6 + 8];  add.f32 %f5, %f5, %f4;
    ld.shared.f32 %f4, [%rd6 + 12]; add.f32 %f5, %f5, %f4;
    ld.shared.f32 %f4, [%rd6 + 16]; add.f32 %f5, %f5, %f4;
    ld.shared.f32 %f4, [%rd6 + 20]; add.f32 %f5, %f5, %f4;
    ld.shared.f32 %f4, [%rd6 + 24]; add.f32 %f5, %f5, %f4;
    ld.shared.f32 %f4, [%rd6 + 28]; add.f32 %f5, %f5, %f4;
    cvt.rn.f32.u32 %f6, %r0; div.rn.f32 %f5, %f5, %f6; add.f32 %f5, %f5, %f0; sqrt.rn.f32 %f5, %f5; rcp.rn.f32 %f7, %f5;
    mov.u32 %r2, %r1;
SCALE_LOOP:
    setp.ge.u32 %p3, %r2, %r0; @%p3 bra DONE;
    cvt.u64.u32 %rd3, %r2; shl.b64 %rd4, %rd3, 2; add.u64 %rd5, %rd0, %rd4; ld.global.f32 %f2, [%rd5];
    shl.b64 %rd8, %rd3, 1; add.u64 %rd9, %rd10, %rd8; ld.global.u16 %rs0, [%rd9];
    cvt.u32.u16 %r5, %rs0; shl.b32 %r5, %r5, 16; mov.b32 %f8, %r5;
    add.f32 %f8, %f8, %f11;
    mul.f32 %f9, %f2, %f7; mul.f32 %f9, %f9, %f8; add.u64 %rd5, %rd2, %rd4; st.global.f32 [%rd5], %f9;
    add.u32 %r2, %r2, 256; bra SCALE_LOOP;
DONE: ret;
}

// 3. Universal Batched NeoX RoPE (Standard, Gemma 4 Proportional p-RoPE, Partial RoPE, Linear Scaling)
//    grid (num_heads, B, 1), block (256, 1, 1) — handles ANY head_dim!
.visible .entry rope_neox_inplace_f32(
    .param .u64 p_vec, .param .u32 p_num_heads, .param .u32 p_head_dim, .param .u64 p_meta,
    .param .f32 p_neg_log2_theta, .param .u32 p_rotary_pairs, .param .u32 p_freq_dim, .param .f32 p_inv_factor
) {
    .reg .u32 %r<16>; .reg .u64 %rd<10>; .reg .f32 %f<16>; .reg .pred %p<2>;
    ld.param.u64 %rd0, [p_vec]; ld.param.u32 %r9, [p_num_heads]; ld.param.u32 %r0, [p_head_dim];
    ld.param.u64 %rd8, [p_meta]; ld.param.f32 %f0, [p_neg_log2_theta];
    ld.param.u32 %r12, [p_rotary_pairs]; ld.param.u32 %r13, [p_freq_dim]; ld.param.f32 %f14, [p_inv_factor];
    mov.u32 %r10, %ctaid.y;           // b
    cvt.u64.u32 %rd9, %r10; shl.b64 %rd9, %rd9, 4; add.u64 %rd9, %rd8, %rd9;
    ld.global.u32 %r1, [%rd9 + 4];    // pos
    shr.u32 %r2, %r0, 1;              // half = head_dim / 2
    mov.u32 %r4, %ctaid.x;            // head
    mad.lo.u32 %r11, %r10, %r9, %r4;  // global_head
    mul.lo.u32 %r5, %r11, %r0;        // head_base
    cvt.rn.f32.u32 %f2, %r13;         // f32(freq_dim)
    cvt.rn.f32.u32 %f6, %r1;          // f32(pos)
    mov.u32 %r3, %tid.x;
RLOOP:
    setp.ge.u32 %p0, %r3, %r12; @%p0 bra DONE;
    add.u32 %r6, %r5, %r3; add.u32 %r7, %r6, %r2;
    shl.b32 %r8, %r3, 1; cvt.rn.f32.u32 %f1, %r8;
    div.rn.f32 %f3, %f1, %f2; mul.f32 %f4, %f0, %f3; ex2.approx.f32 %f5, %f4;
    mul.f32 %f5, %f5, %f14;
    mul.f32 %f7, %f6, %f5; sin.approx.f32 %f8, %f7; cos.approx.f32 %f9, %f7;
    cvt.u64.u32 %rd1, %r6; shl.b64 %rd1, %rd1, 2; add.u64 %rd2, %rd0, %rd1;
    cvt.u64.u32 %rd3, %r7; shl.b64 %rd3, %rd3, 2; add.u64 %rd4, %rd0, %rd3;
    ld.global.f32 %f10, [%rd2]; ld.global.f32 %f11, [%rd4];
    mul.f32 %f12, %f10, %f9; mul.f32 %f13, %f11, %f8; sub.f32 %f12, %f12, %f13; st.global.f32 [%rd2], %f12;
    mul.f32 %f12, %f11, %f9; fma.rn.f32 %f12, %f10, %f8, %f12; st.global.f32 [%rd4], %f12;
    add.u32 %r3, %r3, 256; bra RLOOP;
DONE: ret;
}

// 4. Batched Multi-Slot BF16 KVCacheWritePaged (2x VRAM & bandwidth savings!): grid (ceil(kv_dim/128), B, 1)
.visible .entry kv_cache_write_paged(
    .param .u64 p_k_pool, .param .u64 p_v_pool, .param .u64 p_k_in, .param .u64 p_v_in,
    .param .u64 p_block_table, .param .u64 p_meta,
    .param .u32 p_block_size, .param .u32 p_max_blocks, .param .u32 p_kv_dim
) {
    .reg .u32 %r<16>; .reg .u16 %rs<2>; .reg .u64 %rd<14>; .reg .f32 %f<4>; .reg .pred %p<2>;
    ld.param.u64 %rd0, [p_k_pool]; ld.param.u64 %rd1, [p_v_pool];
    ld.param.u64 %rd2, [p_k_in]; ld.param.u64 %rd3, [p_v_in];
    ld.param.u64 %rd4, [p_block_table]; ld.param.u64 %rd12, [p_meta];
    ld.param.u32 %r1, [p_block_size]; ld.param.u32 %r10, [p_max_blocks]; ld.param.u32 %r2, [p_kv_dim];
    mov.u32 %r11, %ctaid.y;           // b
    cvt.u64.u32 %rd13, %r11; shl.b64 %rd13, %rd13, 4; add.u64 %rd13, %rd12, %rd13;
    ld.global.u32 %r0, [%rd13 + 4];   // seq_pos
    ld.global.u32 %r12, [%rd13 + 12]; // slot_id
    mov.u32 %r3, %ctaid.x; mov.u32 %r4, %ntid.x; mov.u32 %r5, %tid.x;
    mad.lo.u32 %r6, %r3, %r4, %r5; setp.ge.u32 %p0, %r6, %r2; @%p0 bra DONE;
    div.u32 %r7, %r0, %r1; rem.u32 %r8, %r0, %r1;
    mad.lo.u32 %r13, %r12, %r10, %r7;
    cvt.u64.u32 %rd5, %r13; shl.b64 %rd5, %rd5, 2; add.u64 %rd6, %rd4, %rd5;
    ld.global.u32 %r9, [%rd6];
    mad.lo.u32 %r9, %r9, %r1, %r8;
    mul.wide.u32 %rd7, %r9, %r2; cvt.u64.u32 %rd8, %r6; add.u64 %rd7, %rd7, %rd8; shl.b64 %rd7, %rd7, 1;
    mul.wide.u32 %rd9, %r11, %r2; add.u64 %rd9, %rd9, %rd8; shl.b64 %rd9, %rd9, 2;
    add.u64 %rd10, %rd2, %rd9; ld.global.f32 %f0, [%rd10];
    mov.b32 %r14, %f0; add.u32 %r14, %r14, 0x7fff; shr.u32 %r14, %r14, 16; cvt.u16.u32 %rs0, %r14;
    add.u64 %rd11, %rd0, %rd7; st.global.u16 [%rd11], %rs0;
    add.u64 %rd10, %rd3, %rd9; ld.global.f32 %f1, [%rd10];
    mov.b32 %r15, %f1; add.u32 %r15, %r15, 0x7fff; shr.u32 %r15, %r15, 16; cvt.u16.u32 %rs1, %r15;
    add.u64 %rd11, %rd1, %rd7; st.global.u16 [%rd11], %rs1;
DONE: ret;
}

// 5. Batched GatedAct (act=0: SiLU/SwiGLU, act=1: GeLU_tanh/GeGLU): grid (ceil(n/256), B, 1)
.visible .entry gated_act_f32(
    .param .u64 p_out, .param .u64 p_gate, .param .u64 p_up, .param .u32 p_n, .param .u32 p_act
) {
    .reg .u32 %r<9>; .reg .u64 %rd<8>; .reg .f32 %f<10>; .reg .pred %p<3>;
    ld.param.u64 %rd0, [p_out]; ld.param.u64 %rd1, [p_gate]; ld.param.u64 %rd2, [p_up];
    ld.param.u32 %r0, [p_n]; ld.param.u32 %r6, [p_act];
    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3; setp.ge.u32 %p0, %r4, %r0; @%p0 bra DONE;
    mov.u32 %r5, %ctaid.y; mul.wide.u32 %rd3, %r5, %r0; cvt.u64.u32 %rd7, %r4; add.u64 %rd3, %rd3, %rd7; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd1, %rd3; add.u64 %rd5, %rd2, %rd3;
    ld.global.f32 %f0, [%rd4]; ld.global.f32 %f1, [%rd5];
    setp.eq.u32 %p1, %r6, 0; @%p1 bra DO_SILU;
    mul.f32 %f7, %f0, %f0; mul.f32 %f7, %f7, %f0;
    fma.rn.f32 %f7, %f7, 0f3d372713, %f0;
    mul.f32 %f7, %f7, 0f3f4c422a;
    min.f32 %f7, %f7, 0f41200000; max.f32 %f7, %f7, 0fc1200000;
    mul.f32 %f2, %f7, 0fc038aa3b; bra DO_SIG;
DO_SILU:
    mul.f32 %f2, %f0, 0fbfb8aa3b;
DO_SIG:
    ex2.approx.f32 %f3, %f2; add.f32 %f4, %f3, 0f3f800000;
    div.rn.f32 %f5, %f0, %f4; mul.f32 %f6, %f5, %f1;
    add.u64 %rd6, %rd0, %rd3; st.global.f32 [%rd6], %f6;
DONE: ret;
}

// 5b. Batched Non-Gated ElemAct (act=0: SiLU, act=1: GeLU_tanh for BERT/BGE encoders): grid (ceil(n/256), B, 1)
.visible .entry elem_act_f32(
    .param .u64 p_inout, .param .u32 p_n, .param .u32 p_act
) {
    .reg .u32 %r<9>; .reg .u64 %rd<6>; .reg .f32 %f<10>; .reg .pred %p<3>;
    ld.param.u64 %rd0, [p_inout]; ld.param.u32 %r0, [p_n]; ld.param.u32 %r6, [p_act];
    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3; setp.ge.u32 %p0, %r4, %r0; @%p0 bra DONE;
    mov.u32 %r5, %ctaid.y; mul.wide.u32 %rd3, %r5, %r0; cvt.u64.u32 %rd4, %r4; add.u64 %rd3, %rd3, %rd4; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd5, %rd0, %rd3; ld.global.f32 %f0, [%rd5];
    setp.eq.u32 %p1, %r6, 0; @%p1 bra DO_SILU;
    mul.f32 %f7, %f0, %f0; mul.f32 %f7, %f7, %f0;
    fma.rn.f32 %f7, %f7, 0f3d372713, %f0;
    mul.f32 %f7, %f7, 0f3f4c422a;
    min.f32 %f7, %f7, 0f41200000; max.f32 %f7, %f7, 0fc1200000;
    mul.f32 %f2, %f7, 0fc038aa3b; bra DO_SIG;
DO_SILU:
    mul.f32 %f2, %f0, 0fbfb8aa3b;
DO_SIG:
    ex2.approx.f32 %f3, %f2; add.f32 %f4, %f3, 0f3f800000;
    div.rn.f32 %f5, %f0, %f4; st.global.f32 [%rd5], %f5;
DONE: ret;
}

// 5c. Batched PosEmbedAdd (learned position_embeddings[pos] + optional token_type_embeddings[0]): grid (ceil(dim/256), B, 1)
.visible .entry pos_embed_add_bf16_to_f32(
    .param .u64 p_inout, .param .u64 p_pos_w, .param .u64 p_type_w, .param .u64 p_meta, .param .u32 p_dim
) {
    .reg .u32 %r<12>; .reg .u16 %rs<3>; .reg .u64 %rd<12>; .reg .f32 %f<5>; .reg .pred %p<3>;
    ld.param.u64 %rd0, [p_inout]; ld.param.u64 %rd1, [p_pos_w]; ld.param.u64 %rd2, [p_type_w];
    ld.param.u64 %rd3, [p_meta]; ld.param.u32 %r0, [p_dim];
    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3; setp.ge.u32 %p0, %r4, %r0; @%p0 bra DONE;
    mov.u32 %r5, %ctaid.y;
    cvt.u64.u32 %rd4, %r5; shl.b64 %rd4, %rd4, 4; add.u64 %rd4, %rd3, %rd4;
    ld.global.u32 %r6, [%rd4 + 4]; // pos
    mul.wide.u32 %rd5, %r6, %r0; cvt.u64.u32 %rd6, %r4; add.u64 %rd5, %rd5, %rd6; shl.b64 %rd5, %rd5, 1;
    add.u64 %rd7, %rd1, %rd5; ld.global.u16 %rs0, [%rd7];
    cvt.u32.u16 %r7, %rs0; shl.b32 %r7, %r7, 16; mov.b32 %f1, %r7;
    setp.eq.u64 %p1, %rd2, 0; @%p1 bra NO_TYPE;
    shl.b64 %rd8, %rd6, 1; add.u64 %rd9, %rd2, %rd8; ld.global.u16 %rs1, [%rd9];
    cvt.u32.u16 %r8, %rs1; shl.b32 %r8, %r8, 16; mov.b32 %f2, %r8;
    add.f32 %f1, %f1, %f2;
NO_TYPE:
    mul.wide.u32 %rd10, %r5, %r0; add.u64 %rd10, %rd10, %rd6; shl.b64 %rd10, %rd10, 2;
    add.u64 %rd11, %rd0, %rd10; ld.global.f32 %f0, [%rd11];
    add.f32 %f0, %f0, %f1; st.global.f32 [%rd11], %f0;
DONE: ret;
}

// 5d. Batched LayerNorm (mean + variance + BF16 weight + optional BF16 bias): grid (B, 1, 1), block (256, 1, 1)
.visible .entry layernorm_f32_bf16w(
    .param .u64 p_out, .param .u64 p_in, .param .u64 p_w, .param .u64 p_bias,
    .param .u32 p_n, .param .f32 p_eps, .param .u32 p_row_off
) {
    .shared .align 4 .f32 smem[8];
    .reg .u32 %r<15>; .reg .u16 %rs<3>; .reg .u64 %rd<14>; .reg .f32 %f<16>; .reg .pred %p<6>;
    ld.param.u64 %rd0, [p_out]; ld.param.u64 %rd1, [p_in]; ld.param.u64 %rd2, [p_w]; ld.param.u64 %rd12, [p_bias];
    ld.param.u32 %r0, [p_n]; ld.param.f32 %f0, [p_eps]; ld.param.u32 %r12, [p_row_off];
    mov.u32 %r11, %ctaid.x; add.u32 %r13, %r11, %r12;
    mul.wide.u32 %rd10, %r13, %r0; shl.b64 %rd10, %rd10, 2; add.u64 %rd1, %rd1, %rd10;
    mul.wide.u32 %rd11, %r11, %r0; shl.b64 %rd11, %rd11, 2; add.u64 %rd0, %rd0, %rd11;
    mov.u32 %r1, %tid.x; shr.u32 %r6, %r1, 5; and.b32 %r7, %r1, 31;
    mov.f32 %f1, 0f00000000; mov.u32 %r2, %r1;
MEAN_LOOP:
    setp.ge.u32 %p0, %r2, %r0; @%p0 bra MEAN_RED;
    cvt.u64.u32 %rd3, %r2; shl.b64 %rd4, %rd3, 2; add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f2, [%rd5]; add.f32 %f1, %f1, %f2; add.u32 %r2, %r2, 256; bra MEAN_LOOP;
MEAN_RED:
    mov.b32 %r8, %f1; shfl.sync.bfly.b32 %r9, %r8, 16, 31, 0xffffffff; mov.b32 %f3, %r9; add.f32 %f1, %f1, %f3;
    mov.b32 %r8, %f1; shfl.sync.bfly.b32 %r9, %r8,  8, 31, 0xffffffff; mov.b32 %f3, %r9; add.f32 %f1, %f1, %f3;
    mov.b32 %r8, %f1; shfl.sync.bfly.b32 %r9, %r8,  4, 31, 0xffffffff; mov.b32 %f3, %r9; add.f32 %f1, %f1, %f3;
    mov.b32 %r8, %f1; shfl.sync.bfly.b32 %r9, %r8,  2, 31, 0xffffffff; mov.b32 %f3, %r9; add.f32 %f1, %f1, %f3;
    mov.b32 %r8, %f1; shfl.sync.bfly.b32 %r9, %r8,  1, 31, 0xffffffff; mov.b32 %f3, %r9; add.f32 %f1, %f1, %f3;
    mov.u64 %rd6, smem; setp.ne.u32 %p1, %r7, 0; @%p1 bra WAIT_M;
    cvt.u64.u32 %rd3, %r6; shl.b64 %rd4, %rd3, 2; add.u64 %rd7, %rd6, %rd4; st.shared.f32 [%rd7], %f1;
WAIT_M: bar.sync 0;
    ld.shared.f32 %f10, [%rd6];
    ld.shared.f32 %f4, [%rd6 + 4];  add.f32 %f10, %f10, %f4;
    ld.shared.f32 %f4, [%rd6 + 8];  add.f32 %f10, %f10, %f4;
    ld.shared.f32 %f4, [%rd6 + 12]; add.f32 %f10, %f10, %f4;
    ld.shared.f32 %f4, [%rd6 + 16]; add.f32 %f10, %f10, %f4;
    ld.shared.f32 %f4, [%rd6 + 20]; add.f32 %f10, %f10, %f4;
    ld.shared.f32 %f4, [%rd6 + 24]; add.f32 %f10, %f10, %f4;
    ld.shared.f32 %f4, [%rd6 + 28]; add.f32 %f10, %f10, %f4;
    cvt.rn.f32.u32 %f6, %r0; div.rn.f32 %f10, %f10, %f6; // mean
    bar.sync 0;
    mov.f32 %f1, 0f00000000; mov.u32 %r2, %r1;
VAR_LOOP:
    setp.ge.u32 %p0, %r2, %r0; @%p0 bra VAR_RED;
    cvt.u64.u32 %rd3, %r2; shl.b64 %rd4, %rd3, 2; add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f2, [%rd5]; sub.f32 %f2, %f2, %f10; fma.rn.f32 %f1, %f2, %f2, %f1;
    add.u32 %r2, %r2, 256; bra VAR_LOOP;
VAR_RED:
    mov.b32 %r8, %f1; shfl.sync.bfly.b32 %r9, %r8, 16, 31, 0xffffffff; mov.b32 %f3, %r9; add.f32 %f1, %f1, %f3;
    mov.b32 %r8, %f1; shfl.sync.bfly.b32 %r9, %r8,  8, 31, 0xffffffff; mov.b32 %f3, %r9; add.f32 %f1, %f1, %f3;
    mov.b32 %r8, %f1; shfl.sync.bfly.b32 %r9, %r8,  4, 31, 0xffffffff; mov.b32 %f3, %r9; add.f32 %f1, %f1, %f3;
    mov.b32 %r8, %f1; shfl.sync.bfly.b32 %r9, %r8,  2, 31, 0xffffffff; mov.b32 %f3, %r9; add.f32 %f1, %f1, %f3;
    mov.b32 %r8, %f1; shfl.sync.bfly.b32 %r9, %r8,  1, 31, 0xffffffff; mov.b32 %f3, %r9; add.f32 %f1, %f1, %f3;
    setp.ne.u32 %p1, %r7, 0; @%p1 bra WAIT_V;
    cvt.u64.u32 %rd3, %r6; shl.b64 %rd4, %rd3, 2; add.u64 %rd7, %rd6, %rd4; st.shared.f32 [%rd7], %f1;
WAIT_V: bar.sync 0;
    ld.shared.f32 %f5, [%rd6];
    ld.shared.f32 %f4, [%rd6 + 4];  add.f32 %f5, %f5, %f4;
    ld.shared.f32 %f4, [%rd6 + 8];  add.f32 %f5, %f5, %f4;
    ld.shared.f32 %f4, [%rd6 + 12]; add.f32 %f5, %f5, %f4;
    ld.shared.f32 %f4, [%rd6 + 16]; add.f32 %f5, %f5, %f4;
    ld.shared.f32 %f4, [%rd6 + 20]; add.f32 %f5, %f5, %f4;
    ld.shared.f32 %f4, [%rd6 + 24]; add.f32 %f5, %f5, %f4;
    ld.shared.f32 %f4, [%rd6 + 28]; add.f32 %f5, %f5, %f4;
    div.rn.f32 %f5, %f5, %f6; add.f32 %f5, %f5, %f0; sqrt.rn.f32 %f5, %f5; rcp.rn.f32 %f7, %f5;
    setp.eq.u64 %p5, %rd12, 0;
    mov.u32 %r2, %r1;
LN_SCALE:
    setp.ge.u32 %p3, %r2, %r0; @%p3 bra DONE;
    cvt.u64.u32 %rd3, %r2; shl.b64 %rd4, %rd3, 2; add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f2, [%rd5]; sub.f32 %f2, %f2, %f10; mul.f32 %f9, %f2, %f7;
    shl.b64 %rd8, %rd3, 1; add.u64 %rd9, %rd2, %rd8; ld.global.u16 %rs0, [%rd9];
    cvt.u32.u16 %r5, %rs0; shl.b32 %r5, %r5, 16; mov.b32 %f8, %r5; mul.f32 %f9, %f9, %f8;
    @%p5 bra LN_STORE;
    add.u64 %rd13, %rd12, %rd8; ld.global.u16 %rs1, [%rd13];
    cvt.u32.u16 %r14, %rs1; shl.b32 %r14, %r14, 16; mov.b32 %f11, %r14; add.f32 %f9, %f9, %f11;
LN_STORE:
    add.u64 %rd5, %rd0, %rd4; st.global.f32 [%rd5], %f9;
    add.u32 %r2, %r2, 256; bra LN_SCALE;
DONE: ret;
}

// 6. Batched ResidualAdd (inout = alpha*inout + beta*addend): grid (ceil(n/256), B, 1)
.visible .entry residual_add_f32(
    .param .u64 p_inout, .param .u64 p_addend, .param .u32 p_n, .param .f32 p_alpha, .param .f32 p_beta
) {
    .reg .u32 %r<8>; .reg .u64 %rd<8>; .reg .f32 %f<6>; .reg .pred %p<2>;
    ld.param.u64 %rd0, [p_inout]; ld.param.u64 %rd1, [p_addend]; ld.param.u32 %r0, [p_n];
    ld.param.f32 %f3, [p_alpha]; ld.param.f32 %f4, [p_beta];
    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3; setp.ge.u32 %p0, %r4, %r0; @%p0 bra DONE;
    mov.u32 %r5, %ctaid.y; mul.wide.u32 %rd2, %r5, %r0; cvt.u64.u32 %rd6, %r4; add.u64 %rd2, %rd2, %rd6; shl.b64 %rd2, %rd2, 2;
    add.u64 %rd3, %rd0, %rd2; add.u64 %rd4, %rd1, %rd2;
    ld.global.f32 %f0, [%rd3]; ld.global.f32 %f1, [%rd4];
    mul.f32 %f2, %f0, %f3; fma.rn.f32 %f2, %f1, %f4, %f2; st.global.f32 [%rd3], %f2;
DONE: ret;
}

// 6b. Batched ElemScale (inout *= scale * (w[i] if w != 0 else 1)): grid (ceil(n/256), B, 1)
.visible .entry elem_scale_f32(
    .param .u64 p_inout, .param .u64 p_w, .param .u32 p_n, .param .f32 p_scale
) {
    .reg .u32 %r<9>; .reg .u16 %rs<2>; .reg .u64 %rd<8>; .reg .f32 %f<4>; .reg .pred %p<3>;
    ld.param.u64 %rd0, [p_inout]; ld.param.u64 %rd1, [p_w]; ld.param.u32 %r0, [p_n]; ld.param.f32 %f1, [p_scale];
    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3; setp.ge.u32 %p0, %r4, %r0; @%p0 bra DONE;
    mov.u32 %r5, %ctaid.y; mul.wide.u32 %rd2, %r5, %r0; cvt.u64.u32 %rd6, %r4; add.u64 %rd2, %rd2, %rd6; shl.b64 %rd2, %rd2, 2;
    add.u64 %rd3, %rd0, %rd2; ld.global.f32 %f0, [%rd3]; mul.f32 %f0, %f0, %f1;
    setp.eq.u64 %p1, %rd1, 0; @%p1 bra STORE_ES;
    shl.b64 %rd4, %rd6, 1; add.u64 %rd5, %rd1, %rd4; ld.global.u16 %rs0, [%rd5];
    cvt.u32.u16 %r6, %rs0; shl.b32 %r6, %r6, 16; mov.b32 %f2, %r6; mul.f32 %f0, %f0, %f2;
STORE_ES:
    st.global.f32 [%rd3], %f0;
DONE: ret;
}

// 6c. Batched CopySlice: out[b*size + i] = src[b*src_stride + src_offset + i], grid (ceil(size/256), B, 1)
.visible .entry copy_slice_f32(
    .param .u64 p_out, .param .u64 p_src, .param .u32 p_size, .param .u32 p_src_stride, .param .u32 p_src_off
) {
    .reg .u32 %r<10>; .reg .u64 %rd<8>; .reg .f32 %f<2>; .reg .pred %p<2>;
    ld.param.u64 %rd0, [p_out]; ld.param.u64 %rd1, [p_src];
    ld.param.u32 %r0, [p_size]; ld.param.u32 %r6, [p_src_stride]; ld.param.u32 %r7, [p_src_off];
    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3; setp.ge.u32 %p0, %r4, %r0; @%p0 bra DONE;
    mov.u32 %r5, %ctaid.y;
    mul.wide.u32 %rd2, %r5, %r6; add.u32 %r8, %r7, %r4; cvt.u64.u32 %rd3, %r8; add.u64 %rd2, %rd2, %rd3; shl.b64 %rd2, %rd2, 2;
    add.u64 %rd4, %rd1, %rd2; ld.global.f32 %f0, [%rd4];
    mul.wide.u32 %rd5, %r5, %r0; cvt.u64.u32 %rd6, %r4; add.u64 %rd5, %rd5, %rd6; shl.b64 %rd5, %rd5, 2;
    add.u64 %rd7, %rd0, %rd5; st.global.f32 [%rd7], %f0;
DONE: ret;
}

// 6d. Batched LogitSoftcap: x = cap * tanh(x / cap), grid (ceil(n/256), B, 1)
.visible .entry logit_softcap_f32(
    .param .u64 p_inout, .param .u32 p_n, .param .f32 p_cap
) {
    .reg .u32 %r<8>; .reg .u64 %rd<6>; .reg .f32 %f<8>; .reg .pred %p<2>;
    ld.param.u64 %rd0, [p_inout]; ld.param.u32 %r0, [p_n]; ld.param.f32 %f1, [p_cap];
    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3; setp.ge.u32 %p0, %r4, %r0; @%p0 bra DONE;
    mov.u32 %r5, %ctaid.y; mul.wide.u32 %rd2, %r5, %r0; cvt.u64.u32 %rd3, %r4; add.u64 %rd2, %rd2, %rd3; shl.b64 %rd2, %rd2, 2;
    add.u64 %rd4, %rd0, %rd2; ld.global.f32 %f0, [%rd4];
    div.rn.f32 %f2, %f0, %f1; min.f32 %f2, %f2, 0f41200000; max.f32 %f2, %f2, 0fc1200000;
    mul.f32 %f3, %f2, 0fc038aa3b; ex2.approx.f32 %f4, %f3; add.f32 %f4, %f4, 0f3f800000;
    div.rn.f32 %f5, 0f40000000, %f4; sub.f32 %f5, %f5, 0f3f800000; mul.f32 %f6, %f5, %f1;
    st.global.f32 [%rd4], %f6;
DONE: ret;
}

// 6e. Batched MoE Softmax + TopK Router (up to 256 experts): grid (B, 1, 1), block (256, 1, 1)
.visible .entry moe_router_f32(
    .param .u64 p_topk_ids, .param .u64 p_topk_w, .param .u64 p_scores, .param .u64 p_exp_scale,
    .param .u32 p_num_experts, .param .u32 p_top_k, .param .u32 p_norm_topk
) {
    .shared .align 4 .f32 s_prob[256];
    .reg .u32 %r<16>; .reg .u16 %rs<2>; .reg .u64 %rd<12>; .reg .f32 %f<12>; .reg .pred %p<7>;
    ld.param.u64 %rd0, [p_topk_ids]; ld.param.u64 %rd1, [p_topk_w]; ld.param.u64 %rd2, [p_scores]; ld.param.u64 %rd3, [p_exp_scale];
    ld.param.u32 %r0, [p_num_experts]; ld.param.u32 %r1, [p_top_k]; ld.param.u32 %r2, [p_norm_topk];
    mov.u32 %r3, %ctaid.x; mov.u32 %r4, %tid.x;
    mul.wide.u32 %rd4, %r3, %r0; shl.b64 %rd4, %rd4, 2; add.u64 %rd2, %rd2, %rd4;
    mov.u64 %rd5, s_prob; cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd7, %rd5, %rd6;
    mov.f32 %f0, 0fc9742400; // -1e6
    setp.ge.u32 %p0, %r4, %r0; @%p0 bra STORE_INIT;
    add.u64 %rd8, %rd2, %rd6; ld.global.f32 %f0, [%rd8];
STORE_INIT:
    st.shared.f32 [%rd7], %f0; bar.sync 0;
    setp.ne.u32 %p1, %r4, 0; @%p1 bra DONE;
    // Thread 0 computes exact softmax + top_k in shared memory (E <= 256 -> ~2us!)
    mov.f32 %f1, 0fc9742400; mov.u32 %r5, 0;
MAX_L:
    setp.ge.u32 %p2, %r5, %r0; @%p2 bra MAX_D;
    cvt.u64.u32 %rd8, %r5; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd5, %rd8;
    ld.shared.f32 %f2, [%rd8]; max.f32 %f1, %f1, %f2; add.u32 %r5, %r5, 1; bra MAX_L;
MAX_D:
    mov.f32 %f3, 0f00000000; mov.u32 %r5, 0;
EXP_L:
    setp.ge.u32 %p2, %r5, %r0; @%p2 bra EXP_D;
    cvt.u64.u32 %rd8, %r5; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd5, %rd8;
    ld.shared.f32 %f2, [%rd8]; sub.f32 %f2, %f2, %f1; mul.f32 %f2, %f2, 0f3fb8aa3b;
    ex2.approx.f32 %f2, %f2; st.shared.f32 [%rd8], %f2; add.f32 %f3, %f3, %f2;
    add.u32 %r5, %r5, 1; bra EXP_L;
EXP_D:
    rcp.rn.f32 %f4, %f3; mov.u32 %r5, 0;
NORM_L:
    setp.ge.u32 %p2, %r5, %r0; @%p2 bra NORM_D;
    cvt.u64.u32 %rd8, %r5; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd5, %rd8;
    ld.shared.f32 %f2, [%rd8]; mul.f32 %f2, %f2, %f4; st.shared.f32 [%rd8], %f2;
    add.u32 %r5, %r5, 1; bra NORM_L;
NORM_D:
    mul.wide.u32 %rd9, %r3, %r1; shl.b64 %rd9, %rd9, 2;
    add.u64 %rd10, %rd0, %rd9; add.u64 %rd11, %rd1, %rd9;
    mov.f32 %f5, 0f00000000; mov.u32 %r6, 0;
TOPK_L:
    setp.ge.u32 %p2, %r6, %r1; @%p2 bra TOPK_D;
    mov.f32 %f6, 0fbf800000; mov.u32 %r7, 0; mov.u32 %r5, 0;
FIND_L:
    setp.ge.u32 %p3, %r5, %r0; @%p3 bra FIND_D;
    cvt.u64.u32 %rd8, %r5; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd5, %rd8;
    ld.shared.f32 %f2, [%rd8]; setp.gt.f32 %p4, %f2, %f6;
    selp.f32 %f6, %f2, %f6, %p4; selp.u32 %r7, %r5, %r7, %p4;
    add.u32 %r5, %r5, 1; bra FIND_L;
FIND_D:
    cvt.u64.u32 %rd8, %r7; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd5, %rd8;
    mov.f32 %f7, 0fbf800000; st.shared.f32 [%rd8], %f7; // mark used
    cvt.u64.u32 %rd8, %r6; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd6, %rd10, %rd8; st.global.u32 [%rd6], %r7;
    add.u64 %rd6, %rd11, %rd8; st.global.f32 [%rd6], %f6;
    add.f32 %f5, %f5, %f6; add.u32 %r6, %r6, 1; bra TOPK_L;
TOPK_D:
    rcp.rn.f32 %f8, %f5; mov.u32 %r6, 0;
    setp.ne.u32 %p5, %r2, 0; setp.ne.u64 %p6, %rd3, 0;
POST_L:
    setp.ge.u32 %p2, %r6, %r1; @%p2 bra DONE;
    cvt.u64.u32 %rd8, %r6; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd6, %rd11, %rd8; ld.global.f32 %f6, [%rd6];
    @%p5 mul.f32 %f6, %f6, %f8;
    @!%p6 bra SKIP_ES;
    add.u64 %rd7, %rd10, %rd8; ld.global.u32 %r7, [%rd7];
    cvt.u64.u32 %rd7, %r7; shl.b64 %rd7, %rd7, 1; add.u64 %rd7, %rd3, %rd7;
    ld.global.u16 %rs0, [%rd7]; cvt.u32.u16 %r8, %rs0; shl.b32 %r8, %r8, 16; mov.b32 %f9, %r8;
    mul.f32 %f6, %f6, %f9;
SKIP_ES:
    st.global.f32 [%rd6], %f6; add.u32 %r6, %r6, 1; bra POST_L;
DONE: ret;
}

// 6f. Batched MoE Gate+Up+Act (Q4_G32): grid (ceil(M/4), top_k, B), block (128, 1, 1)
//     gate_up_qs layout: [E, 2*M, H/8], gate_up_sc: [E, 2*M, H/32]
.visible .entry moe_gate_up_act_q4(
    .param .u64 p_act_out, .param .u64 p_x, .param .u64 p_gu_qs, .param .u64 p_gu_sc,
    .param .u64 p_topk_ids, .param .u32 p_m, .param .u32 p_h, .param .u32 p_top_k, .param .u32 p_act
) {
    .reg .u32 %r<32>; .reg .u64 %rd<18>; .reg .f32 %fx<8>; .reg .f32 %fw<2>; .reg .f32 %fg<2>; .reg .f32 %fu<2>; .reg .f32 %fs<4>; .reg .f32 %ft<8>; .reg .pred %p<6>;
    ld.param.u64 %rd0, [p_act_out]; ld.param.u64 %rd1, [p_x]; ld.param.u64 %rd2, [p_gu_qs]; ld.param.u64 %rd3, [p_gu_sc]; ld.param.u64 %rd4, [p_topk_ids];
    ld.param.u32 %r0, [p_m]; ld.param.u32 %r1, [p_h]; ld.param.u32 %r2, [p_top_k]; ld.param.u32 %r23, [p_act];
    mov.u32 %r3, %tid.x; shr.u32 %r4, %r3, 5; and.b32 %r5, %r3, 31; mov.u32 %r6, %ctaid.x;
    mad.lo.u32 %r7, %r6, 4, %r4; setp.ge.u32 %p0, %r7, %r0; @%p0 bra DONE;
    mov.u32 %r8, %ctaid.y; mov.u32 %r9, %ctaid.z; // j=ctaid.y, b=ctaid.z
    mad.lo.u32 %r10, %r9, %r2, %r8; // slot = b * top_k + j
    cvt.u64.u32 %rd5, %r10; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd4, %rd5;
    ld.global.u32 %r11, [%rd5];     // expert_id
    shl.b32 %r12, %r0, 1;           // 2*M
    mad.lo.u32 %r13, %r11, %r12, %r7; // gate_row = e*2*M + r
    add.u32 %r14, %r13, %r0;          // up_row = gate_row + M
    shr.u32 %r15, %r1, 3; shr.u32 %r16, %r1, 5;
    mul.wide.u32 %rd6, %r13, %r15; shl.b64 %rd6, %rd6, 2; add.u64 %rd10, %rd2, %rd6; // g_qs
    mul.wide.u32 %rd6, %r14, %r15; shl.b64 %rd6, %rd6, 2; add.u64 %rd11, %rd2, %rd6; // u_qs
    mul.wide.u32 %rd6, %r13, %r16; shl.b64 %rd6, %rd6, 2; add.u64 %rd12, %rd3, %rd6; // g_sc
    mul.wide.u32 %rd6, %r14, %r16; shl.b64 %rd6, %rd6, 2; add.u64 %rd13, %rd3, %rd6; // u_sc
    mul.wide.u32 %rd9, %r9, %r1; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd1, %rd9;    // x_row
    mov.f32 %fg0, 0f00000000; mov.f32 %fg1, 0f00000000; mov.f32 %fu0, 0f00000000; mov.f32 %fu1, 0f00000000;
    mov.u32 %r17, %r5;
LOOP:
    setp.ge.u32 %p1, %r17, %r15; @%p1 bra RED;
    cvt.u64.u32 %rd14, %r17; shl.b64 %rd15, %rd14, 2;
    shr.u32 %r18, %r17, 2; cvt.u64.u32 %rd16, %r18; shl.b64 %rd16, %rd16, 2;
    shl.b64 %rd17, %rd14, 5; add.u64 %rd17, %rd9, %rd17;
    ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd17];
    ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd17 + 16];
    add.u64 %rd6, %rd10, %rd15; ld.global.u32 %r19, [%rd6];
    add.u64 %rd6, %rd12, %rd16; ld.global.f32 %fs0, [%rd6]; mul.f32 %fs1, %fs0, 0fc1000000;
"#,
    );
    ptx.push_str(&ptx_q4_dot8("%r19", "%fs0", "%fs1", "%fg0", "%fg1"));
    ptx.push_str(
        r#"    add.u64 %rd6, %rd11, %rd15; ld.global.u32 %r20, [%rd6];
    add.u64 %rd6, %rd13, %rd16; ld.global.f32 %fs2, [%rd6]; mul.f32 %fs3, %fs2, 0fc1000000;
"#,
    );
    ptx.push_str(&ptx_q4_dot8("%r20", "%fs2", "%fs3", "%fu0", "%fu1"));
    ptx.push_str(
        r#"    add.u32 %r17, %r17, 32; bra LOOP;
RED:
    add.f32 %fg0, %fg0, %fg1; add.f32 %fu0, %fu0, %fu1;
    mov.b32 %r21, %fg0; shfl.sync.bfly.b32 %r22, %r21, 16, 31, 0xffffffff; mov.b32 %ft0, %r22; add.f32 %fg0, %fg0, %ft0;
    mov.b32 %r21, %fg0; shfl.sync.bfly.b32 %r22, %r21,  8, 31, 0xffffffff; mov.b32 %ft0, %r22; add.f32 %fg0, %fg0, %ft0;
    mov.b32 %r21, %fg0; shfl.sync.bfly.b32 %r22, %r21,  4, 31, 0xffffffff; mov.b32 %ft0, %r22; add.f32 %fg0, %fg0, %ft0;
    mov.b32 %r21, %fg0; shfl.sync.bfly.b32 %r22, %r21,  2, 31, 0xffffffff; mov.b32 %ft0, %r22; add.f32 %fg0, %fg0, %ft0;
    mov.b32 %r21, %fg0; shfl.sync.bfly.b32 %r22, %r21,  1, 31, 0xffffffff; mov.b32 %ft0, %r22; add.f32 %fg0, %fg0, %ft0;
    mov.b32 %r21, %fu0; shfl.sync.bfly.b32 %r22, %r21, 16, 31, 0xffffffff; mov.b32 %ft0, %r22; add.f32 %fu0, %fu0, %ft0;
    mov.b32 %r21, %fu0; shfl.sync.bfly.b32 %r22, %r21,  8, 31, 0xffffffff; mov.b32 %ft0, %r22; add.f32 %fu0, %fu0, %ft0;
    mov.b32 %r21, %fu0; shfl.sync.bfly.b32 %r22, %r21,  4, 31, 0xffffffff; mov.b32 %ft0, %r22; add.f32 %fu0, %fu0, %ft0;
    mov.b32 %r21, %fu0; shfl.sync.bfly.b32 %r22, %r21,  2, 31, 0xffffffff; mov.b32 %ft0, %r22; add.f32 %fu0, %fu0, %ft0;
    mov.b32 %r21, %fu0; shfl.sync.bfly.b32 %r22, %r21,  1, 31, 0xffffffff; mov.b32 %ft0, %r22; add.f32 %fu0, %fu0, %ft0;
    setp.ne.u32 %p2, %r5, 0; @%p2 bra DONE;
    setp.eq.u32 %p3, %r23, 0; @%p3 bra M_SILU;
    mul.f32 %ft6, %fg0, %fg0; mul.f32 %ft6, %ft6, %fg0;
    fma.rn.f32 %ft6, %ft6, 0f3d372713, %fg0; mul.f32 %ft6, %ft6, 0f3f4c422a;
    min.f32 %ft6, %ft6, 0f41200000; max.f32 %ft6, %ft6, 0fc1200000;
    mul.f32 %ft1, %ft6, 0fc038aa3b; bra M_SIG;
M_SILU:
    mul.f32 %ft1, %fg0, 0fbfb8aa3b;
M_SIG:
    ex2.approx.f32 %ft2, %ft1; add.f32 %ft3, %ft2, 0f3f800000;
    div.rn.f32 %ft4, %fg0, %ft3; mul.f32 %ft5, %ft4, %fu0;
    mul.wide.u32 %rd14, %r10, %r0; cvt.u64.u32 %rd15, %r7; add.u64 %rd14, %rd14, %rd15;
    shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd0, %rd14; st.global.f32 [%rd14], %ft5;
DONE: ret;
}

// 6g. Batched MoE Down + Weighted Reduce (Q4_G32): grid (ceil(H/4), B, 1), block (128, 1, 1)
.visible .entry moe_down_reduce_q4(
    .param .u64 p_out, .param .u64 p_act, .param .u64 p_d_qs, .param .u64 p_d_sc,
    .param .u64 p_topk_ids, .param .u64 p_topk_w, .param .u32 p_h, .param .u32 p_m, .param .u32 p_top_k
) {
    .reg .u32 %r<32>; .reg .u64 %rd<18>; .reg .f32 %fx<8>; .reg .f32 %fw<2>; .reg .f32 %fa<4>; .reg .f32 %fs<4>; .reg .f32 %ft<4>; .reg .pred %p<6>;
    ld.param.u64 %rd0, [p_out]; ld.param.u64 %rd1, [p_act]; ld.param.u64 %rd2, [p_d_qs]; ld.param.u64 %rd3, [p_d_sc];
    ld.param.u64 %rd4, [p_topk_ids]; ld.param.u64 %rd5, [p_topk_w];
    ld.param.u32 %r0, [p_h]; ld.param.u32 %r1, [p_m]; ld.param.u32 %r2, [p_top_k];
    mov.u32 %r3, %tid.x; shr.u32 %r4, %r3, 5; and.b32 %r5, %r3, 31; mov.u32 %r6, %ctaid.x;
    mad.lo.u32 %r7, %r6, 4, %r4; setp.ge.u32 %p0, %r7, %r0; @%p0 bra DONE;
    mov.u32 %r8, %ctaid.y;          // b
    shr.u32 %r9, %r1, 3; shr.u32 %r10, %r1, 5;
    mov.f32 %fa2, 0f00000000; mov.u32 %r11, 0;
JLOOP:
    setp.ge.u32 %p1, %r11, %r2; @%p1 bra RED;
    mad.lo.u32 %r12, %r8, %r2, %r11; // slot = b*top_k + j
    cvt.u64.u32 %rd6, %r12; shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd4, %rd6; ld.global.u32 %r13, [%rd7]; // expert_id
    add.u64 %rd7, %rd5, %rd6; ld.global.f32 %ft2, [%rd7]; // expert_w
    mad.lo.u32 %r14, %r13, %r0, %r7; // down_row = e*H + r
    mul.wide.u32 %rd8, %r14, %r9; shl.b64 %rd8, %rd8, 2; add.u64 %rd10, %rd2, %rd8;
    mul.wide.u32 %rd8, %r14, %r10; shl.b64 %rd8, %rd8, 2; add.u64 %rd11, %rd3, %rd8;
    mul.wide.u32 %rd12, %r12, %r1; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd1, %rd12;
    mov.f32 %fa0, 0f00000000; mov.f32 %fa1, 0f00000000; mov.u32 %r15, %r5;
KLOOP:
    setp.ge.u32 %p2, %r15, %r9; @%p2 bra KDONE;
    cvt.u64.u32 %rd13, %r15; shl.b64 %rd14, %rd13, 2;
    shr.u32 %r16, %r15, 2; cvt.u64.u32 %rd15, %r16; shl.b64 %rd15, %rd15, 2;
    shl.b64 %rd16, %rd13, 5; add.u64 %rd16, %rd12, %rd16;
    ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd16];
    ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd16 + 16];
    add.u64 %rd17, %rd10, %rd14; ld.global.u32 %r17, [%rd17];
    add.u64 %rd17, %rd11, %rd15; ld.global.f32 %fs0, [%rd17]; mul.f32 %fs1, %fs0, 0fc1000000;
"#,
    );
    ptx.push_str(&ptx_q4_dot8("%r17", "%fs0", "%fs1", "%fa0", "%fa1"));
    ptx.push_str(
        r#"    add.u32 %r15, %r15, 32; bra KLOOP;
KDONE:
    add.f32 %fa0, %fa0, %fa1; fma.rn.f32 %fa2, %fa0, %ft2, %fa2;
    add.u32 %r11, %r11, 1; bra JLOOP;
RED:
    mov.b32 %r18, %fa2; shfl.sync.bfly.b32 %r19, %r18, 16, 31, 0xffffffff; mov.b32 %ft0, %r19; add.f32 %fa2, %fa2, %ft0;
    mov.b32 %r18, %fa2; shfl.sync.bfly.b32 %r19, %r18,  8, 31, 0xffffffff; mov.b32 %ft0, %r19; add.f32 %fa2, %fa2, %ft0;
    mov.b32 %r18, %fa2; shfl.sync.bfly.b32 %r19, %r18,  4, 31, 0xffffffff; mov.b32 %ft0, %r19; add.f32 %fa2, %fa2, %ft0;
    mov.b32 %r18, %fa2; shfl.sync.bfly.b32 %r19, %r18,  2, 31, 0xffffffff; mov.b32 %ft0, %r19; add.f32 %fa2, %fa2, %ft0;
    mov.b32 %r18, %fa2; shfl.sync.bfly.b32 %r19, %r18,  1, 31, 0xffffffff; mov.b32 %ft0, %r19; add.f32 %fa2, %fa2, %ft0;
    setp.ne.u32 %p3, %r5, 0; @%p3 bra DONE;
    mul.wide.u32 %rd14, %r8, %r0; cvt.u64.u32 %rd15, %r7; add.u64 %rd14, %rd14, %rd15;
    shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd0, %rd14; st.global.f32 [%rd14], %fa2;
DONE: ret;
}

// 6h. Batched MoE Gate+Up+Act (BF16) & Down+Reduce (BF16)
.visible .entry moe_gate_up_act_bf16(
    .param .u64 p_act_out, .param .u64 p_x, .param .u64 p_gu_w,
    .param .u64 p_topk_ids, .param .u32 p_m, .param .u32 p_h, .param .u32 p_top_k, .param .u32 p_act
) {
    .reg .u32 %r<26>; .reg .u16 %rs<2>; .reg .u64 %rd<16>; .reg .f32 %fx<4>; .reg .f32 %fw<4>; .reg .f32 %fg<2>; .reg .f32 %fu<2>; .reg .f32 %ft<8>; .reg .pred %p<6>;
    ld.param.u64 %rd0, [p_act_out]; ld.param.u64 %rd1, [p_x]; ld.param.u64 %rd2, [p_gu_w]; ld.param.u64 %rd4, [p_topk_ids];
    ld.param.u32 %r0, [p_m]; ld.param.u32 %r1, [p_h]; ld.param.u32 %r2, [p_top_k]; ld.param.u32 %r23, [p_act];
    mov.u32 %r3, %tid.x; shr.u32 %r4, %r3, 5; and.b32 %r5, %r3, 31; mov.u32 %r6, %ctaid.x;
    mad.lo.u32 %r7, %r6, 4, %r4; setp.ge.u32 %p0, %r7, %r0; @%p0 bra DONE;
    mov.u32 %r8, %ctaid.y; mov.u32 %r9, %ctaid.z;
    mad.lo.u32 %r10, %r9, %r2, %r8;
    cvt.u64.u32 %rd5, %r10; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd4, %rd5; ld.global.u32 %r11, [%rd5];
    shl.b32 %r12, %r0, 1; mad.lo.u32 %r13, %r11, %r12, %r7; add.u32 %r14, %r13, %r0;
    mul.wide.u32 %rd6, %r13, %r1; shl.b64 %rd6, %rd6, 1; add.u64 %rd10, %rd2, %rd6;
    mul.wide.u32 %rd6, %r14, %r1; shl.b64 %rd6, %rd6, 1; add.u64 %rd11, %rd2, %rd6;
    mul.wide.u32 %rd9, %r9, %r1; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd1, %rd9;
    mov.f32 %fg0, 0f00000000; mov.f32 %fu0, 0f00000000; mov.u32 %r15, %r5;
LOOP:
    setp.ge.u32 %p1, %r15, %r1; @%p1 bra RED;
    cvt.u64.u32 %rd12, %r15; shl.b64 %rd13, %rd12, 2; add.u64 %rd14, %rd9, %rd13; ld.global.f32 %fx0, [%rd14];
    shl.b64 %rd13, %rd12, 1;
    add.u64 %rd14, %rd10, %rd13; ld.global.u16 %rs0, [%rd14]; cvt.u32.u16 %r16, %rs0; shl.b32 %r16, %r16, 16; mov.b32 %fw0, %r16;
    add.u64 %rd14, %rd11, %rd13; ld.global.u16 %rs0, [%rd14]; cvt.u32.u16 %r16, %rs0; shl.b32 %r16, %r16, 16; mov.b32 %fw1, %r16;
    fma.rn.f32 %fg0, %fw0, %fx0, %fg0; fma.rn.f32 %fu0, %fw1, %fx0, %fu0;
    add.u32 %r15, %r15, 32; bra LOOP;
RED:
    mov.b32 %r21, %fg0; shfl.sync.bfly.b32 %r22, %r21, 16, 31, 0xffffffff; mov.b32 %ft0, %r22; add.f32 %fg0, %fg0, %ft0;
    mov.b32 %r21, %fg0; shfl.sync.bfly.b32 %r22, %r21,  8, 31, 0xffffffff; mov.b32 %ft0, %r22; add.f32 %fg0, %fg0, %ft0;
    mov.b32 %r21, %fg0; shfl.sync.bfly.b32 %r22, %r21,  4, 31, 0xffffffff; mov.b32 %ft0, %r22; add.f32 %fg0, %fg0, %ft0;
    mov.b32 %r21, %fg0; shfl.sync.bfly.b32 %r22, %r21,  2, 31, 0xffffffff; mov.b32 %ft0, %r22; add.f32 %fg0, %fg0, %ft0;
    mov.b32 %r21, %fg0; shfl.sync.bfly.b32 %r22, %r21,  1, 31, 0xffffffff; mov.b32 %ft0, %r22; add.f32 %fg0, %fg0, %ft0;
    mov.b32 %r21, %fu0; shfl.sync.bfly.b32 %r22, %r21, 16, 31, 0xffffffff; mov.b32 %ft0, %r22; add.f32 %fu0, %fu0, %ft0;
    mov.b32 %r21, %fu0; shfl.sync.bfly.b32 %r22, %r21,  8, 31, 0xffffffff; mov.b32 %ft0, %r22; add.f32 %fu0, %fu0, %ft0;
    mov.b32 %r21, %fu0; shfl.sync.bfly.b32 %r22, %r21,  4, 31, 0xffffffff; mov.b32 %ft0, %r22; add.f32 %fu0, %fu0, %ft0;
    mov.b32 %r21, %fu0; shfl.sync.bfly.b32 %r22, %r21,  2, 31, 0xffffffff; mov.b32 %ft0, %r22; add.f32 %fu0, %fu0, %ft0;
    mov.b32 %r21, %fu0; shfl.sync.bfly.b32 %r22, %r21,  1, 31, 0xffffffff; mov.b32 %ft0, %r22; add.f32 %fu0, %fu0, %ft0;
    setp.ne.u32 %p2, %r5, 0; @%p2 bra DONE;
    setp.eq.u32 %p3, %r23, 0; @%p3 bra MB_SILU;
    mul.f32 %ft6, %fg0, %fg0; mul.f32 %ft6, %ft6, %fg0;
    fma.rn.f32 %ft6, %ft6, 0f3d372713, %fg0; mul.f32 %ft6, %ft6, 0f3f4c422a;
    min.f32 %ft6, %ft6, 0f41200000; max.f32 %ft6, %ft6, 0fc1200000;
    mul.f32 %ft1, %ft6, 0fc038aa3b; bra MB_SIG;
MB_SILU:
    mul.f32 %ft1, %fg0, 0fbfb8aa3b;
MB_SIG:
    ex2.approx.f32 %ft2, %ft1; add.f32 %ft3, %ft2, 0f3f800000;
    div.rn.f32 %ft4, %fg0, %ft3; mul.f32 %ft5, %ft4, %fu0;
    mul.wide.u32 %rd14, %r10, %r0; cvt.u64.u32 %rd15, %r7; add.u64 %rd14, %rd14, %rd15;
    shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd0, %rd14; st.global.f32 [%rd14], %ft5;
DONE: ret;
}

.visible .entry moe_down_reduce_bf16(
    .param .u64 p_out, .param .u64 p_act, .param .u64 p_d_w,
    .param .u64 p_topk_ids, .param .u64 p_topk_w, .param .u32 p_h, .param .u32 p_m, .param .u32 p_top_k
) {
    .reg .u32 %r<22>; .reg .u16 %rs<2>; .reg .u64 %rd<16>; .reg .f32 %fx<2>; .reg .f32 %fw<2>; .reg .f32 %fa<4>; .reg .f32 %ft<4>; .reg .pred %p<5>;
    ld.param.u64 %rd0, [p_out]; ld.param.u64 %rd1, [p_act]; ld.param.u64 %rd2, [p_d_w];
    ld.param.u64 %rd4, [p_topk_ids]; ld.param.u64 %rd5, [p_topk_w];
    ld.param.u32 %r0, [p_h]; ld.param.u32 %r1, [p_m]; ld.param.u32 %r2, [p_top_k];
    mov.u32 %r3, %tid.x; shr.u32 %r4, %r3, 5; and.b32 %r5, %r3, 31; mov.u32 %r6, %ctaid.x;
    mad.lo.u32 %r7, %r6, 4, %r4; setp.ge.u32 %p0, %r7, %r0; @%p0 bra DONE;
    mov.u32 %r8, %ctaid.y;
    mov.f32 %fa2, 0f00000000; mov.u32 %r11, 0;
JLOOP:
    setp.ge.u32 %p1, %r11, %r2; @%p1 bra RED;
    mad.lo.u32 %r12, %r8, %r2, %r11;
    cvt.u64.u32 %rd6, %r12; shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd4, %rd6; ld.global.u32 %r13, [%rd7];
    add.u64 %rd7, %rd5, %rd6; ld.global.f32 %ft2, [%rd7];
    mad.lo.u32 %r14, %r13, %r0, %r7;
    mul.wide.u32 %rd8, %r14, %r1; shl.b64 %rd8, %rd8, 1; add.u64 %rd10, %rd2, %rd8;
    mul.wide.u32 %rd12, %r12, %r1; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd1, %rd12;
    mov.f32 %fa0, 0f00000000; mov.u32 %r15, %r5;
KLOOP:
    setp.ge.u32 %p2, %r15, %r1; @%p2 bra KDONE;
    cvt.u64.u32 %rd13, %r15; shl.b64 %rd14, %rd13, 2; add.u64 %rd15, %rd12, %rd14; ld.global.f32 %fx0, [%rd15];
    shl.b64 %rd14, %rd13, 1; add.u64 %rd15, %rd10, %rd14; ld.global.u16 %rs0, [%rd15];
    cvt.u32.u16 %r16, %rs0; shl.b32 %r16, %r16, 16; mov.b32 %fw0, %r16;
    fma.rn.f32 %fa0, %fw0, %fx0, %fa0; add.u32 %r15, %r15, 32; bra KLOOP;
KDONE:
    fma.rn.f32 %fa2, %fa0, %ft2, %fa2; add.u32 %r11, %r11, 1; bra JLOOP;
RED:
    mov.b32 %r18, %fa2; shfl.sync.bfly.b32 %r19, %r18, 16, 31, 0xffffffff; mov.b32 %ft0, %r19; add.f32 %fa2, %fa2, %ft0;
    mov.b32 %r18, %fa2; shfl.sync.bfly.b32 %r19, %r18,  8, 31, 0xffffffff; mov.b32 %ft0, %r19; add.f32 %fa2, %fa2, %ft0;
    mov.b32 %r18, %fa2; shfl.sync.bfly.b32 %r19, %r18,  4, 31, 0xffffffff; mov.b32 %ft0, %r19; add.f32 %fa2, %fa2, %ft0;
    mov.b32 %r18, %fa2; shfl.sync.bfly.b32 %r19, %r18,  2, 31, 0xffffffff; mov.b32 %ft0, %r19; add.f32 %fa2, %fa2, %ft0;
    mov.b32 %r18, %fa2; shfl.sync.bfly.b32 %r19, %r18,  1, 31, 0xffffffff; mov.b32 %ft0, %r19; add.f32 %fa2, %fa2, %ft0;
    setp.ne.u32 %p3, %r5, 0; @%p3 bra DONE;
    mul.wide.u32 %rd14, %r8, %r0; cvt.u64.u32 %rd15, %r7; add.u64 %rd14, %rd14, %rd15;
    shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd0, %rd14; st.global.f32 [%rd14], %fa2;
DONE: ret;
}

// 7a. Batched 2-Stage Parallel Argmax Stage 1: grid (64, B, 1)
.visible .entry argmax_stage1_f32(
    .param .u64 p_part_vals, .param .u64 p_part_idxs, .param .u64 p_logits, .param .u32 p_n
) {
    .shared .align 4 .f32 s_val[256]; .shared .align 4 .u32 s_idx[256];
    .reg .u32 %r<14>; .reg .u64 %rd<13>; .reg .f32 %f<6>; .reg .pred %p<6>;
    ld.param.u64 %rd0, [p_part_vals]; ld.param.u64 %rd1, [p_part_idxs]; ld.param.u64 %rd2, [p_logits]; ld.param.u32 %r0, [p_n];
    mov.u32 %r12, %ctaid.y;           // b
    mul.wide.u32 %rd11, %r12, %r0; shl.b64 %rd11, %rd11, 2; add.u64 %rd2, %rd2, %rd11;
    mov.u32 %r1, %tid.x; mov.u32 %r10, %ctaid.x; mov.u32 %r11, %nctaid.x;
    shl.b32 %r9, %r11, 8; mad.lo.u32 %r3, %r10, 256, %r1;
    mov.f32 %f0, 0fff7fffff; mov.u32 %r2, 0;
SCAN:
    setp.ge.u32 %p0, %r3, %r0; @%p0 bra SCAN_DONE;
    cvt.u64.u32 %rd3, %r3; shl.b64 %rd3, %rd3, 2; add.u64 %rd4, %rd2, %rd3;
    ld.global.f32 %f1, [%rd4]; setp.gt.f32 %p1, %f1, %f0;
    selp.f32 %f0, %f1, %f0, %p1; selp.u32 %r2, %r3, %r2, %p1; add.u32 %r3, %r3, %r9; bra SCAN;
SCAN_DONE:
    mov.u64 %rd5, s_val; mov.u64 %rd6, s_idx; cvt.u64.u32 %rd3, %r1; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd7, %rd5, %rd3; add.u64 %rd8, %rd6, %rd3;
    st.shared.f32 [%rd7], %f0; st.shared.u32 [%rd8], %r2; bar.sync 0;
    mov.u32 %r4, 128;
RED:
    setp.eq.u32 %p2, %r4, 0; @%p2 bra WRITE; setp.ge.u32 %p3, %r1, %r4; @%p3 bra SKIP;
    add.u32 %r5, %r1, %r4; cvt.u64.u32 %rd3, %r5; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd9, %rd5, %rd3; add.u64 %rd10, %rd6, %rd3;
    ld.shared.f32 %f2, [%rd7]; ld.shared.f32 %f3, [%rd9]; ld.shared.u32 %r6, [%rd8]; ld.shared.u32 %r7, [%rd10];
    setp.gt.f32 %p4, %f3, %f2; selp.f32 %f2, %f3, %f2, %p4; selp.u32 %r6, %r7, %r6, %p4;
    st.shared.f32 [%rd7], %f2; st.shared.u32 [%rd8], %r6;
SKIP: bar.sync 0; shr.u32 %r4, %r4, 1; bra RED;
WRITE:
    setp.ne.u32 %p5, %r1, 0; @%p5 bra DONE;
    ld.shared.f32 %f4, [%rd5]; ld.shared.u32 %r8, [%rd6];
    mad.lo.u32 %r13, %r12, %r11, %r10; // b * 64 + cta_x
    cvt.u64.u32 %rd3, %r13; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd9, %rd0, %rd3; add.u64 %rd10, %rd1, %rd3;
    st.global.f32 [%rd9], %f4; st.global.u32 [%rd10], %r8;
DONE: ret;
}

// 7b. Batched 2-Stage Parallel Argmax Stage 2: grid (1, B, 1)
.visible .entry argmax_stage2_f32(
    .param .u64 p_out_idx, .param .u64 p_part_vals, .param .u64 p_part_idxs, .param .u32 p_num_parts
) {
    .shared .align 4 .f32 s_val[64]; .shared .align 4 .u32 s_idx[64];
    .reg .u32 %r<12>; .reg .u64 %rd<12>; .reg .f32 %f<6>; .reg .pred %p<6>;
    ld.param.u64 %rd0, [p_out_idx]; ld.param.u64 %rd1, [p_part_vals]; ld.param.u64 %rd2, [p_part_idxs]; ld.param.u32 %r0, [p_num_parts];
    mov.u32 %r10, %ctaid.y;           // b
    mul.wide.u32 %rd10, %r10, %r0; shl.b64 %rd10, %rd10, 2;
    add.u64 %rd1, %rd1, %rd10; add.u64 %rd2, %rd2, %rd10;
    mov.u32 %r1, %tid.x; mov.f32 %f0, 0fff7fffff; mov.u32 %r2, 0;
    setp.ge.u32 %p0, %r1, %r0; @%p0 bra STORE_S;
    cvt.u64.u32 %rd3, %r1; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd1, %rd3; add.u64 %rd5, %rd2, %rd3;
    ld.global.f32 %f0, [%rd4]; ld.global.u32 %r2, [%rd5];
STORE_S:
    mov.u64 %rd4, s_val; mov.u64 %rd5, s_idx; cvt.u64.u32 %rd3, %r1; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd6, %rd4, %rd3; add.u64 %rd7, %rd5, %rd3;
    st.shared.f32 [%rd6], %f0; st.shared.u32 [%rd7], %r2; bar.sync 0;
    mov.u32 %r4, 32;
RED:
    setp.eq.u32 %p2, %r4, 0; @%p2 bra WRITE; setp.ge.u32 %p3, %r1, %r4; @%p3 bra SKIP;
    add.u32 %r5, %r1, %r4; cvt.u64.u32 %rd3, %r5; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd8, %rd4, %rd3; add.u64 %rd9, %rd5, %rd3;
    ld.shared.f32 %f2, [%rd6]; ld.shared.f32 %f3, [%rd8]; ld.shared.u32 %r6, [%rd7]; ld.shared.u32 %r7, [%rd9];
    setp.gt.f32 %p4, %f3, %f2; selp.f32 %f2, %f3, %f2, %p4; selp.u32 %r6, %r7, %r6, %p4;
    st.shared.f32 [%rd6], %f2; st.shared.u32 [%rd7], %r6;
SKIP: bar.sync 0; shr.u32 %r4, %r4, 1; bra RED;
WRITE:
    setp.ne.u32 %p5, %r1, 0; @%p5 bra DONE;
    ld.shared.u32 %r8, [%rd5];
    cvt.u64.u32 %rd11, %r10; shl.b64 %rd11, %rd11, 2; add.u64 %rd0, %rd0, %rd11;
    st.global.u32 [%rd0], %r8;
DONE: ret;
}
"#,
    );

    // 8. Batched Multi-Slot PagedAttn GQA (compiled for EACH unique head_dim: 64, 96, 128, 256, 512!)
    //    Supports sliding_window (>0) AND attention logit_softcap (>0.0)!
    for &head_dim in head_dims {
        let hd_pow2 = head_dim.next_power_of_two().min(1024);
        let half_hd = hd_pow2 / 2;
        ptx.push_str(&format!(
            r#"
.visible .entry paged_attention_gqa_f32_{head_dim}(
    .param .u64 p_out, .param .u64 p_q, .param .u64 p_k_pool, .param .u64 p_v_pool,
    .param .u64 p_block_table, .param .u64 p_meta,
    .param .u32 p_block_size, .param .u32 p_max_blocks,
    .param .u32 p_num_heads, .param .u32 p_n_kv_heads, .param .u32 p_gqa_group,
    .param .f32 p_scale, .param .u32 p_sliding_win, .param .f32 p_softcap
) {{
    .shared .align 4 .f32 s_dot[{hd_pow2}];
    .reg .u32 %r<26>; .reg .u16 %rs<2>; .reg .u64 %rd<16>; .reg .f32 %f<20>; .reg .pred %p<9>;
    ld.param.u64 %rd0, [p_out]; ld.param.u64 %rd1, [p_q]; ld.param.u64 %rd2, [p_k_pool]; ld.param.u64 %rd3, [p_v_pool];
    ld.param.u64 %rd4, [p_block_table]; ld.param.u64 %rd14, [p_meta];
    ld.param.u32 %r1, [p_block_size]; ld.param.u32 %r16, [p_max_blocks];
    ld.param.u32 %r17, [p_num_heads]; ld.param.u32 %r2, [p_n_kv_heads]; ld.param.u32 %r3, [p_gqa_group];
    ld.param.f32 %f0, [p_scale]; ld.param.u32 %r22, [p_sliding_win]; ld.param.f32 %f15, [p_softcap];
    mov.u32 %r18, %ctaid.y;           // b
    cvt.u64.u32 %rd15, %r18; shl.b64 %rd15, %rd15, 4; add.u64 %rd15, %rd14, %rd15;
    ld.global.u32 %r0, [%rd15 + 8];   // seq_len
    ld.global.u32 %r19, [%rd15 + 12]; // slot_id
    mul.lo.u32 %r20, %r19, %r16;      // bt_base = slot * max_blocks
    mov.u32 %r4, %ctaid.x; mov.u32 %r5, %tid.x;
    setp.lt.u32 %p5, %r5, {head_dim};
    div.u32 %r6, %r4, %r3; mul.lo.u32 %r7, %r2, {head_dim};
    mad.lo.u32 %r21, %r18, %r17, %r4; // global_q_head
    mad.lo.u32 %r8, %r21, {head_dim}, %r5;
    cvt.u64.u32 %rd5, %r8; shl.b64 %rd5, %rd5, 2; add.u64 %rd6, %rd1, %rd5;
    mov.f32 %f1, 0f00000000;
    @%p5 ld.global.f32 %f1, [%rd6];
    mov.u64 %rd7, s_dot; cvt.u64.u32 %rd8, %r5; shl.b64 %rd8, %rd8, 2; add.u64 %rd9, %rd7, %rd8;
    mov.f32 %f2, 0f00000000; mov.f32 %f3, 0fc9742400; mov.f32 %f4, 0f00000000;
    // Sliding window start: t = (sw > 0 && seq_len > sw) ? (seq_len - sw) : 0
    mov.u32 %r9, 0;
    setp.eq.u32 %p6, %r22, 0; @%p6 bra WIN_OK;
    setp.le.u32 %p7, %r0, %r22; @%p7 bra WIN_OK;
    sub.u32 %r9, %r0, %r22;
WIN_OK:
    setp.gt.f32 %p8, %f15, 0f00000000;
T_LOOP:
    setp.ge.u32 %p0, %r9, %r0; @%p0 bra T_DONE;
    div.u32 %r10, %r9, %r1; rem.u32 %r11, %r9, %r1;
    add.u32 %r10, %r10, %r20;
    cvt.u64.u32 %rd10, %r10; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd4, %rd10;
    ld.global.u32 %r12, [%rd10];
    mad.lo.u32 %r12, %r12, %r1, %r11; mul.wide.u32 %rd10, %r12, %r7;
    mad.lo.u32 %r13, %r6, {head_dim}, %r5; cvt.u64.u32 %rd11, %r13; add.u64 %rd10, %rd10, %rd11; shl.b64 %rd10, %rd10, 1;
    add.u64 %rd12, %rd2, %rd10;
    mov.u16 %rs0, 0;
    @%p5 ld.global.u16 %rs0, [%rd12];
    cvt.u32.u16 %r24, %rs0; shl.b32 %r24, %r24, 16; mov.b32 %f5, %r24;
    mul.f32 %f6, %f1, %f5; st.shared.f32 [%rd9], %f6; bar.sync 0;
    mov.u32 %r14, {half_hd};
DOT_RED:
    setp.eq.u32 %p1, %r14, 0; @%p1 bra DOT_DONE; setp.ge.u32 %p2, %r5, %r14; @%p2 bra DOT_SKIP;
    add.u32 %r15, %r5, %r14; cvt.u64.u32 %rd11, %r15; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd7, %rd11;
    ld.shared.f32 %f7, [%rd9]; ld.shared.f32 %f8, [%rd11]; add.f32 %f7, %f7, %f8; st.shared.f32 [%rd9], %f7;
DOT_SKIP: bar.sync 0; shr.u32 %r14, %r14, 1; bra DOT_RED;
DOT_DONE:
    ld.shared.f32 %f9, [%rd7]; mul.f32 %f9, %f9, %f0;
    @!%p8 bra NO_CAP;
    div.rn.f32 %f16, %f9, %f15; min.f32 %f16, %f16, 0f41200000; max.f32 %f16, %f16, 0fc1200000;
    mul.f32 %f17, %f16, 0fc038aa3b; ex2.approx.f32 %f18, %f17; add.f32 %f18, %f18, 0f3f800000;
    div.rn.f32 %f19, 0f40000000, %f18; sub.f32 %f19, %f19, 0f3f800000; mul.f32 %f9, %f19, %f15;
NO_CAP:
    max.f32 %f10, %f3, %f9;
    sub.f32 %f11, %f3, %f10; mul.f32 %f11, %f11, 0f3fb8aa3b; ex2.approx.f32 %f11, %f11;
    sub.f32 %f12, %f9, %f10; mul.f32 %f12, %f12, 0f3fb8aa3b; ex2.approx.f32 %f12, %f12;
    fma.rn.f32 %f4, %f4, %f11, %f12;
    add.u64 %rd13, %rd3, %rd10;
    mov.u16 %rs1, 0;
    @%p5 ld.global.u16 %rs1, [%rd13];
    cvt.u32.u16 %r25, %rs1; shl.b32 %r25, %r25, 16; mov.b32 %f13, %r25;
    mul.f32 %f2, %f2, %f11; fma.rn.f32 %f2, %f12, %f13, %f2; mov.f32 %f3, %f10;
    bar.sync 0; add.u32 %r9, %r9, 1; bra T_LOOP;
T_DONE:
    div.rn.f32 %f14, %f2, %f4; add.u64 %rd6, %rd0, %rd5;
    @%p5 st.global.f32 [%rd6], %f14;
    ret;
}}
"#
        ));
    }

    // All BF16 & Q4_G32 GEMV candidates (for B=1 autotuning!)
    for cfg in cuda_gemv_candidates(QuantMode::Bf16) {
        if cfg.vec_width >= 4 {
            ptx.push_str(&emit_bf16_gemv_vec(cfg));
        } else {
            ptx.push_str(&emit_bf16_gemv_scalar_or_vec2(cfg));
        }
    }
    for cfg in cuda_gemv_candidates(QuantMode::Int4) {
        ptx.push_str(&emit_q4_gemv(cfg));
    }

    // Batched GEMM & Fused Gate+Up+SwiGLU for continuous batching & chunked prefill!
    ptx.push_str(&emit_q4_gemm_batched(4));
    ptx.push_str(&emit_q4_gemm_batched(8));
    ptx.push_str(&emit_bf16_gemm_batched(4));
    ptx.push_str(&emit_bf16_gemm_batched(8));
    ptx.push_str(&emit_fused_gate_up_swiglu_q4(1));
    ptx.push_str(&emit_fused_gate_up_swiglu_q4(4));
    ptx.push_str(&emit_fused_gate_up_swiglu_bf16(1));
    ptx.push_str(&emit_fused_gate_up_swiglu_bf16(4));

    ptx
}
