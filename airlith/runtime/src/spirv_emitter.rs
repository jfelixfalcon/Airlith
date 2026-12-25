//! Pure-Rust Direct SPIR-V 1.3 Compute Shader Binary Emitter (v0.4.0 — Q4_G32 INT4 + Continuous Batching).
//!
//! ZERO `glslc`, ZERO `shaderc`, ZERO `naga`, ZERO LLVM!
//! Every emitted shader is 100% spec-compliant SPIR-V 1.3 (`spirv-val --target-env vulkan1.2` clean),
//! using `SubgroupId` + `NumSubgroups` + `OpGroupNonUniformFAdd` for wave8/16/32/64 portability
//! across AMD RADV (Navi 31), Intel ANV (RPL-S/Arc), and NVIDIA Vulkan.

use crate::backend::{GemvConfig, QuantMode};

const OP_EXT_INST_IMPORT: u16 = 11;
const OP_EXT_INST: u16 = 12;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT: u16 = 43;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_CONVERT_UTOF: u16 = 112;
const OP_BITCAST: u16 = 124;
const OP_IADD: u16 = 128;
const OP_FADD: u16 = 129;
const OP_ISUB: u16 = 130;
const OP_FSUB: u16 = 131;
const OP_IMUL: u16 = 132;
const OP_FMUL: u16 = 133;
const OP_UDIV: u16 = 134;
const OP_FDIV: u16 = 136;
const OP_UMOD: u16 = 137;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_BITWISE_OR: u16 = 197;
const OP_BITWISE_AND: u16 = 199;
const OP_SELECT: u16 = 169;
const OP_IEQUAL: u16 = 170;
const OP_INOTEQUAL: u16 = 171;
const OP_UGREATER_THAN: u16 = 172;
const OP_ULESS_THAN: u16 = 176;
const OP_FORD_GREATER_THAN: u16 = 186;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_RETURN: u16 = 253;
const OP_GROUP_NON_UNIFORM_FADD: u16 = 350;

const CAP_SHADER: u32 = 1;
const CAP_GROUP_NON_UNIFORM: u32 = 61;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;

const SC_INPUT: u32 = 1;
const SC_WORKGROUP: u32 = 4;
const SC_FUNCTION: u32 = 7;
const SC_PUSH_CONSTANT: u32 = 9;
const SC_STORAGE_BUFFER: u32 = 12;

const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILTIN: u32 = 11;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;

const BUILTIN_WORKGROUP_ID: u32 = 26;
const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;
const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;
const BUILTIN_NUM_SUBGROUPS: u32 = 38;
const BUILTIN_SUBGROUP_ID: u32 = 40;
const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;

const GLSL_SIN: u32 = 13;
const GLSL_COS: u32 = 14;
const GLSL_EXP2: u32 = 29;
const GLSL_SQRT: u32 = 31;
const GLSL_FMAX: u32 = 40;
const GLSL_FCLAMP: u32 = 43;
const GLSL_FMA: u32 = 50;

pub fn vulkan_gemv_candidates(quant: QuantMode) -> Vec<GemvConfig> {
    match quant {
        QuantMode::Bf16 => vec![
            GemvConfig { id: 0, name: "spv_gemv_r4_t32_scalar",      param_a: 4, param_b: 32, vec_width: 1, rows_per_group: 1, use_subgroup: false, is_q4: false },
            GemvConfig { id: 1, name: "spv_gemv_g1_t64_vec8_sg",     param_a: 1, param_b: 64, vec_width: 8, rows_per_group: 1, use_subgroup: true,  is_q4: false },
            GemvConfig { id: 2, name: "spv_gemv_g2_t64_vec8_sg",     param_a: 2, param_b: 64, vec_width: 8, rows_per_group: 1, use_subgroup: true,  is_q4: false },
            GemvConfig { id: 3, name: "spv_gemv_g4_t64_vec8_sg",     param_a: 4, param_b: 64, vec_width: 8, rows_per_group: 1, use_subgroup: true,  is_q4: false },
            GemvConfig { id: 4, name: "spv_gemv_g2_t64_vec8_mr2_sg", param_a: 2, param_b: 64, vec_width: 8, rows_per_group: 2, use_subgroup: true,  is_q4: false },
            GemvConfig { id: 5, name: "spv_gemv_g1_t64_vec8_mr4_sg", param_a: 1, param_b: 64, vec_width: 8, rows_per_group: 4, use_subgroup: true,  is_q4: false },
        ],
        QuantMode::Int4 => vec![
            GemvConfig { id: 0, name: "spv_gemv_q4_g2_t64_u32_sg",     param_a: 2, param_b: 64, vec_width: 8,  rows_per_group: 1, use_subgroup: true, is_q4: true },
            GemvConfig { id: 1, name: "spv_gemv_q4_g1_t64_u32_sg",     param_a: 1, param_b: 64, vec_width: 8,  rows_per_group: 1, use_subgroup: true, is_q4: true },
            GemvConfig { id: 2, name: "spv_gemv_q4_g4_t64_u32_sg",     param_a: 4, param_b: 64, vec_width: 8,  rows_per_group: 1, use_subgroup: true, is_q4: true },
            GemvConfig { id: 3, name: "spv_gemv_q4_g1_t64_v4u32_sg",   param_a: 1, param_b: 64, vec_width: 32, rows_per_group: 1, use_subgroup: true, is_q4: true },
            GemvConfig { id: 4, name: "spv_gemv_q4_g2_t64_v4u32_sg",   param_a: 2, param_b: 64, vec_width: 32, rows_per_group: 1, use_subgroup: true, is_q4: true },
            GemvConfig { id: 5, name: "spv_gemv_q4_g2_t64_u32_mr2_sg", param_a: 2, param_b: 64, vec_width: 8,  rows_per_group: 2, use_subgroup: true, is_q4: true },
            GemvConfig { id: 6, name: "spv_gemv_q4_g1_t64_u32_mr4_sg", param_a: 1, param_b: 64, vec_width: 8,  rows_per_group: 4, use_subgroup: true, is_q4: true },
        ],
    }
}

#[derive(Clone, Copy)]
enum BufKind {
    F32,
    U32,
    V4F32,
    V4U32,
}

struct SpvBuilder {
    next_id: u32,
    annotations: Vec<u32>,
    types_and_globals: Vec<u32>,
    func_vars: Vec<u32>,
    body: Vec<u32>,
    uses_subgroup: bool,

    glsl_ext: u32,
    t_void: u32,
    t_bool: u32,
    t_u32: u32,
    t_f32: u32,
    t_v3u32: u32,
    t_v4u32: u32,
    t_v4f32: u32,
    t_fn_void: u32,
    t_ptr_fn_u32: u32,
    t_ptr_fn_f32: u32,
    t_ptr_in_u32: u32,
    t_ptr_in_v3u32: u32,
    t_ptr_sb_u32: u32,
    t_ptr_sb_f32: u32,
    t_ptr_sb_v4u32: u32,
    t_ptr_sb_v4f32: u32,
    t_ptr_pc_u32: u32,
    t_ptr_wg_f32: u32,
    t_ptr_wg_u32: u32,

    v_wg_id: u32,
    v_lid: u32,
    v_gid: u32,
    v_num_sgs: u32,
    v_sg_id: u32,
    v_sg_lid: u32,
    v_pc: u32,

    c_u32: std::collections::HashMap<u32, u32>,
    c_f32: std::collections::HashMap<u32, u32>,
    buf_vars: std::collections::HashMap<u32, u32>,
    wg_vars: Vec<u32>,
    local_size: (u32, u32, u32),
}

fn push_inst(dst: &mut Vec<u32>, op: u16, words: &[u32]) {
    let wc = (words.len() + 1) as u32;
    dst.push((wc << 16) | (op as u32));
    dst.extend_from_slice(words);
}

fn str_to_words(s: &str) -> Vec<u32> {
    let mut b = s.as_bytes().to_vec();
    b.push(0);
    while b.len() % 4 != 0 {
        b.push(0);
    }
    b.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

impl SpvBuilder {
    fn new(local_size: (u32, u32, u32), bindings: &[(u32, BufKind)], uses_subgroup: bool) -> Self {
        let mut b = Self {
            next_id: 1,
            annotations: Vec::new(),
            types_and_globals: Vec::new(),
            func_vars: Vec::new(),
            body: Vec::new(),
            uses_subgroup,
            glsl_ext: 0,
            t_void: 0,
            t_bool: 0,
            t_u32: 0,
            t_f32: 0,
            t_v3u32: 0,
            t_v4u32: 0,
            t_v4f32: 0,
            t_fn_void: 0,
            t_ptr_fn_u32: 0,
            t_ptr_fn_f32: 0,
            t_ptr_in_u32: 0,
            t_ptr_in_v3u32: 0,
            t_ptr_sb_u32: 0,
            t_ptr_sb_f32: 0,
            t_ptr_sb_v4u32: 0,
            t_ptr_sb_v4f32: 0,
            t_ptr_pc_u32: 0,
            t_ptr_wg_f32: 0,
            t_ptr_wg_u32: 0,
            v_wg_id: 0,
            v_lid: 0,
            v_gid: 0,
            v_num_sgs: 0,
            v_sg_id: 0,
            v_sg_lid: 0,
            v_pc: 0,
            c_u32: std::collections::HashMap::new(),
            c_f32: std::collections::HashMap::new(),
            buf_vars: std::collections::HashMap::new(),
            wg_vars: Vec::new(),
            local_size,
        };

        b.glsl_ext = b.id();
        b.t_void = b.id(); push_inst(&mut b.types_and_globals, OP_TYPE_VOID, &[b.t_void]);
        b.t_bool = b.id(); push_inst(&mut b.types_and_globals, OP_TYPE_BOOL, &[b.t_bool]);
        b.t_u32 = b.id(); push_inst(&mut b.types_and_globals, OP_TYPE_INT, &[b.t_u32, 32, 0]);
        b.t_f32 = b.id(); push_inst(&mut b.types_and_globals, OP_TYPE_FLOAT, &[b.t_f32, 32]);
        b.t_v3u32 = b.id(); push_inst(&mut b.types_and_globals, OP_TYPE_VECTOR, &[b.t_v3u32, b.t_u32, 3]);
        b.t_v4u32 = b.id(); push_inst(&mut b.types_and_globals, OP_TYPE_VECTOR, &[b.t_v4u32, b.t_u32, 4]);
        b.t_v4f32 = b.id(); push_inst(&mut b.types_and_globals, OP_TYPE_VECTOR, &[b.t_v4f32, b.t_f32, 4]);
        b.t_fn_void = b.id(); push_inst(&mut b.types_and_globals, OP_TYPE_FUNCTION, &[b.t_fn_void, b.t_void]);

        b.t_ptr_fn_u32 = b.id(); push_inst(&mut b.types_and_globals, OP_TYPE_POINTER, &[b.t_ptr_fn_u32, SC_FUNCTION, b.t_u32]);
        b.t_ptr_fn_f32 = b.id(); push_inst(&mut b.types_and_globals, OP_TYPE_POINTER, &[b.t_ptr_fn_f32, SC_FUNCTION, b.t_f32]);
        b.t_ptr_in_u32 = b.id(); push_inst(&mut b.types_and_globals, OP_TYPE_POINTER, &[b.t_ptr_in_u32, SC_INPUT, b.t_u32]);
        b.t_ptr_in_v3u32 = b.id(); push_inst(&mut b.types_and_globals, OP_TYPE_POINTER, &[b.t_ptr_in_v3u32, SC_INPUT, b.t_v3u32]);
        b.t_ptr_sb_u32 = b.id(); push_inst(&mut b.types_and_globals, OP_TYPE_POINTER, &[b.t_ptr_sb_u32, SC_STORAGE_BUFFER, b.t_u32]);
        b.t_ptr_sb_f32 = b.id(); push_inst(&mut b.types_and_globals, OP_TYPE_POINTER, &[b.t_ptr_sb_f32, SC_STORAGE_BUFFER, b.t_f32]);
        b.t_ptr_sb_v4u32 = b.id(); push_inst(&mut b.types_and_globals, OP_TYPE_POINTER, &[b.t_ptr_sb_v4u32, SC_STORAGE_BUFFER, b.t_v4u32]);
        b.t_ptr_sb_v4f32 = b.id(); push_inst(&mut b.types_and_globals, OP_TYPE_POINTER, &[b.t_ptr_sb_v4f32, SC_STORAGE_BUFFER, b.t_v4f32]);
        b.t_ptr_pc_u32 = b.id(); push_inst(&mut b.types_and_globals, OP_TYPE_POINTER, &[b.t_ptr_pc_u32, SC_PUSH_CONSTANT, b.t_u32]);
        b.t_ptr_wg_f32 = b.id(); push_inst(&mut b.types_and_globals, OP_TYPE_POINTER, &[b.t_ptr_wg_f32, SC_WORKGROUP, b.t_f32]);
        b.t_ptr_wg_u32 = b.id(); push_inst(&mut b.types_and_globals, OP_TYPE_POINTER, &[b.t_ptr_wg_u32, SC_WORKGROUP, b.t_u32]);

        b.v_wg_id = b.id();
        push_inst(&mut b.types_and_globals, OP_VARIABLE, &[b.t_ptr_in_v3u32, b.v_wg_id, SC_INPUT]);
        push_inst(&mut b.annotations, OP_DECORATE, &[b.v_wg_id, DEC_BUILTIN, BUILTIN_WORKGROUP_ID]);

        b.v_lid = b.id();
        push_inst(&mut b.types_and_globals, OP_VARIABLE, &[b.t_ptr_in_v3u32, b.v_lid, SC_INPUT]);
        push_inst(&mut b.annotations, OP_DECORATE, &[b.v_lid, DEC_BUILTIN, BUILTIN_LOCAL_INVOCATION_ID]);

        b.v_gid = b.id();
        push_inst(&mut b.types_and_globals, OP_VARIABLE, &[b.t_ptr_in_v3u32, b.v_gid, SC_INPUT]);
        push_inst(&mut b.annotations, OP_DECORATE, &[b.v_gid, DEC_BUILTIN, BUILTIN_GLOBAL_INVOCATION_ID]);

        if uses_subgroup {
            b.v_num_sgs = b.id();
            push_inst(&mut b.types_and_globals, OP_VARIABLE, &[b.t_ptr_in_u32, b.v_num_sgs, SC_INPUT]);
            push_inst(&mut b.annotations, OP_DECORATE, &[b.v_num_sgs, DEC_BUILTIN, BUILTIN_NUM_SUBGROUPS]);

            b.v_sg_id = b.id();
            push_inst(&mut b.types_and_globals, OP_VARIABLE, &[b.t_ptr_in_u32, b.v_sg_id, SC_INPUT]);
            push_inst(&mut b.annotations, OP_DECORATE, &[b.v_sg_id, DEC_BUILTIN, BUILTIN_SUBGROUP_ID]);

            b.v_sg_lid = b.id();
            push_inst(&mut b.types_and_globals, OP_VARIABLE, &[b.t_ptr_in_u32, b.v_sg_lid, SC_INPUT]);
            push_inst(&mut b.annotations, OP_DECORATE, &[b.v_sg_lid, DEC_BUILTIN, BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID]);
        }

        let t_pc_struct = b.id();
        push_inst(
            &mut b.types_and_globals,
            OP_TYPE_STRUCT,
            &[t_pc_struct, b.t_u32, b.t_u32, b.t_u32, b.t_u32, b.t_u32, b.t_u32, b.t_u32, b.t_u32],
        );
        push_inst(&mut b.annotations, OP_DECORATE, &[t_pc_struct, DEC_BLOCK]);
        for i in 0..8u32 {
            push_inst(&mut b.annotations, OP_MEMBER_DECORATE, &[t_pc_struct, i, DEC_OFFSET, i * 4]);
        }
        let t_ptr_pc_struct = b.id();
        push_inst(&mut b.types_and_globals, OP_TYPE_POINTER, &[t_ptr_pc_struct, SC_PUSH_CONSTANT, t_pc_struct]);
        b.v_pc = b.id();
        push_inst(&mut b.types_and_globals, OP_VARIABLE, &[t_ptr_pc_struct, b.v_pc, SC_PUSH_CONSTANT]);

        let mk_sb = |b: &mut SpvBuilder, elem_ty: u32, stride: u32| -> u32 {
            let t_rta = b.id();
            push_inst(&mut b.types_and_globals, OP_TYPE_RUNTIME_ARRAY, &[t_rta, elem_ty]);
            push_inst(&mut b.annotations, OP_DECORATE, &[t_rta, DEC_ARRAY_STRIDE, stride]);
            let t_sb = b.id();
            push_inst(&mut b.types_and_globals, OP_TYPE_STRUCT, &[t_sb, t_rta]);
            push_inst(&mut b.annotations, OP_DECORATE, &[t_sb, DEC_BLOCK]);
            push_inst(&mut b.annotations, OP_MEMBER_DECORATE, &[t_sb, 0, DEC_OFFSET, 0]);
            let t_ptr = b.id();
            push_inst(&mut b.types_and_globals, OP_TYPE_POINTER, &[t_ptr, SC_STORAGE_BUFFER, t_sb]);
            t_ptr
        };
        let (tf, tu, tvf, tvu) = (b.t_f32, b.t_u32, b.t_v4f32, b.t_v4u32);
        let p_sb_f32 = mk_sb(&mut b, tf, 4);
        let p_sb_u32 = mk_sb(&mut b, tu, 4);
        let p_sb_v4f32 = mk_sb(&mut b, tvf, 16);
        let p_sb_v4u32 = mk_sb(&mut b, tvu, 16);

        for &(binding, kind) in bindings {
            let var = b.id();
            let ptr_ty = match kind {
                BufKind::F32 => p_sb_f32,
                BufKind::U32 => p_sb_u32,
                BufKind::V4F32 => p_sb_v4f32,
                BufKind::V4U32 => p_sb_v4u32,
            };
            push_inst(&mut b.types_and_globals, OP_VARIABLE, &[ptr_ty, var, SC_STORAGE_BUFFER]);
            push_inst(&mut b.annotations, OP_DECORATE, &[var, DEC_DESCRIPTOR_SET, 0]);
            push_inst(&mut b.annotations, OP_DECORATE, &[var, DEC_BINDING, binding]);
            b.buf_vars.insert(binding, var);
        }
        b
    }

    fn id(&mut self) -> u32 { let v = self.next_id; self.next_id += 1; v }
    fn cu32(&mut self, val: u32) -> u32 {
        if let Some(&id) = self.c_u32.get(&val) { return id; }
        let id = self.id();
        push_inst(&mut self.types_and_globals, OP_CONSTANT, &[self.t_u32, id, val]);
        self.c_u32.insert(val, id);
        id
    }
    fn cf32(&mut self, val: f32) -> u32 {
        let bits = val.to_bits();
        if let Some(&id) = self.c_f32.get(&bits) { return id; }
        let id = self.id();
        push_inst(&mut self.types_and_globals, OP_CONSTANT, &[self.t_f32, id, bits]);
        self.c_f32.insert(bits, id);
        id
    }
    fn add_wg_array_f32(&mut self, len: u32) -> u32 {
        let clen = self.cu32(len);
        let t_arr = self.id(); push_inst(&mut self.types_and_globals, OP_TYPE_ARRAY, &[t_arr, self.t_f32, clen]);
        let t_ptr = self.id(); push_inst(&mut self.types_and_globals, OP_TYPE_POINTER, &[t_ptr, SC_WORKGROUP, t_arr]);
        let var = self.id(); push_inst(&mut self.types_and_globals, OP_VARIABLE, &[t_ptr, var, SC_WORKGROUP]);
        self.wg_vars.push(var); var
    }
    fn add_wg_array_u32(&mut self, len: u32) -> u32 {
        let clen = self.cu32(len);
        let t_arr = self.id(); push_inst(&mut self.types_and_globals, OP_TYPE_ARRAY, &[t_arr, self.t_u32, clen]);
        let t_ptr = self.id(); push_inst(&mut self.types_and_globals, OP_TYPE_POINTER, &[t_ptr, SC_WORKGROUP, t_arr]);
        let var = self.id(); push_inst(&mut self.types_and_globals, OP_VARIABLE, &[t_ptr, var, SC_WORKGROUP]);
        self.wg_vars.push(var); var
    }
    fn var_u32(&mut self, init: u32) -> u32 {
        let v = self.id(); push_inst(&mut self.func_vars, OP_VARIABLE, &[self.t_ptr_fn_u32, v, SC_FUNCTION]);
        push_inst(&mut self.body, OP_STORE, &[v, init]); v
    }
    fn var_f32(&mut self, init: u32) -> u32 {
        let v = self.id(); push_inst(&mut self.func_vars, OP_VARIABLE, &[self.t_ptr_fn_f32, v, SC_FUNCTION]);
        push_inst(&mut self.body, OP_STORE, &[v, init]); v
    }
    fn load_u32(&mut self, ptr: u32) -> u32 { let r = self.id(); push_inst(&mut self.body, OP_LOAD, &[self.t_u32, r, ptr]); r }
    fn load_f32(&mut self, ptr: u32) -> u32 { let r = self.id(); push_inst(&mut self.body, OP_LOAD, &[self.t_f32, r, ptr]); r }
    fn store(&mut self, ptr: u32, val: u32) { push_inst(&mut self.body, OP_STORE, &[ptr, val]); }
    fn builtin_comp(&mut self, var: u32, comp: u32) -> u32 {
        let v = self.id(); push_inst(&mut self.body, OP_LOAD, &[self.t_v3u32, v, var]);
        let x = self.id(); push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[self.t_u32, x, v, comp]); x
    }
    fn builtin_x(&mut self, var: u32) -> u32 { self.builtin_comp(var, 0) }
    fn builtin_y(&mut self, var: u32) -> u32 { self.builtin_comp(var, 1) }
    fn builtin_z(&mut self, var: u32) -> u32 { self.builtin_comp(var, 2) }

    /// Branchless gated activation: act_kind == 0 -> SiLU(g), act_kind == 1 -> GeLU_tanh(g).
    fn spv_act(&mut self, g: u32, act_kind: u32) -> u32 {
        let c0 = self.cu32(0);
        let c1f = self.cf32(1.0);
        let c_neg_log2e = self.cf32(-std::f32::consts::LOG2_E);
        let c_neg2_log2e = self.cf32(-2.0 * std::f32::consts::LOG2_E);
        let c_k0 = self.cf32(0.044715);
        let c_s2pi = self.cf32(0.7978845608);
        let c_lo = self.cf32(-10.0);
        let c_hi = self.cf32(10.0);

        let g2 = self.op2(OP_FMUL, self.t_f32, g, g);
        let g3 = self.op2(OP_FMUL, self.t_f32, g2, g);
        let inner = self.glsl3(GLSL_FMA, c_k0, g3, g);
        let z_raw = self.op2(OP_FMUL, self.t_f32, inner, c_s2pi);
        let z = self.glsl3(GLSL_FCLAMP, z_raw, c_lo, c_hi);
        let arg_gelu = self.op2(OP_FMUL, self.t_f32, z, c_neg2_log2e);
        let arg_silu = self.op2(OP_FMUL, self.t_f32, g, c_neg_log2e);
        let is_silu = self.op2(OP_IEQUAL, self.t_bool, act_kind, c0);
        let earg = self.select(self.t_f32, is_silu, arg_silu, arg_gelu);
        let e = self.glsl1(GLSL_EXP2, earg);
        let denom = self.op2(OP_FADD, self.t_f32, e, c1f);
        self.op2(OP_FDIV, self.t_f32, g, denom)
    }

    /// Exact softcap: cap * tanh(x / cap).
    fn spv_softcap(&mut self, x: u32, cap: u32) -> u32 {
        let c1f = self.cf32(1.0);
        let c2f = self.cf32(2.0);
        let c_lo = self.cf32(-10.0);
        let c_hi = self.cf32(10.0);
        let c_neg2_log2e = self.cf32(-2.0 * std::f32::consts::LOG2_E);
        let ratio = self.op2(OP_FDIV, self.t_f32, x, cap);
        let z = self.glsl3(GLSL_FCLAMP, ratio, c_lo, c_hi);
        let earg = self.op2(OP_FMUL, self.t_f32, z, c_neg2_log2e);
        let e = self.glsl1(GLSL_EXP2, earg);
        let denom = self.op2(OP_FADD, self.t_f32, e, c1f);
        let two_sig = self.op2(OP_FDIV, self.t_f32, c2f, denom);
        let th = self.op2(OP_FSUB, self.t_f32, two_sig, c1f);
        self.op2(OP_FMUL, self.t_f32, th, cap)
    }

    fn pc_u32(&mut self, idx: u32) -> u32 {
        let cidx = self.cu32(idx);
        let ptr = self.id(); push_inst(&mut self.body, OP_ACCESS_CHAIN, &[self.t_ptr_pc_u32, ptr, self.v_pc, cidx]);
        self.load_u32(ptr)
    }
    fn pc_f32(&mut self, idx: u32) -> u32 {
        let u = self.pc_u32(idx); let r = self.id(); push_inst(&mut self.body, OP_BITCAST, &[self.t_f32, r, u]); r
    }
    fn buf_f32_load(&mut self, binding: u32, idx: u32) -> u32 {
        let c0 = self.cu32(0); let var = self.buf_vars[&binding];
        let ptr = self.id(); push_inst(&mut self.body, OP_ACCESS_CHAIN, &[self.t_ptr_sb_f32, ptr, var, c0, idx]);
        self.load_f32(ptr)
    }
    fn buf_f32_store(&mut self, binding: u32, idx: u32, val: u32) {
        let c0 = self.cu32(0); let var = self.buf_vars[&binding];
        let ptr = self.id(); push_inst(&mut self.body, OP_ACCESS_CHAIN, &[self.t_ptr_sb_f32, ptr, var, c0, idx]);
        self.store(ptr, val);
    }
    fn buf_u32_load(&mut self, binding: u32, idx: u32) -> u32 {
        let c0 = self.cu32(0); let var = self.buf_vars[&binding];
        let ptr = self.id(); push_inst(&mut self.body, OP_ACCESS_CHAIN, &[self.t_ptr_sb_u32, ptr, var, c0, idx]);
        self.load_u32(ptr)
    }
    fn buf_u32_store(&mut self, binding: u32, idx: u32, val: u32) {
        let c0 = self.cu32(0); let var = self.buf_vars[&binding];
        let ptr = self.id(); push_inst(&mut self.body, OP_ACCESS_CHAIN, &[self.t_ptr_sb_u32, ptr, var, c0, idx]);
        self.store(ptr, val);
    }
    fn buf_v4f32_load(&mut self, binding: u32, idx: u32) -> [u32; 4] {
        let c0 = self.cu32(0); let var = self.buf_vars[&binding];
        let ptr = self.id(); push_inst(&mut self.body, OP_ACCESS_CHAIN, &[self.t_ptr_sb_v4f32, ptr, var, c0, idx]);
        let v = self.id(); push_inst(&mut self.body, OP_LOAD, &[self.t_v4f32, v, ptr]);
        let mut out = [0u32; 4];
        for lane in 0..4u32 {
            let e = self.id(); push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[self.t_f32, e, v, lane]);
            out[lane as usize] = e;
        }
        out
    }
    fn buf_v4u32_load(&mut self, binding: u32, idx: u32) -> [u32; 4] {
        let c0 = self.cu32(0); let var = self.buf_vars[&binding];
        let ptr = self.id(); push_inst(&mut self.body, OP_ACCESS_CHAIN, &[self.t_ptr_sb_v4u32, ptr, var, c0, idx]);
        let v = self.id(); push_inst(&mut self.body, OP_LOAD, &[self.t_v4u32, v, ptr]);
        let mut out = [0u32; 4];
        for lane in 0..4u32 {
            let e = self.id(); push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[self.t_u32, e, v, lane]);
            out[lane as usize] = e;
        }
        out
    }
    fn unpack_bf16_pair(&mut self, word: u32) -> (u32, u32) {
        let c16 = self.cu32(16); let cmask = self.cu32(0xFFFF0000);
        let lo = self.op2(OP_SHIFT_LEFT_LOGICAL, self.t_u32, word, c16);
        let hi = self.op2(OP_BITWISE_AND, self.t_u32, word, cmask);
        let f0 = self.id(); push_inst(&mut self.body, OP_BITCAST, &[self.t_f32, f0, lo]);
        let f1 = self.id(); push_inst(&mut self.body, OP_BITCAST, &[self.t_f32, f1, hi]);
        (f0, f1)
    }
    fn buf_bf16_load_8(&mut self, binding: u32, v4_idx: u32) -> [u32; 8] {
        let ws = self.buf_v4u32_load(binding, v4_idx);
        let mut out = [0u32; 8];
        for lane in 0..4 {
            let (f0, f1) = self.unpack_bf16_pair(ws[lane]);
            out[lane * 2] = f0;
            out[lane * 2 + 1] = f1;
        }
        out
    }
    fn buf_bf16_load(&mut self, binding: u32, elem_idx: u32) -> u32 {
        let c1 = self.cu32(1); let c16 = self.cu32(16); let c0 = self.cu32(0); let cmask = self.cu32(0xFFFF0000);
        let word_idx = self.op2(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, elem_idx, c1);
        let word = self.buf_u32_load(binding, word_idx);
        let parity = self.op2(OP_BITWISE_AND, self.t_u32, elem_idx, c1);
        let is_even = self.op2(OP_IEQUAL, self.t_bool, parity, c0);
        let lo = self.op2(OP_SHIFT_LEFT_LOGICAL, self.t_u32, word, c16);
        let hi = self.op2(OP_BITWISE_AND, self.t_u32, word, cmask);
        let bits = self.select(self.t_u32, is_even, lo, hi);
        let r = self.id(); push_inst(&mut self.body, OP_BITCAST, &[self.t_f32, r, bits]); r
    }
    /// Unpack 8 INT4 nibbles from 1 u32 word into 8 dequantized f32 weights using (scale, -8*scale).
    fn unpack_q4_8(&mut self, word: u32, scale: u32, neg8_scale: u32) -> [u32; 8] {
        let cmask = self.cu32(15);
        let mut out = [0u32; 8];
        for n in 0..8u32 {
            let shifted = if n == 0 {
                word
            } else {
                let csh = self.cu32(n * 4);
                self.op2(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, word, csh)
            };
            let nib = self.op2(OP_BITWISE_AND, self.t_u32, shifted, cmask);
            let nf = self.utof(nib);
            out[n as usize] = self.glsl3(GLSL_FMA, nf, scale, neg8_scale);
        }
        out
    }

    fn wg_f32_load(&mut self, wg_var: u32, idx: u32) -> u32 {
        let ptr = self.id(); push_inst(&mut self.body, OP_ACCESS_CHAIN, &[self.t_ptr_wg_f32, ptr, wg_var, idx]);
        self.load_f32(ptr)
    }
    fn wg_f32_store(&mut self, wg_var: u32, idx: u32, val: u32) {
        let ptr = self.id(); push_inst(&mut self.body, OP_ACCESS_CHAIN, &[self.t_ptr_wg_f32, ptr, wg_var, idx]);
        self.store(ptr, val);
    }
    fn wg_u32_load(&mut self, wg_var: u32, idx: u32) -> u32 {
        let ptr = self.id(); push_inst(&mut self.body, OP_ACCESS_CHAIN, &[self.t_ptr_wg_u32, ptr, wg_var, idx]);
        self.load_u32(ptr)
    }
    fn wg_u32_store(&mut self, wg_var: u32, idx: u32, val: u32) {
        let ptr = self.id(); push_inst(&mut self.body, OP_ACCESS_CHAIN, &[self.t_ptr_wg_u32, ptr, wg_var, idx]);
        self.store(ptr, val);
    }
    fn op2(&mut self, op: u16, ty: u32, a: u32, b: u32) -> u32 { let r = self.id(); push_inst(&mut self.body, op, &[ty, r, a, b]); r }
    fn select(&mut self, ty: u32, cond: u32, t_val: u32, f_val: u32) -> u32 { let r = self.id(); push_inst(&mut self.body, OP_SELECT, &[ty, r, cond, t_val, f_val]); r }
    fn utof(&mut self, u: u32) -> u32 { let r = self.id(); push_inst(&mut self.body, OP_CONVERT_UTOF, &[self.t_f32, r, u]); r }
    fn glsl1(&mut self, ext_op: u32, x: u32) -> u32 { let r = self.id(); push_inst(&mut self.body, OP_EXT_INST, &[self.t_f32, r, self.glsl_ext, ext_op, x]); r }
    fn glsl2(&mut self, ext_op: u32, a: u32, b: u32) -> u32 { let r = self.id(); push_inst(&mut self.body, OP_EXT_INST, &[self.t_f32, r, self.glsl_ext, ext_op, a, b]); r }
    fn glsl3(&mut self, ext_op: u32, a: u32, b: u32, c: u32) -> u32 { let r = self.id(); push_inst(&mut self.body, OP_EXT_INST, &[self.t_f32, r, self.glsl_ext, ext_op, a, b, c]); r }
    fn subgroup_fadd(&mut self, val: u32) -> u32 {
        let scope_sg = self.cu32(3);
        let r = self.id();
        push_inst(&mut self.body, OP_GROUP_NON_UNIFORM_FADD, &[self.t_f32, r, scope_sg, 0, val]); r
    }
    fn barrier(&mut self) {
        let scope_wg = self.cu32(2); let sem = self.cu32(0x108);
        push_inst(&mut self.body, OP_CONTROL_BARRIER, &[scope_wg, scope_wg, sem]);
    }
    fn if_then<F: FnOnce(&mut Self)>(&mut self, cond: u32, then_fn: F) {
        let l_then = self.id(); let l_merge = self.id();
        push_inst(&mut self.body, OP_SELECTION_MERGE, &[l_merge, 0]);
        push_inst(&mut self.body, OP_BRANCH_CONDITIONAL, &[cond, l_then, l_merge]);
        push_inst(&mut self.body, OP_LABEL, &[l_then]);
        then_fn(self);
        push_inst(&mut self.body, OP_BRANCH, &[l_merge]);
        push_inst(&mut self.body, OP_LABEL, &[l_merge]);
    }
    fn while_loop<C: FnOnce(&mut Self) -> u32, B: FnOnce(&mut Self)>(&mut self, cond_fn: C, body_fn: B) {
        let l_head = self.id(); let l_body = self.id(); let l_cont = self.id(); let l_merge = self.id();
        push_inst(&mut self.body, OP_BRANCH, &[l_head]);
        push_inst(&mut self.body, OP_LABEL, &[l_head]);
        let cond = cond_fn(self);
        push_inst(&mut self.body, OP_LOOP_MERGE, &[l_merge, l_cont, 0]);
        push_inst(&mut self.body, OP_BRANCH_CONDITIONAL, &[cond, l_body, l_merge]);
        push_inst(&mut self.body, OP_LABEL, &[l_body]);
        body_fn(self);
        push_inst(&mut self.body, OP_BRANCH, &[l_cont]);
        push_inst(&mut self.body, OP_LABEL, &[l_cont]);
        push_inst(&mut self.body, OP_BRANCH, &[l_head]);
        push_inst(&mut self.body, OP_LABEL, &[l_merge]);
    }
    fn finish(mut self) -> Vec<u32> {
        let fn_main = self.id(); let entry_lbl = self.id();
        let mut out = Vec::with_capacity(512 + self.body.len());
        out.push(0x07230203); out.push(0x00010300); out.push(0); out.push(self.next_id); out.push(0);
        push_inst(&mut out, OP_CAPABILITY, &[CAP_SHADER]);
        if self.uses_subgroup {
            push_inst(&mut out, OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM]);
            push_inst(&mut out, OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM_ARITHMETIC]);
        }
        let mut ext_words = vec![self.glsl_ext];
        ext_words.extend(str_to_words("GLSL.std.450"));
        push_inst(&mut out, OP_EXT_INST_IMPORT, &ext_words);
        push_inst(&mut out, OP_MEMORY_MODEL, &[0, 1]);
        let mut ep = vec![5, fn_main];
        ep.extend(str_to_words("main"));
        ep.push(self.v_wg_id); ep.push(self.v_lid); ep.push(self.v_gid);
        if self.uses_subgroup { ep.push(self.v_num_sgs); ep.push(self.v_sg_id); ep.push(self.v_sg_lid); }
        push_inst(&mut out, OP_ENTRY_POINT, &ep);
        push_inst(&mut out, OP_EXECUTION_MODE, &[fn_main, 17, self.local_size.0, self.local_size.1, self.local_size.2]);
        out.extend_from_slice(&self.annotations);
        out.extend_from_slice(&self.types_and_globals);
        push_inst(&mut out, OP_FUNCTION, &[self.t_void, fn_main, 0, self.t_fn_void]);
        push_inst(&mut out, OP_LABEL, &[entry_lbl]);
        out.extend_from_slice(&self.func_vars);
        out.extend_from_slice(&self.body);
        push_inst(&mut out, OP_RETURN, &[]);
        push_inst(&mut out, OP_FUNCTION_END, &[]);
        out
    }
}

/// Helper: reduce `vals` across a 64-thread group using SubgroupId/NumSubgroups (0 barriers on wave64, 1 barrier on wave32/SIMD16!).
fn subgroup_group64_reduce(
    b: &mut SpvBuilder,
    vals: &[u32],
    smem: u32,
    groups_per_wg: u32,
    group_local: u32,
    lane: u32,
    num_sgs: u32,
    sg_id: u32,
    sg_lid: u32,
) -> Vec<u32> {
    let k = vals.len();
    let c0 = b.cu32(0);
    let c1 = b.cu32(1);
    let c8 = b.cu32(8);
    let ck = b.cu32(k as u32);
    let c_gpw = b.cu32(groups_per_wg);
    let c0f = b.cf32(0.0);

    let mut sg_sums = Vec::with_capacity(k);
    let mut v_finals = Vec::with_capacity(k);
    for &v in vals {
        let s = b.subgroup_fadd(v);
        sg_sums.push(s);
        v_finals.push(b.var_f32(s));
    }

    let nsubs = b.op2(OP_UDIV, b.t_u32, num_sgs, c_gpw);
    let need_smem = b.op2(OP_ULESS_THAN, b.t_bool, c1, nsubs);
    let base_idx = b.op2(OP_IMUL, b.t_u32, group_local, ck);

    b.if_then(need_smem, |b| {
        let is_sg0 = b.op2(OP_IEQUAL, b.t_bool, sg_lid, c0);
        b.if_then(is_sg0, |b| {
            let sub_idx = b.op2(OP_UMOD, b.t_u32, sg_id, nsubs);
            for m in 0..k {
                let cm = b.cu32(m as u32);
                let rloc = if m == 0 { base_idx } else { b.op2(OP_IADD, b.t_u32, base_idx, cm) };
                let sbase = b.op2(OP_IMUL, b.t_u32, rloc, c8);
                let slot = b.op2(OP_IADD, b.t_u32, sbase, sub_idx);
                b.wg_f32_store(smem, slot, sg_sums[m]);
            }
        });
        b.barrier();

        let is_lane0 = b.op2(OP_IEQUAL, b.t_bool, lane, c0);
        b.if_then(is_lane0, |b| {
            for m in 0..k {
                let cm = b.cu32(m as u32);
                let rloc = if m == 0 { base_idx } else { b.op2(OP_IADD, b.t_u32, base_idx, cm) };
                let sbase = b.op2(OP_IMUL, b.t_u32, rloc, c8);
                let v_s = b.var_u32(c0);
                let v_sum = b.var_f32(c0f);
                b.while_loop(
                    |b| { let s = b.load_u32(v_s); b.op2(OP_ULESS_THAN, b.t_bool, s, nsubs) },
                    |b| {
                        let s = b.load_u32(v_s);
                        let slot = b.op2(OP_IADD, b.t_u32, sbase, s);
                        let v = b.wg_f32_load(smem, slot);
                        let cur = b.load_f32(v_sum);
                        let nxt = b.op2(OP_FADD, b.t_f32, cur, v);
                        b.store(v_sum, nxt);
                        let sn = b.op2(OP_IADD, b.t_u32, s, c1);
                        b.store(v_s, sn);
                    },
                );
                let fv = b.load_f32(v_sum);
                b.store(v_finals[m], fv);
            }
        });
    });

    v_finals
}

/// 1. Batched EmbedLookup (with optional scale): grid (ceil(dim/256), B, 1); pc: p0=dim, p1=scale(f32)
pub fn emit_spv_embed() -> Vec<u32> {
    let mut b = SpvBuilder::new((256, 1, 1), &[(0, BufKind::F32), (1, BufKind::U32), (5, BufKind::U32)], false);
    let gid = b.builtin_x(b.v_gid);
    let b_idx = b.builtin_y(b.v_wg_id);
    let c2 = b.cu32(2);
    let mbase = b.op2(OP_SHIFT_LEFT_LOGICAL, b.t_u32, b_idx, c2);
    let tok = b.buf_u32_load(5, mbase);
    let dim = b.pc_u32(0);
    let scale = b.pc_f32(1);
    let in_bounds = b.op2(OP_ULESS_THAN, b.t_bool, gid, dim);
    b.if_then(in_bounds, |b| {
        let base = b.op2(OP_IMUL, b.t_u32, tok, dim);
        let idx = b.op2(OP_IADD, b.t_u32, base, gid);
        let raw = b.buf_bf16_load(1, idx);
        let val = b.op2(OP_FMUL, b.t_f32, raw, scale);
        let obase = b.op2(OP_IMUL, b.t_u32, b_idx, dim);
        let oidx = b.op2(OP_IADD, b.t_u32, obase, gid);
        b.buf_f32_store(0, oidx, val);
    });
    b.finish()
}

/// 2. Universal Batched RMSNorm (standard, Gemma +1, weightless v_norm, per-head QK-norm!):
///    grid (B * num_heads, 1, 1); pc: p0=n, p1=eps, p2=src_row_off, p3=has_weight, p4=weight_offset
pub fn emit_spv_rmsnorm() -> Vec<u32> {
    let mut b = SpvBuilder::new((256, 1, 1), &[(0, BufKind::F32), (1, BufKind::F32), (2, BufKind::U32)], true);
    let smem = b.add_wg_array_f32(32);
    let b_out = b.builtin_x(b.v_wg_id);
    let lid = b.builtin_x(b.v_lid);
    let num_sgs = b.load_u32(b.v_num_sgs);
    let sg_id = b.load_u32(b.v_sg_id);
    let sg_lid = b.load_u32(b.v_sg_lid);
    let n = b.pc_u32(0);
    let eps = b.pc_f32(1);
    let src_off = b.pc_u32(2);
    let has_weight = b.pc_u32(3);
    let w_offset = b.pc_f32(4);
    let b_in = b.op2(OP_IADD, b.t_u32, b_out, src_off);
    let in_base = b.op2(OP_IMUL, b.t_u32, b_in, n);
    let out_base = b.op2(OP_IMUL, b.t_u32, b_out, n);
    let c0 = b.cu32(0); let c1 = b.cu32(1); let c0f = b.cf32(0.0); let c1f = b.cf32(1.0); let c256 = b.cu32(256);

    let v_acc = b.var_f32(c0f);
    let v_i = b.var_u32(lid);
    b.while_loop(
        |b| { let i = b.load_u32(v_i); b.op2(OP_ULESS_THAN, b.t_bool, i, n) },
        |b| {
            let i = b.load_u32(v_i);
            let xi = b.op2(OP_IADD, b.t_u32, in_base, i);
            let x = b.buf_f32_load(1, xi);
            let acc = b.load_f32(v_acc);
            let acc2 = b.glsl3(GLSL_FMA, x, x, acc);
            b.store(v_acc, acc2);
            let inext = b.op2(OP_IADD, b.t_u32, i, c256);
            b.store(v_i, inext);
        },
    );
    let acc_val = b.load_f32(v_acc);
    let sg_sum = b.subgroup_fadd(acc_val);
    let is_sg0 = b.op2(OP_IEQUAL, b.t_bool, sg_lid, c0);
    b.if_then(is_sg0, |b| { b.wg_f32_store(smem, sg_id, sg_sum); });
    b.barrier();

    let v_tot = b.var_f32(c0f);
    let v_s = b.var_u32(c0);
    b.while_loop(
        |b| { let s = b.load_u32(v_s); b.op2(OP_ULESS_THAN, b.t_bool, s, num_sgs) },
        |b| {
            let s = b.load_u32(v_s);
            let part = b.wg_f32_load(smem, s);
            let cur = b.load_f32(v_tot);
            let nxt = b.op2(OP_FADD, b.t_f32, cur, part);
            b.store(v_tot, nxt);
            let sn = b.op2(OP_IADD, b.t_u32, s, c1);
            b.store(v_s, sn);
        },
    );
    let sum_sq = b.load_f32(v_tot);
    let nf = b.utof(n);
    let mean = b.op2(OP_FDIV, b.t_f32, sum_sq, nf);
    let mean_eps = b.op2(OP_FADD, b.t_f32, mean, eps);
    let rms = b.glsl1(GLSL_SQRT, mean_eps);
    let inv_rms = b.op2(OP_FDIV, b.t_f32, c1f, rms);
    let do_w = b.op2(OP_INOTEQUAL, b.t_bool, has_weight, c0);

    b.store(v_i, lid);
    b.while_loop(
        |b| { let i = b.load_u32(v_i); b.op2(OP_ULESS_THAN, b.t_bool, i, n) },
        |b| {
            let i = b.load_u32(v_i);
            let xi = b.op2(OP_IADD, b.t_u32, in_base, i);
            let x = b.buf_f32_load(1, xi);
            let scaled = b.op2(OP_FMUL, b.t_f32, x, inv_rms);
            let v_y = b.var_f32(scaled);
            b.if_then(do_w, |b| {
                let w_raw = b.buf_bf16_load(2, i);
                let w = b.op2(OP_FADD, b.t_f32, w_raw, w_offset);
                let cur = b.load_f32(v_y);
                let wy = b.op2(OP_FMUL, b.t_f32, cur, w);
                b.store(v_y, wy);
            });
            let y = b.load_f32(v_y);
            let oi = b.op2(OP_IADD, b.t_u32, out_base, i);
            b.buf_f32_store(0, oi, y);
            let inext = b.op2(OP_IADD, b.t_u32, i, c256);
            b.store(v_i, inext);
        },
    );
    b.finish()
}

/// 2b. Batched FusedResidualRMSNorm: grid (B, 1, 1); pc: p0=n, p1=eps, p2=weight_offset
pub fn emit_spv_fused_res_rmsnorm() -> Vec<u32> {
    let mut b = SpvBuilder::new((256, 1, 1), &[(0, BufKind::F32), (1, BufKind::F32), (2, BufKind::F32), (3, BufKind::U32)], true);
    let smem = b.add_wg_array_f32(32);
    let b_idx = b.builtin_x(b.v_wg_id);
    let lid = b.builtin_x(b.v_lid);
    let num_sgs = b.load_u32(b.v_num_sgs);
    let sg_id = b.load_u32(b.v_sg_id);
    let sg_lid = b.load_u32(b.v_sg_lid);
    let n = b.pc_u32(0);
    let eps = b.pc_f32(1);
    let w_offset = b.pc_f32(2);
    let base = b.op2(OP_IMUL, b.t_u32, b_idx, n);
    let c0 = b.cu32(0); let c1 = b.cu32(1); let c0f = b.cf32(0.0); let c1f = b.cf32(1.0); let c256 = b.cu32(256);

    let v_acc = b.var_f32(c0f);
    let v_i = b.var_u32(lid);
    b.while_loop(
        |b| { let i = b.load_u32(v_i); b.op2(OP_ULESS_THAN, b.t_bool, i, n) },
        |b| {
            let i = b.load_u32(v_i);
            let idx = b.op2(OP_IADD, b.t_u32, base, i);
            let x = b.buf_f32_load(0, idx);
            let a = b.buf_f32_load(1, idx);
            let sum = b.op2(OP_FADD, b.t_f32, x, a);
            b.buf_f32_store(0, idx, sum);
            let acc = b.load_f32(v_acc);
            let acc2 = b.glsl3(GLSL_FMA, sum, sum, acc);
            b.store(v_acc, acc2);
            let inext = b.op2(OP_IADD, b.t_u32, i, c256);
            b.store(v_i, inext);
        },
    );
    let acc_val = b.load_f32(v_acc);
    let sg_sum = b.subgroup_fadd(acc_val);
    let is_sg0 = b.op2(OP_IEQUAL, b.t_bool, sg_lid, c0);
    b.if_then(is_sg0, |b| { b.wg_f32_store(smem, sg_id, sg_sum); });
    b.barrier();

    let v_tot = b.var_f32(c0f);
    let v_s = b.var_u32(c0);
    b.while_loop(
        |b| { let s = b.load_u32(v_s); b.op2(OP_ULESS_THAN, b.t_bool, s, num_sgs) },
        |b| {
            let s = b.load_u32(v_s);
            let part = b.wg_f32_load(smem, s);
            let cur = b.load_f32(v_tot);
            let nxt = b.op2(OP_FADD, b.t_f32, cur, part);
            b.store(v_tot, nxt);
            let sn = b.op2(OP_IADD, b.t_u32, s, c1);
            b.store(v_s, sn);
        },
    );
    let sum_sq = b.load_f32(v_tot);
    let nf = b.utof(n);
    let mean = b.op2(OP_FDIV, b.t_f32, sum_sq, nf);
    let mean_eps = b.op2(OP_FADD, b.t_f32, mean, eps);
    let rms = b.glsl1(GLSL_SQRT, mean_eps);
    let inv_rms = b.op2(OP_FDIV, b.t_f32, c1f, rms);

    b.store(v_i, lid);
    b.while_loop(
        |b| { let i = b.load_u32(v_i); b.op2(OP_ULESS_THAN, b.t_bool, i, n) },
        |b| {
            let i = b.load_u32(v_i);
            let idx = b.op2(OP_IADD, b.t_u32, base, i);
            let x = b.buf_f32_load(0, idx);
            let w_raw = b.buf_bf16_load(3, i);
            let w = b.op2(OP_FADD, b.t_f32, w_raw, w_offset);
            let scaled = b.op2(OP_FMUL, b.t_f32, x, inv_rms);
            let y = b.op2(OP_FMUL, b.t_f32, scaled, w);
            b.buf_f32_store(2, idx, y);
            let inext = b.op2(OP_IADD, b.t_u32, i, c256);
            b.store(v_i, inext);
        },
    );
    b.finish()
}

/// 3a. BF16 GEMV (B=1): scalar baseline or 128-bit vec8 + multi-row + subgroup!
pub fn emit_spv_bf16_gemv(cfg: GemvConfig) -> Vec<u32> {
    if cfg.vec_width == 1 {
        let rows_per_wg = cfg.param_a;
        let tpr = cfg.param_b;
        let wg_size = rows_per_wg * tpr;
        let mut b = SpvBuilder::new((wg_size, 1, 1), &[(0, BufKind::F32), (1, BufKind::F32), (2, BufKind::U32), (3, BufKind::U32)], false);
        let smem = b.add_wg_array_f32(wg_size);
        let lid = b.builtin_x(b.v_lid); let wg_id = b.builtin_x(b.v_wg_id);
        let out_dim = b.pc_u32(0); let in_dim = b.pc_u32(1); let has_bias = b.pc_u32(2);
        let c_tpr = b.cu32(tpr); let c_rpw = b.cu32(rows_per_wg); let c0 = b.cu32(0); let c0f = b.cf32(0.0);
        let row_local = b.op2(OP_UDIV, b.t_u32, lid, c_tpr);
        let lane = b.op2(OP_UMOD, b.t_u32, lid, c_tpr);
        let wg_base_row = b.op2(OP_IMUL, b.t_u32, wg_id, c_rpw);
        let row = b.op2(OP_IADD, b.t_u32, wg_base_row, row_local);
        let valid_row = b.op2(OP_ULESS_THAN, b.t_bool, row, out_dim);
        let v_acc = b.var_f32(c0f); let v_k = b.var_u32(lane);
        b.if_then(valid_row, |b| {
            let row_off = b.op2(OP_IMUL, b.t_u32, row, in_dim);
            b.while_loop(
                |b| { let k = b.load_u32(v_k); b.op2(OP_ULESS_THAN, b.t_bool, k, in_dim) },
                |b| {
                    let k = b.load_u32(v_k);
                    let w_idx = b.op2(OP_IADD, b.t_u32, row_off, k);
                    let wv = b.buf_bf16_load(2, w_idx);
                    let xv = b.buf_f32_load(1, k);
                    let acc = b.load_f32(v_acc);
                    let acc2 = b.glsl3(GLSL_FMA, wv, xv, acc);
                    b.store(v_acc, acc2);
                    let knext = b.op2(OP_IADD, b.t_u32, k, c_tpr);
                    b.store(v_k, knext);
                },
            );
        });
        let acc_val = b.load_f32(v_acc); b.wg_f32_store(smem, lid, acc_val); b.barrier();
        let mut stride = tpr / 2;
        while stride >= 1 {
            let cs = b.cu32(stride); let active = b.op2(OP_ULESS_THAN, b.t_bool, lane, cs);
            b.if_then(active, |b| {
                let other = b.op2(OP_IADD, b.t_u32, lid, cs);
                let a = b.wg_f32_load(smem, lid); let bv = b.wg_f32_load(smem, other);
                let s = b.op2(OP_FADD, b.t_f32, a, bv); b.wg_f32_store(smem, lid, s);
            });
            b.barrier(); stride /= 2;
        }
        let is_lane0 = b.op2(OP_IEQUAL, b.t_bool, lane, c0);
        b.if_then(is_lane0, |b| {
            b.if_then(valid_row, |b| {
                let init_sum = b.wg_f32_load(smem, lid);
                let v_final = b.var_f32(init_sum);
                let do_bias = b.op2(OP_INOTEQUAL, b.t_bool, has_bias, c0);
                b.if_then(do_bias, |b| {
                    let bv = b.buf_bf16_load(3, row); let cur = b.load_f32(v_final);
                    let added = b.op2(OP_FADD, b.t_f32, cur, bv); b.store(v_final, added);
                });
                let res = b.load_f32(v_final); b.buf_f32_store(0, row, res);
            });
        });
        return b.finish();
    }

    let groups_per_wg = cfg.param_a;
    let tpr = cfg.param_b;
    let mr = cfg.rows_per_group as usize;
    let wg_size = groups_per_wg * tpr;
    let rows_per_wg = groups_per_wg * cfg.rows_per_group;

    let mut b = SpvBuilder::new((wg_size, 1, 1), &[(0, BufKind::F32), (1, BufKind::V4F32), (2, BufKind::V4U32), (3, BufKind::U32)], true);
    let smem = b.add_wg_array_f32(rows_per_wg * 8);
    let lid = b.builtin_x(b.v_lid); let wg_id = b.builtin_x(b.v_wg_id);
    let num_sgs = b.load_u32(b.v_num_sgs); let sg_id = b.load_u32(b.v_sg_id); let sg_lid = b.load_u32(b.v_sg_lid);
    let out_dim = b.pc_u32(0); let in_dim = b.pc_u32(1); let has_bias = b.pc_u32(2);
    let c_tpr = b.cu32(tpr); let c_mr = b.cu32(cfg.rows_per_group); let c_rpw = b.cu32(rows_per_wg);
    let c0 = b.cu32(0); let c1 = b.cu32(1); let c3 = b.cu32(3); let c0f = b.cf32(0.0);

    let group_local = b.op2(OP_UDIV, b.t_u32, lid, c_tpr);
    let lane = b.op2(OP_UMOD, b.t_u32, lid, c_tpr);
    let wg_base_row = b.op2(OP_IMUL, b.t_u32, wg_id, c_rpw);
    let grp_row_off = b.op2(OP_IMUL, b.t_u32, group_local, c_mr);
    let row0 = b.op2(OP_IADD, b.t_u32, wg_base_row, grp_row_off);
    let in_v8 = b.op2(OP_SHIFT_RIGHT_LOGICAL, b.t_u32, in_dim, c3);

    let (mut rows, mut valids, mut rbases, mut v_aa, mut v_ab) = (vec![], vec![], vec![], vec![], vec![]);
    for m in 0..mr {
        let cm = b.cu32(m as u32);
        let r = if m == 0 { row0 } else { b.op2(OP_IADD, b.t_u32, row0, cm) };
        rows.push(r); valids.push(b.op2(OP_ULESS_THAN, b.t_bool, r, out_dim));
        rbases.push(b.op2(OP_IMUL, b.t_u32, r, in_v8));
        v_aa.push(b.var_f32(c0f)); v_ab.push(b.var_f32(c0f));
    }
    let v_j = b.var_u32(lane);
    b.if_then(valids[0], |b| {
        b.while_loop(
            |b| { let j = b.load_u32(v_j); b.op2(OP_ULESS_THAN, b.t_bool, j, in_v8) },
            |b| {
                let j = b.load_u32(v_j);
                let x0i = b.op2(OP_SHIFT_LEFT_LOGICAL, b.t_u32, j, c1);
                let x1i = b.op2(OP_IADD, b.t_u32, x0i, c1);
                let xa = b.buf_v4f32_load(1, x0i); let xb = b.buf_v4f32_load(1, x1i);
                let xv = [xa[0], xa[1], xa[2], xa[3], xb[0], xb[1], xb[2], xb[3]];
                for m in 0..mr {
                    let (rbase, va, vb) = (rbases[m], v_aa[m], v_ab[m]);
                    let do_r = |b: &mut SpvBuilder| {
                        let w_idx = b.op2(OP_IADD, b.t_u32, rbase, j);
                        let wv = b.buf_bf16_load_8(2, w_idx);
                        let mut aa = b.load_f32(va); let mut ab = b.load_f32(vb);
                        for k in 0..4 {
                            aa = b.glsl3(GLSL_FMA, wv[k * 2], xv[k * 2], aa);
                            ab = b.glsl3(GLSL_FMA, wv[k * 2 + 1], xv[k * 2 + 1], ab);
                        }
                        b.store(va, aa); b.store(vb, ab);
                    };
                    if m == 0 { do_r(b); } else { b.if_then(valids[m], do_r); }
                }
                let jn = b.op2(OP_IADD, b.t_u32, j, c_tpr); b.store(v_j, jn);
            },
        );
    });
    let mut tots = Vec::with_capacity(mr);
    for m in 0..mr {
        let aa = b.load_f32(v_aa[m]); let ab = b.load_f32(v_ab[m]);
        tots.push(b.op2(OP_FADD, b.t_f32, aa, ab));
    }
    let v_finals = subgroup_group64_reduce(&mut b, &tots, smem, groups_per_wg, group_local, lane, num_sgs, sg_id, sg_lid);
    let is_lane0 = b.op2(OP_IEQUAL, b.t_bool, lane, c0);
    b.if_then(is_lane0, |b| {
        let do_bias = b.op2(OP_INOTEQUAL, b.t_bool, has_bias, c0);
        for m in 0..mr {
            let (r, vf) = (rows[m], v_finals[m]);
            b.if_then(valids[m], |b| {
                b.if_then(do_bias, |b| {
                    let bv = b.buf_bf16_load(3, r); let cur = b.load_f32(vf);
                    let added = b.op2(OP_FADD, b.t_f32, cur, bv); b.store(vf, added);
                });
                let res = b.load_f32(vf); b.buf_f32_store(0, r, res);
            });
        }
    });
    b.finish()
}

/// 3b. Group-32 INT4 (`Q4_G32`) GEMV (B=1): b0=out(f32), b1=x(v4f32), b2=qs(u32 or v4u32), b3=scales(f32), b4=bias(u32)
///     pc: p0=out_dim, p1=in_dim, p2=has_bias
pub fn emit_spv_q4_gemv(cfg: GemvConfig) -> Vec<u32> {
    let groups_per_wg = cfg.param_a;
    let tpr = cfg.param_b; // 64
    let mr = cfg.rows_per_group as usize;
    let wg_size = groups_per_wg * tpr;
    let rows_per_wg = groups_per_wg * cfg.rows_per_group;
    let qs_kind = if cfg.vec_width == 32 { BufKind::V4U32 } else { BufKind::U32 };

    let mut b = SpvBuilder::new(
        (wg_size, 1, 1),
        &[(0, BufKind::F32), (1, BufKind::V4F32), (2, qs_kind), (3, BufKind::F32), (4, BufKind::U32)],
        true,
    );
    let smem = b.add_wg_array_f32(rows_per_wg * 8);
    let lid = b.builtin_x(b.v_lid); let wg_id = b.builtin_x(b.v_wg_id);
    let num_sgs = b.load_u32(b.v_num_sgs); let sg_id = b.load_u32(b.v_sg_id); let sg_lid = b.load_u32(b.v_sg_lid);
    let out_dim = b.pc_u32(0); let in_dim = b.pc_u32(1); let has_bias = b.pc_u32(2);
    let c_tpr = b.cu32(tpr); let c_mr = b.cu32(cfg.rows_per_group); let c_rpw = b.cu32(rows_per_wg);
    let c0 = b.cu32(0); let c1 = b.cu32(1); let c2 = b.cu32(2); let c3 = b.cu32(3); let c5 = b.cu32(5);
    let c0f = b.cf32(0.0); let c_neg8 = b.cf32(-8.0);

    let group_local = b.op2(OP_UDIV, b.t_u32, lid, c_tpr);
    let lane = b.op2(OP_UMOD, b.t_u32, lid, c_tpr);
    let wg_base_row = b.op2(OP_IMUL, b.t_u32, wg_id, c_rpw);
    let grp_row_off = b.op2(OP_IMUL, b.t_u32, group_local, c_mr);
    let row0 = b.op2(OP_IADD, b.t_u32, wg_base_row, grp_row_off);
    let num_groups = b.op2(OP_SHIFT_RIGHT_LOGICAL, b.t_u32, in_dim, c5); // in_dim / 32
    let in_u32 = b.op2(OP_SHIFT_RIGHT_LOGICAL, b.t_u32, in_dim, c3);     // in_dim / 8

    let (mut rows, mut valids, mut qbases, mut sbases, mut v_aa, mut v_ab) = (vec![], vec![], vec![], vec![], vec![], vec![]);
    for m in 0..mr {
        let cm = b.cu32(m as u32);
        let r = if m == 0 { row0 } else { b.op2(OP_IADD, b.t_u32, row0, cm) };
        rows.push(r); valids.push(b.op2(OP_ULESS_THAN, b.t_bool, r, out_dim));
        let stride = if cfg.vec_width == 32 { num_groups } else { in_u32 };
        qbases.push(b.op2(OP_IMUL, b.t_u32, r, stride));
        sbases.push(b.op2(OP_IMUL, b.t_u32, r, num_groups));
        v_aa.push(b.var_f32(c0f)); v_ab.push(b.var_f32(c0f));
    }

    let v_j = b.var_u32(lane);
    if cfg.vec_width == 32 {
        // 128-bit vec4<u32>: 1 thread = 1 full 32-weight group!
        b.if_then(valids[0], |b| {
            b.while_loop(
                |b| { let g = b.load_u32(v_j); b.op2(OP_ULESS_THAN, b.t_bool, g, num_groups) },
                |b| {
                    let g = b.load_u32(v_j);
                    let qidx = b.op2(OP_IADD, b.t_u32, qbases[0], g);
                    let sidx = b.op2(OP_IADD, b.t_u32, sbases[0], g);
                    let ws = b.buf_v4u32_load(2, qidx);
                    let scale = b.buf_f32_load(3, sidx);
                    let neg8s = b.op2(OP_FMUL, b.t_f32, scale, c_neg8);
                    let x_base_v4 = b.op2(OP_SHIFT_LEFT_LOGICAL, b.t_u32, g, c3); // g * 8 vec4s = 32 f32s
                    let mut aa = b.load_f32(v_aa[0]);
                    let mut ab = b.load_f32(v_ab[0]);
                    for wi in 0..4u32 {
                        let wv = b.unpack_q4_8(ws[wi as usize], scale, neg8s);
                        let ci0 = b.cu32(wi * 2); let ci1 = b.cu32(wi * 2 + 1);
                        let xi0 = b.op2(OP_IADD, b.t_u32, x_base_v4, ci0);
                        let xi1 = b.op2(OP_IADD, b.t_u32, x_base_v4, ci1);
                        let xa = b.buf_v4f32_load(1, xi0); let xb = b.buf_v4f32_load(1, xi1);
                        let xv = [xa[0], xa[1], xa[2], xa[3], xb[0], xb[1], xb[2], xb[3]];
                        for k in 0..4 {
                            aa = b.glsl3(GLSL_FMA, wv[k * 2], xv[k * 2], aa);
                            ab = b.glsl3(GLSL_FMA, wv[k * 2 + 1], xv[k * 2 + 1], ab);
                        }
                    }
                    b.store(v_aa[0], aa); b.store(v_ab[0], ab);
                    let gn = b.op2(OP_IADD, b.t_u32, g, c_tpr); b.store(v_j, gn);
                },
            );
        });
    } else {
        // u32 (8 nibbles/thread, mr = 1, 2, or 4)
        b.if_then(valids[0], |b| {
            b.while_loop(
                |b| { let j = b.load_u32(v_j); b.op2(OP_ULESS_THAN, b.t_bool, j, in_u32) },
                |b| {
                    let j = b.load_u32(v_j);
                    let g = b.op2(OP_SHIFT_RIGHT_LOGICAL, b.t_u32, j, c2); // j / 4
                    let x0i = b.op2(OP_SHIFT_LEFT_LOGICAL, b.t_u32, j, c1);
                    let x1i = b.op2(OP_IADD, b.t_u32, x0i, c1);
                    let xa = b.buf_v4f32_load(1, x0i); let xb = b.buf_v4f32_load(1, x1i);
                    let xv = [xa[0], xa[1], xa[2], xa[3], xb[0], xb[1], xb[2], xb[3]];
                    for m in 0..mr {
                        let (qb, sb, va, vb) = (qbases[m], sbases[m], v_aa[m], v_ab[m]);
                        let do_r = |b: &mut SpvBuilder| {
                            let qidx = b.op2(OP_IADD, b.t_u32, qb, j);
                            let sidx = b.op2(OP_IADD, b.t_u32, sb, g);
                            let word = b.buf_u32_load(2, qidx);
                            let scale = b.buf_f32_load(3, sidx);
                            let neg8s = b.op2(OP_FMUL, b.t_f32, scale, c_neg8);
                            let wv = b.unpack_q4_8(word, scale, neg8s);
                            let mut aa = b.load_f32(va); let mut ab = b.load_f32(vb);
                            for k in 0..4 {
                                aa = b.glsl3(GLSL_FMA, wv[k * 2], xv[k * 2], aa);
                                ab = b.glsl3(GLSL_FMA, wv[k * 2 + 1], xv[k * 2 + 1], ab);
                            }
                            b.store(va, aa); b.store(vb, ab);
                        };
                        if m == 0 { do_r(b); } else { b.if_then(valids[m], do_r); }
                    }
                    let jn = b.op2(OP_IADD, b.t_u32, j, c_tpr); b.store(v_j, jn);
                },
            );
        });
    }

    let mut tots = Vec::with_capacity(mr);
    for m in 0..mr {
        let aa = b.load_f32(v_aa[m]); let ab = b.load_f32(v_ab[m]);
        tots.push(b.op2(OP_FADD, b.t_f32, aa, ab));
    }
    let v_finals = subgroup_group64_reduce(&mut b, &tots, smem, groups_per_wg, group_local, lane, num_sgs, sg_id, sg_lid);
    let is_lane0 = b.op2(OP_IEQUAL, b.t_bool, lane, c0);
    b.if_then(is_lane0, |b| {
        let do_bias = b.op2(OP_INOTEQUAL, b.t_bool, has_bias, c0);
        for m in 0..mr {
            let (r, vf) = (rows[m], v_finals[m]);
            b.if_then(valids[m], |b| {
                b.if_then(do_bias, |b| {
                    let bv = b.buf_bf16_load(4, r); let cur = b.load_f32(vf);
                    let added = b.op2(OP_FADD, b.t_f32, cur, bv); b.store(vf, added);
                });
                let res = b.load_f32(vf); b.buf_f32_store(0, r, res);
            });
        }
    });
    b.finish()
}

/// 3c. Batched Q4_G32 GEMM (`bt = 4` or `8`): grid (ceil(out_dim/4), ceil(B/bt), 1), 4 groups x 64 threads = 256 threads (<65535 WGs even on 152k vocab!).
///     b0=out(f32), b1=x(v4f32), b2=qs(u32), b3=scales(f32), b4=bias(u32); pc: p0=out_dim, p1=in_dim, p2=has_bias, p3=batch
pub fn emit_spv_q4_gemm_batched(bt: usize) -> Vec<u32> {
    let groups_per_wg = 4u32;
    let tpr = 64u32;
    let mut b = SpvBuilder::new(
        (groups_per_wg * tpr, 1, 1),
        &[(0, BufKind::F32), (1, BufKind::V4F32), (2, BufKind::U32), (3, BufKind::F32), (4, BufKind::U32)],
        true,
    );
    let smem = b.add_wg_array_f32(groups_per_wg * (bt as u32) * 8);
    let lid = b.builtin_x(b.v_lid); let wg_x = b.builtin_x(b.v_wg_id); let wg_y = b.builtin_y(b.v_wg_id);
    let num_sgs = b.load_u32(b.v_num_sgs); let sg_id = b.load_u32(b.v_sg_id); let sg_lid = b.load_u32(b.v_sg_lid);
    let out_dim = b.pc_u32(0); let in_dim = b.pc_u32(1); let has_bias = b.pc_u32(2); let batch = b.pc_u32(3);

    let c_tpr = b.cu32(tpr); let c_gpw = b.cu32(groups_per_wg); let c_bt = b.cu32(bt as u32);
    let c0 = b.cu32(0); let c1 = b.cu32(1); let c2 = b.cu32(2); let c3 = b.cu32(3); let c5 = b.cu32(5);
    let c0f = b.cf32(0.0); let c_neg8 = b.cf32(-8.0);

    let group_local = b.op2(OP_UDIV, b.t_u32, lid, c_tpr);
    let lane = b.op2(OP_UMOD, b.t_u32, lid, c_tpr);
    let wg_base_row = b.op2(OP_IMUL, b.t_u32, wg_x, c_gpw);
    let row = b.op2(OP_IADD, b.t_u32, wg_base_row, group_local);
    let valid_row = b.op2(OP_ULESS_THAN, b.t_bool, row, out_dim);
    let b_base = b.op2(OP_IMUL, b.t_u32, wg_y, c_bt);

    let in_u32 = b.op2(OP_SHIFT_RIGHT_LOGICAL, b.t_u32, in_dim, c3);
    let in_v4 = b.op2(OP_SHIFT_RIGHT_LOGICAL, b.t_u32, in_dim, c2); // in_dim / 4 (v4f32 per token)
    let num_groups = b.op2(OP_SHIFT_RIGHT_LOGICAL, b.t_u32, in_dim, c5);
    let qbase = b.op2(OP_IMUL, b.t_u32, row, in_u32);
    let sbase = b.op2(OP_IMUL, b.t_u32, row, num_groups);

    let (mut b_ids, mut b_valids, mut x_bases, mut v_accs) = (vec![], vec![], vec![], vec![]);
    for t in 0..bt {
        let ct = b.cu32(t as u32);
        let bi = if t == 0 { b_base } else { b.op2(OP_IADD, b.t_u32, b_base, ct) };
        b_ids.push(bi);
        b_valids.push(b.op2(OP_ULESS_THAN, b.t_bool, bi, batch));
        x_bases.push(b.op2(OP_IMUL, b.t_u32, bi, in_v4));
        v_accs.push(b.var_f32(c0f));
    }

    let v_j = b.var_u32(lane);
    b.if_then(valid_row, |b| {
        b.while_loop(
            |b| { let j = b.load_u32(v_j); b.op2(OP_ULESS_THAN, b.t_bool, j, in_u32) },
            |b| {
                let j = b.load_u32(v_j);
                let g = b.op2(OP_SHIFT_RIGHT_LOGICAL, b.t_u32, j, c2);
                let qidx = b.op2(OP_IADD, b.t_u32, qbase, j);
                let sidx = b.op2(OP_IADD, b.t_u32, sbase, g);
                let word = b.buf_u32_load(2, qidx);
                let scale = b.buf_f32_load(3, sidx);
                let neg8s = b.op2(OP_FMUL, b.t_f32, scale, c_neg8);
                let wv = b.unpack_q4_8(word, scale, neg8s);
                let x_off0 = b.op2(OP_SHIFT_LEFT_LOGICAL, b.t_u32, j, c1);
                let x_off1 = b.op2(OP_IADD, b.t_u32, x_off0, c1);

                for t in 0..bt {
                    let (xb, va) = (x_bases[t], v_accs[t]);
                    b.if_then(b_valids[t], |b| {
                        let xi0 = b.op2(OP_IADD, b.t_u32, xb, x_off0);
                        let xi1 = b.op2(OP_IADD, b.t_u32, xb, x_off1);
                        let xa = b.buf_v4f32_load(1, xi0); let xbb = b.buf_v4f32_load(1, xi1);
                        let xv = [xa[0], xa[1], xa[2], xa[3], xbb[0], xbb[1], xbb[2], xbb[3]];
                        let mut acc = b.load_f32(va);
                        for k in 0..8 { acc = b.glsl3(GLSL_FMA, wv[k], xv[k], acc); }
                        b.store(va, acc);
                    });
                }
                let jn = b.op2(OP_IADD, b.t_u32, j, c_tpr); b.store(v_j, jn);
            },
        );
    });

    let acc_vals: Vec<u32> = v_accs.iter().map(|&v| b.load_f32(v)).collect();
    let v_finals = subgroup_group64_reduce(&mut b, &acc_vals, smem, groups_per_wg, group_local, lane, num_sgs, sg_id, sg_lid);

    let is_lane0 = b.op2(OP_IEQUAL, b.t_bool, lane, c0);
    b.if_then(is_lane0, |b| {
        b.if_then(valid_row, |b| {
            let v_bias = b.var_f32(c0f);
            let do_bias = b.op2(OP_INOTEQUAL, b.t_bool, has_bias, c0);
            b.if_then(do_bias, |b| {
                let bv = b.buf_bf16_load(4, row);
                b.store(v_bias, bv);
            });
            let bv = b.load_f32(v_bias);
            for t in 0..bt {
                let (bi, vf) = (b_ids[t], v_finals[t]);
                b.if_then(b_valids[t], |b| {
                    let val = b.load_f32(vf);
                    let res = b.op2(OP_FADD, b.t_f32, val, bv);
                    let obase = b.op2(OP_IMUL, b.t_u32, bi, out_dim);
                    let oidx = b.op2(OP_IADD, b.t_u32, obase, row);
                    b.buf_f32_store(0, oidx, res);
                });
            }
        });
    });
    b.finish()
}

/// 3d. Batched BF16 GEMM (`bt = 4` or `8`): grid (ceil(out_dim/4), ceil(B/bt), 1), 256 threads (4 wave64!).
///     b0=out(f32), b1=x(v4f32), b2=w(v4u32), b3=bias(u32); pc: p0=out_dim, p1=in_dim, p2=has_bias, p3=batch
pub fn emit_spv_bf16_gemm_batched(bt: usize) -> Vec<u32> {
    let groups_per_wg = 4u32;
    let tpr = 64u32;
    let mut b = SpvBuilder::new(
        (groups_per_wg * tpr, 1, 1),
        &[(0, BufKind::F32), (1, BufKind::V4F32), (2, BufKind::V4U32), (3, BufKind::U32)],
        true,
    );
    let smem = b.add_wg_array_f32(groups_per_wg * (bt as u32) * 8);
    let lid = b.builtin_x(b.v_lid); let wg_x = b.builtin_x(b.v_wg_id); let wg_y = b.builtin_y(b.v_wg_id);
    let num_sgs = b.load_u32(b.v_num_sgs); let sg_id = b.load_u32(b.v_sg_id); let sg_lid = b.load_u32(b.v_sg_lid);
    let out_dim = b.pc_u32(0); let in_dim = b.pc_u32(1); let has_bias = b.pc_u32(2); let batch = b.pc_u32(3);

    let c_tpr = b.cu32(tpr); let c_gpw = b.cu32(groups_per_wg); let c_bt = b.cu32(bt as u32);
    let c0 = b.cu32(0); let c1 = b.cu32(1); let c2 = b.cu32(2); let c3 = b.cu32(3); let c0f = b.cf32(0.0);

    let group_local = b.op2(OP_UDIV, b.t_u32, lid, c_tpr);
    let lane = b.op2(OP_UMOD, b.t_u32, lid, c_tpr);
    let wg_base_row = b.op2(OP_IMUL, b.t_u32, wg_x, c_gpw);
    let row = b.op2(OP_IADD, b.t_u32, wg_base_row, group_local);
    let valid_row = b.op2(OP_ULESS_THAN, b.t_bool, row, out_dim);
    let b_base = b.op2(OP_IMUL, b.t_u32, wg_y, c_bt);

    let in_v8 = b.op2(OP_SHIFT_RIGHT_LOGICAL, b.t_u32, in_dim, c3);
    let in_v4 = b.op2(OP_SHIFT_RIGHT_LOGICAL, b.t_u32, in_dim, c2);
    let rbase = b.op2(OP_IMUL, b.t_u32, row, in_v8);

    let (mut b_ids, mut b_valids, mut x_bases, mut v_accs) = (vec![], vec![], vec![], vec![]);
    for t in 0..bt {
        let ct = b.cu32(t as u32);
        let bi = if t == 0 { b_base } else { b.op2(OP_IADD, b.t_u32, b_base, ct) };
        b_ids.push(bi); b_valids.push(b.op2(OP_ULESS_THAN, b.t_bool, bi, batch));
        x_bases.push(b.op2(OP_IMUL, b.t_u32, bi, in_v4)); v_accs.push(b.var_f32(c0f));
    }

    let v_j = b.var_u32(lane);
    b.if_then(valid_row, |b| {
        b.while_loop(
            |b| { let j = b.load_u32(v_j); b.op2(OP_ULESS_THAN, b.t_bool, j, in_v8) },
            |b| {
                let j = b.load_u32(v_j);
                let w_idx = b.op2(OP_IADD, b.t_u32, rbase, j);
                let wv = b.buf_bf16_load_8(2, w_idx);
                let x_off0 = b.op2(OP_SHIFT_LEFT_LOGICAL, b.t_u32, j, c1);
                let x_off1 = b.op2(OP_IADD, b.t_u32, x_off0, c1);
                for t in 0..bt {
                    let (xb, va) = (x_bases[t], v_accs[t]);
                    b.if_then(b_valids[t], |b| {
                        let xi0 = b.op2(OP_IADD, b.t_u32, xb, x_off0);
                        let xi1 = b.op2(OP_IADD, b.t_u32, xb, x_off1);
                        let xa = b.buf_v4f32_load(1, xi0); let xbb = b.buf_v4f32_load(1, xi1);
                        let xv = [xa[0], xa[1], xa[2], xa[3], xbb[0], xbb[1], xbb[2], xbb[3]];
                        let mut acc = b.load_f32(va);
                        for k in 0..8 { acc = b.glsl3(GLSL_FMA, wv[k], xv[k], acc); }
                        b.store(va, acc);
                    });
                }
                let jn = b.op2(OP_IADD, b.t_u32, j, c_tpr); b.store(v_j, jn);
            },
        );
    });

    let acc_vals: Vec<u32> = v_accs.iter().map(|&v| b.load_f32(v)).collect();
    let v_finals = subgroup_group64_reduce(&mut b, &acc_vals, smem, groups_per_wg, group_local, lane, num_sgs, sg_id, sg_lid);

    let is_lane0 = b.op2(OP_IEQUAL, b.t_bool, lane, c0);
    b.if_then(is_lane0, |b| {
        b.if_then(valid_row, |b| {
            let v_bias = b.var_f32(c0f);
            let do_bias = b.op2(OP_INOTEQUAL, b.t_bool, has_bias, c0);
            b.if_then(do_bias, |b| { let bv = b.buf_bf16_load(3, row); b.store(v_bias, bv); });
            let bv = b.load_f32(v_bias);
            for t in 0..bt {
                let (bi, vf) = (b_ids[t], v_finals[t]);
                b.if_then(b_valids[t], |b| {
                    let val = b.load_f32(vf);
                    let res = b.op2(OP_FADD, b.t_f32, val, bv);
                    let obase = b.op2(OP_IMUL, b.t_u32, bi, out_dim);
                    let oidx = b.op2(OP_IADD, b.t_u32, obase, row);
                    b.buf_f32_store(0, oidx, res);
                });
            }
        });
    });
    b.finish()
}

/// 3e. Batched FusedGateUpSwiGLU for Q4_G32 (`bt = 1` or `4`): 4 groups x 64 threads = 256 threads + single x load!
///     b0=out(f32), b1=x(v4f32), b2=wg_qs(u32), b3=wg_sc(f32), b4=wu_qs(u32), b5=wu_sc(f32)
///     pc: p0=out_dim, p1=in_dim, p2=batch
pub fn emit_spv_fused_gate_up_swiglu_q4(bt: usize) -> Vec<u32> {
    let groups_per_wg = 4u32;
    let tpr = 64u32;
    let mut b = SpvBuilder::new(
        (groups_per_wg * tpr, 1, 1),
        &[(0, BufKind::F32), (1, BufKind::V4F32), (2, BufKind::U32), (3, BufKind::F32), (4, BufKind::U32), (5, BufKind::F32)],
        true,
    );
    let smem = b.add_wg_array_f32(groups_per_wg * (bt as u32) * 2 * 8);
    let lid = b.builtin_x(b.v_lid); let wg_x = b.builtin_x(b.v_wg_id); let wg_y = b.builtin_y(b.v_wg_id);
    let num_sgs = b.load_u32(b.v_num_sgs); let sg_id = b.load_u32(b.v_sg_id); let sg_lid = b.load_u32(b.v_sg_lid);
    let out_dim = b.pc_u32(0); let in_dim = b.pc_u32(1); let batch = b.pc_u32(2); let act_kind = b.pc_u32(3);

    let c_tpr = b.cu32(tpr); let c_gpw = b.cu32(groups_per_wg); let c_bt = b.cu32(bt as u32);
    let c0 = b.cu32(0); let c1 = b.cu32(1); let c2 = b.cu32(2); let c3 = b.cu32(3); let c5 = b.cu32(5);
    let c0f = b.cf32(0.0); let c_neg8 = b.cf32(-8.0);

    let group_local = b.op2(OP_UDIV, b.t_u32, lid, c_tpr);
    let lane = b.op2(OP_UMOD, b.t_u32, lid, c_tpr);
    let wg_base_row = b.op2(OP_IMUL, b.t_u32, wg_x, c_gpw);
    let row = b.op2(OP_IADD, b.t_u32, wg_base_row, group_local);
    let valid_row = b.op2(OP_ULESS_THAN, b.t_bool, row, out_dim);
    let b_base = b.op2(OP_IMUL, b.t_u32, wg_y, c_bt);

    let in_u32 = b.op2(OP_SHIFT_RIGHT_LOGICAL, b.t_u32, in_dim, c3);
    let in_v4 = b.op2(OP_SHIFT_RIGHT_LOGICAL, b.t_u32, in_dim, c2);
    let num_groups = b.op2(OP_SHIFT_RIGHT_LOGICAL, b.t_u32, in_dim, c5);
    let qbase = b.op2(OP_IMUL, b.t_u32, row, in_u32);
    let sbase = b.op2(OP_IMUL, b.t_u32, row, num_groups);

    let (mut b_ids, mut b_valids, mut x_bases, mut v_g, mut v_u) = (vec![], vec![], vec![], vec![], vec![]);
    for t in 0..bt {
        let ct = b.cu32(t as u32);
        let bi = if t == 0 { b_base } else { b.op2(OP_IADD, b.t_u32, b_base, ct) };
        b_ids.push(bi); b_valids.push(b.op2(OP_ULESS_THAN, b.t_bool, bi, batch));
        x_bases.push(b.op2(OP_IMUL, b.t_u32, bi, in_v4));
        v_g.push(b.var_f32(c0f)); v_u.push(b.var_f32(c0f));
    }

    let v_j = b.var_u32(lane);
    b.if_then(valid_row, |b| {
        b.while_loop(
            |b| { let j = b.load_u32(v_j); b.op2(OP_ULESS_THAN, b.t_bool, j, in_u32) },
            |b| {
                let j = b.load_u32(v_j);
                let g = b.op2(OP_SHIFT_RIGHT_LOGICAL, b.t_u32, j, c2);
                let qidx = b.op2(OP_IADD, b.t_u32, qbase, j);
                let sidx = b.op2(OP_IADD, b.t_u32, sbase, g);
                let wg_w = b.buf_u32_load(2, qidx); let wg_s = b.buf_f32_load(3, sidx);
                let wg_n8 = b.op2(OP_FMUL, b.t_f32, wg_s, c_neg8);
                let wg = b.unpack_q4_8(wg_w, wg_s, wg_n8);
                let wu_w = b.buf_u32_load(4, qidx); let wu_s = b.buf_f32_load(5, sidx);
                let wu_n8 = b.op2(OP_FMUL, b.t_f32, wu_s, c_neg8);
                let wu = b.unpack_q4_8(wu_w, wu_s, wu_n8);

                let x_off0 = b.op2(OP_SHIFT_LEFT_LOGICAL, b.t_u32, j, c1);
                let x_off1 = b.op2(OP_IADD, b.t_u32, x_off0, c1);
                for t in 0..bt {
                    let (xb, vg, vu) = (x_bases[t], v_g[t], v_u[t]);
                    b.if_then(b_valids[t], |b| {
                        let xi0 = b.op2(OP_IADD, b.t_u32, xb, x_off0);
                        let xi1 = b.op2(OP_IADD, b.t_u32, xb, x_off1);
                        let xa = b.buf_v4f32_load(1, xi0); let xbb = b.buf_v4f32_load(1, xi1);
                        let xv = [xa[0], xa[1], xa[2], xa[3], xbb[0], xbb[1], xbb[2], xbb[3]];
                        let mut ag = b.load_f32(vg); let mut au = b.load_f32(vu);
                        for k in 0..8 {
                            ag = b.glsl3(GLSL_FMA, wg[k], xv[k], ag);
                            au = b.glsl3(GLSL_FMA, wu[k], xv[k], au);
                        }
                        b.store(vg, ag); b.store(vu, au);
                    });
                }
                let jn = b.op2(OP_IADD, b.t_u32, j, c_tpr); b.store(v_j, jn);
            },
        );
    });

    let mut all_vals = Vec::with_capacity(bt * 2);
    for t in 0..bt { all_vals.push(b.load_f32(v_g[t])); }
    for t in 0..bt { all_vals.push(b.load_f32(v_u[t])); }
    let v_finals = subgroup_group64_reduce(&mut b, &all_vals, smem, groups_per_wg, group_local, lane, num_sgs, sg_id, sg_lid);

    let is_lane0 = b.op2(OP_IEQUAL, b.t_bool, lane, c0);
    b.if_then(is_lane0, |b| {
        b.if_then(valid_row, |b| {
            for t in 0..bt {
                let (bi, vfg, vfu) = (b_ids[t], v_finals[t], v_finals[bt + t]);
                b.if_then(b_valids[t], |b| {
                    let g = b.load_f32(vfg); let u = b.load_f32(vfu);
                    let act_g = b.spv_act(g, act_kind);
                    let out = b.op2(OP_FMUL, b.t_f32, act_g, u);
                    let obase = b.op2(OP_IMUL, b.t_u32, bi, out_dim);
                    let oidx = b.op2(OP_IADD, b.t_u32, obase, row);
                    b.buf_f32_store(0, oidx, out);
                });
            }
        });
    });
    b.finish()
}

/// 3f. Batched FusedGateUpSwiGLU for BF16 (`bt = 1` or `4`): 256 threads + single x load!
pub fn emit_spv_fused_gate_up_swiglu_bf16(bt: usize) -> Vec<u32> {
    let groups_per_wg = 4u32;
    let tpr = 64u32;
    let mut b = SpvBuilder::new(
        (groups_per_wg * tpr, 1, 1),
        &[(0, BufKind::F32), (1, BufKind::V4F32), (2, BufKind::V4U32), (3, BufKind::V4U32)],
        true,
    );
    let smem = b.add_wg_array_f32(groups_per_wg * (bt as u32) * 2 * 8);
    let lid = b.builtin_x(b.v_lid); let wg_x = b.builtin_x(b.v_wg_id); let wg_y = b.builtin_y(b.v_wg_id);
    let num_sgs = b.load_u32(b.v_num_sgs); let sg_id = b.load_u32(b.v_sg_id); let sg_lid = b.load_u32(b.v_sg_lid);
    let out_dim = b.pc_u32(0); let in_dim = b.pc_u32(1); let batch = b.pc_u32(2); let act_kind = b.pc_u32(3);

    let c_tpr = b.cu32(tpr); let c_gpw = b.cu32(groups_per_wg); let c_bt = b.cu32(bt as u32);
    let c0 = b.cu32(0); let c1 = b.cu32(1); let c2 = b.cu32(2); let c3 = b.cu32(3);
    let c0f = b.cf32(0.0);

    let group_local = b.op2(OP_UDIV, b.t_u32, lid, c_tpr);
    let lane = b.op2(OP_UMOD, b.t_u32, lid, c_tpr);
    let wg_base_row = b.op2(OP_IMUL, b.t_u32, wg_x, c_gpw);
    let row = b.op2(OP_IADD, b.t_u32, wg_base_row, group_local);
    let valid_row = b.op2(OP_ULESS_THAN, b.t_bool, row, out_dim);
    let b_base = b.op2(OP_IMUL, b.t_u32, wg_y, c_bt);

    let in_v8 = b.op2(OP_SHIFT_RIGHT_LOGICAL, b.t_u32, in_dim, c3);
    let in_v4 = b.op2(OP_SHIFT_RIGHT_LOGICAL, b.t_u32, in_dim, c2);
    let rbase = b.op2(OP_IMUL, b.t_u32, row, in_v8);

    let (mut b_ids, mut b_valids, mut x_bases, mut v_g, mut v_u) = (vec![], vec![], vec![], vec![], vec![]);
    for t in 0..bt {
        let ct = b.cu32(t as u32);
        let bi = if t == 0 { b_base } else { b.op2(OP_IADD, b.t_u32, b_base, ct) };
        b_ids.push(bi); b_valids.push(b.op2(OP_ULESS_THAN, b.t_bool, bi, batch));
        x_bases.push(b.op2(OP_IMUL, b.t_u32, bi, in_v4));
        v_g.push(b.var_f32(c0f)); v_u.push(b.var_f32(c0f));
    }

    let v_j = b.var_u32(lane);
    b.if_then(valid_row, |b| {
        b.while_loop(
            |b| { let j = b.load_u32(v_j); b.op2(OP_ULESS_THAN, b.t_bool, j, in_v8) },
            |b| {
                let j = b.load_u32(v_j);
                let w_idx = b.op2(OP_IADD, b.t_u32, rbase, j);
                let wg = b.buf_bf16_load_8(2, w_idx);
                let wu = b.buf_bf16_load_8(3, w_idx);
                let x_off0 = b.op2(OP_SHIFT_LEFT_LOGICAL, b.t_u32, j, c1);
                let x_off1 = b.op2(OP_IADD, b.t_u32, x_off0, c1);
                for t in 0..bt {
                    let (xb, vg, vu) = (x_bases[t], v_g[t], v_u[t]);
                    b.if_then(b_valids[t], |b| {
                        let xi0 = b.op2(OP_IADD, b.t_u32, xb, x_off0);
                        let xi1 = b.op2(OP_IADD, b.t_u32, xb, x_off1);
                        let xa = b.buf_v4f32_load(1, xi0); let xbb = b.buf_v4f32_load(1, xi1);
                        let xv = [xa[0], xa[1], xa[2], xa[3], xbb[0], xbb[1], xbb[2], xbb[3]];
                        let mut ag = b.load_f32(vg); let mut au = b.load_f32(vu);
                        for k in 0..8 {
                            ag = b.glsl3(GLSL_FMA, wg[k], xv[k], ag);
                            au = b.glsl3(GLSL_FMA, wu[k], xv[k], au);
                        }
                        b.store(vg, ag); b.store(vu, au);
                    });
                }
                let jn = b.op2(OP_IADD, b.t_u32, j, c_tpr); b.store(v_j, jn);
            },
        );
    });

    let mut all_vals = Vec::with_capacity(bt * 2);
    for t in 0..bt { all_vals.push(b.load_f32(v_g[t])); }
    for t in 0..bt { all_vals.push(b.load_f32(v_u[t])); }
    let v_finals = subgroup_group64_reduce(&mut b, &all_vals, smem, groups_per_wg, group_local, lane, num_sgs, sg_id, sg_lid);

    let is_lane0 = b.op2(OP_IEQUAL, b.t_bool, lane, c0);
    b.if_then(is_lane0, |b| {
        b.if_then(valid_row, |b| {
            for t in 0..bt {
                let (bi, vfg, vfu) = (b_ids[t], v_finals[t], v_finals[bt + t]);
                b.if_then(b_valids[t], |b| {
                    let g = b.load_f32(vfg); let u = b.load_f32(vfu);
                    let act_g = b.spv_act(g, act_kind);
                    let out = b.op2(OP_FMUL, b.t_f32, act_g, u);
                    let obase = b.op2(OP_IMUL, b.t_u32, bi, out_dim);
                    let oidx = b.op2(OP_IADD, b.t_u32, obase, row);
                    b.buf_f32_store(0, oidx, out);
                });
            }
        });
    });
    b.finish()
}

/// 4. Universal Batched NeoX RoPE (Standard, Gemma 4 p-RoPE, Partial RoPE, Linear Scaling)
///    grid (num_heads, B, 1), local (256, 1, 1); pc: p0=num_heads, p1=head_dim, p2=neg_log2_theta, p3=rotary_pairs, p4=freq_dim, p5=inv_factor
pub fn emit_spv_rope() -> Vec<u32> {
    let mut b = SpvBuilder::new((256, 1, 1), &[(0, BufKind::F32), (5, BufKind::U32)], false);
    let head = b.builtin_x(b.v_wg_id);
    let b_idx = b.builtin_y(b.v_wg_id);
    let lid = b.builtin_x(b.v_lid);
    let c1 = b.cu32(1); let c2 = b.cu32(2); let c256 = b.cu32(256);
    let num_heads = b.pc_u32(0); let hd = b.pc_u32(1); let neg_log2_theta = b.pc_f32(2);
    let rotary_pairs = b.pc_u32(3); let freq_dim = b.pc_u32(4); let inv_factor = b.pc_f32(5);
    let mbase = b.op2(OP_SHIFT_LEFT_LOGICAL, b.t_u32, b_idx, c2);
    let mpos = b.op2(OP_IADD, b.t_u32, mbase, c1);
    let pos = b.buf_u32_load(5, mpos);
    let posf = b.utof(pos);
    let half = b.op2(OP_SHIFT_RIGHT_LOGICAL, b.t_u32, hd, c1);
    let fdf = b.utof(freq_dim);

    let b_nh = b.op2(OP_IMUL, b.t_u32, b_idx, num_heads);
    let ghead = b.op2(OP_IADD, b.t_u32, b_nh, head);
    let head_base = b.op2(OP_IMUL, b.t_u32, ghead, hd);

    let v_j = b.var_u32(lid);
    b.while_loop(
        |b| { let j = b.load_u32(v_j); b.op2(OP_ULESS_THAN, b.t_bool, j, rotary_pairs) },
        |b| {
            let j = b.load_u32(v_j);
            let idx0 = b.op2(OP_IADD, b.t_u32, head_base, j);
            let idx1 = b.op2(OP_IADD, b.t_u32, idx0, half);
            let j2 = b.op2(OP_SHIFT_LEFT_LOGICAL, b.t_u32, j, c1);
            let j2f = b.utof(j2);
            let ratio = b.op2(OP_FDIV, b.t_f32, j2f, fdf);
            let exp_arg = b.op2(OP_FMUL, b.t_f32, neg_log2_theta, ratio);
            let freq0 = b.glsl1(GLSL_EXP2, exp_arg);
            let freq = b.op2(OP_FMUL, b.t_f32, freq0, inv_factor);
            let angle = b.op2(OP_FMUL, b.t_f32, posf, freq);
            let s = b.glsl1(GLSL_SIN, angle); let c = b.glsl1(GLSL_COS, angle);
            let x0 = b.buf_f32_load(0, idx0); let x1 = b.buf_f32_load(0, idx1);
            let x0c = b.op2(OP_FMUL, b.t_f32, x0, c); let x1s = b.op2(OP_FMUL, b.t_f32, x1, s);
            let out0 = b.op2(OP_FSUB, b.t_f32, x0c, x1s);
            let x1c = b.op2(OP_FMUL, b.t_f32, x1, c);
            let out1 = b.glsl3(GLSL_FMA, x0, s, x1c);
            b.buf_f32_store(0, idx0, out0); b.buf_f32_store(0, idx1, out1);
            let jn = b.op2(OP_IADD, b.t_u32, j, c256);
            b.store(v_j, jn);
        },
    );
    b.finish()
}

/// 5. Batched Multi-Slot BF16-Packed KVCacheWritePaged (2x VRAM & bandwidth savings!):
///    grid (ceil((kv_dim/2)/128), B, 1); b0=k_pool(u32 bf16x2), b1=v_pool(u32 bf16x2), b2=k(f32), b3=v(f32), b4=bt(u32), b5=meta(u32)
///    pc: p0=block_size, p1=max_blocks, p2=kv_dim
pub fn emit_spv_kv_write() -> Vec<u32> {
    let mut b = SpvBuilder::new(
        (128, 1, 1),
        &[(0, BufKind::U32), (1, BufKind::U32), (2, BufKind::F32), (3, BufKind::F32), (4, BufKind::U32), (5, BufKind::U32)],
        false,
    );
    let gid = b.builtin_x(b.v_gid);
    let b_idx = b.builtin_y(b.v_wg_id);
    let c1 = b.cu32(1); let c2 = b.cu32(2); let c3 = b.cu32(3);
    let c16 = b.cu32(16); let c_rnd = b.cu32(0x7fff);
    let mbase = b.op2(OP_SHIFT_LEFT_LOGICAL, b.t_u32, b_idx, c2);
    let mpos = b.op2(OP_IADD, b.t_u32, mbase, c1);
    let mslot = b.op2(OP_IADD, b.t_u32, mbase, c3);
    let seq_pos = b.buf_u32_load(5, mpos);
    let slot_id = b.buf_u32_load(5, mslot);
    let blk_sz = b.pc_u32(0); let max_blks = b.pc_u32(1); let kv_dim = b.pc_u32(2);
    let half_kv = b.op2(OP_SHIFT_RIGHT_LOGICAL, b.t_u32, kv_dim, c1);

    let valid = b.op2(OP_ULESS_THAN, b.t_bool, gid, half_kv);
    b.if_then(valid, |b| {
        let log_blk = b.op2(OP_UDIV, b.t_u32, seq_pos, blk_sz);
        let blk_off = b.op2(OP_UMOD, b.t_u32, seq_pos, blk_sz);
        let bt_base = b.op2(OP_IMUL, b.t_u32, slot_id, max_blks);
        let bt_idx = b.op2(OP_IADD, b.t_u32, bt_base, log_blk);
        let phys_blk = b.buf_u32_load(4, bt_idx);
        let pbase = b.op2(OP_IMUL, b.t_u32, phys_blk, blk_sz);
        let slot = b.op2(OP_IADD, b.t_u32, pbase, blk_off);
        let slot_off = b.op2(OP_IMUL, b.t_u32, slot, half_kv);
        let dst_idx = b.op2(OP_IADD, b.t_u32, slot_off, gid);

        let src_base = b.op2(OP_IMUL, b.t_u32, b_idx, kv_dim);
        let elem0 = b.op2(OP_SHIFT_LEFT_LOGICAL, b.t_u32, gid, c1);
        let elem1 = b.op2(OP_IADD, b.t_u32, elem0, c1);
        let si0 = b.op2(OP_IADD, b.t_u32, src_base, elem0);
        let si1 = b.op2(OP_IADD, b.t_u32, src_base, elem1);

        let k0 = b.buf_f32_load(2, si0);
        let k1 = b.buf_f32_load(2, si1);
        let k0u = b.id(); push_inst(&mut b.body, OP_BITCAST, &[b.t_u32, k0u, k0]);
        let k1u = b.id(); push_inst(&mut b.body, OP_BITCAST, &[b.t_u32, k1u, k1]);
        let k0r = b.op2(OP_IADD, b.t_u32, k0u, c_rnd);
        let k1r = b.op2(OP_IADD, b.t_u32, k1u, c_rnd);
        let k0b = b.op2(OP_SHIFT_RIGHT_LOGICAL, b.t_u32, k0r, c16);
        let k1b = b.op2(OP_SHIFT_RIGHT_LOGICAL, b.t_u32, k1r, c16);
        let k1s = b.op2(OP_SHIFT_LEFT_LOGICAL, b.t_u32, k1b, c16);
        let kpack = b.op2(OP_BITWISE_OR, b.t_u32, k0b, k1s);
        b.buf_u32_store(0, dst_idx, kpack);

        let v0 = b.buf_f32_load(3, si0);
        let v1 = b.buf_f32_load(3, si1);
        let v0u = b.id(); push_inst(&mut b.body, OP_BITCAST, &[b.t_u32, v0u, v0]);
        let v1u = b.id(); push_inst(&mut b.body, OP_BITCAST, &[b.t_u32, v1u, v1]);
        let v0r = b.op2(OP_IADD, b.t_u32, v0u, c_rnd);
        let v1r = b.op2(OP_IADD, b.t_u32, v1u, c_rnd);
        let v0b = b.op2(OP_SHIFT_RIGHT_LOGICAL, b.t_u32, v0r, c16);
        let v1b = b.op2(OP_SHIFT_RIGHT_LOGICAL, b.t_u32, v1r, c16);
        let v1s = b.op2(OP_SHIFT_LEFT_LOGICAL, b.t_u32, v1b, c16);
        let vpack = b.op2(OP_BITWISE_OR, b.t_u32, v0b, v1s);
        b.buf_u32_store(1, dst_idx, vpack);
    });
    b.finish()
}

/// 6. Batched Multi-Slot BF16 PagedAttention GQA (supports ANY head_dim, sliding_window, logit_softcap!):
///    grid (num_heads, B, 1); pc: p0=block_size, p1=max_blocks, p2=num_heads, p3=n_kv_heads, p4=gqa_group, p5=scale(f32), p6=sliding_window, p7=logit_softcap(f32)
pub fn emit_spv_paged_attn(head_dim: u32) -> Vec<u32> {
    let mut b = SpvBuilder::new(
        (head_dim, 1, 1),
        &[(0, BufKind::F32), (1, BufKind::F32), (2, BufKind::U32), (3, BufKind::U32), (4, BufKind::U32), (5, BufKind::U32)],
        true,
    );
    let s_dot = b.add_wg_array_f32(64);
    let q_head = b.builtin_x(b.v_wg_id);
    let b_idx = b.builtin_y(b.v_wg_id);
    let d = b.builtin_x(b.v_lid);
    let nsubs = b.load_u32(b.v_num_sgs); let sg_id = b.load_u32(b.v_sg_id); let sg_lid = b.load_u32(b.v_sg_lid);

    let c0 = b.cu32(0); let c1 = b.cu32(1); let c2 = b.cu32(2); let c3 = b.cu32(3);
    let mbase = b.op2(OP_SHIFT_LEFT_LOGICAL, b.t_u32, b_idx, c2);
    let msl = b.op2(OP_IADD, b.t_u32, mbase, c2);
    let mslot = b.op2(OP_IADD, b.t_u32, mbase, c3);
    let seq_len = b.buf_u32_load(5, msl);
    let slot_id = b.buf_u32_load(5, mslot);

    let blk_sz = b.pc_u32(0); let max_blks = b.pc_u32(1); let num_heads = b.pc_u32(2);
    let n_kv_heads = b.pc_u32(3); let gqa_group = b.pc_u32(4); let scale = b.pc_f32(5);
    let sliding_win = b.pc_u32(6); let softcap = b.pc_f32(7);

    let c_hd = b.cu32(head_dim);
    let c0f = b.cf32(0.0); let c1f = b.cf32(1.0); let c_neg_inf = b.cf32(-1_000_000.0); let c_log2e = b.cf32(std::f32::consts::LOG2_E);

    let bt_base = b.op2(OP_IMUL, b.t_u32, slot_id, max_blks);
    let kv_head = b.op2(OP_UDIV, b.t_u32, q_head, gqa_group);
    let kv_dim = b.op2(OP_IMUL, b.t_u32, n_kv_heads, c_hd);
    let b_nh = b.op2(OP_IMUL, b.t_u32, b_idx, num_heads);
    let g_qhead = b.op2(OP_IADD, b.t_u32, b_nh, q_head);
    let q_base = b.op2(OP_IMUL, b.t_u32, g_qhead, c_hd);
    let q_idx = b.op2(OP_IADD, b.t_u32, q_base, d);
    let q_val = b.buf_f32_load(1, q_idx);
    let kv_head_mul = b.op2(OP_IMUL, b.t_u32, kv_head, c_hd);
    let kv_head_off = b.op2(OP_IADD, b.t_u32, kv_head_mul, d);

    let need_smem = b.op2(OP_ULESS_THAN, b.t_bool, c1, nsubs);
    let is_sg0 = b.op2(OP_IEQUAL, b.t_bool, sg_lid, c0);

    // Sliding window start: t_start = (sw != 0 && seq_len > sw) ? (seq_len - sw) : 0
    let has_sw = b.op2(OP_INOTEQUAL, b.t_bool, sliding_win, c0);
    let gt_sw = b.op2(OP_UGREATER_THAN, b.t_bool, seq_len, sliding_win);
    let sw_diff = b.op2(OP_ISUB, b.t_u32, seq_len, sliding_win);
    let t_cand = b.select(b.t_u32, gt_sw, sw_diff, c0);
    let t_start = b.select(b.t_u32, has_sw, t_cand, c0);

    let do_cap = b.op2(OP_FORD_GREATER_THAN, b.t_bool, softcap, c0f);
    let safe_cap = b.select(b.t_f32, do_cap, softcap, c1f);

    let v_acc = b.var_f32(c0f); let v_m = b.var_f32(c_neg_inf); let v_l = b.var_f32(c0f); let v_t = b.var_u32(t_start);

    b.while_loop(
        |b| { let t = b.load_u32(v_t); b.op2(OP_ULESS_THAN, b.t_bool, t, seq_len) },
        |b| {
            let t = b.load_u32(v_t);
            let log_blk = b.op2(OP_UDIV, b.t_u32, t, blk_sz);
            let blk_off = b.op2(OP_UMOD, b.t_u32, t, blk_sz);
            let bt_idx = b.op2(OP_IADD, b.t_u32, bt_base, log_blk);
            let phys_blk = b.buf_u32_load(4, bt_idx);
            let slot_base = b.op2(OP_IMUL, b.t_u32, phys_blk, blk_sz);
            let slot = b.op2(OP_IADD, b.t_u32, slot_base, blk_off);
            let slot_off = b.op2(OP_IMUL, b.t_u32, slot, kv_dim);
            let elem_idx = b.op2(OP_IADD, b.t_u32, slot_off, kv_head_off);

            let k_val = b.buf_bf16_load(2, elem_idx);
            let prod = b.op2(OP_FMUL, b.t_f32, q_val, k_val);
            let sg_dot = b.subgroup_fadd(prod);
            let v_dot = b.var_f32(sg_dot);

            b.if_then(need_smem, |b| {
                b.if_then(is_sg0, |b| { b.wg_f32_store(s_dot, sg_id, sg_dot); });
                b.barrier();
                let v_s = b.var_u32(c0); let v_tot = b.var_f32(c0f);
                b.while_loop(
                    |b| { let s = b.load_u32(v_s); b.op2(OP_ULESS_THAN, b.t_bool, s, nsubs) },
                    |b| {
                        let s = b.load_u32(v_s); let part = b.wg_f32_load(s_dot, s);
                        let cur = b.load_f32(v_tot); let nxt = b.op2(OP_FADD, b.t_f32, cur, part);
                        b.store(v_tot, nxt); let sn = b.op2(OP_IADD, b.t_u32, s, c1); b.store(v_s, sn);
                    },
                );
                let dt = b.load_f32(v_tot); b.store(v_dot, dt);
                b.barrier();
            });

            let dot = b.load_f32(v_dot);
            let raw_score = b.op2(OP_FMUL, b.t_f32, dot, scale);
            let capped = b.spv_softcap(raw_score, safe_cap);
            let score = b.select(b.t_f32, do_cap, capped, raw_score);
            let m_old = b.load_f32(v_m); let l_old = b.load_f32(v_l); let acc_old = b.load_f32(v_acc);
            let m_new = b.glsl2(GLSL_FMAX, m_old, score);
            let m_diff = b.op2(OP_FSUB, b.t_f32, m_old, m_new);
            let alpha_arg = b.op2(OP_FMUL, b.t_f32, m_diff, c_log2e);
            let alpha = b.glsl1(GLSL_EXP2, alpha_arg);
            let s_diff = b.op2(OP_FSUB, b.t_f32, score, m_new);
            let p_arg = b.op2(OP_FMUL, b.t_f32, s_diff, c_log2e);
            let p = b.glsl1(GLSL_EXP2, p_arg);
            let l_new = b.glsl3(GLSL_FMA, l_old, alpha, p);
            let v_val = b.buf_bf16_load(3, elem_idx);
            let acc_scaled = b.op2(OP_FMUL, b.t_f32, acc_old, alpha);
            let acc_new = b.glsl3(GLSL_FMA, p, v_val, acc_scaled);
            b.store(v_m, m_new); b.store(v_l, l_new); b.store(v_acc, acc_new);
            let tnext = b.op2(OP_IADD, b.t_u32, t, c1); b.store(v_t, tnext);
        },
    );
    let acc_final = b.load_f32(v_acc); let l_final = b.load_f32(v_l);
    let out_val = b.op2(OP_FDIV, b.t_f32, acc_final, l_final);
    b.buf_f32_store(0, q_idx, out_val);
    b.finish()
}

/// 7. Batched GatedAct (act=0: SiLU/SwiGLU, act=1: GeLU_tanh/GeGLU): grid (ceil(n/256), B, 1); pc: p0=n, p1=act_kind
pub fn emit_spv_gated_act() -> Vec<u32> {
    let mut b = SpvBuilder::new((256, 1, 1), &[(0, BufKind::F32), (1, BufKind::F32), (2, BufKind::F32)], false);
    let gid = b.builtin_x(b.v_gid); let b_idx = b.builtin_y(b.v_wg_id);
    let n = b.pc_u32(0); let act_kind = b.pc_u32(1);
    let valid = b.op2(OP_ULESS_THAN, b.t_bool, gid, n);
    b.if_then(valid, |b| {
        let base = b.op2(OP_IMUL, b.t_u32, b_idx, n);
        let idx = b.op2(OP_IADD, b.t_u32, base, gid);
        let g = b.buf_f32_load(1, idx); let u = b.buf_f32_load(2, idx);
        let act_g = b.spv_act(g, act_kind);
        let out = b.op2(OP_FMUL, b.t_f32, act_g, u);
        b.buf_f32_store(0, idx, out);
    });
    b.finish()
}

/// 7b. Batched Non-Gated ElemAct (act=0: SiLU, act=1: GeLU_tanh): grid (ceil(n/256), B, 1); pc: p0=n, p1=act_kind
pub fn emit_spv_elem_act() -> Vec<u32> {
    let mut b = SpvBuilder::new((256, 1, 1), &[(0, BufKind::F32)], false);
    let gid = b.builtin_x(b.v_gid); let b_idx = b.builtin_y(b.v_wg_id);
    let n = b.pc_u32(0); let act_kind = b.pc_u32(1);
    let valid = b.op2(OP_ULESS_THAN, b.t_bool, gid, n);
    b.if_then(valid, |b| {
        let base = b.op2(OP_IMUL, b.t_u32, b_idx, n);
        let idx = b.op2(OP_IADD, b.t_u32, base, gid);
        let x = b.buf_f32_load(0, idx);
        let y = b.spv_act(x, act_kind);
        b.buf_f32_store(0, idx, y);
    });
    b.finish()
}

/// 7c. Batched PosEmbedAdd (learned pos_weight[pos] + optional type_weight[0]):
///     b0=inout(f32), b1=pos_weight(u32 bf16), b2=type_weight(u32 bf16), b5=meta(u32); pc: p0=dim, p1=has_type
pub fn emit_spv_pos_embed_add() -> Vec<u32> {
    let mut b = SpvBuilder::new(
        (256, 1, 1),
        &[(0, BufKind::F32), (1, BufKind::U32), (2, BufKind::U32), (5, BufKind::U32)],
        false,
    );
    let gid = b.builtin_x(b.v_gid);
    let b_idx = b.builtin_y(b.v_wg_id);
    let dim = b.pc_u32(0);
    let has_type = b.pc_u32(1);
    let c0 = b.cu32(0); let c1 = b.cu32(1); let c2 = b.cu32(2);
    let valid = b.op2(OP_ULESS_THAN, b.t_bool, gid, dim);
    b.if_then(valid, |b| {
        let mbase = b.op2(OP_SHIFT_LEFT_LOGICAL, b.t_u32, b_idx, c2);
        let mpos = b.op2(OP_IADD, b.t_u32, mbase, c1);
        let pos = b.buf_u32_load(5, mpos);
        let pbase = b.op2(OP_IMUL, b.t_u32, pos, dim);
        let pidx = b.op2(OP_IADD, b.t_u32, pbase, gid);
        let pv = b.buf_bf16_load(1, pidx);
        let v_add = b.var_f32(pv);
        let do_type = b.op2(OP_INOTEQUAL, b.t_bool, has_type, c0);
        b.if_then(do_type, |b| {
            let tv = b.buf_bf16_load(2, gid);
            let cur = b.load_f32(v_add);
            let sum = b.op2(OP_FADD, b.t_f32, cur, tv);
            b.store(v_add, sum);
        });
        let obase = b.op2(OP_IMUL, b.t_u32, b_idx, dim);
        let oidx = b.op2(OP_IADD, b.t_u32, obase, gid);
        let cur_x = b.buf_f32_load(0, oidx);
        let add_v = b.load_f32(v_add);
        let res = b.op2(OP_FADD, b.t_f32, cur_x, add_v);
        b.buf_f32_store(0, oidx, res);
    });
    b.finish()
}

/// 7d. Batched LayerNorm (mean + var + BF16 weight + optional BF16 bias):
///     b0=out(f32), b1=in(f32), b2=w(u32 bf16), b3=bias(u32 bf16); pc: p0=n, p1=eps, p2=src_row_off, p3=has_bias
pub fn emit_spv_layernorm() -> Vec<u32> {
    let mut b = SpvBuilder::new(
        (256, 1, 1),
        &[(0, BufKind::F32), (1, BufKind::F32), (2, BufKind::U32), (3, BufKind::U32)],
        true,
    );
    let smem = b.add_wg_array_f32(32);
    let b_out = b.builtin_x(b.v_wg_id);
    let lid = b.builtin_x(b.v_lid);
    let num_sgs = b.load_u32(b.v_num_sgs);
    let sg_id = b.load_u32(b.v_sg_id);
    let sg_lid = b.load_u32(b.v_sg_lid);
    let n = b.pc_u32(0);
    let eps = b.pc_f32(1);
    let src_off = b.pc_u32(2);
    let has_bias = b.pc_u32(3);
    let b_in = b.op2(OP_IADD, b.t_u32, b_out, src_off);
    let in_base = b.op2(OP_IMUL, b.t_u32, b_in, n);
    let out_base = b.op2(OP_IMUL, b.t_u32, b_out, n);
    let c0 = b.cu32(0); let c1 = b.cu32(1); let c0f = b.cf32(0.0); let c1f = b.cf32(1.0); let c256 = b.cu32(256);

    // Pass 1: mean
    let v_acc = b.var_f32(c0f);
    let v_i = b.var_u32(lid);
    b.while_loop(
        |b| { let i = b.load_u32(v_i); b.op2(OP_ULESS_THAN, b.t_bool, i, n) },
        |b| {
            let i = b.load_u32(v_i);
            let xi = b.op2(OP_IADD, b.t_u32, in_base, i);
            let x = b.buf_f32_load(1, xi);
            let acc = b.load_f32(v_acc);
            let nxt = b.op2(OP_FADD, b.t_f32, acc, x);
            b.store(v_acc, nxt);
            let inext = b.op2(OP_IADD, b.t_u32, i, c256);
            b.store(v_i, inext);
        },
    );
    let acc_val1 = b.load_f32(v_acc);
    let sg_sum = b.subgroup_fadd(acc_val1);
    let is_sg0 = b.op2(OP_IEQUAL, b.t_bool, sg_lid, c0);
    b.if_then(is_sg0, |b| { b.wg_f32_store(smem, sg_id, sg_sum); });
    b.barrier();

    let v_tot = b.var_f32(c0f);
    let v_s = b.var_u32(c0);
    b.while_loop(
        |b| { let s = b.load_u32(v_s); b.op2(OP_ULESS_THAN, b.t_bool, s, num_sgs) },
        |b| {
            let s = b.load_u32(v_s);
            let part = b.wg_f32_load(smem, s);
            let cur = b.load_f32(v_tot);
            let nxt = b.op2(OP_FADD, b.t_f32, cur, part);
            b.store(v_tot, nxt);
            let sn = b.op2(OP_IADD, b.t_u32, s, c1);
            b.store(v_s, sn);
        },
    );
    let nf = b.utof(n);
    let tot_sum = b.load_f32(v_tot);
    let mean = b.op2(OP_FDIV, b.t_f32, tot_sum, nf);
    b.barrier();

    // Pass 2: variance
    b.store(v_acc, c0f);
    b.store(v_i, lid);
    b.while_loop(
        |b| { let i = b.load_u32(v_i); b.op2(OP_ULESS_THAN, b.t_bool, i, n) },
        |b| {
            let i = b.load_u32(v_i);
            let xi = b.op2(OP_IADD, b.t_u32, in_base, i);
            let x = b.buf_f32_load(1, xi);
            let diff = b.op2(OP_FSUB, b.t_f32, x, mean);
            let acc = b.load_f32(v_acc);
            let nxt = b.glsl3(GLSL_FMA, diff, diff, acc);
            b.store(v_acc, nxt);
            let inext = b.op2(OP_IADD, b.t_u32, i, c256);
            b.store(v_i, inext);
        },
    );
    let acc_val2 = b.load_f32(v_acc);
    let sg_var = b.subgroup_fadd(acc_val2);
    b.if_then(is_sg0, |b| { b.wg_f32_store(smem, sg_id, sg_var); });
    b.barrier();

    b.store(v_tot, c0f);
    b.store(v_s, c0);
    b.while_loop(
        |b| { let s = b.load_u32(v_s); b.op2(OP_ULESS_THAN, b.t_bool, s, num_sgs) },
        |b| {
            let s = b.load_u32(v_s);
            let part = b.wg_f32_load(smem, s);
            let cur = b.load_f32(v_tot);
            let nxt = b.op2(OP_FADD, b.t_f32, cur, part);
            b.store(v_tot, nxt);
            let sn = b.op2(OP_IADD, b.t_u32, s, c1);
            b.store(v_s, sn);
        },
    );
    let tot_var = b.load_f32(v_tot);
    let var = b.op2(OP_FDIV, b.t_f32, tot_var, nf);
    let var_eps = b.op2(OP_FADD, b.t_f32, var, eps);
    let std = b.glsl1(GLSL_SQRT, var_eps);
    let inv_std = b.op2(OP_FDIV, b.t_f32, c1f, std);
    let do_bias = b.op2(OP_INOTEQUAL, b.t_bool, has_bias, c0);

    // Pass 3: normalize + weight + optional bias
    b.store(v_i, lid);
    b.while_loop(
        |b| { let i = b.load_u32(v_i); b.op2(OP_ULESS_THAN, b.t_bool, i, n) },
        |b| {
            let i = b.load_u32(v_i);
            let xi = b.op2(OP_IADD, b.t_u32, in_base, i);
            let x = b.buf_f32_load(1, xi);
            let diff = b.op2(OP_FSUB, b.t_f32, x, mean);
            let norm = b.op2(OP_FMUL, b.t_f32, diff, inv_std);
            let w = b.buf_bf16_load(2, i);
            let scaled = b.op2(OP_FMUL, b.t_f32, norm, w);
            let v_y = b.var_f32(scaled);
            b.if_then(do_bias, |b| {
                let bv = b.buf_bf16_load(3, i);
                let cur = b.load_f32(v_y);
                let sum = b.op2(OP_FADD, b.t_f32, cur, bv);
                b.store(v_y, sum);
            });
            let y = b.load_f32(v_y);
            let oi = b.op2(OP_IADD, b.t_u32, out_base, i);
            b.buf_f32_store(0, oi, y);
            let inext = b.op2(OP_IADD, b.t_u32, i, c256);
            b.store(v_i, inext);
        },
    );
    b.finish()
}

/// 8. Batched ResidualAdd (inout = alpha*inout + beta*addend): grid (ceil(n/256), B, 1); pc: p0=n, p1=alpha, p2=beta
pub fn emit_spv_residual_add() -> Vec<u32> {
    let mut b = SpvBuilder::new((256, 1, 1), &[(0, BufKind::F32), (1, BufKind::F32)], false);
    let gid = b.builtin_x(b.v_gid); let b_idx = b.builtin_y(b.v_wg_id);
    let n = b.pc_u32(0); let alpha = b.pc_f32(1); let beta = b.pc_f32(2);
    let valid = b.op2(OP_ULESS_THAN, b.t_bool, gid, n);
    b.if_then(valid, |b| {
        let base = b.op2(OP_IMUL, b.t_u32, b_idx, n);
        let idx = b.op2(OP_IADD, b.t_u32, base, gid);
        let a = b.buf_f32_load(0, idx); let bv = b.buf_f32_load(1, idx);
        let sa = b.op2(OP_FMUL, b.t_f32, a, alpha);
        let s = b.glsl3(GLSL_FMA, bv, beta, sa);
        b.buf_f32_store(0, idx, s);
    });
    b.finish()
}

/// 8b. Batched ElemScale: inout *= scale * (bf16(w[i]) if has_w != 0 else 1), grid (ceil(n/256), B, 1); pc: p0=n, p1=scale, p2=has_w
pub fn emit_spv_elem_scale() -> Vec<u32> {
    let mut b = SpvBuilder::new((256, 1, 1), &[(0, BufKind::F32), (1, BufKind::U32)], false);
    let gid = b.builtin_x(b.v_gid); let b_idx = b.builtin_y(b.v_wg_id);
    let n = b.pc_u32(0); let scale = b.pc_f32(1); let has_w = b.pc_u32(2);
    let c0 = b.cu32(0);
    let valid = b.op2(OP_ULESS_THAN, b.t_bool, gid, n);
    b.if_then(valid, |b| {
        let base = b.op2(OP_IMUL, b.t_u32, b_idx, n);
        let idx = b.op2(OP_IADD, b.t_u32, base, gid);
        let x = b.buf_f32_load(0, idx);
        let xs = b.op2(OP_FMUL, b.t_f32, x, scale);
        let v_y = b.var_f32(xs);
        let do_w = b.op2(OP_INOTEQUAL, b.t_bool, has_w, c0);
        b.if_then(do_w, |b| {
            let w = b.buf_bf16_load(1, gid);
            let cur = b.load_f32(v_y);
            let wy = b.op2(OP_FMUL, b.t_f32, cur, w);
            b.store(v_y, wy);
        });
        let res = b.load_f32(v_y);
        b.buf_f32_store(0, idx, res);
    });
    b.finish()
}

/// 8c. Batched CopySlice: out[b*size + i] = src[b*src_stride + src_off + i], grid (ceil(size/256), B, 1)
pub fn emit_spv_copy_slice() -> Vec<u32> {
    let mut b = SpvBuilder::new((256, 1, 1), &[(0, BufKind::F32), (1, BufKind::F32)], false);
    let gid = b.builtin_x(b.v_gid); let b_idx = b.builtin_y(b.v_wg_id);
    let size = b.pc_u32(0); let src_stride = b.pc_u32(1); let src_off = b.pc_u32(2);
    let valid = b.op2(OP_ULESS_THAN, b.t_bool, gid, size);
    b.if_then(valid, |b| {
        let sbase = b.op2(OP_IMUL, b.t_u32, b_idx, src_stride);
        let soff = b.op2(OP_IADD, b.t_u32, sbase, src_off);
        let sidx = b.op2(OP_IADD, b.t_u32, soff, gid);
        let val = b.buf_f32_load(1, sidx);
        let obase = b.op2(OP_IMUL, b.t_u32, b_idx, size);
        let oidx = b.op2(OP_IADD, b.t_u32, obase, gid);
        b.buf_f32_store(0, oidx, val);
    });
    b.finish()
}

/// 8d. Batched LogitSoftcap: x = cap * tanh(x / cap), grid (ceil(n/256), B, 1); pc: p0=n, p1=cap
pub fn emit_spv_logit_softcap() -> Vec<u32> {
    let mut b = SpvBuilder::new((256, 1, 1), &[(0, BufKind::F32)], false);
    let gid = b.builtin_x(b.v_gid); let b_idx = b.builtin_y(b.v_wg_id);
    let n = b.pc_u32(0); let cap = b.pc_f32(1);
    let valid = b.op2(OP_ULESS_THAN, b.t_bool, gid, n);
    b.if_then(valid, |b| {
        let base = b.op2(OP_IMUL, b.t_u32, b_idx, n);
        let idx = b.op2(OP_IADD, b.t_u32, base, gid);
        let x = b.buf_f32_load(0, idx);
        let y = b.spv_softcap(x, cap);
        b.buf_f32_store(0, idx, y);
    });
    b.finish()
}

/// 8e. Batched MoE Softmax + TopK Router (up to 256 experts): grid (B, 1, 1), local (256, 1, 1)
///     b0=topk_ids(u32), b1=topk_w(f32), b2=scores(f32), b3=per_expert_scale(u32 bf16)
///     pc: p0=num_experts, p1=top_k, p2=norm_topk, p3=has_exp_scale
pub fn emit_spv_moe_router() -> Vec<u32> {
    let mut b = SpvBuilder::new(
        (256, 1, 1),
        &[(0, BufKind::U32), (1, BufKind::F32), (2, BufKind::F32), (3, BufKind::U32)],
        false,
    );
    let s_prob = b.add_wg_array_f32(256);
    let b_idx = b.builtin_x(b.v_wg_id); let lid = b.builtin_x(b.v_lid);
    let num_exp = b.pc_u32(0); let top_k = b.pc_u32(1); let norm_topk = b.pc_u32(2); let has_es = b.pc_u32(3);
    let c0 = b.cu32(0); let c1 = b.cu32(1); let c0f = b.cf32(0.0); let c1f = b.cf32(1.0);
    let c_neg1 = b.cf32(-1.0); let c_neg_inf = b.cf32(-1_000_000.0); let c_log2e = b.cf32(std::f32::consts::LOG2_E);

    let sbase = b.op2(OP_IMUL, b.t_u32, b_idx, num_exp);
    let v_val = b.var_f32(c_neg_inf);
    let in_e = b.op2(OP_ULESS_THAN, b.t_bool, lid, num_exp);
    b.if_then(in_e, |b| {
        let si = b.op2(OP_IADD, b.t_u32, sbase, lid);
        let sv = b.buf_f32_load(2, si);
        b.store(v_val, sv);
    });
    let sv0 = b.load_f32(v_val);
    b.wg_f32_store(s_prob, lid, sv0);
    b.barrier();

    let is_0 = b.op2(OP_IEQUAL, b.t_bool, lid, c0);
    b.if_then(is_0, |b| {
        let v_mx = b.var_f32(c_neg_inf);
        let v_i = b.var_u32(c0);
        b.while_loop(|b| { let i = b.load_u32(v_i); b.op2(OP_ULESS_THAN, b.t_bool, i, num_exp) }, |b| {
            let i = b.load_u32(v_i); let v = b.wg_f32_load(s_prob, i); let mx = b.load_f32(v_mx);
            let nmx = b.glsl2(GLSL_FMAX, mx, v); b.store(v_mx, nmx);
            let inext = b.op2(OP_IADD, b.t_u32, i, c1); b.store(v_i, inext);
        });
        let mx = b.load_f32(v_mx);
        let v_sum = b.var_f32(c0f);
        b.store(v_i, c0);
        b.while_loop(|b| { let i = b.load_u32(v_i); b.op2(OP_ULESS_THAN, b.t_bool, i, num_exp) }, |b| {
            let i = b.load_u32(v_i); let v = b.wg_f32_load(s_prob, i);
            let d = b.op2(OP_FSUB, b.t_f32, v, mx); let arg = b.op2(OP_FMUL, b.t_f32, d, c_log2e);
            let e = b.glsl1(GLSL_EXP2, arg); b.wg_f32_store(s_prob, i, e);
            let cur = b.load_f32(v_sum); let nxt = b.op2(OP_FADD, b.t_f32, cur, e); b.store(v_sum, nxt);
            let inext = b.op2(OP_IADD, b.t_u32, i, c1); b.store(v_i, inext);
        });
        let sum = b.load_f32(v_sum);
        let inv_sum = b.op2(OP_FDIV, b.t_f32, c1f, sum);
        b.store(v_i, c0);
        b.while_loop(|b| { let i = b.load_u32(v_i); b.op2(OP_ULESS_THAN, b.t_bool, i, num_exp) }, |b| {
            let i = b.load_u32(v_i); let v = b.wg_f32_load(s_prob, i);
            let p = b.op2(OP_FMUL, b.t_f32, v, inv_sum); b.wg_f32_store(s_prob, i, p);
            let inext = b.op2(OP_IADD, b.t_u32, i, c1); b.store(v_i, inext);
        });

        let obase = b.op2(OP_IMUL, b.t_u32, b_idx, top_k);
        let v_ksum = b.var_f32(c0f);
        let v_k = b.var_u32(c0);
        b.while_loop(|b| { let k = b.load_u32(v_k); b.op2(OP_ULESS_THAN, b.t_bool, k, top_k) }, |b| {
            let k = b.load_u32(v_k);
            let v_bv = b.var_f32(c_neg1); let v_bi = b.var_u32(c0);
            b.store(v_i, c0);
            b.while_loop(|b| { let i = b.load_u32(v_i); b.op2(OP_ULESS_THAN, b.t_bool, i, num_exp) }, |b| {
                let i = b.load_u32(v_i); let v = b.wg_f32_load(s_prob, i);
                let bv = b.load_f32(v_bv); let bi = b.load_u32(v_bi);
                let better = b.op2(OP_FORD_GREATER_THAN, b.t_bool, v, bv);
                let nbv = b.select(b.t_f32, better, v, bv); let nbi = b.select(b.t_u32, better, i, bi);
                b.store(v_bv, nbv); b.store(v_bi, nbi);
                let inext = b.op2(OP_IADD, b.t_u32, i, c1); b.store(v_i, inext);
            });
            let bv = b.load_f32(v_bv); let bi = b.load_u32(v_bi);
            b.wg_f32_store(s_prob, bi, c_neg1);
            let oi = b.op2(OP_IADD, b.t_u32, obase, k);
            b.buf_u32_store(0, oi, bi); b.buf_f32_store(1, oi, bv);
            let cur = b.load_f32(v_ksum); let nxt = b.op2(OP_FADD, b.t_f32, cur, bv); b.store(v_ksum, nxt);
            let kn = b.op2(OP_IADD, b.t_u32, k, c1); b.store(v_k, kn);
        });

        let ksum = b.load_f32(v_ksum);
        let inv_ksum = b.op2(OP_FDIV, b.t_f32, c1f, ksum);
        let do_norm = b.op2(OP_INOTEQUAL, b.t_bool, norm_topk, c0);
        let do_es = b.op2(OP_INOTEQUAL, b.t_bool, has_es, c0);
        b.store(v_k, c0);
        b.while_loop(|b| { let k = b.load_u32(v_k); b.op2(OP_ULESS_THAN, b.t_bool, k, top_k) }, |b| {
            let k = b.load_u32(v_k);
            let oi = b.op2(OP_IADD, b.t_u32, obase, k);
            let w0 = b.buf_f32_load(1, oi);
            let v_w = b.var_f32(w0);
            b.if_then(do_norm, |b| {
                let cw = b.load_f32(v_w); let nw = b.op2(OP_FMUL, b.t_f32, cw, inv_ksum); b.store(v_w, nw);
            });
            b.if_then(do_es, |b| {
                let ei = b.buf_u32_load(0, oi);
                let es = b.buf_bf16_load(3, ei);
                let cw = b.load_f32(v_w); let nw = b.op2(OP_FMUL, b.t_f32, cw, es); b.store(v_w, nw);
            });
            let fw = b.load_f32(v_w); b.buf_f32_store(1, oi, fw);
            let kn = b.op2(OP_IADD, b.t_u32, k, c1); b.store(v_k, kn);
        });
    });
    b.finish()
}

/// 8f. Batched MoE Gate+Up+Act (Q4_G32): grid (ceil(M/2), top_k, B), local (128, 1, 1) (2 groups x 64)
///     b0=act_out(f32), b1=x(v4f32), b2=gu_qs(u32), b3=gu_sc(f32), b4=topk_ids(u32); pc: p0=M, p1=H, p2=top_k, p3=act_kind
pub fn emit_spv_moe_gate_up_act_q4() -> Vec<u32> {
    let groups_per_wg = 2u32; let tpr = 64u32;
    let mut b = SpvBuilder::new(
        (groups_per_wg * tpr, 1, 1),
        &[(0, BufKind::F32), (1, BufKind::V4F32), (2, BufKind::U32), (3, BufKind::F32), (4, BufKind::U32)],
        true,
    );
    let smem = b.add_wg_array_f32(groups_per_wg * 2 * 8);
    let lid = b.builtin_x(b.v_lid);
    let wg_x = b.builtin_x(b.v_wg_id); let j_slot = b.builtin_y(b.v_wg_id); let b_idx = b.builtin_z(b.v_wg_id);
    let num_sgs = b.load_u32(b.v_num_sgs); let sg_id = b.load_u32(b.v_sg_id); let sg_lid = b.load_u32(b.v_sg_lid);
    let m_dim = b.pc_u32(0); let h_dim = b.pc_u32(1); let top_k = b.pc_u32(2); let act_kind = b.pc_u32(3);
    let c0 = b.cu32(0); let c1 = b.cu32(1); let c2 = b.cu32(2); let c3 = b.cu32(3); let c5 = b.cu32(5);
    let c_tpr = b.cu32(tpr); let c_gpw = b.cu32(groups_per_wg); let c0f = b.cf32(0.0); let c_neg8 = b.cf32(-8.0);

    let group_local = b.op2(OP_UDIV, b.t_u32, lid, c_tpr);
    let lane = b.op2(OP_UMOD, b.t_u32, lid, c_tpr);
    let wg_r = b.op2(OP_IMUL, b.t_u32, wg_x, c_gpw);
    let row = b.op2(OP_IADD, b.t_u32, wg_r, group_local);
    let valid_row = b.op2(OP_ULESS_THAN, b.t_bool, row, m_dim);

    let btk = b.op2(OP_IMUL, b.t_u32, b_idx, top_k);
    let slot = b.op2(OP_IADD, b.t_u32, btk, j_slot);
    let exp_id = b.buf_u32_load(4, slot);
    let m2 = b.op2(OP_SHIFT_LEFT_LOGICAL, b.t_u32, m_dim, c1);
    let e_m2 = b.op2(OP_IMUL, b.t_u32, exp_id, m2);
    let g_row = b.op2(OP_IADD, b.t_u32, e_m2, row);
    let u_row = b.op2(OP_IADD, b.t_u32, g_row, m_dim);

    let in_u32 = b.op2(OP_SHIFT_RIGHT_LOGICAL, b.t_u32, h_dim, c3);
    let in_v4 = b.op2(OP_SHIFT_RIGHT_LOGICAL, b.t_u32, h_dim, c2);
    let num_grps = b.op2(OP_SHIFT_RIGHT_LOGICAL, b.t_u32, h_dim, c5);
    let g_qb = b.op2(OP_IMUL, b.t_u32, g_row, in_u32); let u_qb = b.op2(OP_IMUL, b.t_u32, u_row, in_u32);
    let g_sb = b.op2(OP_IMUL, b.t_u32, g_row, num_grps); let u_sb = b.op2(OP_IMUL, b.t_u32, u_row, num_grps);
    let x_base = b.op2(OP_IMUL, b.t_u32, b_idx, in_v4);

    let v_g = b.var_f32(c0f); let v_u = b.var_f32(c0f); let v_j = b.var_u32(lane);
    b.if_then(valid_row, |b| {
        b.while_loop(|b| { let j = b.load_u32(v_j); b.op2(OP_ULESS_THAN, b.t_bool, j, in_u32) }, |b| {
            let j = b.load_u32(v_j);
            let g = b.op2(OP_SHIFT_RIGHT_LOGICAL, b.t_u32, j, c2);
            let xo0 = b.op2(OP_SHIFT_LEFT_LOGICAL, b.t_u32, j, c1);
            let xo1 = b.op2(OP_IADD, b.t_u32, xo0, c1);
            let xi0 = b.op2(OP_IADD, b.t_u32, x_base, xo0); let xi1 = b.op2(OP_IADD, b.t_u32, x_base, xo1);
            let xa = b.buf_v4f32_load(1, xi0); let xb = b.buf_v4f32_load(1, xi1);
            let xv = [xa[0], xa[1], xa[2], xa[3], xb[0], xb[1], xb[2], xb[3]];

            let gqi = b.op2(OP_IADD, b.t_u32, g_qb, j); let gsi = b.op2(OP_IADD, b.t_u32, g_sb, g);
            let gw = b.buf_u32_load(2, gqi); let gs = b.buf_f32_load(3, gsi);
            let gn8 = b.op2(OP_FMUL, b.t_f32, gs, c_neg8);
            let wgv = b.unpack_q4_8(gw, gs, gn8);
            let mut ag = b.load_f32(v_g);
            for k in 0..8 { ag = b.glsl3(GLSL_FMA, wgv[k], xv[k], ag); }
            b.store(v_g, ag);

            let uqi = b.op2(OP_IADD, b.t_u32, u_qb, j); let usi = b.op2(OP_IADD, b.t_u32, u_sb, g);
            let uw = b.buf_u32_load(2, uqi); let us = b.buf_f32_load(3, usi);
            let un8 = b.op2(OP_FMUL, b.t_f32, us, c_neg8);
            let wuv = b.unpack_q4_8(uw, us, un8);
            let mut au = b.load_f32(v_u);
            for k in 0..8 { au = b.glsl3(GLSL_FMA, wuv[k], xv[k], au); }
            b.store(v_u, au);

            let jn = b.op2(OP_IADD, b.t_u32, j, c_tpr); b.store(v_j, jn);
        });
    });
    let vg_val = b.load_f32(v_g); let vu_val = b.load_f32(v_u);
    let v_finals = subgroup_group64_reduce(&mut b, &[vg_val, vu_val], smem, groups_per_wg, group_local, lane, num_sgs, sg_id, sg_lid);
    let is_lane0 = b.op2(OP_IEQUAL, b.t_bool, lane, c0);
    b.if_then(is_lane0, |b| {
        b.if_then(valid_row, |b| {
            let gf = b.load_f32(v_finals[0]); let uf = b.load_f32(v_finals[1]);
            let ag = b.spv_act(gf, act_kind);
            let out = b.op2(OP_FMUL, b.t_f32, ag, uf);
            let obase = b.op2(OP_IMUL, b.t_u32, slot, m_dim);
            let oidx = b.op2(OP_IADD, b.t_u32, obase, row);
            b.buf_f32_store(0, oidx, out);
        });
    });
    b.finish()
}

/// 8g. Batched MoE Down + Weighted Reduce (Q4_G32): grid (ceil(H/2), B, 1), local (128, 1, 1)
///     b0=out(f32), b1=act(v4f32), b2=d_qs(u32), b3=d_sc(f32), b4=topk_ids(u32), b5=topk_w(f32); pc: p0=H, p1=M, p2=top_k
pub fn emit_spv_moe_down_reduce_q4() -> Vec<u32> {
    let groups_per_wg = 2u32; let tpr = 64u32;
    let mut b = SpvBuilder::new(
        (groups_per_wg * tpr, 1, 1),
        &[(0, BufKind::F32), (1, BufKind::V4F32), (2, BufKind::U32), (3, BufKind::F32), (4, BufKind::U32), (5, BufKind::F32)],
        true,
    );
    let smem = b.add_wg_array_f32(groups_per_wg * 8);
    let lid = b.builtin_x(b.v_lid); let wg_x = b.builtin_x(b.v_wg_id); let b_idx = b.builtin_y(b.v_wg_id);
    let num_sgs = b.load_u32(b.v_num_sgs); let sg_id = b.load_u32(b.v_sg_id); let sg_lid = b.load_u32(b.v_sg_lid);
    let h_dim = b.pc_u32(0); let m_dim = b.pc_u32(1); let top_k = b.pc_u32(2);
    let c0 = b.cu32(0); let c1 = b.cu32(1); let c2 = b.cu32(2); let c3 = b.cu32(3); let c5 = b.cu32(5);
    let c_tpr = b.cu32(tpr); let c_gpw = b.cu32(groups_per_wg); let c0f = b.cf32(0.0); let c_neg8 = b.cf32(-8.0);

    let group_local = b.op2(OP_UDIV, b.t_u32, lid, c_tpr);
    let lane = b.op2(OP_UMOD, b.t_u32, lid, c_tpr);
    let wg_r = b.op2(OP_IMUL, b.t_u32, wg_x, c_gpw);
    let row = b.op2(OP_IADD, b.t_u32, wg_r, group_local);
    let valid_row = b.op2(OP_ULESS_THAN, b.t_bool, row, h_dim);

    let in_u32 = b.op2(OP_SHIFT_RIGHT_LOGICAL, b.t_u32, m_dim, c3);
    let in_v4 = b.op2(OP_SHIFT_RIGHT_LOGICAL, b.t_u32, m_dim, c2);
    let num_grps = b.op2(OP_SHIFT_RIGHT_LOGICAL, b.t_u32, m_dim, c5);
    let btk = b.op2(OP_IMUL, b.t_u32, b_idx, top_k);

    let v_tot = b.var_f32(c0f); let v_k = b.var_u32(c0);
    b.if_then(valid_row, |b| {
        b.while_loop(|b| { let k = b.load_u32(v_k); b.op2(OP_ULESS_THAN, b.t_bool, k, top_k) }, |b| {
            let k = b.load_u32(v_k);
            let slot = b.op2(OP_IADD, b.t_u32, btk, k);
            let exp_id = b.buf_u32_load(4, slot);
            let exp_w = b.buf_f32_load(5, slot);
            let eh = b.op2(OP_IMUL, b.t_u32, exp_id, h_dim);
            let drow = b.op2(OP_IADD, b.t_u32, eh, row);
            let qb = b.op2(OP_IMUL, b.t_u32, drow, in_u32);
            let sb = b.op2(OP_IMUL, b.t_u32, drow, num_grps);
            let x_base = b.op2(OP_IMUL, b.t_u32, slot, in_v4);
            let v_acc = b.var_f32(c0f); let v_j = b.var_u32(lane);
            b.while_loop(|b| { let j = b.load_u32(v_j); b.op2(OP_ULESS_THAN, b.t_bool, j, in_u32) }, |b| {
                let j = b.load_u32(v_j);
                let g = b.op2(OP_SHIFT_RIGHT_LOGICAL, b.t_u32, j, c2);
                let qi = b.op2(OP_IADD, b.t_u32, qb, j); let si = b.op2(OP_IADD, b.t_u32, sb, g);
                let w = b.buf_u32_load(2, qi); let s = b.buf_f32_load(3, si);
                let n8 = b.op2(OP_FMUL, b.t_f32, s, c_neg8);
                let wv = b.unpack_q4_8(w, s, n8);
                let xo0 = b.op2(OP_SHIFT_LEFT_LOGICAL, b.t_u32, j, c1);
                let xo1 = b.op2(OP_IADD, b.t_u32, xo0, c1);
                let xi0 = b.op2(OP_IADD, b.t_u32, x_base, xo0); let xi1 = b.op2(OP_IADD, b.t_u32, x_base, xo1);
                let xa = b.buf_v4f32_load(1, xi0); let xb = b.buf_v4f32_load(1, xi1);
                let xv = [xa[0], xa[1], xa[2], xa[3], xb[0], xb[1], xb[2], xb[3]];
                let mut acc = b.load_f32(v_acc);
                for ii in 0..8 { acc = b.glsl3(GLSL_FMA, wv[ii], xv[ii], acc); }
                b.store(v_acc, acc);
                let jn = b.op2(OP_IADD, b.t_u32, j, c_tpr); b.store(v_j, jn);
            });
            let acc = b.load_f32(v_acc);
            let cur = b.load_f32(v_tot);
            let nxt = b.glsl3(GLSL_FMA, acc, exp_w, cur);
            b.store(v_tot, nxt);
            let kn = b.op2(OP_IADD, b.t_u32, k, c1); b.store(v_k, kn);
        });
    });
    let tot_val = b.load_f32(v_tot);
    let v_finals = subgroup_group64_reduce(&mut b, &[tot_val], smem, groups_per_wg, group_local, lane, num_sgs, sg_id, sg_lid);
    let is_lane0 = b.op2(OP_IEQUAL, b.t_bool, lane, c0);
    b.if_then(is_lane0, |b| {
        b.if_then(valid_row, |b| {
            let res = b.load_f32(v_finals[0]);
            let obase = b.op2(OP_IMUL, b.t_u32, b_idx, h_dim);
            let oidx = b.op2(OP_IADD, b.t_u32, obase, row);
            b.buf_f32_store(0, oidx, res);
        });
    });
    b.finish()
}

/// 8h. Batched MoE Gate+Up+Act (BF16) & Down+Reduce (BF16)
pub fn emit_spv_moe_gate_up_act_bf16() -> Vec<u32> {
    let groups_per_wg = 2u32; let tpr = 64u32;
    let mut b = SpvBuilder::new(
        (groups_per_wg * tpr, 1, 1),
        &[(0, BufKind::F32), (1, BufKind::F32), (2, BufKind::U32), (4, BufKind::U32)],
        true,
    );
    let smem = b.add_wg_array_f32(groups_per_wg * 2 * 8);
    let lid = b.builtin_x(b.v_lid);
    let wg_x = b.builtin_x(b.v_wg_id); let j_slot = b.builtin_y(b.v_wg_id); let b_idx = b.builtin_z(b.v_wg_id);
    let num_sgs = b.load_u32(b.v_num_sgs); let sg_id = b.load_u32(b.v_sg_id); let sg_lid = b.load_u32(b.v_sg_lid);
    let m_dim = b.pc_u32(0); let h_dim = b.pc_u32(1); let top_k = b.pc_u32(2); let act_kind = b.pc_u32(3);
    let c0 = b.cu32(0); let c1 = b.cu32(1); let c_tpr = b.cu32(tpr); let c_gpw = b.cu32(groups_per_wg); let c0f = b.cf32(0.0);

    let group_local = b.op2(OP_UDIV, b.t_u32, lid, c_tpr);
    let lane = b.op2(OP_UMOD, b.t_u32, lid, c_tpr);
    let wg_r = b.op2(OP_IMUL, b.t_u32, wg_x, c_gpw);
    let row = b.op2(OP_IADD, b.t_u32, wg_r, group_local);
    let valid_row = b.op2(OP_ULESS_THAN, b.t_bool, row, m_dim);
    let btk = b.op2(OP_IMUL, b.t_u32, b_idx, top_k);
    let slot = b.op2(OP_IADD, b.t_u32, btk, j_slot);
    let exp_id = b.buf_u32_load(4, slot);
    let m2 = b.op2(OP_SHIFT_LEFT_LOGICAL, b.t_u32, m_dim, c1);
    let e_m2 = b.op2(OP_IMUL, b.t_u32, exp_id, m2);
    let g_row = b.op2(OP_IADD, b.t_u32, e_m2, row);
    let u_row = b.op2(OP_IADD, b.t_u32, g_row, m_dim);
    let g_base = b.op2(OP_IMUL, b.t_u32, g_row, h_dim); let u_base = b.op2(OP_IMUL, b.t_u32, u_row, h_dim);
    let x_base = b.op2(OP_IMUL, b.t_u32, b_idx, h_dim);

    let v_g = b.var_f32(c0f); let v_u = b.var_f32(c0f); let v_j = b.var_u32(lane);
    b.if_then(valid_row, |b| {
        b.while_loop(|b| { let j = b.load_u32(v_j); b.op2(OP_ULESS_THAN, b.t_bool, j, h_dim) }, |b| {
            let j = b.load_u32(v_j);
            let xi = b.op2(OP_IADD, b.t_u32, x_base, j); let xv = b.buf_f32_load(1, xi);
            let gi = b.op2(OP_IADD, b.t_u32, g_base, j); let gw = b.buf_bf16_load(2, gi);
            let ui = b.op2(OP_IADD, b.t_u32, u_base, j); let uw = b.buf_bf16_load(2, ui);
            let ag = b.load_f32(v_g); let ng = b.glsl3(GLSL_FMA, gw, xv, ag); b.store(v_g, ng);
            let au = b.load_f32(v_u); let nu = b.glsl3(GLSL_FMA, uw, xv, au); b.store(v_u, nu);
            let jn = b.op2(OP_IADD, b.t_u32, j, c_tpr); b.store(v_j, jn);
        });
    });
    let vg_val = b.load_f32(v_g); let vu_val = b.load_f32(v_u);
    let v_finals = subgroup_group64_reduce(&mut b, &[vg_val, vu_val], smem, groups_per_wg, group_local, lane, num_sgs, sg_id, sg_lid);
    let is_lane0 = b.op2(OP_IEQUAL, b.t_bool, lane, c0);
    b.if_then(is_lane0, |b| {
        b.if_then(valid_row, |b| {
            let gf = b.load_f32(v_finals[0]); let uf = b.load_f32(v_finals[1]);
            let ag = b.spv_act(gf, act_kind);
            let out = b.op2(OP_FMUL, b.t_f32, ag, uf);
            let obase = b.op2(OP_IMUL, b.t_u32, slot, m_dim);
            let oidx = b.op2(OP_IADD, b.t_u32, obase, row);
            b.buf_f32_store(0, oidx, out);
        });
    });
    b.finish()
}

pub fn emit_spv_moe_down_reduce_bf16() -> Vec<u32> {
    let groups_per_wg = 2u32; let tpr = 64u32;
    let mut b = SpvBuilder::new(
        (groups_per_wg * tpr, 1, 1),
        &[(0, BufKind::F32), (1, BufKind::F32), (2, BufKind::U32), (4, BufKind::U32), (5, BufKind::F32)],
        true,
    );
    let smem = b.add_wg_array_f32(groups_per_wg * 8);
    let lid = b.builtin_x(b.v_lid); let wg_x = b.builtin_x(b.v_wg_id); let b_idx = b.builtin_y(b.v_wg_id);
    let num_sgs = b.load_u32(b.v_num_sgs); let sg_id = b.load_u32(b.v_sg_id); let sg_lid = b.load_u32(b.v_sg_lid);
    let h_dim = b.pc_u32(0); let m_dim = b.pc_u32(1); let top_k = b.pc_u32(2);
    let c0 = b.cu32(0); let c1 = b.cu32(1); let c_tpr = b.cu32(tpr); let c_gpw = b.cu32(groups_per_wg); let c0f = b.cf32(0.0);

    let group_local = b.op2(OP_UDIV, b.t_u32, lid, c_tpr);
    let lane = b.op2(OP_UMOD, b.t_u32, lid, c_tpr);
    let wg_r = b.op2(OP_IMUL, b.t_u32, wg_x, c_gpw);
    let row = b.op2(OP_IADD, b.t_u32, wg_r, group_local);
    let valid_row = b.op2(OP_ULESS_THAN, b.t_bool, row, h_dim);
    let btk = b.op2(OP_IMUL, b.t_u32, b_idx, top_k);

    let v_tot = b.var_f32(c0f); let v_k = b.var_u32(c0);
    b.if_then(valid_row, |b| {
        b.while_loop(|b| { let k = b.load_u32(v_k); b.op2(OP_ULESS_THAN, b.t_bool, k, top_k) }, |b| {
            let k = b.load_u32(v_k);
            let slot = b.op2(OP_IADD, b.t_u32, btk, k);
            let exp_id = b.buf_u32_load(4, slot); let exp_w = b.buf_f32_load(5, slot);
            let eh = b.op2(OP_IMUL, b.t_u32, exp_id, h_dim);
            let drow = b.op2(OP_IADD, b.t_u32, eh, row);
            let wb = b.op2(OP_IMUL, b.t_u32, drow, m_dim);
            let xb = b.op2(OP_IMUL, b.t_u32, slot, m_dim);
            let v_acc = b.var_f32(c0f); let v_j = b.var_u32(lane);
            b.while_loop(|b| { let j = b.load_u32(v_j); b.op2(OP_ULESS_THAN, b.t_bool, j, m_dim) }, |b| {
                let j = b.load_u32(v_j);
                let wi = b.op2(OP_IADD, b.t_u32, wb, j); let wv = b.buf_bf16_load(2, wi);
                let xi = b.op2(OP_IADD, b.t_u32, xb, j); let xv = b.buf_f32_load(1, xi);
                let a = b.load_f32(v_acc); let na = b.glsl3(GLSL_FMA, wv, xv, a); b.store(v_acc, na);
                let jn = b.op2(OP_IADD, b.t_u32, j, c_tpr); b.store(v_j, jn);
            });
            let acc = b.load_f32(v_acc); let cur = b.load_f32(v_tot);
            let nxt = b.glsl3(GLSL_FMA, acc, exp_w, cur); b.store(v_tot, nxt);
            let kn = b.op2(OP_IADD, b.t_u32, k, c1); b.store(v_k, kn);
        });
    });
    let tot_val = b.load_f32(v_tot);
    let v_finals = subgroup_group64_reduce(&mut b, &[tot_val], smem, groups_per_wg, group_local, lane, num_sgs, sg_id, sg_lid);
    let is_lane0 = b.op2(OP_IEQUAL, b.t_bool, lane, c0);
    b.if_then(is_lane0, |b| {
        b.if_then(valid_row, |b| {
            let res = b.load_f32(v_finals[0]);
            let obase = b.op2(OP_IMUL, b.t_u32, b_idx, h_dim);
            let oidx = b.op2(OP_IADD, b.t_u32, obase, row);
            b.buf_f32_store(0, oidx, res);
        });
    });
    b.finish()
}

/// 9a. Batched Argmax Stage 1: grid (64, B, 1)
pub fn emit_spv_argmax_stage1() -> Vec<u32> {
    let mut b = SpvBuilder::new((256, 1, 1), &[(0, BufKind::F32), (1, BufKind::U32), (2, BufKind::F32)], false);
    let s_val = b.add_wg_array_f32(256); let s_idx = b.add_wg_array_u32(256);
    let wg_x = b.builtin_x(b.v_wg_id); let b_idx = b.builtin_y(b.v_wg_id);
    let lid = b.builtin_x(b.v_lid); let gid = b.builtin_x(b.v_gid);
    let n = b.pc_u32(0); let stride = b.pc_u32(1); let nparts = b.pc_u32(2);
    let c0 = b.cu32(0); let c_neg_max = b.cf32(-3.4e38);
    let lbase = b.op2(OP_IMUL, b.t_u32, b_idx, n);

    let v_bv = b.var_f32(c_neg_max); let v_bi = b.var_u32(c0); let v_i = b.var_u32(gid);
    b.while_loop(
        |b| { let i = b.load_u32(v_i); b.op2(OP_ULESS_THAN, b.t_bool, i, n) },
        |b| {
            let i = b.load_u32(v_i);
            let li = b.op2(OP_IADD, b.t_u32, lbase, i);
            let val = b.buf_f32_load(2, li);
            let cv = b.load_f32(v_bv); let ci = b.load_u32(v_bi);
            let better = b.op2(OP_FORD_GREATER_THAN, b.t_bool, val, cv);
            let nv = b.select(b.t_f32, better, val, cv); let ni = b.select(b.t_u32, better, i, ci);
            b.store(v_bv, nv); b.store(v_bi, ni);
            let inext = b.op2(OP_IADD, b.t_u32, i, stride); b.store(v_i, inext);
        },
    );
    let bv0 = b.load_f32(v_bv); let bi0 = b.load_u32(v_bi);
    b.wg_f32_store(s_val, lid, bv0); b.wg_u32_store(s_idx, lid, bi0); b.barrier();
    for st in [128u32, 64, 32, 16, 8, 4, 2, 1] {
        let cs = b.cu32(st); let act = b.op2(OP_ULESS_THAN, b.t_bool, lid, cs);
        b.if_then(act, |b| {
            let other = b.op2(OP_IADD, b.t_u32, lid, cs);
            let va = b.wg_f32_load(s_val, lid); let vb = b.wg_f32_load(s_val, other);
            let ia = b.wg_u32_load(s_idx, lid); let ib = b.wg_u32_load(s_idx, other);
            let better = b.op2(OP_FORD_GREATER_THAN, b.t_bool, vb, va);
            let nv = b.select(b.t_f32, better, vb, va); let ni = b.select(b.t_u32, better, ib, ia);
            b.wg_f32_store(s_val, lid, nv); b.wg_u32_store(s_idx, lid, ni);
        });
        b.barrier();
    }
    let is_0 = b.op2(OP_IEQUAL, b.t_bool, lid, c0);
    b.if_then(is_0, |b| {
        let wv = b.wg_f32_load(s_val, c0); let wi = b.wg_u32_load(s_idx, c0);
        let pbase = b.op2(OP_IMUL, b.t_u32, b_idx, nparts);
        let pidx = b.op2(OP_IADD, b.t_u32, pbase, wg_x);
        b.buf_f32_store(0, pidx, wv); b.buf_u32_store(1, pidx, wi);
    });
    b.finish()
}

/// 9b. Batched Argmax Stage 2: grid (1, B, 1)
pub fn emit_spv_argmax_stage2() -> Vec<u32> {
    let mut b = SpvBuilder::new((64, 1, 1), &[(0, BufKind::U32), (1, BufKind::F32), (2, BufKind::U32)], false);
    let s_val = b.add_wg_array_f32(64); let s_idx = b.add_wg_array_u32(64);
    let b_idx = b.builtin_y(b.v_wg_id); let lid = b.builtin_x(b.v_lid);
    let n = b.pc_u32(0); let c0 = b.cu32(0); let c_neg_max = b.cf32(-3.4e38);
    let pbase = b.op2(OP_IMUL, b.t_u32, b_idx, n);

    let v_val = b.var_f32(c_neg_max); let v_idx = b.var_u32(c0);
    let valid = b.op2(OP_ULESS_THAN, b.t_bool, lid, n);
    b.if_then(valid, |b| {
        let pi = b.op2(OP_IADD, b.t_u32, pbase, lid);
        let pv = b.buf_f32_load(1, pi); let px = b.buf_u32_load(2, pi);
        b.store(v_val, pv); b.store(v_idx, px);
    });
    let bv0 = b.load_f32(v_val); let bi0 = b.load_u32(v_idx);
    b.wg_f32_store(s_val, lid, bv0); b.wg_u32_store(s_idx, lid, bi0); b.barrier();
    for st in [32u32, 16, 8, 4, 2, 1] {
        let cs = b.cu32(st); let act = b.op2(OP_ULESS_THAN, b.t_bool, lid, cs);
        b.if_then(act, |b| {
            let other = b.op2(OP_IADD, b.t_u32, lid, cs);
            let va = b.wg_f32_load(s_val, lid); let vb = b.wg_f32_load(s_val, other);
            let ia = b.wg_u32_load(s_idx, lid); let ib = b.wg_u32_load(s_idx, other);
            let better = b.op2(OP_FORD_GREATER_THAN, b.t_bool, vb, va);
            let nv = b.select(b.t_f32, better, vb, va); let ni = b.select(b.t_u32, better, ib, ia);
            b.wg_f32_store(s_val, lid, nv); b.wg_u32_store(s_idx, lid, ni);
        });
        b.barrier();
    }
    let is_0 = b.op2(OP_IEQUAL, b.t_bool, lid, c0);
    b.if_then(is_0, |b| {
        let winner = b.wg_u32_load(s_idx, c0);
        b.buf_u32_store(0, b_idx, winner);
    });
    b.finish()
}
