//! Multi-threaded CPU BF16 -> Q4_G32 (Group-32 Symmetric INT4) Weight Quantizer.
//!
//! Zero offline conversion required: raw Hugging Face BF16 Safetensors are quantized
//! directly into packed 4-bit VRAM tensors at engine boot (~40-80ms across CPU cores!),
//! reducing per-token VRAM weight reads by 3.2x (942 MiB -> ~294 MiB on Qwen2.5-0.5B).
//!
//! Layout for matrix [out_dim, in_dim] (in_dim % 32 == 0):
//!   - `qs`:     [out_dim, in_dim / 8] of u32  (4 u32 = 16 bytes = 1 vec4<u32> per 32-weight group)
//!               nibble j in 0..8 sits in bits [4*j .. 4*j+3], value u in 0..15
//!   - `scales`: [out_dim, in_dim / 32] of f32 (1 exact f32 scale per 32-weight group)
//!   - Dequantization: w_hat = (f32(u) - 8.0) * scale

pub const Q4_GROUP_SIZE: usize = 32;

pub struct QuantizedQ4 {
    pub qs_bytes: Vec<u8>,
    pub scales_bytes: Vec<u8>,
}

#[inline(always)]
fn bf16_to_f32(lo: u8, hi: u8) -> f32 {
    let bits = ((hi as u32) << 24) | ((lo as u32) << 16);
    f32::from_bits(bits)
}

pub fn quantize_bf16_to_q4_g32(bf16_bytes: &[u8], out_dim: usize, in_dim: usize) -> QuantizedQ4 {
    assert_eq!(in_dim % Q4_GROUP_SIZE, 0, "in_dim must be a multiple of 32");
    assert_eq!(bf16_bytes.len(), out_dim * in_dim * 2, "BF16 byte length mismatch");

    let groups_per_row = in_dim / Q4_GROUP_SIZE;
    let u32s_per_row = in_dim / 8;

    let mut qs_u32 = vec![0u32; out_dim * u32s_per_row];
    let mut scales_f32 = vec![0.0f32; out_dim * groups_per_row];

    let num_threads = std::thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(4)
        .min(out_dim.max(1));
    let rows_per_chunk = (out_dim + num_threads - 1) / num_threads;

    std::thread::scope(|scope| {
        let mut qs_rest = qs_u32.as_mut_slice();
        let mut sc_rest = scales_f32.as_mut_slice();
        let mut row_start = 0usize;

        while row_start < out_dim {
            let chunk_rows = (out_dim - row_start).min(rows_per_chunk);
            let (qs_chunk, qs_tail) = qs_rest.split_at_mut(chunk_rows * u32s_per_row);
            let (sc_chunk, sc_tail) = sc_rest.split_at_mut(chunk_rows * groups_per_row);
            qs_rest = qs_tail;
            sc_rest = sc_tail;

            let src_slice = &bf16_bytes[row_start * in_dim * 2..(row_start + chunk_rows) * in_dim * 2];
            scope.spawn(move || {
                for r in 0..chunk_rows {
                    let row_src = &src_slice[r * in_dim * 2..(r + 1) * in_dim * 2];
                    let row_qs = &mut qs_chunk[r * u32s_per_row..(r + 1) * u32s_per_row];
                    let row_sc = &mut sc_chunk[r * groups_per_row..(r + 1) * groups_per_row];

                    for g in 0..groups_per_row {
                        let base = g * Q4_GROUP_SIZE;
                        let mut vals = [0.0f32; Q4_GROUP_SIZE];
                        let mut amax = 0.0f32;
                        for k in 0..Q4_GROUP_SIZE {
                            let off = (base + k) * 2;
                            let v = bf16_to_f32(row_src[off], row_src[off + 1]);
                            vals[k] = v;
                            let av = v.abs();
                            if av > amax {
                                amax = av;
                            }
                        }

                        let scale = amax / 7.0;
                        let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                        row_sc[g] = scale;

                        for w_i in 0..4 {
                            let mut packed = 0u32;
                            for n in 0..8 {
                                let v = vals[w_i * 8 + n];
                                let q = (v * inv_scale).round().clamp(-8.0, 7.0) as i32;
                                let u = (q + 8) as u32;
                                packed |= (u & 0xF) << (n * 4);
                            }
                            row_qs[g * 4 + w_i] = packed;
                        }
                    }
                }
            });

            row_start += chunk_rows;
        }
    });

    let qs_bytes = unsafe {
        let len = qs_u32.len() * 4;
        let ptr = qs_u32.as_ptr() as *const u8;
        std::slice::from_raw_parts(ptr, len).to_vec()
    };
    let scales_bytes = unsafe {
        let len = scales_f32.len() * 4;
        let ptr = scales_f32.as_ptr() as *const u8;
        std::slice::from_raw_parts(ptr, len).to_vec()
    };
    QuantizedQ4 {
        qs_bytes,
        scales_bytes,
    }
}
