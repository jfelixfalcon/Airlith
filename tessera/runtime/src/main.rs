mod backend;
mod crypto;
mod cuda_backend;
mod cuda_driver;
mod engine;
mod kv_alloc;
mod metrics;
mod ptx_emitter;
mod quant;
mod sampler;
mod server;
mod spirv_emitter;
mod tgraph;
mod tokenizer;
mod vulkan_driver;

use backend::{QuantMode, MAX_BATCH_SIZE};
use engine::LoadOptions;
use server::ServerConfig;
use std::env;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

static GLOBAL_SHUTDOWN: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_posix_signal(_sig: libc::c_int) {
    GLOBAL_SHUTDOWN.store(true, Ordering::SeqCst);
}

fn parse_quant(s: &str) -> QuantMode {
    match s.to_ascii_lowercase().as_str() {
        "bf16" | "fp16" | "none" => QuantMode::Bf16,
        _ => QuantMode::Int4,
    }
}

fn main() {
    unsafe {
        libc::signal(libc::SIGTERM, handle_posix_signal as *const () as usize);
        libc::signal(libc::SIGINT, handle_posix_signal as *const () as usize);
        libc::signal(libc::SIGPIPE, libc::SIG_IGN);
    }

    let args: Vec<String> = env::args().collect();
    let mut model_dir = PathBuf::from("/models/Qwen2.5-0.5B-Instruct");
    let mut cache_dir = PathBuf::from("/cache");
    let mut served_name = String::from("qwen2.5-0.5b");
    let mut host = String::from("0.0.0.0");
    let mut port: u16 = 8090;
    let mut max_seq_len: usize = 2048;
    let mut backend_pref = env::var("TESSERA_BACKEND").unwrap_or_else(|_| "auto".to_string());
    let mut quant_mode = env::var("TESSERA_QUANT")
        .map(|v| parse_quant(&v))
        .unwrap_or(QuantMode::Int4);
    let mut max_batch_size: usize = env::var("TESSERA_MAX_BATCH_SIZE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(16)
        .clamp(1, MAX_BATCH_SIZE);
    let mut prefix_cache_enabled = env::var("TESSERA_NO_PREFIX_CACHE")
        .map(|v| v != "1" && !v.eq_ignore_ascii_case("true"))
        .unwrap_or(true);
    let mut kv_cache_blocks: Option<usize> = env::var("TESSERA_KV_CACHE_BLOCKS")
        .ok()
        .and_then(|v| v.parse().ok());
    let mut weight_cache_enabled = env::var("TESSERA_NO_WEIGHT_CACHE")
        .map(|v| v != "1" && !v.eq_ignore_ascii_case("true"))
        .unwrap_or(true);
    let mut api_key: Option<String> = env::var("TESSERA_API_KEY").ok().filter(|s| !s.is_empty());
    let mut signing_key: Option<String> = env::var("TESSERA_SIGNING_KEY").ok().filter(|s| !s.is_empty());
    let mut http_workers: usize = env::var("TESSERA_HTTP_WORKERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    let mut max_queue: usize = env::var("TESSERA_MAX_QUEUE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(256);

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "--model-dir" | "-m" => {
                if i + 1 < args.len() {
                    model_dir = PathBuf::from(&args[i + 1]);
                    i += 1;
                }
            }
            "--served-model-name" | "--alias" => {
                if i + 1 < args.len() {
                    served_name = args[i + 1].clone();
                    i += 1;
                }
            }
            "--cache-dir" => {
                if i + 1 < args.len() {
                    cache_dir = PathBuf::from(&args[i + 1]);
                    i += 1;
                }
            }
            "--host" => {
                if i + 1 < args.len() {
                    host = args[i + 1].clone();
                    i += 1;
                }
            }
            "--port" => {
                if i + 1 < args.len() {
                    port = args[i + 1].parse().unwrap_or(8090);
                    i += 1;
                }
            }
            "--max-model-len" => {
                if i + 1 < args.len() {
                    max_seq_len = args[i + 1].parse().unwrap_or(2048);
                    i += 1;
                }
            }
            "--backend" => {
                if i + 1 < args.len() {
                    backend_pref = args[i + 1].clone();
                    i += 1;
                }
            }
            "--quant" => {
                if i + 1 < args.len() {
                    quant_mode = parse_quant(&args[i + 1]);
                    i += 1;
                }
            }
            "--max-batch-size" => {
                if i + 1 < args.len() {
                    max_batch_size = args[i + 1]
                        .parse::<usize>()
                        .unwrap_or(16)
                        .clamp(1, MAX_BATCH_SIZE);
                    i += 1;
                }
            }
            "--kv-cache-blocks" => {
                if i + 1 < args.len() {
                    kv_cache_blocks = args[i + 1].parse().ok();
                    i += 1;
                }
            }
            "--api-key" => {
                if i + 1 < args.len() {
                    api_key = Some(args[i + 1].clone());
                    i += 1;
                }
            }
            "--signing-key" => {
                if i + 1 < args.len() {
                    signing_key = Some(args[i + 1].clone());
                    i += 1;
                }
            }
            "--http-workers" => {
                if i + 1 < args.len() {
                    http_workers = args[i + 1].parse().unwrap_or(64);
                    i += 1;
                }
            }
            "--max-queue" => {
                if i + 1 < args.len() {
                    max_queue = args[i + 1].parse().unwrap_or(256);
                    i += 1;
                }
            }
            "--no-prefix-cache" => {
                prefix_cache_enabled = false;
            }
            "--no-weight-cache" => {
                weight_cache_enabled = false;
            }
            "--dump-spv" => {
                if i + 1 < args.len() {
                    let dir = PathBuf::from(&args[i + 1]);
                    let _ = std::fs::create_dir_all(&dir);
                    let mut shaders: Vec<(String, Vec<u32>)> = vec![
                        ("embed".into(), spirv_emitter::emit_spv_embed()),
                        ("rmsnorm".into(), spirv_emitter::emit_spv_rmsnorm()),
                        ("rope".into(), spirv_emitter::emit_spv_rope()),
                        ("kv_write".into(), spirv_emitter::emit_spv_kv_write()),
                        ("gated_act".into(), spirv_emitter::emit_spv_gated_act()),
                        ("residual_add".into(), spirv_emitter::emit_spv_residual_add()),
                        ("elem_scale".into(), spirv_emitter::emit_spv_elem_scale()),
                        ("copy_slice".into(), spirv_emitter::emit_spv_copy_slice()),
                        ("logit_softcap".into(), spirv_emitter::emit_spv_logit_softcap()),
                        ("fused_res_rmsnorm".into(), spirv_emitter::emit_spv_fused_res_rmsnorm()),
                        ("fused_gus_q4_bt1".into(), spirv_emitter::emit_spv_fused_gate_up_swiglu_q4(1)),
                        ("fused_gus_q4_bt4".into(), spirv_emitter::emit_spv_fused_gate_up_swiglu_q4(4)),
                        ("fused_gus_bf16_bt1".into(), spirv_emitter::emit_spv_fused_gate_up_swiglu_bf16(1)),
                        ("fused_gus_bf16_bt4".into(), spirv_emitter::emit_spv_fused_gate_up_swiglu_bf16(4)),
                        ("gemm_q4_bt4".into(), spirv_emitter::emit_spv_q4_gemm_batched(4)),
                        ("gemm_q4_bt8".into(), spirv_emitter::emit_spv_q4_gemm_batched(8)),
                        ("gemm_bf16_bt4".into(), spirv_emitter::emit_spv_bf16_gemm_batched(4)),
                        ("gemm_bf16_bt8".into(), spirv_emitter::emit_spv_bf16_gemm_batched(8)),
                        ("moe_router".into(), spirv_emitter::emit_spv_moe_router()),
                        ("moe_gu_q4".into(), spirv_emitter::emit_spv_moe_gate_up_act_q4()),
                        ("moe_down_q4".into(), spirv_emitter::emit_spv_moe_down_reduce_q4()),
                        ("moe_gu_bf16".into(), spirv_emitter::emit_spv_moe_gate_up_act_bf16()),
                        ("moe_down_bf16".into(), spirv_emitter::emit_spv_moe_down_reduce_bf16()),
                        ("argmax_stage1".into(), spirv_emitter::emit_spv_argmax_stage1()),
                        ("argmax_stage2".into(), spirv_emitter::emit_spv_argmax_stage2()),
                    ];
                    for hd in [64u32, 128, 256, 512] {
                        shaders.push((format!("paged_attn_{hd}"), spirv_emitter::emit_spv_paged_attn(hd)));
                    }
                    for cfg in spirv_emitter::vulkan_gemv_candidates(QuantMode::Bf16) {
                        shaders.push((cfg.name.into(), spirv_emitter::emit_spv_bf16_gemv(cfg)));
                    }
                    for cfg in spirv_emitter::vulkan_gemv_candidates(QuantMode::Int4) {
                        shaders.push((cfg.name.into(), spirv_emitter::emit_spv_q4_gemv(cfg)));
                    }
                    for (name, words) in &shaders {
                        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                        let _ = std::fs::write(dir.join(format!("{name}.spv")), bytes);
                    }
                    eprintln!("[tessera] Dumped {} SPIR-V shaders to {}", shaders.len(), dir.display());
                    return;
                }
            }
            _ => {}
        }
        i += 1;
    }

    eprintln!(
        "[tessera] Starting TESSERA v0.6.0 Production Multi-Vendor Zero-SDK Engine (backend={}, quant={}, kv=bf16, max_batch={}, prefix_cache={}, weight_cache={}, model={}, max_len={})",
        backend_pref,
        quant_mode.as_str(),
        max_batch_size,
        prefix_cache_enabled,
        weight_cache_enabled,
        model_dir.display(),
        max_seq_len
    );

    let opts = LoadOptions {
        max_seq_len,
        backend_pref,
        quant_mode,
        max_batch_size,
        prefix_cache_enabled,
        kv_cache_blocks,
        weight_cache_enabled,
        signing_key,
    };

    let eng = match engine::TesseraEngine::load(&model_dir, &cache_dir, &opts) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[tessera] FATAL: {e}");
            std::process::exit(1);
        }
    };

    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_watcher = Arc::clone(&shutdown);
    std::thread::spawn(move || loop {
        if GLOBAL_SHUTDOWN.load(Ordering::SeqCst) {
            shutdown_watcher.store(true, Ordering::SeqCst);
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    });

    let draining = Arc::new(AtomicBool::new(false));
    let handle = engine::spawn_scheduler(eng, Arc::clone(&draining), max_queue);
    let srv_cfg = ServerConfig {
        host,
        port,
        served_name,
        http_workers,
        api_key,
    };
    if let Err(e) = server::serve(srv_cfg, handle, shutdown) {
        eprintln!("[tessera] HTTP server failed: {e}");
        std::process::exit(1);
    }
}
