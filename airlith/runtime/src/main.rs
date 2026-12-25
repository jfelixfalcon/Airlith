#![recursion_limit = "256"]

mod airpack;
mod backend;
mod cpu_backend;
mod crypto;
mod cuda_backend;
mod cuda_driver;
mod engine;
mod grammar;
mod graph;
mod kv_alloc;
mod metrics;
mod ptx_emitter;
mod quant;
mod sampler;
mod server;
mod spirv_emitter;
mod tokenizer;
mod tracing;
mod vulkan_driver;

use airpack::{pack_model_dir_to_airpack, sign_airgraph_file_ed25519, sign_airpack_file_ed25519, PackSigningOpts};
use backend::{QuantMode, MAX_BATCH_SIZE};
use crypto::{generate_ed25519_keypair, load_ed25519_private_key, load_ed25519_trust_keys};
use engine::LoadOptions;
use graph::TrustPolicy;
use server::ServerConfig;
use std::env;
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tracing::OtlpTracer;

fn run_healthcheck(port: u16) -> ! {
    let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port);
    let ok = TcpStream::connect_timeout(&addr, Duration::from_secs(2))
        .and_then(|mut s| {
            let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
            let _ = s.set_write_timeout(Some(Duration::from_secs(2)));
            s.write_all(b"GET /health/live HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")?;
            let mut buf = [0u8; 64];
            let n = s.read(&mut buf)?;
            let head = std::str::from_utf8(&buf[..n]).unwrap_or("");
            Ok(head.starts_with("HTTP/1.1 200") || head.starts_with("HTTP/1.0 200"))
        })
        .unwrap_or(false);
    std::process::exit(if ok { 0 } else { 1 });
}

static GLOBAL_SHUTDOWN: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_posix_signal(_sig: libc::c_int) {
    GLOBAL_SHUTDOWN.store(true, Ordering::SeqCst);
}

fn env_opt(suffix: &str) -> Option<String> {
    env::var(format!("AIRLITH_{suffix}"))
        .or_else(|_| env::var(format!("TESSERA_{suffix}")))
        .ok()
        .filter(|s| !s.is_empty())
}

fn env_bool(suffix: &str) -> bool {
    env_opt(suffix)
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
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
    let mut backend_pref = env_opt("BACKEND").unwrap_or_else(|| "auto".to_string());
    let mut allow_cpu_fallback = env_bool("ALLOW_CPU_FALLBACK");
    let mut cpu_threads: Option<usize> = env_opt("CPU_THREADS").and_then(|v| v.parse().ok());
    let mut quant_mode = env_opt("QUANT")
        .map(|v| parse_quant(&v))
        .unwrap_or(QuantMode::Int4);
    let mut max_batch_size_explicit: Option<usize> = env_opt("MAX_BATCH_SIZE")
        .and_then(|v| v.parse().ok());
    let mut prefix_cache_enabled = env_opt("NO_PREFIX_CACHE")
        .map(|v| v != "1" && !v.eq_ignore_ascii_case("true"))
        .unwrap_or(true);
    let mut max_pinned_kv_ratio: f32 = env_opt("MAX_PINNED_KV_RATIO")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.35);
    let mut kv_cache_blocks: Option<usize> = env_opt("KV_CACHE_BLOCKS")
        .and_then(|v| v.parse().ok());
    let mut weight_cache_enabled = env_opt("NO_WEIGHT_CACHE")
        .map(|v| v != "1" && !v.eq_ignore_ascii_case("true"))
        .unwrap_or(true);
    let mut api_key: Option<String> = env_opt("API_KEY");
    let mut signing_key: Option<String> = env_opt("SIGNING_KEY");
    let mut ed25519_pubkey_specs: Vec<String> = env_opt("ED25519_PUBKEYS")
        .map(|v| vec![v])
        .unwrap_or_default();
    let mut ed25519_trust_dir: Option<PathBuf> = env_opt("ED25519_TRUST_DIR").map(PathBuf::from);
    let mut admin_api_enabled = env_bool("ENABLE_ADMIN_API");
    let mut admin_key: Option<String> = env_opt("ADMIN_KEY");
    let mut models_root: Option<PathBuf> = env_opt("MODELS_ROOT").map(PathBuf::from);
    let mut otlp_endpoint: Option<String> = env_opt("OTLP_ENDPOINT");
    let mut otlp_service_name: String = env_opt("OTLP_SERVICE_NAME")
        .unwrap_or_else(|| "airlith-server".to_string());
    let mut http_workers: usize = env_opt("HTTP_WORKERS")
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    let mut max_queue: usize = env_opt("MAX_QUEUE")
        .and_then(|v| v.parse().ok())
        .unwrap_or(256);

    // Offline packing / signing subcommand options
    let mut do_pack = false;
    let mut pack_out: Option<PathBuf> = None;
    let mut ed25519_priv_key: Option<PathBuf> = None;
    let mut ed25519_kid: Option<String> = None;
    let mut sign_target: Option<PathBuf> = None;
    let mut keygen_prefix: Option<PathBuf> = None;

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
            "--allow-cpu-fallback" => {
                allow_cpu_fallback = true;
            }
            "--cpu-threads" => {
                if i + 1 < args.len() {
                    cpu_threads = args[i + 1].parse().ok();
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
                    max_batch_size_explicit = args[i + 1].parse().ok();
                    i += 1;
                }
            }
            "--kv-cache-blocks" => {
                if i + 1 < args.len() {
                    kv_cache_blocks = args[i + 1].parse().ok();
                    i += 1;
                }
            }
            "--max-pinned-kv-ratio" => {
                if i + 1 < args.len() {
                    max_pinned_kv_ratio = args[i + 1].parse().unwrap_or(0.35);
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
            "--ed25519-pubkey" => {
                if i + 1 < args.len() {
                    ed25519_pubkey_specs.push(args[i + 1].clone());
                    i += 1;
                }
            }
            "--ed25519-trust-dir" => {
                if i + 1 < args.len() {
                    ed25519_trust_dir = Some(PathBuf::from(&args[i + 1]));
                    i += 1;
                }
            }
            "--enable-admin-api" => {
                admin_api_enabled = true;
            }
            "--admin-key" => {
                if i + 1 < args.len() {
                    admin_key = Some(args[i + 1].clone());
                    i += 1;
                }
            }
            "--models-root" => {
                if i + 1 < args.len() {
                    models_root = Some(PathBuf::from(&args[i + 1]));
                    i += 1;
                }
            }
            "--otlp-endpoint" => {
                if i + 1 < args.len() {
                    otlp_endpoint = Some(args[i + 1].clone());
                    i += 1;
                }
            }
            "--otlp-service-name" => {
                if i + 1 < args.len() {
                    otlp_service_name = args[i + 1].clone();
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
            "--pack" => {
                do_pack = true;
            }
            "--out" => {
                if i + 1 < args.len() {
                    pack_out = Some(PathBuf::from(&args[i + 1]));
                    i += 1;
                }
            }
            "--ed25519-key" => {
                if i + 1 < args.len() {
                    ed25519_priv_key = Some(PathBuf::from(&args[i + 1]));
                    i += 1;
                }
            }
            "--key-id" => {
                if i + 1 < args.len() {
                    ed25519_kid = Some(args[i + 1].clone());
                    i += 1;
                }
            }
            "--sign-cartridge" => {
                if i + 1 < args.len() {
                    sign_target = Some(PathBuf::from(&args[i + 1]));
                    i += 1;
                }
            }
            "--ed25519-keygen" => {
                if i + 1 < args.len() {
                    keygen_prefix = Some(PathBuf::from(&args[i + 1]));
                    i += 1;
                }
            }
            "--healthcheck" => {
                run_healthcheck(port);
            }
            "--dump-spv" => {
                if i + 1 < args.len() {
                    let dir = PathBuf::from(&args[i + 1]);
                    let _ = std::fs::create_dir_all(&dir);
                    let mut shaders: Vec<(String, Vec<u32>)> = vec![
                        ("embed".into(), spirv_emitter::emit_spv_embed()),
                        ("pos_embed_add".into(), spirv_emitter::emit_spv_pos_embed_add()),
                        ("rmsnorm".into(), spirv_emitter::emit_spv_rmsnorm()),
                        ("layernorm".into(), spirv_emitter::emit_spv_layernorm()),
                        ("rope".into(), spirv_emitter::emit_spv_rope()),
                        ("kv_write".into(), spirv_emitter::emit_spv_kv_write()),
                        ("gated_act".into(), spirv_emitter::emit_spv_gated_act()),
                        ("elem_act".into(), spirv_emitter::emit_spv_elem_act()),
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
                    eprintln!("[airlith] Dumped {} SPIR-V shaders to {}", shaders.len(), dir.display());
                    return;
                }
            }
            _ => {}
        }
        i += 1;
    }

    // Subcommand 1: Ed25519 Keypair Generation
    if let Some(prefix) = keygen_prefix {
        match generate_ed25519_keypair(&prefix) {
            Ok((priv_path, pub_hex)) => {
                println!("Generated Ed25519 keypair:");
                println!("  Private key (keep offline!): {priv_path}");
                println!("  Public key PEM:              {}.pub.pem", prefix.display());
                println!("  Public key hex:              {pub_hex}");
                return;
            }
            Err(e) => {
                eprintln!("[airlith] FATAL keygen failed: {e}");
                std::process::exit(1);
            }
        }
    }

    // Subcommand 2: Sign existing .airgraph or .airpack with Ed25519 (supports dual-signing for rotation!)
    if let Some(target) = sign_target {
        let Some(key_path) = ed25519_priv_key else {
            eprintln!("[airlith] FATAL: --sign-cartridge requires --ed25519-key <path>");
            std::process::exit(1);
        };
        let seed = match load_ed25519_private_key(&key_path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("[airlith] FATAL: {e}");
                std::process::exit(1);
            }
        };
        let is_pack = target
            .extension()
            .and_then(|s| s.to_str())
            .map(|e| e.eq_ignore_ascii_case("airpack"))
            .unwrap_or(false);
        let res = if is_pack {
            sign_airpack_file_ed25519(&target, &seed, ed25519_kid.as_deref())
        } else {
            sign_airgraph_file_ed25519(&target, &seed, ed25519_kid.as_deref())
        };
        match res {
            Ok(sig) => {
                println!(
                    "Signed {} with Ed25519 (kid={}): {}",
                    target.display(),
                    ed25519_kid.as_deref().unwrap_or("<default>"),
                    &sig[..32]
                );
                return;
            }
            Err(e) => {
                eprintln!("[airlith] FATAL sign failed: {e}");
                std::process::exit(1);
            }
        }
    }

    // Subcommand 3: Pack HF model directory -> self-contained, page-aligned, signed .airpack!
    if do_pack {
        let out_path = pack_out.unwrap_or_else(|| model_dir.join("model.airpack"));
        let seed_opt = match ed25519_priv_key {
            Some(ref kp) => match load_ed25519_private_key(kp) {
                Ok(s) => Some(s),
                Err(e) => {
                    eprintln!("[airlith] FATAL: {e}");
                    std::process::exit(1);
                }
            },
            None => None,
        };
        match pack_model_dir_to_airpack(
            &model_dir,
            &out_path,
            quant_mode,
            &PackSigningOpts {
                hmac_key: signing_key.as_deref(),
                ed25519_seed: seed_opt.as_ref(),
                ed25519_kid: ed25519_kid.as_deref(),
            },
        ) {
            Ok(m) => {
                let sz = std::fs::metadata(&out_path).map(|md| md.len()).unwrap_or(0);
                println!(
                    "Packed Airlith .airpack: {} ({:.2} MiB, quant={}, entries={}, ed25519_sigs={}, hmac={})",
                    out_path.display(),
                    sz as f64 / (1024.0 * 1024.0),
                    m.quant_mode,
                    m.entries.len(),
                    m.signatures_ed25519.len(),
                    m.signature_hmac_sha256.is_some()
                );
                return;
            }
            Err(e) => {
                eprintln!("[airlith] FATAL pack failed: {e}");
                std::process::exit(1);
            }
        }
    }

    // Normal serving startup
    let ed25519_keys = match load_ed25519_trust_keys(&ed25519_pubkey_specs, ed25519_trust_dir.as_deref()) {
        Ok(k) => k,
        Err(e) => {
            eprintln!("[airlith] FATAL loading Ed25519 trust keys: {e}");
            std::process::exit(1);
        }
    };

    let tracer = match otlp_endpoint {
        Some(ref ep) => match OtlpTracer::start(ep, otlp_service_name) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("[airlith] WARNING: OTLP tracing disabled ({e})");
                OtlpTracer::disabled()
            }
        },
        None => OtlpTracer::disabled(),
    };

    let default_batch = if backend_pref.eq_ignore_ascii_case("cpu") { 4 } else { 16 };
    let max_batch_size = max_batch_size_explicit
        .unwrap_or(default_batch)
        .clamp(1, MAX_BATCH_SIZE);

    eprintln!(
        "[airlith] Starting Airlith v{} Multi-Vendor Zero-SDK Engine (backend={}, cpu_fallback={}, quant={}, kv=bf16, max_batch={}, prefix_cache={}, pin_ratio={:.2}, ed25519_keys={}, model={}, max_len={})",
        env!("CARGO_PKG_VERSION"),
        backend_pref,
        allow_cpu_fallback,
        quant_mode.as_str(),
        max_batch_size,
        prefix_cache_enabled,
        max_pinned_kv_ratio,
        ed25519_keys.len(),
        model_dir.display(),
        max_seq_len
    );

    let opts = LoadOptions {
        served_name: served_name.clone(),
        max_seq_len,
        backend_pref,
        allow_cpu_fallback,
        cpu_threads,
        quant_mode,
        max_batch_size,
        prefix_cache_enabled,
        max_pinned_kv_ratio,
        kv_cache_blocks,
        weight_cache_enabled,
        trust: TrustPolicy {
            hmac_key: signing_key,
            ed25519_keys,
        },
    };

    let eng = match engine::AirlithEngine::load(&model_dir, &cache_dir, &opts) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[airlith] FATAL: {e}");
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

    let effective_models_root = models_root.unwrap_or_else(|| {
        model_dir
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| PathBuf::from("/models"))
    });

    let draining = Arc::new(AtomicBool::new(false));
    let handle = engine::spawn_scheduler(eng, cache_dir, opts, Arc::clone(&draining), max_queue);
    let srv_cfg = ServerConfig {
        host,
        port,
        http_workers,
        api_key,
        admin_api_enabled,
        admin_key,
        models_root: effective_models_root,
        tracer,
    };
    if let Err(e) = server::serve(srv_cfg, handle, shutdown) {
        eprintln!("[airlith] HTTP server failed: {e}");
        std::process::exit(1);
    }
}
