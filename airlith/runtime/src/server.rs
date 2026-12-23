//! Production-Hardened OpenAI-Compatible HTTP/1.1 Server (v0.6.0).
//!
//! - Bounded worker thread pool (no unbounded thread-per-connection DoS)
//! - HTTP/1.1 Keep-Alive, socket timeouts (30s read / 180s write), 4 MiB body cap (`413`)
//! - Constant-time Bearer API-key authentication (`--api-key` / `AIRLITH_API_KEY`) on `/v1/*`
//! - Full OpenAI Chat Completions (`/v1/chat/completions`), Raw Completions (`/v1/completions`),
//!   Models (`/v1/models`), Tools/Function Calling, `reasoning_content`, `stream_options.include_usage`
//! - Native Prometheus `/metrics` + split `/health/live` & `/health/ready` + graceful `SIGTERM` drain!

use crate::crypto::ct_eq_str;
use crate::engine::{EngineHandle, InferRequest, StreamEvent};
use crate::sampler::SamplingParams;
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const MAX_BODY_BYTES: usize = 4 * 1024 * 1024; // 4 MiB request body cap

#[derive(Debug, Deserialize)]
struct ChatMessage {
    role: String,
    #[serde(default)]
    content: Value,
}

impl ChatMessage {
    fn content_text(&self) -> String {
        if let Some(s) = self.content.as_str() {
            s.to_string()
        } else if let Some(arr) = self.content.as_array() {
            let mut out = String::new();
            for item in arr {
                if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                    out.push_str(t);
                }
            }
            out
        } else {
            String::new()
        }
    }
}

#[derive(Debug, Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

#[derive(Debug, Deserialize)]
struct ChatRequest {
    model: Option<String>,
    messages: Vec<ChatMessage>,
    max_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    min_p: Option<f32>,
    repetition_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    seed: Option<u64>,
    stop: Option<Value>,
    stream: Option<bool>,
    stream_options: Option<StreamOptions>,
    response_format: Option<Value>,
    tools: Option<Vec<Value>>,
    #[allow(dead_code)]
    tool_choice: Option<Value>,
    enable_thinking: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct CompletionRequest {
    model: Option<String>,
    prompt: Value,
    max_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    min_p: Option<f32>,
    repetition_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    seed: Option<u64>,
    stop: Option<Value>,
    stream: Option<bool>,
}

pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub served_name: String,
    pub http_workers: usize,
    pub api_key: Option<String>,
}

fn parse_stop_strings(v: &Option<Value>) -> Vec<String> {
    match v {
        Some(Value::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|x| x.as_str().filter(|s| !s.is_empty()).map(|s| s.to_string()))
            .collect(),
        _ => Vec::new(),
    }
}

fn make_seed(opt: Option<u64>) -> u64 {
    opt.unwrap_or_else(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9e3779b97f4a7c15)
            ^ 0xa0761d6478bd642f
    })
}

pub fn serve(
    cfg: ServerConfig,
    handle: EngineHandle,
    shutdown: Arc<AtomicBool>,
) -> Result<(), String> {
    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener =
        TcpListener::bind(&addr).map_err(|e| format!("Failed to bind {addr}: {e}"))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("set_nonblocking: {e}"))?;

    let workers = cfg.http_workers.clamp(4, 256);
    eprintln!(
        "[airlith-http] Listening on http://{addr} (model={}, quant={}, kv={}, max_batch={}, workers={}, auth={})",
        cfg.served_name,
        handle.info.quant_mode.as_str(),
        handle.info.kv_dtype,
        handle.info.max_batch_size,
        workers,
        cfg.api_key.is_some()
    );

    let (conn_tx, conn_rx) = mpsc::channel::<TcpStream>();
    let shared_rx = Arc::new(Mutex::new(conn_rx));
    let api_key = Arc::new(cfg.api_key);
    let served_name = Arc::new(cfg.served_name);

    let mut worker_handles = Vec::with_capacity(workers);
    for w_idx in 0..workers {
        let rx = Arc::clone(&shared_rx);
        let h = handle.clone();
        let name = Arc::clone(&served_name);
        let key = Arc::clone(&api_key);
        let sd = Arc::clone(&shutdown);
        worker_handles.push(
            thread::Builder::new()
                .name(format!("airlith-http-{w_idx}"))
                .spawn(move || loop {
                    let stream = {
                        let Ok(guard) = rx.lock() else { break };
                        match guard.recv() {
                            Ok(s) => s,
                            Err(_) => break,
                        }
                    };
                    let _ = handle_connection(stream, &h, &name, key.as_deref(), &sd);
                })
                .expect("Failed to spawn HTTP worker"),
        );
    }

    loop {
        if shutdown.load(Ordering::Relaxed) {
            handle.draining.store(true, Ordering::Relaxed);
            eprintln!("[airlith-http] SIGTERM/SIGINT received -> /health/ready=503, draining active requests...");
            break;
        }
        match listener.accept() {
            Ok((stream, _)) => {
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_nodelay(true);
                let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
                let _ = stream.set_write_timeout(Some(Duration::from_secs(180)));
                let _ = conn_tx.send(stream);
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(20));
            }
            Err(_) => {
                thread::sleep(Duration::from_millis(20));
            }
        }
    }

    // Graceful drain: wait up to 30 seconds for all active + queued requests to finish!
    let drain_start = Instant::now();
    while drain_start.elapsed() < Duration::from_secs(30) {
        let active = handle.metrics.active_requests.load(Ordering::Relaxed);
        let queued = handle.metrics.queued_requests.load(Ordering::Relaxed);
        if active == 0 && queued == 0 {
            break;
        }
        thread::sleep(Duration::from_millis(50));
    }
    drop(conn_tx);
    eprintln!("[airlith-http] Graceful drain complete. Exiting cleanly.");
    Ok(())
}

fn handle_connection(
    mut stream: TcpStream,
    handle: &EngineHandle,
    served_name: &str,
    api_key: Option<&str>,
    shutdown: &AtomicBool,
) -> Result<(), String> {
    let mut reader = BufReader::new(stream.try_clone().map_err(|e| e.to_string())?);

    // HTTP/1.1 Keep-Alive loop (up to 64 requests per connection)
    for _ in 0..64 {
        let mut request_line = String::new();
        match reader.read_line(&mut request_line) {
            Ok(0) => return Ok(()),
            Ok(_) => {}
            Err(_) => return Ok(()),
        }
        let parts: Vec<&str> = request_line.split_whitespace().collect();
        if parts.len() < 2 {
            return Ok(());
        }
        let method = parts[0];
        let raw_path = parts[1];
        let path = raw_path.split('?').next().unwrap_or(raw_path);

        let mut content_len = 0usize;
        let mut auth_header: Option<String> = None;
        let mut client_wants_close = false;
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line).unwrap_or(0) == 0 {
                return Ok(());
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                break;
            }
            if let Some((k, v)) = trimmed.split_once(':') {
                let val = v.trim();
                if k.eq_ignore_ascii_case("content-length") {
                    content_len = val.parse().unwrap_or(0);
                } else if k.eq_ignore_ascii_case("authorization") {
                    auth_header = Some(val.to_string());
                } else if k.eq_ignore_ascii_case("connection") && val.eq_ignore_ascii_case("close")
                {
                    client_wants_close = true;
                }
            }
        }

        if content_len > MAX_BODY_BYTES {
            let _ = write_json(
                &mut stream,
                413,
                &json!({"error": {"message": "Request body exceeds 4 MiB limit"}}),
                false,
            );
            return Ok(());
        }

        let mut body = vec![0u8; content_len];
        if content_len > 0 && reader.read_exact(&mut body).is_err() {
            return Ok(());
        }

        // Enforce optional Bearer API key auth on all /v1/* routes (probes & /metrics stay open!)
        if path.starts_with("/v1/") {
            if let Some(expected_key) = api_key {
                let provided = auth_header
                    .as_deref()
                    .and_then(|h| h.strip_prefix("Bearer ").or_else(|| h.strip_prefix("bearer ")))
                    .unwrap_or("");
                if !ct_eq_str(provided, expected_key) {
                    let _ = write_json(
                        &mut stream,
                        401,
                        &json!({"error": {"message": "Invalid or missing Bearer API key", "type": "authentication_error"}}),
                        !client_wants_close,
                    );
                    if client_wants_close {
                        return Ok(());
                    }
                    continue;
                }
            }
        }

        let keep_alive = !client_wants_close && !shutdown.load(Ordering::Relaxed);

        match (method, path) {
            ("GET", "/health/live") => {
                write_json(&mut stream, 200, &json!({"status": "alive"}), keep_alive)?;
            }
            ("GET", "/health/ready") => {
                if handle.draining.load(Ordering::Relaxed) {
                    write_json(&mut stream, 503, &json!({"status": "draining"}), false)?;
                    return Ok(());
                }
                write_json(
                    &mut stream,
                    200,
                    &json!({"status": "ready", "model": served_name, "version": "0.6.0"}),
                    keep_alive,
                )?;
            }
            ("GET", "/health") => {
                let info = &handle.info;
                let binfo = &info.backend_info;
                let m = &handle.metrics;
                let status_code = if handle.draining.load(Ordering::Relaxed) { 503 } else { 200 };
                let payload = json!({
                    "status": if status_code == 200 { "ok" } else { "draining" },
                    "engine": "airlith-multivendor-zero-sdk",
                    "version": "0.6.0",
                    "model": served_name,
                    "model_type": info.model_type,
                    "chat_template": info.chat_template,
                    "unique_head_dims": info.unique_head_dims,
                    "kv_layers": info.kv_layers,
                    "kv_dtype": info.kv_dtype,
                    "kv_blocks_total": info.kv_total_blocks,
                    "kv_blocks_active": m.kv_blocks_active.load(Ordering::Relaxed),
                    "kv_blocks_cached": m.kv_blocks_cached.load(Ordering::Relaxed),
                    "kv_shared_refs": m.kv_shared_refs.load(Ordering::Relaxed),
                    "host_offloaded_embeds": info.host_offloaded_embeds,
                    "host_embed_mmap": info.host_embed_mmap,
                    "weight_cache_hit": info.weight_cache_hit,
                    "crypto_integrity_verified": info.crypto_integrity_verified,
                    "vendor": binfo.vendor,
                    "backend": binfo.backend_kind,
                    "quant": info.quant_mode.as_str(),
                    "max_batch_size": info.max_batch_size,
                    "max_seq_len": info.max_seq_len,
                    "max_observed_batch": m.max_observed_batch.load(Ordering::Relaxed),
                    "active_requests": m.active_requests.load(Ordering::Relaxed),
                    "queued_requests": m.queued_requests.load(Ordering::Relaxed),
                    "total_requests": m.requests_ok.load(Ordering::Relaxed) + m.requests_err.load(Ordering::Relaxed),
                    "total_batches": m.total_batches.load(Ordering::Relaxed),
                    "exec_mode": info.exec_mode,
                    "prefix_cache": info.prefix_cache_enabled,
                    "prefix_cache_hits": m.prefix_cache_hits.load(Ordering::Relaxed),
                    "prefix_tokens_reused": m.prefix_tokens_reused.load(Ordering::Relaxed),
                    "gpu": binfo.device_name,
                    "arch_tag": binfo.arch_tag,
                    "driver": binfo.driver_info,
                    "autotune_winner": info.autotune.winner_name,
                    "autotune_narrow_winner": info.autotune.narrow_winner_name,
                    "autotune_speedup_x": info.autotune.speedup_x,
                    "cartridge_ops": info.cartridge_ops,
                    "zero_sdk": true,
                    "zero_python": true
                });
                write_json(&mut stream, status_code, &payload, keep_alive)?;
            }
            ("GET", "/metrics") => {
                let info = &handle.info;
                let text = handle.metrics.render_prometheus(
                    served_name,
                    &info.backend_info.vendor,
                    &info.backend_info.backend_kind,
                );
                write_text(
                    &mut stream,
                    200,
                    "text/plain; version=0.0.4; charset=utf-8",
                    &text,
                    keep_alive,
                )?;
            }
            ("GET", "/v1/models") => {
                let payload = json!({
                    "object": "list",
                    "data": [{
                        "id": served_name,
                        "object": "model",
                        "owned_by": "airlith-zero-sdk"
                    }]
                });
                write_json(&mut stream, 200, &payload, keep_alive)?;
            }
            ("POST", "/v1/chat/completions") => {
                let is_stream = handle_chat_completions(&mut stream, &body, handle, served_name, keep_alive)?;
                if is_stream {
                    return Ok(());
                }
            }
            ("POST", "/v1/completions") => {
                let is_stream = handle_raw_completions(&mut stream, &body, handle, served_name, keep_alive)?;
                if is_stream {
                    return Ok(());
                }
            }
            _ => {
                write_json(&mut stream, 404, &json!({"error": "not found"}), keep_alive)?;
            }
        }

        if !keep_alive {
            return Ok(());
        }
    }
    Ok(())
}

fn handle_chat_completions(
    stream: &mut TcpStream,
    body: &[u8],
    handle: &EngineHandle,
    served_name: &str,
    keep_alive: bool,
) -> Result<bool, String> {
    let req: ChatRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            write_json(stream, 400, &json!({"error": {"message": format!("Invalid JSON: {e}")}}), keep_alive)?;
            return Ok(false);
        }
    };
    let max_tokens = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or(128)
        .min(handle.info.max_seq_len);
    let stream_mode = req.stream.unwrap_or(false);
    let include_usage = req.stream_options.as_ref().map(|s| s.include_usage).unwrap_or(false);
    let req_model = req.model.unwrap_or_else(|| served_name.to_string());
    let enable_thinking = req.enable_thinking.unwrap_or(false);

    let mut msgs: Vec<(String, String)> = req
        .messages
        .iter()
        .map(|m| (m.role.clone(), m.content_text()))
        .collect();

    // OpenAI Tools / Function Calling & JSON Schema FSM Constrained Decoding
    let mut tool_mode = false;
    let mut json_schema = req.response_format.as_ref().and_then(|rf| {
        match rf.get("type").and_then(|t| t.as_str()) {
            Some("json_schema") => {
                let s = rf.pointer("/json_schema/schema").or(Some(rf)).cloned()?;
                let is_empty_obj = s.get("type").and_then(|t| t.as_str()) == Some("object")
                    && s.get("properties").is_none()
                    && s.get("required").is_none();
                if is_empty_obj { None } else { Some(s) }
            }
            _ => None,
        }
    });
    if req
        .response_format
        .as_ref()
        .and_then(|rf| rf.get("type").and_then(|t| t.as_str()))
        == Some("json_object")
    {
        msgs.insert(
            0,
            (
                "system".to_string(),
                "Reply strictly with a single valid JSON object and no extra text or markdown."
                    .to_string(),
            ),
        );
    }

    if let Some(tools) = &req.tools {
        if !tools.is_empty() && json_schema.is_none() {
            let tool_names: Vec<Value> = tools
                .iter()
                .filter_map(|t| t.pointer("/function/name").cloned())
                .collect();
            if !tool_names.is_empty() {
                let tools_desc = serde_json::to_string(tools).unwrap_or_default();
                msgs.insert(
                    0,
                    (
                        "system".to_string(),
                        format!(
                            "You have access to these tools: {tools_desc}. Call the best matching tool by replying with a JSON object containing `tool_name` and `arguments`."
                        ),
                    ),
                );
                // If single tool has parameter schema, build exact typed schema for `arguments`!
                let arg_schema = if tools.len() == 1 {
                    tools[0]
                        .pointer("/function/parameters")
                        .cloned()
                        .unwrap_or_else(|| json!({"type": "object"}))
                } else {
                    json!({"type": "string"})
                };
                json_schema = Some(json!({
                    "type": "object",
                    "required": ["tool_name", "arguments"],
                    "properties": {
                        "tool_name": {"type": "string", "enum": tool_names},
                        "arguments": arg_schema
                    }
                }));
                tool_mode = true;
            }
        }
    }

    let sampling = SamplingParams {
        temperature: req.temperature.unwrap_or(0.0).clamp(0.0, 5.0),
        top_p: req.top_p.unwrap_or(1.0).clamp(0.01, 1.0),
        top_k: req.top_k.unwrap_or(0),
        min_p: req.min_p.unwrap_or(0.0).clamp(0.0, 1.0),
        repetition_penalty: req.repetition_penalty.unwrap_or(1.0).clamp(0.5, 3.0),
        presence_penalty: req.presence_penalty.unwrap_or(0.0).clamp(-2.0, 2.0),
        seed: make_seed(req.seed),
        stop_strings: parse_stop_strings(&req.stop),
    };

    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let id = format!("chatcmpl-airlith-{created}");

    let (resp_tx, resp_rx) = mpsc::channel();
    if let Err((code, msg)) = handle.submit(InferRequest {
        messages: msgs,
        raw_prompt: None,
        max_tokens,
        sampling,
        json_schema,
        enable_thinking,
        submitted_at: Instant::now(),
        resp_tx,
    }) {
        write_json(stream, code, &json!({"error": {"message": msg}}), keep_alive)?;
        return Ok(false);
    }

    if stream_mode && !tool_mode {
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        stream.write_all(hdr.as_bytes()).map_err(|e| e.to_string())?;
        let _ = stream.flush();

        let mut finish_reason = "stop";
        let mut usage_pair = (0usize, 0usize);
        for ev in resp_rx {
            match ev {
                StreamEvent::Token(piece) => {
                    let chunk = json!({
                        "id": id, "object": "chat.completion.chunk", "created": created, "model": req_model,
                        "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": null}]
                    });
                    if stream.write_all(format!("data: {chunk}\n\n").as_bytes()).is_err() || stream.flush().is_err() {
                        return Ok(true);
                    }
                }
                StreamEvent::Reasoning(piece) => {
                    let chunk = json!({
                        "id": id, "object": "chat.completion.chunk", "created": created, "model": req_model,
                        "choices": [{"index": 0, "delta": {"reasoning_content": piece}, "finish_reason": null}]
                    });
                    if stream.write_all(format!("data: {chunk}\n\n").as_bytes()).is_err() || stream.flush().is_err() {
                        return Ok(true);
                    }
                }
                StreamEvent::Done { prompt_tokens, completion_tokens, finish_reason: fr } => {
                    finish_reason = fr;
                    usage_pair = (prompt_tokens, completion_tokens);
                    break;
                }
                StreamEvent::Error(e) => {
                    eprintln!("[airlith-http] generation error: {e}");
                    break;
                }
            }
        }
        let final_chunk = json!({
            "id": id, "object": "chat.completion.chunk", "created": created, "model": req_model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]
        });
        let _ = stream.write_all(format!("data: {final_chunk}\n\n").as_bytes());
        if include_usage {
            let usage_chunk = json!({
                "id": id, "object": "chat.completion.chunk", "created": created, "model": req_model,
                "choices": [],
                "usage": {
                    "prompt_tokens": usage_pair.0,
                    "completion_tokens": usage_pair.1,
                    "total_tokens": usage_pair.0 + usage_pair.1
                }
            });
            let _ = stream.write_all(format!("data: {usage_chunk}\n\n").as_bytes());
        }
        let _ = stream.write_all(b"data: [DONE]\n\n");
        let _ = stream.flush();
        Ok(true)
    } else {
        let mut full = String::new();
        let mut reasoning = String::new();
        let mut prompt_toks = 0usize;
        let mut comp_toks = 0usize;
        let mut finish_reason = "stop";
        for ev in resp_rx {
            match ev {
                StreamEvent::Token(piece) => full.push_str(&piece),
                StreamEvent::Reasoning(piece) => reasoning.push_str(&piece),
                StreamEvent::Done { prompt_tokens, completion_tokens, finish_reason: fr } => {
                    prompt_toks = prompt_tokens;
                    comp_toks = completion_tokens;
                    finish_reason = fr;
                    break;
                }
                StreamEvent::Error(e) => {
                    write_json(stream, 500, &json!({"error": {"message": e}}), keep_alive)?;
                    return Ok(false);
                }
            }
        }

        let mut msg_obj = if tool_mode {
            if let Ok(parsed) = serde_json::from_str::<Value>(&full) {
                let tname = parsed.get("tool_name").and_then(|v| v.as_str()).unwrap_or("unknown");
                let args_val = parsed.get("arguments").cloned().unwrap_or(json!({}));
                let args_str = if let Some(s) = args_val.as_str() {
                    s.to_string()
                } else {
                    serde_json::to_string(&args_val).unwrap_or_else(|_| "{}".into())
                };
                finish_reason = "tool_calls";
                json!({
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": format!("call_airlith_{created}"),
                        "type": "function",
                        "function": {"name": tname, "arguments": args_str}
                    }]
                })
            } else {
                json!({"role": "assistant", "content": full})
            }
        } else {
            json!({"role": "assistant", "content": full})
        };
        if !reasoning.is_empty() {
            if let Some(m) = msg_obj.as_object_mut() {
                m.insert("reasoning_content".to_string(), Value::String(reasoning));
            }
        }

        let payload = json!({
            "id": id,
            "object": "chat.completion",
            "created": created,
            "model": req_model,
            "choices": [{
                "index": 0,
                "message": msg_obj,
                "finish_reason": finish_reason
            }],
            "usage": {
                "prompt_tokens": prompt_toks,
                "completion_tokens": comp_toks,
                "total_tokens": prompt_toks + comp_toks
            }
        });
        write_json(stream, 200, &payload, keep_alive)?;
        Ok(false)
    }
}

fn handle_raw_completions(
    stream: &mut TcpStream,
    body: &[u8],
    handle: &EngineHandle,
    served_name: &str,
    keep_alive: bool,
) -> Result<bool, String> {
    let req: CompletionRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            write_json(stream, 400, &json!({"error": {"message": format!("Invalid JSON: {e}")}}), keep_alive)?;
            return Ok(false);
        }
    };
    let prompt_str = match &req.prompt {
        Value::String(s) => s.clone(),
        Value::Array(arr) => arr.first().and_then(|v| v.as_str()).unwrap_or("").to_string(),
        _ => String::new(),
    };
    let max_tokens = req.max_tokens.unwrap_or(64).min(handle.info.max_seq_len);
    let stream_mode = req.stream.unwrap_or(false);
    let req_model = req.model.unwrap_or_else(|| served_name.to_string());
    let sampling = SamplingParams {
        temperature: req.temperature.unwrap_or(0.0).clamp(0.0, 5.0),
        top_p: req.top_p.unwrap_or(1.0).clamp(0.01, 1.0),
        top_k: req.top_k.unwrap_or(0),
        min_p: req.min_p.unwrap_or(0.0).clamp(0.0, 1.0),
        repetition_penalty: req.repetition_penalty.unwrap_or(1.0).clamp(0.5, 3.0),
        presence_penalty: req.presence_penalty.unwrap_or(0.0).clamp(-2.0, 2.0),
        seed: make_seed(req.seed),
        stop_strings: parse_stop_strings(&req.stop),
    };

    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let id = format!("cmpl-airlith-{created}");

    let (resp_tx, resp_rx) = mpsc::channel();
    if let Err((code, msg)) = handle.submit(InferRequest {
        messages: Vec::new(),
        raw_prompt: Some(prompt_str),
        max_tokens,
        sampling,
        json_schema: None,
        enable_thinking: false,
        submitted_at: Instant::now(),
        resp_tx,
    }) {
        write_json(stream, code, &json!({"error": {"message": msg}}), keep_alive)?;
        return Ok(false);
    }

    if stream_mode {
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        stream.write_all(hdr.as_bytes()).map_err(|e| e.to_string())?;
        let _ = stream.flush();
        for ev in resp_rx {
            match ev {
                StreamEvent::Token(piece) => {
                    let chunk = json!({
                        "id": id, "object": "text_completion", "created": created, "model": req_model,
                        "choices": [{"index": 0, "text": piece, "finish_reason": null}]
                    });
                    if stream.write_all(format!("data: {chunk}\n\n").as_bytes()).is_err() || stream.flush().is_err() {
                        return Ok(true);
                    }
                }
                StreamEvent::Done { .. } | StreamEvent::Error(_) => break,
                _ => {}
            }
        }
        let _ = stream.write_all(b"data: [DONE]\n\n");
        let _ = stream.flush();
        Ok(true)
    } else {
        let mut full = String::new();
        let mut prompt_toks = 0usize;
        let mut comp_toks = 0usize;
        let mut finish_reason = "stop";
        for ev in resp_rx {
            match ev {
                StreamEvent::Token(p) => full.push_str(&p),
                StreamEvent::Done { prompt_tokens, completion_tokens, finish_reason: fr } => {
                    prompt_toks = prompt_tokens;
                    comp_toks = completion_tokens;
                    finish_reason = fr;
                    break;
                }
                StreamEvent::Error(e) => {
                    write_json(stream, 500, &json!({"error": {"message": e}}), keep_alive)?;
                    return Ok(false);
                }
                _ => {}
            }
        }
        let payload = json!({
            "id": id, "object": "text_completion", "created": created, "model": req_model,
            "choices": [{"index": 0, "text": full, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": prompt_toks, "completion_tokens": comp_toks, "total_tokens": prompt_toks + comp_toks}
        });
        write_json(stream, 200, &payload, keep_alive)?;
        Ok(false)
    }
}

fn status_reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        413 => "Payload Too Large",
        503 => "Service Unavailable",
        _ => "Error",
    }
}

fn write_json(stream: &mut TcpStream, status: u16, body: &Value, keep_alive: bool) -> Result<(), String> {
    let data = serde_json::to_vec(body).map_err(|e| e.to_string())?;
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let hdr = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: {conn}\r\n\r\n",
        status_reason(status),
        data.len()
    );
    stream.write_all(hdr.as_bytes()).map_err(|e| e.to_string())?;
    stream.write_all(&data).map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())
}

fn write_text(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &str,
    keep_alive: bool,
) -> Result<(), String> {
    let data = body.as_bytes();
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let hdr = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: {conn}\r\n\r\n",
        status_reason(status),
        data.len()
    );
    stream.write_all(hdr.as_bytes()).map_err(|e| e.to_string())?;
    stream.write_all(data).map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())
}
