//! Production-Hardened OpenAI-Compatible HTTP/1.1 Server (v0.6.3).
//!
//! - Bounded worker thread pool (no unbounded thread-per-connection DoS)
//! - HTTP/1.1 Keep-Alive, `Transfer-Encoding: chunked`, `Expect: 100-continue`, CORS (`OPTIONS`),
//!   socket timeouts (30s read / 180s write), 4 MiB body cap (`413`)
//! - Constant-time Bearer API-key authentication (`--api-key` / `AIRLITH_API_KEY`) on `/v1/*`
//! - Full OpenAI Chat Completions (`/v1/chat/completions`), Raw Completions (`/v1/completions`),
//!   Models (`/v1/models`, `/v1/models/{id}`), context-aware Tools/Function Calling (both streaming
//!   and non-streaming), `reasoning_content`, `stream_options.include_usage`
//! - Native Prometheus `/metrics` + split `/health/live` & `/health/ready` + graceful `SIGTERM` drain!

use crate::crypto::ct_eq_str;
use crate::engine::{EngineHandle, InferRequest, StreamEvent};
use crate::sampler::SamplingParams;
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const MAX_BODY_BYTES: usize = 4 * 1024 * 1024; // 4 MiB request body cap
const DEFAULT_CHAT_MAX_TOKENS: usize = 512;
const DEFAULT_COMPLETION_MAX_TOKENS: usize = 128;
const MAX_AUTO_TOOLS_COUNT: usize = 4;
const PKG_VERSION: &str = env!("CARGO_PKG_VERSION");

static REQUEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn next_request_ids(prefix: &str) -> (u64, String, String) {
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let seq = REQUEST_SEQ.fetch_add(1, Ordering::Relaxed);
    (
        created,
        format!("{prefix}-airlith-{created}-{seq}"),
        format!("call_airlith_{created}_{seq}"),
    )
}

#[derive(Debug, Deserialize)]
struct ChatMessage {
    role: String,
    #[serde(default)]
    content: Value,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<Value>>,
}

impl ChatMessage {
    fn content_text(&self) -> String {
        let mut out = if let Some(s) = self.content.as_str() {
            s.to_string()
        } else if let Some(arr) = self.content.as_array() {
            let mut buf = String::new();
            for item in arr {
                if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                    buf.push_str(t);
                } else if let Some(t) = item.as_str() {
                    buf.push_str(t);
                }
            }
            buf
        } else {
            String::new()
        };

        // Preserve assistant tool_calls history when content is null/empty
        if out.is_empty() {
            if let Some(tcs) = &self.tool_calls {
                if !tcs.is_empty() {
                    out = serde_json::to_string(tcs).unwrap_or_default();
                }
            }
        }
        // Prefix tool response with tool name when provided
        if self.role == "tool" {
            if let Some(name) = &self.name {
                if !name.is_empty() && !out.is_empty() {
                    return format!("[tool:{name}] {out}");
                }
            }
        }
        out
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
    max_tokens: Option<i64>,
    max_completion_tokens: Option<i64>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i64>,
    min_p: Option<f32>,
    repetition_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    seed: Option<i64>,
    stop: Option<Value>,
    stream: Option<bool>,
    stream_options: Option<StreamOptions>,
    response_format: Option<Value>,
    tools: Option<Vec<Value>>,
    tool_choice: Option<Value>,
    enable_thinking: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct CompletionRequest {
    model: Option<String>,
    prompt: Value,
    max_tokens: Option<i64>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i64>,
    min_p: Option<f32>,
    repetition_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    seed: Option<i64>,
    stop: Option<Value>,
    stream: Option<bool>,
    stream_options: Option<StreamOptions>,
}

pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub served_name: String,
    pub http_workers: usize,
    pub api_key: Option<String>,
}

fn parse_positive_limit(primary: Option<i64>, fallback: Option<i64>, default: usize, cap: usize) -> usize {
    let chosen = primary
        .filter(|&v| v > 0)
        .or_else(|| fallback.filter(|&v| v > 0))
        .map(|v| v as usize)
        .unwrap_or(default);
    chosen.max(1).min(cap.max(1))
}

fn parse_top_k(opt: Option<i64>) -> usize {
    opt.filter(|&v| v > 0).map(|v| v as usize).unwrap_or(0)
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

fn make_seed(opt: Option<i64>) -> u64 {
    if let Some(s) = opt {
        if s >= 0 {
            return s as u64;
        }
    }
    let seq = REQUEST_SEQ.fetch_add(1, Ordering::Relaxed);
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x9e3779b97f4a7c15)
        ^ seq.wrapping_mul(0xa0761d6478bd642f)
}

#[derive(Debug, PartialEq)]
enum ToolPlan {
    Disabled,
    SkippedOversized { count: usize, bytes: usize },
    Active {
        system_prompt: String,
        json_schema: Value,
    },
    Error(String),
}

fn resolve_tools_policy(
    tools: Option<&[Value]>,
    tool_choice: Option<&Value>,
    has_explicit_schema: bool,
    max_seq_len: usize,
) -> ToolPlan {
    if has_explicit_schema {
        return ToolPlan::Disabled;
    }
    let Some(tools) = tools else {
        return ToolPlan::Disabled;
    };
    if tools.is_empty() {
        return ToolPlan::Disabled;
    }

    // Parse OpenAI `tool_choice`: "none" | "auto" | "required" | {"type":"function","function":{"name":...}}
    let mut forced = false;
    let mut named_fn: Option<String> = None;
    if let Some(tc) = tool_choice {
        if let Some(s) = tc.as_str() {
            if s.eq_ignore_ascii_case("none") {
                return ToolPlan::Disabled;
            } else if s.eq_ignore_ascii_case("required") {
                forced = true;
            }
        } else if let Some(name) = tc.pointer("/function/name").and_then(|v| v.as_str()) {
            forced = true;
            named_fn = Some(name.to_string());
        }
    }

    let selected: Vec<&Value> = if let Some(ref want) = named_fn {
        tools
            .iter()
            .filter(|t| t.pointer("/function/name").and_then(|v| v.as_str()) == Some(want.as_str()))
            .collect()
    } else {
        tools.iter().collect()
    };

    let tool_names: Vec<Value> = selected
        .iter()
        .filter_map(|t| t.pointer("/function/name").cloned())
        .collect();
    if tool_names.is_empty() {
        if let Some(want) = named_fn {
            return ToolPlan::Error(format!("Requested tool_choice function {want:?} not found in tools"));
        }
        return ToolPlan::Disabled;
    }

    let tools_desc = serde_json::to_string(&selected).unwrap_or_default();
    // Guard against oversized client-injected tool dumps (e.g. Open WebUI attaching 10K+ tokens
    // of built-in tools to a 2048-context model).
    // Roughly 4 bytes/token: `max_seq_len` bytes ≈ 25% of context window.
    let auto_byte_budget = max_seq_len.max(1024);
    let forced_byte_budget = max_seq_len.saturating_mul(3);

    if forced {
        if tools_desc.len() > forced_byte_budget {
            return ToolPlan::Error(format!(
                "Requested tools payload ({} bytes) exceeds model context budget (max_seq_len={}); reduce tools or increase --max-model-len",
                tools_desc.len(),
                max_seq_len
            ));
        }
    } else if selected.len() > MAX_AUTO_TOOLS_COUNT || tools_desc.len() > auto_byte_budget {
        return ToolPlan::SkippedOversized {
            count: selected.len(),
            bytes: tools_desc.len(),
        };
    }

    let arg_schema = if selected.len() == 1 {
        selected[0]
            .pointer("/function/parameters")
            .cloned()
            .unwrap_or_else(|| json!({"type": "object"}))
    } else {
        json!({"type": "string"})
    };

    let system_prompt = format!(
        "You have access to these tools: {tools_desc}. Call the best matching tool by replying with a JSON object containing `tool_name` and `arguments`."
    );
    let json_schema = json!({
        "type": "object",
        "required": ["tool_name", "arguments"],
        "properties": {
            "tool_name": {"type": "string", "enum": tool_names},
            "arguments": arg_schema
        }
    });

    ToolPlan::Active {
        system_prompt,
        json_schema,
    }
}

fn read_chunked_body<R: BufRead>(reader: &mut R, max_bytes: usize) -> Result<Vec<u8>, u16> {
    let mut out = Vec::new();
    loop {
        let mut size_line = String::new();
        if reader.read_line(&mut size_line).map_err(|_| 400u16)? == 0 {
            return Err(400);
        }
        let hex_part = size_line.split(';').next().unwrap_or("").trim();
        let chunk_size = usize::from_str_radix(hex_part, 16).map_err(|_| 400u16)?;
        if chunk_size == 0 {
            // Drain optional trailers until empty CRLF line
            loop {
                let mut trailer = String::new();
                if reader.read_line(&mut trailer).unwrap_or(0) == 0 {
                    break;
                }
                if trailer.trim().is_empty() {
                    break;
                }
            }
            return Ok(out);
        }
        if out.len().saturating_add(chunk_size) > max_bytes {
            return Err(413);
        }
        let prev = out.len();
        out.resize(prev + chunk_size, 0);
        reader.read_exact(&mut out[prev..]).map_err(|_| 400u16)?;
        // Consume trailing CRLF after chunk data
        let mut crlf = [0u8; 2];
        if reader.read_exact(&mut crlf).is_err() {
            return Err(400);
        }
    }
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
        "[airlith-http] Listening on http://{addr} (v{PKG_VERSION}, model={}, quant={}, kv={}, max_batch={}, workers={}, auth={})",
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
        // Ignore leading empty CRLF lines between keep-alive requests (RFC 9112 §2.2)
        let mut request_line = String::new();
        loop {
            request_line.clear();
            match reader.read_line(&mut request_line) {
                Ok(0) => return Ok(()),
                Ok(_) if request_line.trim().is_empty() => continue,
                Ok(_) => break,
                Err(_) => return Ok(()),
            }
        }
        let parts: Vec<&str> = request_line.split_whitespace().collect();
        if parts.len() < 2 {
            return Ok(());
        }
        let method = parts[0];
        let raw_path = parts[1];
        let path_no_query = raw_path.split('?').next().unwrap_or(raw_path);
        let path = if path_no_query.len() > 1 {
            path_no_query.trim_end_matches('/')
        } else {
            path_no_query
        };

        let mut content_len = 0usize;
        let mut is_chunked = false;
        let mut expect_continue = false;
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
                } else if k.eq_ignore_ascii_case("transfer-encoding")
                    && val.to_ascii_lowercase().contains("chunked")
                {
                    is_chunked = true;
                } else if k.eq_ignore_ascii_case("expect")
                    && val.to_ascii_lowercase().contains("100-continue")
                {
                    expect_continue = true;
                } else if k.eq_ignore_ascii_case("authorization") {
                    auth_header = Some(val.to_string());
                } else if k.eq_ignore_ascii_case("connection")
                    && val.to_ascii_lowercase().contains("close")
                {
                    client_wants_close = true;
                }
            }
        }

        if !is_chunked && content_len > MAX_BODY_BYTES {
            let _ = write_json(
                &mut stream,
                413,
                &json!({"error": {"message": "Request body exceeds 4 MiB limit"}}),
                false,
            );
            return Ok(());
        }

        if expect_continue {
            let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
            let _ = stream.flush();
        }

        let body = if is_chunked {
            match read_chunked_body(&mut reader, MAX_BODY_BYTES) {
                Ok(b) => b,
                Err(code) => {
                    let msg = if code == 413 {
                        "Chunked request body exceeds 4 MiB limit"
                    } else {
                        "Malformed chunked request body"
                    };
                    let _ = write_json(&mut stream, code, &json!({"error": {"message": msg}}), false);
                    return Ok(());
                }
            }
        } else {
            let mut buf = vec![0u8; content_len];
            if content_len > 0 && reader.read_exact(&mut buf).is_err() {
                return Ok(());
            }
            buf
        };

        let keep_alive = !client_wants_close && !shutdown.load(Ordering::Relaxed);

        // Handle CORS preflight BEFORE auth so browser / webview clients work with Bearer auth
        if method == "OPTIONS" {
            write_cors_preflight(&mut stream, keep_alive)?;
            if !keep_alive {
                return Ok(());
            }
            continue;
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
                        keep_alive,
                    );
                    if !keep_alive {
                        return Ok(());
                    }
                    continue;
                }
            }
        }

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
                    &json!({"status": "ready", "model": served_name, "version": PKG_VERSION}),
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
                    "version": PKG_VERSION,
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
            ("GET", p) if p.starts_with("/v1/models/") => {
                let requested = &p["/v1/models/".len()..];
                if requested == served_name {
                    let payload = json!({
                        "id": served_name,
                        "object": "model",
                        "owned_by": "airlith-zero-sdk"
                    });
                    write_json(&mut stream, 200, &payload, keep_alive)?;
                } else {
                    write_json(
                        &mut stream,
                        404,
                        &json!({"error": {"message": format!("Model {requested:?} not found"), "type": "invalid_request_error"}}),
                        keep_alive,
                    )?;
                }
            }
            ("POST", "/v1/chat/completions") | ("POST", "/chat/completions") => {
                let is_stream = handle_chat_completions(&mut stream, &body, handle, served_name, keep_alive)?;
                if is_stream {
                    return Ok(());
                }
            }
            ("POST", "/v1/completions") | ("POST", "/completions") => {
                let is_stream = handle_raw_completions(&mut stream, &body, handle, served_name, keep_alive)?;
                if is_stream {
                    return Ok(());
                }
            }
            _ => {
                write_json(
                    &mut stream,
                    404,
                    &json!({"error": {"message": "not found", "type": "invalid_request_error"}}),
                    keep_alive,
                )?;
            }
        }

        if !keep_alive {
            return Ok(());
        }
    }
    Ok(())
}

fn build_tool_call_from_json(full: &str, call_id: &str) -> Option<(String, String, Value)> {
    let parsed = serde_json::from_str::<Value>(full).ok()?;
    let tname = parsed.get("tool_name").and_then(|v| v.as_str())?.to_string();
    let args_val = parsed.get("arguments").cloned().unwrap_or(json!({}));
    let args_str = if let Some(s) = args_val.as_str() {
        s.to_string()
    } else {
        serde_json::to_string(&args_val).unwrap_or_else(|_| "{}".into())
    };
    let tc = json!({
        "index": 0,
        "id": call_id,
        "type": "function",
        "function": {"name": tname, "arguments": args_str}
    });
    Some((tname, args_str, tc))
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
            write_json(
                stream,
                400,
                &json!({"error": {"message": format!("Invalid JSON: {e}"), "type": "invalid_request_error"}}),
                keep_alive,
            )?;
            return Ok(false);
        }
    };
    if req.messages.is_empty() {
        write_json(
            stream,
            400,
            &json!({"error": {"message": "messages must not be empty", "type": "invalid_request_error"}}),
            keep_alive,
        )?;
        return Ok(false);
    }

    let max_tokens = parse_positive_limit(
        req.max_completion_tokens,
        req.max_tokens,
        DEFAULT_CHAT_MAX_TOKENS,
        handle.info.max_seq_len,
    );
    let stream_mode = req.stream.unwrap_or(false);
    let include_usage = req.stream_options.as_ref().map(|s| s.include_usage).unwrap_or(false);
    let req_model = req.model.unwrap_or_else(|| served_name.to_string());
    let enable_thinking = req.enable_thinking.unwrap_or(false);

    let mut msgs: Vec<(String, String)> = req
        .messages
        .iter()
        .map(|m| (m.role.clone(), m.content_text()))
        .collect();

    // OpenAI JSON Schema FSM Constrained Decoding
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

    // Context-aware OpenAI Tools / Function Calling policy
    match resolve_tools_policy(
        req.tools.as_deref(),
        req.tool_choice.as_ref(),
        json_schema.is_some(),
        handle.info.max_seq_len,
    ) {
        ToolPlan::Disabled => {}
        ToolPlan::SkippedOversized { count, bytes } => {
            eprintln!(
                "[airlith-http] Skipping oversized auto tools payload ({count} tools, {bytes} bytes > max_seq_len={} budget) to preserve chat context",
                handle.info.max_seq_len
            );
        }
        ToolPlan::Error(msg) => {
            write_json(
                stream,
                400,
                &json!({"error": {"message": msg, "type": "invalid_request_error"}}),
                keep_alive,
            )?;
            return Ok(false);
        }
        ToolPlan::Active {
            system_prompt,
            json_schema: tool_schema,
        } => {
            msgs.insert(0, ("system".to_string(), system_prompt));
            json_schema = Some(tool_schema);
            tool_mode = true;
        }
    }

    let sampling = SamplingParams {
        temperature: req.temperature.unwrap_or(0.0).clamp(0.0, 5.0),
        top_p: req.top_p.unwrap_or(1.0).clamp(0.01, 1.0),
        top_k: parse_top_k(req.top_k),
        min_p: req.min_p.unwrap_or(0.0).clamp(0.0, 1.0),
        repetition_penalty: req.repetition_penalty.unwrap_or(1.0).clamp(0.5, 3.0),
        presence_penalty: req.presence_penalty.unwrap_or(0.0).clamp(-2.0, 2.0),
        seed: make_seed(req.seed),
        stop_strings: parse_stop_strings(&req.stop),
    };

    let (created, id, call_id) = next_request_ids("chatcmpl");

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
        write_sse_headers(stream)?;

        let mut finish_reason = "stop";
        let mut usage_pair = (0usize, 0usize);
        let mut sent_role = false;
        for ev in resp_rx {
            match ev {
                StreamEvent::Token(piece) => {
                    let delta = if !sent_role {
                        sent_role = true;
                        json!({"role": "assistant", "content": piece})
                    } else {
                        json!({"content": piece})
                    };
                    let chunk = json!({
                        "id": id, "object": "chat.completion.chunk", "created": created, "model": req_model,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": null}]
                    });
                    if stream.write_all(format!("data: {chunk}\n\n").as_bytes()).is_err() || stream.flush().is_err() {
                        return Ok(true);
                    }
                }
                StreamEvent::Reasoning(piece) => {
                    let delta = if !sent_role {
                        sent_role = true;
                        json!({"role": "assistant", "reasoning_content": piece})
                    } else {
                        json!({"reasoning_content": piece})
                    };
                    let chunk = json!({
                        "id": id, "object": "chat.completion.chunk", "created": created, "model": req_model,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": null}]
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

        // Streamed tool_calls response (compliant with OpenAI SSE tool_calls delta spec!)
        if stream_mode && tool_mode {
            write_sse_headers(stream)?;
            if let Some((_, _, tc_delta)) = build_tool_call_from_json(&full, &call_id) {
                finish_reason = "tool_calls";
                let first = json!({
                    "id": id, "object": "chat.completion.chunk", "created": created, "model": req_model,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": null, "tool_calls": [tc_delta]}, "finish_reason": null}]
                });
                let _ = stream.write_all(format!("data: {first}\n\n").as_bytes());
            } else {
                let first = json!({
                    "id": id, "object": "chat.completion.chunk", "created": created, "model": req_model,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": full}, "finish_reason": null}]
                });
                let _ = stream.write_all(format!("data: {first}\n\n").as_bytes());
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
                        "prompt_tokens": prompt_toks,
                        "completion_tokens": comp_toks,
                        "total_tokens": prompt_toks + comp_toks
                    }
                });
                let _ = stream.write_all(format!("data: {usage_chunk}\n\n").as_bytes());
            }
            let _ = stream.write_all(b"data: [DONE]\n\n");
            let _ = stream.flush();
            return Ok(true);
        }

        let mut msg_obj = if tool_mode {
            if let Some((tname, args_str, _)) = build_tool_call_from_json(&full, &call_id) {
                finish_reason = "tool_calls";
                json!({
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": call_id,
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
            write_json(
                stream,
                400,
                &json!({"error": {"message": format!("Invalid JSON: {e}"), "type": "invalid_request_error"}}),
                keep_alive,
            )?;
            return Ok(false);
        }
    };
    let prompt_str = match &req.prompt {
        Value::String(s) => s.clone(),
        Value::Array(arr) => arr.first().and_then(|v| v.as_str()).unwrap_or("").to_string(),
        _ => String::new(),
    };
    if prompt_str.is_empty() {
        write_json(
            stream,
            400,
            &json!({"error": {"message": "prompt must not be empty", "type": "invalid_request_error"}}),
            keep_alive,
        )?;
        return Ok(false);
    }
    let max_tokens = parse_positive_limit(
        req.max_tokens,
        None,
        DEFAULT_COMPLETION_MAX_TOKENS,
        handle.info.max_seq_len,
    );
    let stream_mode = req.stream.unwrap_or(false);
    let include_usage = req.stream_options.as_ref().map(|s| s.include_usage).unwrap_or(false);
    let req_model = req.model.unwrap_or_else(|| served_name.to_string());
    let sampling = SamplingParams {
        temperature: req.temperature.unwrap_or(0.0).clamp(0.0, 5.0),
        top_p: req.top_p.unwrap_or(1.0).clamp(0.01, 1.0),
        top_k: parse_top_k(req.top_k),
        min_p: req.min_p.unwrap_or(0.0).clamp(0.0, 1.0),
        repetition_penalty: req.repetition_penalty.unwrap_or(1.0).clamp(0.5, 3.0),
        presence_penalty: req.presence_penalty.unwrap_or(0.0).clamp(-2.0, 2.0),
        seed: make_seed(req.seed),
        stop_strings: parse_stop_strings(&req.stop),
    };

    let (created, id, _) = next_request_ids("cmpl");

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
        write_sse_headers(stream)?;
        let mut finish_reason = "stop";
        let mut usage_pair = (0usize, 0usize);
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
                StreamEvent::Done { prompt_tokens, completion_tokens, finish_reason: fr } => {
                    finish_reason = fr;
                    usage_pair = (prompt_tokens, completion_tokens);
                    break;
                }
                StreamEvent::Error(_) => break,
                _ => {}
            }
        }
        let final_chunk = json!({
            "id": id, "object": "text_completion", "created": created, "model": req_model,
            "choices": [{"index": 0, "text": "", "finish_reason": finish_reason}]
        });
        let _ = stream.write_all(format!("data: {final_chunk}\n\n").as_bytes());
        if include_usage {
            let usage_chunk = json!({
                "id": id, "object": "text_completion", "created": created, "model": req_model,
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
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        413 => "Payload Too Large",
        503 => "Service Unavailable",
        _ => "Error",
    }
}

fn write_sse_headers(stream: &mut TcpStream) -> Result<(), String> {
    let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
    stream.write_all(hdr.as_bytes()).map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())
}

fn write_cors_preflight(stream: &mut TcpStream, keep_alive: bool) -> Result<(), String> {
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let hdr = format!(
        "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Authorization, Content-Type, X-Requested-With\r\nAccess-Control-Max-Age: 86400\r\nContent-Length: 0\r\nConnection: {conn}\r\n\r\n"
    );
    stream.write_all(hdr.as_bytes()).map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())
}

fn write_json(stream: &mut TcpStream, status: u16, body: &Value, keep_alive: bool) -> Result<(), String> {
    let data = serde_json::to_vec(body).map_err(|e| e.to_string())?;
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let hdr = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {}\r\nConnection: {conn}\r\n\r\n",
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
        "HTTP/1.1 {status} {}\r\nContent-Type: {content_type}\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {}\r\nConnection: {conn}\r\n\r\n",
        status_reason(status),
        data.len()
    );
    stream.write_all(hdr.as_bytes()).map_err(|e| e.to_string())?;
    stream.write_all(data).map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::truncate_prompt_preserving_tail;
    use std::io::Cursor;

    #[test]
    fn chunked_body_decoder_parses_and_enforces_limit() {
        let raw = b"5;ext=1\r\nhello\r\n6\r\n world\r\n0\r\nX-Trailer: ok\r\n\r\n";
        let mut cursor = Cursor::new(&raw[..]);
        let decoded = read_chunked_body(&mut cursor, 1024).expect("chunked decode");
        assert_eq!(decoded, b"hello world");

        let big = b"a\r\n0123456789\r\n0\r\n\r\n";
        let mut cur2 = Cursor::new(&big[..]);
        assert_eq!(read_chunked_body(&mut cur2, 5), Err(413));
    }

    #[test]
    fn open_webui_oversized_tools_skipped_while_compact_tools_stay_active() {
        let small_tool = vec![json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {"type": "object", "required": ["city"], "properties": {"city": {"type": "string"}}}
            }
        })];
        match resolve_tools_policy(Some(&small_tool), None, false, 2048) {
            ToolPlan::Active { .. } => {}
            other => panic!("expected Active for compact single tool, got {other:?}"),
        }

        // `tool_choice: "none"` disables tools completely
        assert_eq!(
            resolve_tools_policy(Some(&small_tool), Some(&json!("none")), false, 2048),
            ToolPlan::Disabled
        );

        // Simulate Open WebUI injecting 12 large built-in tools (> 2048 byte auto budget)
        let huge_tools: Vec<Value> = (0..12)
            .map(|i| {
                json!({
                    "type": "function",
                    "function": {
                        "name": format!("builtin_tool_{i}"),
                        "description": "x".repeat(400),
                        "parameters": {"type": "object"}
                    }
                })
            })
            .collect();
        match resolve_tools_policy(Some(&huge_tools), Some(&json!("auto")), false, 2048) {
            ToolPlan::SkippedOversized { count, bytes } => {
                assert_eq!(count, 12);
                assert!(bytes > 2048);
            }
            other => panic!("expected SkippedOversized for 12 huge tools, got {other:?}"),
        }

        // Explicit `tool_choice: "required"` with oversized tools returns clear 400 error
        match resolve_tools_policy(Some(&huge_tools), Some(&json!("required")), false, 1024) {
            ToolPlan::Error(msg) => assert!(msg.contains("exceeds model context budget")),
            other => panic!("expected Error for oversized required tools, got {other:?}"),
        }
    }

    #[test]
    fn negative_sentinel_params_and_multimodal_content_parse_cleanly() {
        let payload = json!({
            "model": "qwen2.5-0.5b",
            "messages": [
                {"role": "developer", "content": "Be brief."},
                {"role": "user", "content": [{"type": "text", "text": "Hi "}, {"type": "text", "text": "there"}]},
                {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "ping", "arguments": "{}"}}]},
                {"role": "tool", "name": "ping", "content": "pong"}
            ],
            "max_tokens": -1,
            "top_k": -1,
            "seed": -1
        });
        let req: ChatRequest = serde_json::from_value(payload).expect("must accept -1 sentinels");
        assert_eq!(req.messages[1].content_text(), "Hi there");
        assert!(req.messages[2].content_text().contains("ping"));
        assert_eq!(req.messages[3].content_text(), "[tool:ping] pong");
        assert_eq!(
            parse_positive_limit(req.max_completion_tokens, req.max_tokens, 512, 2048),
            512
        );
        assert_eq!(parse_top_k(req.top_k), 0);
    }

    #[test]
    fn left_truncation_preserves_bos_latest_turn_and_reply_headroom() {
        let mut ids: Vec<u32> = std::iter::once(1u32).chain(10u32..3010u32).collect();
        let trimmed = truncate_prompt_preserving_tail(&mut ids, 2048, 256, true, 1);
        assert!(trimmed);
        // Reserved 256 reply tokens -> 1792 prompt tokens (BOS + last 1791 tokens)
        assert_eq!(ids.len(), 1792);
        assert_eq!(ids[0], 1);
        assert_eq!(*ids.last().unwrap(), 3009);
    }

    #[test]
    fn request_ids_are_strictly_unique() {
        let (_, id1, c1) = next_request_ids("chatcmpl");
        let (_, id2, c2) = next_request_ids("chatcmpl");
        assert_ne!(id1, id2);
        assert_ne!(c1, c2);
    }
}
