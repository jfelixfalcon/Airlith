//! Production-Hardened OpenAI-Compatible HTTP/1.1 Server (v0.7.0).
//!
//! - Bounded worker thread pool, HTTP/1.1 Keep-Alive, `Transfer-Encoding: chunked`,
//!   `Expect: 100-continue`, CORS (`OPTIONS`), socket timeouts, 4 MiB body cap (`413`)
//! - Constant-time Bearer API-key auth on `/v1/*` + separate opt-in admin token on `/v1/admin/*`
//! - OpenAI Chat (`/v1/chat/completions`), Raw Completions (`/v1/completions`),
//!   Embeddings (`/v1/embeddings` float + base64 + Matryoshka dimensions),
//!   Models (`/v1/models`, `/v1/models/{id}`), Authenticated Status (`/v1/status`),
//!   and Opt-In Model Hot-Swap (`/v1/admin/load`, `/v1/admin/models`, `/v1/admin/prefix/unpin`)
//! - Constrained decoding: Typed JSON Schema FSM (with string `pattern`), DFA Regex, & EBNF/GBNF
//! - W3C `traceparent` propagation, `X-Trace-ID` echo, & optional zero-dep OTLP/HTTP JSON tracing!

use crate::backend::QuantMode;
use crate::crypto::{base64_encode, ct_eq_str};
use crate::engine::{
    append_system_guidance, EmbedRequest, EngineHandle, HotSwapRequest, InferRequest, StreamEvent,
};
use crate::sampler::{SamplingParams, TokenConstraint};
use crate::tracing::{end_unix_nanos, OtlpTracer, SpanRecord, TraceContext};
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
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

        if out.is_empty() {
            if let Some(tcs) = &self.tool_calls {
                if !tcs.is_empty() {
                    out = serde_json::to_string(tcs).unwrap_or_default();
                }
            }
        }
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
    guided_regex: Option<String>,
    guided_grammar: Option<String>,
    prompt_cache_key: Option<String>,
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
    guided_regex: Option<String>,
    guided_grammar: Option<String>,
    prompt_cache_key: Option<String>,
}

#[derive(Debug, Deserialize)]
struct EmbeddingsRequest {
    model: Option<String>,
    input: Value,
    encoding_format: Option<String>,
    dimensions: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct AdminLoadRequest {
    model_path: String,
    served_model_name: Option<String>,
    quant: Option<String>,
    max_model_len: Option<usize>,
    max_batch_size: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct AdminUnpinRequest {
    prompt_cache_key: String,
}

pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub http_workers: usize,
    pub api_key: Option<String>,
    pub admin_api_enabled: bool,
    pub admin_key: Option<String>,
    pub models_root: PathBuf,
    pub tracer: OtlpTracer,
}

struct SharedServerCtx {
    api_key: Option<String>,
    admin_api_enabled: bool,
    admin_key: Option<String>,
    models_root: PathBuf,
    tracer: OtlpTracer,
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
    has_explicit_constraint: bool,
    max_seq_len: usize,
) -> ToolPlan {
    if has_explicit_constraint {
        return ToolPlan::Disabled;
    }
    let Some(tools) = tools else {
        return ToolPlan::Disabled;
    };
    if tools.is_empty() {
        return ToolPlan::Disabled;
    }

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
        let mut crlf = [0u8; 2];
        if reader.read_exact(&mut crlf).is_err() {
            return Err(400);
        }
    }
}

fn resolve_confined_model_path(models_root: &Path, requested: &str) -> Result<PathBuf, (u16, String)> {
    let req = requested.trim();
    if req.is_empty() || req.contains('\0') {
        return Err((400, "model_path must not be empty".into()));
    }
    let root_canon = std::fs::canonicalize(models_root).map_err(|e| {
        (
            500,
            format!("models_root {} cannot be resolved: {e}", models_root.display()),
        )
    })?;
    let req_path = Path::new(req);
    let candidate = if req_path.is_absolute() {
        req_path.to_path_buf()
    } else {
        root_canon.join(req_path)
    };
    let target_canon = std::fs::canonicalize(&candidate)
        .map_err(|_| (404, format!("Requested model path {req:?} does not exist")))?;
    if target_canon != root_canon && !target_canon.starts_with(&root_canon) {
        return Err((
            403,
            format!(
                "Security violation: model_path {req:?} escapes allowed models root"
            ),
        ));
    }
    Ok(target_canon)
}

fn list_available_models(models_root: &Path) -> Vec<Value> {
    let mut found = Vec::new();
    let Ok(rd) = std::fs::read_dir(models_root) else {
        return found;
    };
    let mut entries: Vec<_> = rd.filter_map(|e| e.ok()).map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        if p.is_file()
            && p.extension()
                .and_then(|s| s.to_str())
                .map(|e| e.eq_ignore_ascii_case("airpack"))
                .unwrap_or(false)
        {
            let size_bytes = p.metadata().map(|m| m.len()).unwrap_or(0);
            found.push(json!({
                "name": name,
                "path": p.display().to_string(),
                "format": "airpack",
                "size_bytes": size_bytes
            }));
        } else if p.is_dir()
            && (p.join("architecture.airgraph").is_file()
                || p.join("architecture.tgraph").is_file()
                || p.join("model.airpack").is_file())
        {
            let fmt = if p.join("model.airpack").is_file() && !p.join("architecture.airgraph").is_file() {
                "airpack"
            } else {
                "airgraph"
            };
            found.push(json!({
                "name": name,
                "path": p.display().to_string(),
                "format": fmt
            }));
        }
    }
    found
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

    let info = handle.snapshot_info();
    let workers = cfg.http_workers.clamp(4, 256);
    eprintln!(
        "[airlith-http] Listening on http://{addr} (v{PKG_VERSION}, model={}, task={}, quant={}, kv={}, max_batch={}, workers={}, auth={}, admin_api={}, otlp={})",
        info.served_name,
        info.task,
        info.quant_mode.as_str(),
        info.kv_dtype,
        info.max_batch_size,
        workers,
        cfg.api_key.is_some(),
        cfg.admin_api_enabled,
        cfg.tracer.is_enabled()
    );

    let (conn_tx, conn_rx) = mpsc::channel::<TcpStream>();
    let shared_rx = Arc::new(Mutex::new(conn_rx));
    let ctx = Arc::new(SharedServerCtx {
        api_key: cfg.api_key,
        admin_api_enabled: cfg.admin_api_enabled,
        admin_key: cfg.admin_key,
        models_root: cfg.models_root,
        tracer: cfg.tracer,
    });

    let mut worker_handles = Vec::with_capacity(workers);
    for w_idx in 0..workers {
        let rx = Arc::clone(&shared_rx);
        let h = handle.clone();
        let c = Arc::clone(&ctx);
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
                    let _ = handle_connection(stream, &h, &c, &sd);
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

fn extract_bearer(auth_header: Option<&str>) -> &str {
    auth_header
        .and_then(|h| h.strip_prefix("Bearer ").or_else(|| h.strip_prefix("bearer ")))
        .unwrap_or("")
}

fn handle_connection(
    mut stream: TcpStream,
    handle: &EngineHandle,
    ctx: &SharedServerCtx,
    shutdown: &AtomicBool,
) -> Result<(), String> {
    let mut reader = BufReader::new(stream.try_clone().map_err(|e| e.to_string())?);

    for _ in 0..64 {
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
        let mut traceparent_hdr: Option<String> = None;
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
                } else if k.eq_ignore_ascii_case("traceparent") {
                    traceparent_hdr = Some(val.to_string());
                } else if k.eq_ignore_ascii_case("connection")
                    && val.to_ascii_lowercase().contains("close")
                {
                    client_wants_close = true;
                }
            }
        }

        let trace = TraceContext::from_traceparent_header(traceparent_hdr.as_deref());

        if !is_chunked && content_len > MAX_BODY_BYTES {
            let _ = write_json(
                &mut stream,
                413,
                &json!({"error": {"message": "Request body exceeds 4 MiB limit"}}),
                false,
                &trace,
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
                    let _ = write_json(&mut stream, code, &json!({"error": {"message": msg}}), false, &trace);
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

        if method == "OPTIONS" {
            write_cors_preflight(&mut stream, keep_alive, &trace)?;
            if !keep_alive {
                return Ok(());
            }
            continue;
        }

        // Admin API auth (/v1/admin/*): strictly opt-in and uses dedicated --admin-key!
        if path.starts_with("/v1/admin/") || path == "/v1/admin" {
            if !ctx.admin_api_enabled {
                let _ = write_json(
                    &mut stream,
                    404,
                    &json!({"error": {"message": "Admin API is disabled (pass --enable-admin-api --admin-key ...)", "type": "not_found"}}),
                    keep_alive,
                    &trace,
                );
                if !keep_alive {
                    return Ok(());
                }
                continue;
            }
            let Some(ref expected_admin) = ctx.admin_key else {
                let _ = write_json(
                    &mut stream,
                    403,
                    &json!({"error": {"message": "Admin API requires --admin-key to be configured", "type": "authentication_error"}}),
                    keep_alive,
                    &trace,
                );
                if !keep_alive {
                    return Ok(());
                }
                continue;
            };
            let provided = extract_bearer(auth_header.as_deref());
            if !ct_eq_str(provided, expected_admin) {
                let _ = write_json(
                    &mut stream,
                    401,
                    &json!({"error": {"message": "Invalid or missing Admin Bearer token", "type": "authentication_error"}}),
                    keep_alive,
                    &trace,
                );
                if !keep_alive {
                    return Ok(());
                }
                continue;
            }
        } else if path.starts_with("/v1/") {
            if let Some(ref expected_key) = ctx.api_key {
                let provided = extract_bearer(auth_header.as_deref());
                if !ct_eq_str(provided, expected_key) {
                    let _ = write_json(
                        &mut stream,
                        401,
                        &json!({"error": {"message": "Invalid or missing Bearer API key", "type": "authentication_error"}}),
                        keep_alive,
                        &trace,
                    );
                    if !keep_alive {
                        return Ok(());
                    }
                    continue;
                }
            }
        }

        let info = handle.snapshot_info();
        let served_name = info.served_name.as_str();

        match (method, path) {
            ("GET", "/health/live") => {
                write_json(&mut stream, 200, &json!({"status": "alive"}), keep_alive, &trace)?;
            }
            ("GET", "/health/ready") => {
                if handle.draining.load(Ordering::Relaxed) {
                    write_json(&mut stream, 503, &json!({"status": "draining"}), false, &trace)?;
                    return Ok(());
                }
                if handle.swapping.load(Ordering::Relaxed) {
                    write_json(&mut stream, 503, &json!({"status": "swapping"}), keep_alive, &trace)?;
                    continue;
                }
                write_json(
                    &mut stream,
                    200,
                    &json!({"status": "ready", "model": served_name, "version": PKG_VERSION}),
                    keep_alive,
                    &trace,
                )?;
            }
            ("GET", "/health") => {
                let binfo = &info.backend_info;
                let m = &handle.metrics;
                let unavail = handle.draining.load(Ordering::Relaxed) || handle.swapping.load(Ordering::Relaxed);
                let status_code = if unavail { 503 } else { 200 };
                let prompt_tot = m.prompt_tokens_total.load(Ordering::Relaxed);
                let reused_tot = m.prefix_tokens_reused.load(Ordering::Relaxed);
                let hit_ratio = if prompt_tot > 0 {
                    (reused_tot as f64) / (prompt_tot as f64)
                } else {
                    0.0
                };
                let payload = json!({
                    "status": if status_code == 200 { "ok" } else if handle.swapping.load(Ordering::Relaxed) { "swapping" } else { "draining" },
                    "engine": "airlith-multivendor-zero-sdk",
                    "version": PKG_VERSION,
                    "model": served_name,
                    "model_type": info.model_type,
                    "task": info.task,
                    "chat_template": info.chat_template,
                    "unique_head_dims": info.unique_head_dims,
                    "kv_layers": info.kv_layers,
                    "kv_dtype": info.kv_dtype,
                    "kv_blocks_total": info.kv_total_blocks,
                    "kv_blocks_active": m.kv_blocks_active.load(Ordering::Relaxed),
                    "kv_blocks_cached": m.kv_blocks_cached.load(Ordering::Relaxed),
                    "kv_blocks_pinned": m.kv_blocks_pinned.load(Ordering::Relaxed),
                    "kv_shared_refs": m.kv_shared_refs.load(Ordering::Relaxed),
                    "vram_used_bytes": m.vram_used_bytes.load(Ordering::Relaxed),
                    "vram_total_bytes": m.vram_total_bytes.load(Ordering::Relaxed),
                    "host_offloaded_embeds": info.host_offloaded_embeds,
                    "host_embed_mmap": info.host_embed_mmap,
                    "weight_cache_hit": info.weight_cache_hit,
                    "airpack_loaded": info.airpack_loaded,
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
                    "prompt_tokens_total": prompt_tot,
                    "exec_mode": info.exec_mode,
                    "prefix_cache": info.prefix_cache_enabled,
                    "prefix_cache_hits": m.prefix_cache_hits.load(Ordering::Relaxed),
                    "prefix_tokens_reused": reused_tot,
                    "prefix_cache_hit_ratio": hit_ratio,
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
                write_json(&mut stream, status_code, &payload, keep_alive, &trace)?;
            }
            ("GET", "/v1/status") => {
                let binfo = &info.backend_info;
                let m = &handle.metrics;
                let vram_used = m.vram_used_bytes.load(Ordering::Relaxed);
                let vram_total = m.vram_total_bytes.load(Ordering::Relaxed);
                let prompt_tot = m.prompt_tokens_total.load(Ordering::Relaxed);
                let reused_tot = m.prefix_tokens_reused.load(Ordering::Relaxed);
                let hit_ratio = if prompt_tot > 0 {
                    (reused_tot as f64) / (prompt_tot as f64)
                } else {
                    0.0
                };
                let kv_tot = info.kv_total_blocks;
                let kv_act = m.kv_blocks_active.load(Ordering::Relaxed);
                let kv_usage = if kv_tot > 0 { (kv_act as f64) / (kv_tot as f64) } else { 0.0 };
                let state = if handle.draining.load(Ordering::Relaxed) {
                    "draining"
                } else if handle.swapping.load(Ordering::Relaxed) {
                    "swapping"
                } else {
                    "ready"
                };
                let payload = json!({
                    "status": state,
                    "version": PKG_VERSION,
                    "active_model": {
                        "id": served_name,
                        "path": info.model_path,
                        "model_type": info.model_type,
                        "task": info.task,
                        "pooling": info.pooling,
                        "bidirectional": info.bidirectional,
                        "quant": info.quant_mode.as_str(),
                        "max_seq_len": info.max_seq_len,
                        "airpack_loaded": info.airpack_loaded,
                        "weight_cache_hit": info.weight_cache_hit,
                        "crypto_integrity_verified": info.crypto_integrity_verified
                    },
                    "backend": {
                        "kind": binfo.backend_kind,
                        "vendor": binfo.vendor,
                        "device_name": binfo.device_name,
                        "arch_tag": binfo.arch_tag,
                        "driver": binfo.driver_info,
                        "exec_mode": info.exec_mode
                    },
                    "memory": {
                        "vram_used_bytes": vram_used,
                        "vram_total_bytes": vram_total,
                        "vram_used_mib": (vram_used as f64) / (1024.0 * 1024.0),
                        "vram_total_mib": (vram_total as f64) / (1024.0 * 1024.0)
                    },
                    "kv_cache": {
                        "dtype": info.kv_dtype,
                        "layers": info.kv_layers,
                        "blocks_total": kv_tot,
                        "blocks_active": kv_act,
                        "blocks_cached": m.kv_blocks_cached.load(Ordering::Relaxed),
                        "blocks_pinned": m.kv_blocks_pinned.load(Ordering::Relaxed),
                        "shared_refs": m.kv_shared_refs.load(Ordering::Relaxed),
                        "usage_ratio": kv_usage
                    },
                    "prefix_cache": {
                        "enabled": info.prefix_cache_enabled,
                        "hits": m.prefix_cache_hits.load(Ordering::Relaxed),
                        "tokens_reused": reused_tot,
                        "prompt_tokens_total": prompt_tot,
                        "hit_ratio": hit_ratio
                    },
                    "queue": {
                        "active_requests": m.active_requests.load(Ordering::Relaxed),
                        "queued_requests": m.queued_requests.load(Ordering::Relaxed),
                        "max_queue": handle.max_queue,
                        "max_batch_size": info.max_batch_size
                    },
                    "capabilities": {
                        "admin_api": ctx.admin_api_enabled,
                        "otlp_tracing": ctx.tracer.is_enabled(),
                        "embeddings": info.task == "embedding"
                    }
                });
                write_json(&mut stream, 200, &payload, keep_alive, &trace)?;
            }
            ("GET", "/metrics") => {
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
                    &trace,
                )?;
            }
            ("GET", "/v1/models") => {
                let payload = json!({
                    "object": "list",
                    "data": [{
                        "id": served_name,
                        "object": "model",
                        "owned_by": "airlith-zero-sdk",
                        "task": info.task
                    }]
                });
                write_json(&mut stream, 200, &payload, keep_alive, &trace)?;
            }
            ("GET", p) if p.starts_with("/v1/models/") => {
                let requested = &p["/v1/models/".len()..];
                if requested == served_name {
                    let payload = json!({
                        "id": served_name,
                        "object": "model",
                        "owned_by": "airlith-zero-sdk",
                        "task": info.task
                    });
                    write_json(&mut stream, 200, &payload, keep_alive, &trace)?;
                } else {
                    write_json(
                        &mut stream,
                        404,
                        &json!({"error": {"message": format!("Model {requested:?} not found"), "type": "invalid_request_error"}}),
                        keep_alive,
                        &trace,
                    )?;
                }
            }
            ("GET", "/v1/admin/models") => {
                let models = list_available_models(&ctx.models_root);
                write_json(
                    &mut stream,
                    200,
                    &json!({
                        "models_root": ctx.models_root.display().to_string(),
                        "active_model": served_name,
                        "models": models
                    }),
                    keep_alive,
                    &trace,
                )?;
            }
            ("POST", "/v1/admin/load") => {
                handle_admin_load(&mut stream, &body, handle, &ctx.models_root, keep_alive, &trace)?;
            }
            ("POST", "/v1/admin/prefix/unpin") | ("DELETE", "/v1/admin/prefix/pin") => {
                let req: AdminUnpinRequest = match serde_json::from_slice(&body) {
                    Ok(r) => r,
                    Err(e) => {
                        write_json(
                            &mut stream,
                            400,
                            &json!({"error": {"message": format!("Invalid JSON: {e}")}}),
                            keep_alive,
                            &trace,
                        )?;
                        continue;
                    }
                };
                match handle.unpin_prefix(req.prompt_cache_key.clone()) {
                    Ok(n) => write_json(
                        &mut stream,
                        200,
                        &json!({"status": "ok", "prompt_cache_key": req.prompt_cache_key, "blocks_unpinned": n}),
                        keep_alive,
                        &trace,
                    )?,
                    Err(e) => write_json(
                        &mut stream,
                        500,
                        &json!({"error": {"message": e}}),
                        keep_alive,
                        &trace,
                    )?,
                }
            }
            ("POST", "/v1/embeddings") | ("POST", "/embeddings") => {
                handle_embeddings(&mut stream, &body, handle, &info, &ctx.tracer, keep_alive, &trace)?;
            }
            ("POST", "/v1/chat/completions") | ("POST", "/chat/completions") => {
                let is_stream = handle_chat_completions(
                    &mut stream,
                    &body,
                    handle,
                    &info,
                    &ctx.tracer,
                    keep_alive,
                    &trace,
                )?;
                if is_stream {
                    return Ok(());
                }
            }
            ("POST", "/v1/completions") | ("POST", "/completions") => {
                let is_stream = handle_raw_completions(
                    &mut stream,
                    &body,
                    handle,
                    &info,
                    &ctx.tracer,
                    keep_alive,
                    &trace,
                )?;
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
                    &trace,
                )?;
            }
        }

        if !keep_alive {
            return Ok(());
        }
    }
    Ok(())
}

fn handle_admin_load(
    stream: &mut TcpStream,
    body: &[u8],
    handle: &EngineHandle,
    models_root: &Path,
    keep_alive: bool,
    trace: &TraceContext,
) -> Result<(), String> {
    let req: AdminLoadRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            write_json(
                stream,
                400,
                &json!({"error": {"message": format!("Invalid JSON: {e}"), "type": "invalid_request_error"}}),
                keep_alive,
                trace,
            )?;
            return Ok(());
        }
    };
    let confined = match resolve_confined_model_path(models_root, &req.model_path) {
        Ok(p) => p,
        Err((code, msg)) => {
            write_json(stream, code, &json!({"error": {"message": msg}}), keep_alive, trace)?;
            return Ok(());
        }
    };
    let served_name = req.served_model_name.filter(|s| !s.is_empty()).unwrap_or_else(|| {
        confined
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("model")
            .to_string()
    });
    let quant_mode = req.quant.as_deref().map(|q| match q.to_ascii_lowercase().as_str() {
        "bf16" | "fp16" | "none" => QuantMode::Bf16,
        _ => QuantMode::Int4,
    });

    let (resp_tx, resp_rx) = mpsc::channel();
    if let Err((code, msg)) = handle.submit_hotswap(HotSwapRequest {
        model_path: confined,
        served_name,
        quant_mode,
        max_seq_len: req.max_model_len,
        max_batch_size: req.max_batch_size,
        resp_tx,
    }) {
        write_json(stream, code, &json!({"error": {"message": msg}}), keep_alive, trace)?;
        return Ok(());
    }

    match resp_rx.recv() {
        Ok(Ok(new_info)) => {
            write_json(
                stream,
                200,
                &json!({
                    "status": "loaded",
                    "model": new_info.served_name,
                    "path": new_info.model_path,
                    "model_type": new_info.model_type,
                    "task": new_info.task,
                    "backend": new_info.backend_info.backend_kind,
                    "quant": new_info.quant_mode.as_str(),
                    "airpack_loaded": new_info.airpack_loaded,
                    "crypto_integrity_verified": new_info.crypto_integrity_verified
                }),
                keep_alive,
                trace,
            )?;
        }
        Ok(Err(e)) => {
            write_json(
                stream,
                500,
                &json!({"error": {"message": format!("Hot-swap failed: {e}")}}),
                keep_alive,
                trace,
            )?;
        }
        Err(_) => {
            write_json(
                stream,
                500,
                &json!({"error": {"message": "Scheduler exited during hot-swap"}}),
                keep_alive,
                trace,
            )?;
        }
    }
    Ok(())
}

fn handle_embeddings(
    stream: &mut TcpStream,
    body: &[u8],
    handle: &EngineHandle,
    info: &crate::engine::EngineStaticInfo,
    tracer: &OtlpTracer,
    keep_alive: bool,
    trace: &TraceContext,
) -> Result<(), String> {
    let req: EmbeddingsRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            write_json(
                stream,
                400,
                &json!({"error": {"message": format!("Invalid JSON: {e}"), "type": "invalid_request_error"}}),
                keep_alive,
                trace,
            )?;
            return Ok(());
        }
    };
    let inputs: Vec<String> = match &req.input {
        Value::String(s) => vec![s.clone()],
        Value::Array(arr) => arr
            .iter()
            .filter_map(|v| v.as_str().map(|s| s.to_string()))
            .collect(),
        _ => Vec::new(),
    };
    if inputs.is_empty() {
        write_json(
            stream,
            400,
            &json!({"error": {"message": "input must be a non-empty string or array of strings", "type": "invalid_request_error"}}),
            keep_alive,
            trace,
        )?;
        return Ok(());
    }
    let use_base64 = req
        .encoding_format
        .as_deref()
        .map(|f| f.eq_ignore_ascii_case("base64"))
        .unwrap_or(false);
    let req_model = req.model.unwrap_or_else(|| info.served_name.clone());

    let (resp_tx, resp_rx) = mpsc::channel();
    if let Err((code, msg)) = handle.submit_embed(EmbedRequest {
        inputs,
        dimensions: req.dimensions,
        submitted_at: Instant::now(),
        resp_tx,
    }) {
        write_json(stream, code, &json!({"error": {"message": msg}}), keep_alive, trace)?;
        return Ok(());
    }

    match resp_rx.recv() {
        Ok(Ok(data)) => {
            let items: Vec<Value> = data
                .embeddings
                .iter()
                .enumerate()
                .map(|(idx, vec_f32)| {
                    let emb_val = if use_base64 {
                        let bytes: Vec<u8> = vec_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
                        Value::String(base64_encode(&bytes))
                    } else {
                        json!(vec_f32)
                    };
                    json!({
                        "object": "embedding",
                        "index": idx,
                        "embedding": emb_val
                    })
                })
                .collect();
            tracer.record(SpanRecord {
                trace_id: trace.trace_id.clone(),
                span_id: trace.span_id.clone(),
                parent_span_id: trace.parent_span_id.clone(),
                name: "POST /v1/embeddings".to_string(),
                start_unix_ns: trace.start_unix_ns,
                end_unix_ns: end_unix_nanos(),
                status_ok: true,
                error_message: None,
                model: req_model.clone(),
                vendor: info.backend_info.vendor.clone(),
                backend: info.backend_info.backend_kind.clone(),
                queue_wait_ms: data.queue_wait_ms,
                prefill_ms: data.compute_ms,
                decode_ms: 0.0,
                prompt_tokens: data.prompt_tokens,
                prefix_tokens_reused: 0,
                completion_tokens: 0,
                finish_reason: "stop".to_string(),
            });
            write_json(
                stream,
                200,
                &json!({
                    "object": "list",
                    "data": items,
                    "model": req_model,
                    "usage": {
                        "prompt_tokens": data.prompt_tokens,
                        "total_tokens": data.prompt_tokens
                    }
                }),
                keep_alive,
                trace,
            )?;
        }
        Ok(Err(e)) => {
            let code = if e.contains("not an embedding cartridge") { 400 } else { 500 };
            write_json(stream, code, &json!({"error": {"message": e}}), keep_alive, trace)?;
        }
        Err(_) => {
            write_json(
                stream,
                500,
                &json!({"error": {"message": "Scheduler exited during embedding request"}}),
                keep_alive,
                trace,
            )?;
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

fn parse_constraint_from_request(
    response_format: Option<&Value>,
    guided_regex: Option<&str>,
    guided_grammar: Option<&str>,
) -> Result<(Option<TokenConstraint>, Option<String>, bool), String> {
    if let Some(gram) = guided_grammar.filter(|s| !s.trim().is_empty()) {
        return Ok((Some(TokenConstraint::from_ebnf(gram)?), None, false));
    }
    if let Some(re) = guided_regex.filter(|s| !s.trim().is_empty()) {
        return Ok((Some(TokenConstraint::from_regex(re)?), None, false));
    }
    if let Some(rf) = response_format {
        match rf.get("type").and_then(|t| t.as_str()) {
            Some("json_schema") => {
                if let Some(s) = rf.pointer("/json_schema/schema").or(Some(rf)) {
                    let is_empty_obj = s.get("type").and_then(|t| t.as_str()) == Some("object")
                        && s.get("properties").is_none()
                        && s.get("required").is_none();
                    if !is_empty_obj {
                        let schema_str = serde_json::to_string(s).unwrap_or_default();
                        let guidance = format!(
                            "Respond ONLY with a valid JSON object matching this exact JSON Schema (no markdown, no extra text): {schema_str}"
                        );
                        return Ok((Some(TokenConstraint::from_json_schema(s)), Some(guidance), false));
                    }
                }
            }
            Some("json_object") => {
                return Ok((None, None, true));
            }
            Some("regex") => {
                let pat = rf
                    .get("regex")
                    .or_else(|| rf.pointer("/regex/pattern"))
                    .and_then(|v| v.as_str())
                    .ok_or("response_format.type='regex' requires a 'regex' pattern string")?;
                return Ok((Some(TokenConstraint::from_regex(pat)?), None, false));
            }
            Some("grammar") | Some("ebnf") | Some("gbnf") => {
                let gram = rf
                    .get("grammar")
                    .or_else(|| rf.get("ebnf"))
                    .or_else(|| rf.get("gbnf"))
                    .and_then(|v| v.as_str())
                    .ok_or("response_format.type='grammar' requires a 'grammar' EBNF/GBNF string")?;
                return Ok((Some(TokenConstraint::from_ebnf(gram)?), None, false));
            }
            _ => {}
        }
    }
    Ok((None, None, false))
}

fn handle_chat_completions(
    stream: &mut TcpStream,
    body: &[u8],
    handle: &EngineHandle,
    info: &crate::engine::EngineStaticInfo,
    tracer: &OtlpTracer,
    keep_alive: bool,
    trace: &TraceContext,
) -> Result<bool, String> {
    let req: ChatRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            write_json(
                stream,
                400,
                &json!({"error": {"message": format!("Invalid JSON: {e}"), "type": "invalid_request_error"}}),
                keep_alive,
                trace,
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
            trace,
        )?;
        return Ok(false);
    }

    let max_tokens = parse_positive_limit(
        req.max_completion_tokens,
        req.max_tokens,
        DEFAULT_CHAT_MAX_TOKENS,
        info.max_seq_len,
    );
    let stream_mode = req.stream.unwrap_or(false);
    let include_usage = req.stream_options.as_ref().map(|s| s.include_usage).unwrap_or(false);
    let req_model = req.model.unwrap_or_else(|| info.served_name.clone());
    let enable_thinking = req.enable_thinking.unwrap_or(false);

    let mut msgs: Vec<(String, String)> = req
        .messages
        .iter()
        .map(|m| (m.role.clone(), m.content_text()))
        .collect();

    let (mut constraint, mut json_schema_guidance, is_json_obj) = match parse_constraint_from_request(
        req.response_format.as_ref(),
        req.guided_regex.as_deref(),
        req.guided_grammar.as_deref(),
    ) {
        Ok(t) => t,
        Err(e) => {
            write_json(
                stream,
                400,
                &json!({"error": {"message": e, "type": "invalid_request_error"}}),
                keep_alive,
                trace,
            )?;
            return Ok(false);
        }
    };

    if is_json_obj {
        append_system_guidance(
            &mut msgs,
            "Reply strictly with a single valid JSON object and no extra text or markdown.",
        );
    }

    let mut tool_mode = false;
    match resolve_tools_policy(
        req.tools.as_deref(),
        req.tool_choice.as_ref(),
        constraint.is_some(),
        info.max_seq_len,
    ) {
        ToolPlan::Disabled => {}
        ToolPlan::SkippedOversized { count, bytes } => {
            eprintln!(
                "[airlith-http] Skipping oversized auto tools payload ({count} tools, {bytes} bytes > max_seq_len={} budget) to preserve chat context",
                info.max_seq_len
            );
        }
        ToolPlan::Error(msg) => {
            write_json(
                stream,
                400,
                &json!({"error": {"message": msg, "type": "invalid_request_error"}}),
                keep_alive,
                trace,
            )?;
            return Ok(false);
        }
        ToolPlan::Active {
            system_prompt,
            json_schema: tool_schema,
        } => {
            // Append tool guidance AFTER any leading system prompt so cached SOC prefixes stay intact!
            append_system_guidance(&mut msgs, &system_prompt);
            let schema_str = serde_json::to_string(&tool_schema).unwrap_or_default();
            json_schema_guidance = Some(format!(
                "Respond ONLY with a valid JSON object matching this exact JSON Schema (no markdown, no extra text): {schema_str}"
            ));
            constraint = Some(TokenConstraint::from_json_schema(&tool_schema));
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
        constraint,
        json_schema_guidance,
        prompt_cache_key: req.prompt_cache_key,
        enable_thinking,
        submitted_at: Instant::now(),
        resp_tx,
    }) {
        write_json(stream, code, &json!({"error": {"message": msg}}), keep_alive, trace)?;
        return Ok(false);
    }

    if stream_mode && !tool_mode {
        write_sse_headers(stream, trace)?;

        let mut finish_reason = "stop";
        let mut usage_pair = (0usize, 0usize);
        let mut sent_role = false;
        let mut reused_toks = 0usize;
        let mut timings = (0.0f64, 0.0f64, 0.0f64);
        let mut span_err: Option<String> = None;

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
                StreamEvent::Done {
                    prompt_tokens,
                    prefix_tokens_reused,
                    completion_tokens,
                    finish_reason: fr,
                    queue_wait_ms,
                    prefill_ms,
                    decode_ms,
                } => {
                    finish_reason = fr;
                    usage_pair = (prompt_tokens, completion_tokens);
                    reused_toks = prefix_tokens_reused;
                    timings = (queue_wait_ms, prefill_ms, decode_ms);
                    break;
                }
                StreamEvent::Error(e) => {
                    eprintln!("[airlith-http] generation error: {e}");
                    span_err = Some(e);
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

        tracer.record(SpanRecord {
            trace_id: trace.trace_id.clone(),
            span_id: trace.span_id.clone(),
            parent_span_id: trace.parent_span_id.clone(),
            name: "POST /v1/chat/completions".to_string(),
            start_unix_ns: trace.start_unix_ns,
            end_unix_ns: end_unix_nanos(),
            status_ok: span_err.is_none(),
            error_message: span_err,
            model: req_model,
            vendor: info.backend_info.vendor.clone(),
            backend: info.backend_info.backend_kind.clone(),
            queue_wait_ms: timings.0,
            prefill_ms: timings.1,
            decode_ms: timings.2,
            prompt_tokens: usage_pair.0,
            prefix_tokens_reused: reused_toks,
            completion_tokens: usage_pair.1,
            finish_reason: finish_reason.to_string(),
        });
        Ok(true)
    } else {
        let mut full = String::new();
        let mut reasoning = String::new();
        let mut prompt_toks = 0usize;
        let mut comp_toks = 0usize;
        let mut reused_toks = 0usize;
        let mut timings = (0.0f64, 0.0f64, 0.0f64);
        let mut finish_reason = "stop";
        for ev in resp_rx {
            match ev {
                StreamEvent::Token(piece) => full.push_str(&piece),
                StreamEvent::Reasoning(piece) => reasoning.push_str(&piece),
                StreamEvent::Done {
                    prompt_tokens,
                    prefix_tokens_reused,
                    completion_tokens,
                    finish_reason: fr,
                    queue_wait_ms,
                    prefill_ms,
                    decode_ms,
                } => {
                    prompt_toks = prompt_tokens;
                    comp_toks = completion_tokens;
                    reused_toks = prefix_tokens_reused;
                    timings = (queue_wait_ms, prefill_ms, decode_ms);
                    finish_reason = fr;
                    break;
                }
                StreamEvent::Error(e) => {
                    let code = if e.contains("embedding model") { 400 } else { 500 };
                    write_json(stream, code, &json!({"error": {"message": e}}), keep_alive, trace)?;
                    return Ok(false);
                }
            }
        }

        if stream_mode && tool_mode {
            write_sse_headers(stream, trace)?;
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
            tracer.record(SpanRecord {
                trace_id: trace.trace_id.clone(),
                span_id: trace.span_id.clone(),
                parent_span_id: trace.parent_span_id.clone(),
                name: "POST /v1/chat/completions".to_string(),
                start_unix_ns: trace.start_unix_ns,
                end_unix_ns: end_unix_nanos(),
                status_ok: true,
                error_message: None,
                model: req_model,
                vendor: info.backend_info.vendor.clone(),
                backend: info.backend_info.backend_kind.clone(),
                queue_wait_ms: timings.0,
                prefill_ms: timings.1,
                decode_ms: timings.2,
                prompt_tokens: prompt_toks,
                prefix_tokens_reused: reused_toks,
                completion_tokens: comp_toks,
                finish_reason: finish_reason.to_string(),
            });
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

        tracer.record(SpanRecord {
            trace_id: trace.trace_id.clone(),
            span_id: trace.span_id.clone(),
            parent_span_id: trace.parent_span_id.clone(),
            name: "POST /v1/chat/completions".to_string(),
            start_unix_ns: trace.start_unix_ns,
            end_unix_ns: end_unix_nanos(),
            status_ok: true,
            error_message: None,
            model: req_model.clone(),
            vendor: info.backend_info.vendor.clone(),
            backend: info.backend_info.backend_kind.clone(),
            queue_wait_ms: timings.0,
            prefill_ms: timings.1,
            decode_ms: timings.2,
            prompt_tokens: prompt_toks,
            prefix_tokens_reused: reused_toks,
            completion_tokens: comp_toks,
            finish_reason: finish_reason.to_string(),
        });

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
        write_json(stream, 200, &payload, keep_alive, trace)?;
        Ok(false)
    }
}

fn handle_raw_completions(
    stream: &mut TcpStream,
    body: &[u8],
    handle: &EngineHandle,
    info: &crate::engine::EngineStaticInfo,
    tracer: &OtlpTracer,
    keep_alive: bool,
    trace: &TraceContext,
) -> Result<bool, String> {
    let req: CompletionRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            write_json(
                stream,
                400,
                &json!({"error": {"message": format!("Invalid JSON: {e}"), "type": "invalid_request_error"}}),
                keep_alive,
                trace,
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
            trace,
        )?;
        return Ok(false);
    }
    let (constraint, _, _) = match parse_constraint_from_request(
        None,
        req.guided_regex.as_deref(),
        req.guided_grammar.as_deref(),
    ) {
        Ok(t) => t,
        Err(e) => {
            write_json(
                stream,
                400,
                &json!({"error": {"message": e, "type": "invalid_request_error"}}),
                keep_alive,
                trace,
            )?;
            return Ok(false);
        }
    };
    let max_tokens = parse_positive_limit(
        req.max_tokens,
        None,
        DEFAULT_COMPLETION_MAX_TOKENS,
        info.max_seq_len,
    );
    let stream_mode = req.stream.unwrap_or(false);
    let include_usage = req.stream_options.as_ref().map(|s| s.include_usage).unwrap_or(false);
    let req_model = req.model.unwrap_or_else(|| info.served_name.clone());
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
        constraint,
        json_schema_guidance: None,
        prompt_cache_key: req.prompt_cache_key,
        enable_thinking: false,
        submitted_at: Instant::now(),
        resp_tx,
    }) {
        write_json(stream, code, &json!({"error": {"message": msg}}), keep_alive, trace)?;
        return Ok(false);
    }

    if stream_mode {
        write_sse_headers(stream, trace)?;
        let mut finish_reason = "stop";
        let mut usage_pair = (0usize, 0usize);
        let mut reused_toks = 0usize;
        let mut timings = (0.0f64, 0.0f64, 0.0f64);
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
                StreamEvent::Done {
                    prompt_tokens,
                    prefix_tokens_reused,
                    completion_tokens,
                    finish_reason: fr,
                    queue_wait_ms,
                    prefill_ms,
                    decode_ms,
                } => {
                    finish_reason = fr;
                    usage_pair = (prompt_tokens, completion_tokens);
                    reused_toks = prefix_tokens_reused;
                    timings = (queue_wait_ms, prefill_ms, decode_ms);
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
        tracer.record(SpanRecord {
            trace_id: trace.trace_id.clone(),
            span_id: trace.span_id.clone(),
            parent_span_id: trace.parent_span_id.clone(),
            name: "POST /v1/completions".to_string(),
            start_unix_ns: trace.start_unix_ns,
            end_unix_ns: end_unix_nanos(),
            status_ok: true,
            error_message: None,
            model: req_model,
            vendor: info.backend_info.vendor.clone(),
            backend: info.backend_info.backend_kind.clone(),
            queue_wait_ms: timings.0,
            prefill_ms: timings.1,
            decode_ms: timings.2,
            prompt_tokens: usage_pair.0,
            prefix_tokens_reused: reused_toks,
            completion_tokens: usage_pair.1,
            finish_reason: finish_reason.to_string(),
        });
        Ok(true)
    } else {
        let mut full = String::new();
        let mut prompt_toks = 0usize;
        let mut comp_toks = 0usize;
        let mut reused_toks = 0usize;
        let mut timings = (0.0f64, 0.0f64, 0.0f64);
        let mut finish_reason = "stop";
        for ev in resp_rx {
            match ev {
                StreamEvent::Token(p) => full.push_str(&p),
                StreamEvent::Done {
                    prompt_tokens,
                    prefix_tokens_reused,
                    completion_tokens,
                    finish_reason: fr,
                    queue_wait_ms,
                    prefill_ms,
                    decode_ms,
                } => {
                    prompt_toks = prompt_tokens;
                    comp_toks = completion_tokens;
                    reused_toks = prefix_tokens_reused;
                    timings = (queue_wait_ms, prefill_ms, decode_ms);
                    finish_reason = fr;
                    break;
                }
                StreamEvent::Error(e) => {
                    let code = if e.contains("embedding model") { 400 } else { 500 };
                    write_json(stream, code, &json!({"error": {"message": e}}), keep_alive, trace)?;
                    return Ok(false);
                }
                _ => {}
            }
        }
        tracer.record(SpanRecord {
            trace_id: trace.trace_id.clone(),
            span_id: trace.span_id.clone(),
            parent_span_id: trace.parent_span_id.clone(),
            name: "POST /v1/completions".to_string(),
            start_unix_ns: trace.start_unix_ns,
            end_unix_ns: end_unix_nanos(),
            status_ok: true,
            error_message: None,
            model: req_model.clone(),
            vendor: info.backend_info.vendor.clone(),
            backend: info.backend_info.backend_kind.clone(),
            queue_wait_ms: timings.0,
            prefill_ms: timings.1,
            decode_ms: timings.2,
            prompt_tokens: prompt_toks,
            prefix_tokens_reused: reused_toks,
            completion_tokens: comp_toks,
            finish_reason: finish_reason.to_string(),
        });
        let payload = json!({
            "id": id, "object": "text_completion", "created": created, "model": req_model,
            "choices": [{"index": 0, "text": full, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": prompt_toks, "completion_tokens": comp_toks, "total_tokens": prompt_toks + comp_toks}
        });
        write_json(stream, 200, &payload, keep_alive, trace)?;
        Ok(false)
    }
}

fn status_reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        413 => "Payload Too Large",
        503 => "Service Unavailable",
        _ => "Error",
    }
}

fn write_sse_headers(stream: &mut TcpStream, trace: &TraceContext) -> Result<(), String> {
    let hdr = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Expose-Headers: X-Trace-ID, traceparent\r\nX-Trace-ID: {}\r\ntraceparent: {}\r\nConnection: close\r\n\r\n",
        trace.trace_id,
        trace.traceparent_value()
    );
    stream.write_all(hdr.as_bytes()).map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())
}

fn write_cors_preflight(stream: &mut TcpStream, keep_alive: bool, trace: &TraceContext) -> Result<(), String> {
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let hdr = format!(
        "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\nAccess-Control-Allow-Headers: Authorization, Content-Type, X-Requested-With, traceparent, tracestate\r\nAccess-Control-Expose-Headers: X-Trace-ID, traceparent\r\nAccess-Control-Max-Age: 86400\r\nX-Trace-ID: {}\r\ntraceparent: {}\r\nContent-Length: 0\r\nConnection: {conn}\r\n\r\n",
        trace.trace_id,
        trace.traceparent_value()
    );
    stream.write_all(hdr.as_bytes()).map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())
}

fn write_json(
    stream: &mut TcpStream,
    status: u16,
    body: &Value,
    keep_alive: bool,
    trace: &TraceContext,
) -> Result<(), String> {
    let data = serde_json::to_vec(body).map_err(|e| e.to_string())?;
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let hdr = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Expose-Headers: X-Trace-ID, traceparent\r\nX-Trace-ID: {}\r\ntraceparent: {}\r\nContent-Length: {}\r\nConnection: {conn}\r\n\r\n",
        status_reason(status),
        trace.trace_id,
        trace.traceparent_value(),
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
    trace: &TraceContext,
) -> Result<(), String> {
    let data = body.as_bytes();
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let hdr = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: {content_type}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Expose-Headers: X-Trace-ID, traceparent\r\nX-Trace-ID: {}\r\ntraceparent: {}\r\nContent-Length: {}\r\nConnection: {conn}\r\n\r\n",
        status_reason(status),
        trace.trace_id,
        trace.traceparent_value(),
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

        assert_eq!(
            resolve_tools_policy(Some(&small_tool), Some(&json!("none")), false, 2048),
            ToolPlan::Disabled
        );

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

    #[test]
    fn append_system_guidance_preserves_leading_system_prefix() {
        let mut msgs = vec![
            ("system".to_string(), "STATIC_SOC_SCHEMA_PREFIX".to_string()),
            ("user".to_string(), "Query alerts".to_string()),
        ];
        append_system_guidance(&mut msgs, "Use JSON.");
        assert_eq!(msgs.len(), 2);
        assert!(msgs[0].1.starts_with("STATIC_SOC_SCHEMA_PREFIX\n\nUse JSON."));
    }

    #[test]
    fn confined_model_path_blocks_traversal() {
        let tmp = std::env::temp_dir().join(format!("airlith_confine_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("good_model")).unwrap();
        assert!(resolve_confined_model_path(&tmp, "good_model").is_ok());
        let err = resolve_confined_model_path(&tmp, "../../etc/passwd").unwrap_err();
        assert!(err.0 == 403 || err.0 == 404);
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
