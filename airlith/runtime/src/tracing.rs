//! Zero-Dependency W3C Trace Context (`traceparent` / `X-Trace-ID`) & Lightweight OTLP/HTTP JSON Exporter (v0.7.0).
//!
//! - Parses incoming W3C `traceparent: 00-<32-hex-trace-id>-<16-hex-parent-span-id>-<2-hex-flags>`
//! - Echoes `X-Trace-ID` and `traceparent` on every HTTP response (including SSE streams)
//! - Optionally exports OTLP/HTTP JSON spans (`ExportTraceServiceRequest`) on a non-blocking
//!   background thread over plain HTTP (`std::net::TcpStream` -> in-cluster OTel Collector / sidecar).

use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

static SPAN_COUNTER: AtomicU64 = AtomicU64::new(1);

fn now_unix_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

fn next_random_u64() -> u64 {
    let seq = SPAN_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut x = now_unix_nanos() ^ seq.wrapping_mul(0x9e3779b97f4a7c15) ^ 0xbf58476d1ce4e5b9;
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^= x >> 31;
    if x == 0 { 1 } else { x }
}

fn is_valid_hex_nonzero(s: &str, expected_len: usize) -> bool {
    s.len() == expected_len
        && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        && s.bytes().any(|b| b != b'0')
}

#[derive(Debug, Clone)]
pub struct TraceContext {
    pub trace_id: String,
    pub parent_span_id: Option<String>,
    pub span_id: String,
    pub flags: u8,
    pub start_unix_ns: u64,
}

impl TraceContext {
    pub fn from_traceparent_header(header: Option<&str>) -> Self {
        let start_unix_ns = now_unix_nanos();
        let span_id = format!("{:016x}", next_random_u64());
        if let Some(raw) = header {
            let trimmed = raw.trim().to_ascii_lowercase();
            let parts: Vec<&str> = trimmed.split('-').collect();
            if parts.len() >= 4
                && parts[0].len() == 2
                && parts[0] != "ff"
                && parts[0].bytes().all(|b| b.is_ascii_hexdigit())
                && is_valid_hex_nonzero(parts[1], 32)
                && is_valid_hex_nonzero(parts[2], 16)
                && parts[3].len() == 2
            {
                if let Ok(flags) = u8::from_str_radix(parts[3], 16) {
                    return Self {
                        trace_id: parts[1].to_string(),
                        parent_span_id: Some(parts[2].to_string()),
                        span_id,
                        flags,
                        start_unix_ns,
                    };
                }
            }
        }
        let hi = next_random_u64();
        let lo = next_random_u64();
        Self {
            trace_id: format!("{hi:016x}{lo:016x}"),
            parent_span_id: None,
            span_id,
            flags: 0x01,
            start_unix_ns,
        }
    }

    pub fn traceparent_value(&self) -> String {
        format!("00-{}-{}-{:02x}", self.trace_id, self.span_id, self.flags)
    }
}

#[derive(Debug, Clone)]
pub struct SpanRecord {
    pub trace_id: String,
    pub span_id: String,
    pub parent_span_id: Option<String>,
    pub name: String,
    pub start_unix_ns: u64,
    pub end_unix_ns: u64,
    pub status_ok: bool,
    pub error_message: Option<String>,
    pub model: String,
    pub vendor: String,
    pub backend: String,
    pub queue_wait_ms: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub prompt_tokens: usize,
    pub prefix_tokens_reused: usize,
    pub completion_tokens: usize,
    pub finish_reason: String,
}

#[derive(Debug, Clone)]
struct HttpEndpoint {
    host: String,
    port: u16,
    path: String,
}

fn parse_otlp_http_url(raw: &str) -> Result<HttpEndpoint, String> {
    let trimmed = raw.trim();
    if trimmed.starts_with("https://") {
        return Err(
            "Zero-dependency OTLP exporter supports plaintext http:// endpoints (use an in-cluster OTel Collector sidecar/service or mesh mTLS; no TLS stack bundled in FROM scratch image)"
                .into(),
        );
    }
    let rest = trimmed
        .strip_prefix("http://")
        .ok_or_else(|| format!("OTLP endpoint must start with http://, got {trimmed:?}"))?;
    let (host_port, path_part) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/v1/traces"),
    };
    let path = if path_part == "/" || path_part.is_empty() {
        "/v1/traces".to_string()
    } else {
        path_part.to_string()
    };
    let (host, port) = if let Some((h, p)) = host_port.rsplit_once(':') {
        let port_num = p
            .parse::<u16>()
            .map_err(|_| format!("Invalid OTLP port in {trimmed:?}"))?;
        (h.to_string(), port_num)
    } else {
        (host_port.to_string(), 4318)
    };
    if host.is_empty() {
        return Err(format!("Empty host in OTLP endpoint {trimmed:?}"));
    }
    Ok(HttpEndpoint { host, port, path })
}

pub fn build_otlp_payload(spans: &[SpanRecord], service_name: &str) -> Value {
    let span_objs: Vec<Value> = spans
        .iter()
        .map(|s| {
            let mut attrs = vec![
                json!({"key": "gen_ai.system", "value": {"stringValue": "airlith"}}),
                json!({"key": "gen_ai.request.model", "value": {"stringValue": s.model}}),
                json!({"key": "airlith.vendor", "value": {"stringValue": s.vendor}}),
                json!({"key": "airlith.backend", "value": {"stringValue": s.backend}}),
                json!({"key": "airlith.queue_wait_ms", "value": {"doubleValue": s.queue_wait_ms}}),
                json!({"key": "airlith.prefill_ms", "value": {"doubleValue": s.prefill_ms}}),
                json!({"key": "airlith.decode_ms", "value": {"doubleValue": s.decode_ms}}),
                json!({"key": "gen_ai.usage.input_tokens", "value": {"intValue": s.prompt_tokens.to_string()}}),
                json!({"key": "gen_ai.usage.output_tokens", "value": {"intValue": s.completion_tokens.to_string()}}),
                json!({"key": "airlith.prefix_cache.reused_tokens", "value": {"intValue": s.prefix_tokens_reused.to_string()}}),
                json!({"key": "gen_ai.response.finish_reason", "value": {"stringValue": s.finish_reason}}),
            ];
            if let Some(ref err) = s.error_message {
                attrs.push(json!({"key": "error.message", "value": {"stringValue": err}}));
            }
            let mut obj = json!({
                "traceId": s.trace_id,
                "spanId": s.span_id,
                "name": s.name,
                "kind": 2, // SPAN_KIND_SERVER
                "startTimeUnixNano": s.start_unix_ns.to_string(),
                "endTimeUnixNano": s.end_unix_ns.to_string(),
                "attributes": attrs,
                "status": {
                    "code": if s.status_ok { 1 } else { 2 }
                }
            });
            if let Some(ref parent) = s.parent_span_id {
                if let Some(m) = obj.as_object_mut() {
                    m.insert("parentSpanId".to_string(), Value::String(parent.clone()));
                }
            }
            obj
        })
        .collect();

    json!({
        "resourceSpans": [{
            "resource": {
                "attributes": [
                    {"key": "service.name", "value": {"stringValue": service_name}},
                    {"key": "service.version", "value": {"stringValue": env!("CARGO_PKG_VERSION")}}
                ]
            },
            "scopeSpans": [{
                "scope": {"name": "airlith.runtime", "version": env!("CARGO_PKG_VERSION")},
                "spans": span_objs
            }]
        }]
    })
}

fn post_otlp_batch(ep: &HttpEndpoint, payload: &Value) -> Result<(), String> {
    let body = serde_json::to_vec(payload).map_err(|e| e.to_string())?;
    let addr_str = format!("{}:{}", ep.host, ep.port);
    let sock_addr = addr_str
        .to_socket_addrs()
        .map_err(|e| format!("resolve {addr_str}: {e}"))?
        .next()
        .ok_or_else(|| format!("no address resolved for {addr_str}"))?;
    let mut stream = TcpStream::connect_timeout(&sock_addr, Duration::from_secs(2))
        .map_err(|e| format!("connect {addr_str}: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
    let req = format!(
        "POST {} HTTP/1.1\r\nHost: {}:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        ep.path,
        ep.host,
        ep.port,
        body.len()
    );
    stream
        .write_all(req.as_bytes())
        .and_then(|()| stream.write_all(&body))
        .and_then(|()| stream.flush())
        .map_err(|e| format!("write OTLP POST: {e}"))?;
    let mut resp_buf = [0u8; 512];
    let mut drained = 0usize;
    while drained < 4096 {
        match stream.read(&mut resp_buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => drained += n,
        }
    }
    Ok(())
}

#[derive(Clone, Default)]
pub struct OtlpTracer {
    tx: Option<mpsc::SyncSender<SpanRecord>>,
}

impl OtlpTracer {
    pub fn disabled() -> Self {
        Self { tx: None }
    }

    pub fn start(endpoint_url: &str, service_name: String) -> Result<Self, String> {
        let ep = parse_otlp_http_url(endpoint_url)?;
        let (tx, rx) = mpsc::sync_channel::<SpanRecord>(1024);
        eprintln!(
            "[airlith-otlp] Lightweight zero-dep OTLP/HTTP JSON tracing enabled -> http://{}:{}{}",
            ep.host, ep.port, ep.path
        );
        thread::Builder::new()
            .name("airlith-otlp".to_string())
            .spawn(move || {
                let mut batch: Vec<SpanRecord> = Vec::with_capacity(64);
                loop {
                    match rx.recv_timeout(Duration::from_millis(1500)) {
                        Ok(span) => {
                            batch.push(span);
                            while batch.len() < 64 {
                                match rx.try_recv() {
                                    Ok(s) => batch.push(s),
                                    Err(_) => break,
                                }
                            }
                            if batch.len() >= 64 {
                                let payload = build_otlp_payload(&batch, &service_name);
                                let _ = post_otlp_batch(&ep, &payload);
                                batch.clear();
                            }
                        }
                        Err(mpsc::RecvTimeoutError::Timeout) => {
                            if !batch.is_empty() {
                                let payload = build_otlp_payload(&batch, &service_name);
                                let _ = post_otlp_batch(&ep, &payload);
                                batch.clear();
                            }
                        }
                        Err(mpsc::RecvTimeoutError::Disconnected) => {
                            if !batch.is_empty() {
                                let payload = build_otlp_payload(&batch, &service_name);
                                let _ = post_otlp_batch(&ep, &payload);
                            }
                            break;
                        }
                    }
                }
            })
            .map_err(|e| format!("spawn otlp thread: {e}"))?;
        Ok(Self { tx: Some(tx) })
    }

    pub fn is_enabled(&self) -> bool {
        self.tx.is_some()
    }

    /// Non-blocking span submission (drops on full buffer so inference latency is never impacted).
    pub fn record(&self, span: SpanRecord) {
        if let Some(ref tx) = self.tx {
            let _ = tx.try_send(span);
        }
    }
}

pub fn end_unix_nanos() -> u64 {
    now_unix_nanos()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    #[test]
    fn w3c_traceparent_parse_and_fallback() {
        let valid = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";
        let ctx = TraceContext::from_traceparent_header(Some(valid));
        assert_eq!(ctx.trace_id, "4bf92f3577b34da6a3ce929d0e0e4736");
        assert_eq!(ctx.parent_span_id.as_deref(), Some("00f067aa0ba902b7"));
        assert_ne!(ctx.span_id, "00f067aa0ba902b7");
        assert_eq!(ctx.flags, 1);
        assert!(ctx.traceparent_value().starts_with("00-4bf92f3577b34da6a3ce929d0e0e4736-"));

        // Invalid all-zero trace_id generates fresh valid trace_id
        let bad = TraceContext::from_traceparent_header(Some(
            "00-00000000000000000000000000000000-00f067aa0ba902b7-01",
        ));
        assert_eq!(bad.trace_id.len(), 32);
        assert!(bad.parent_span_id.is_none());
    }

    #[test]
    fn otlp_http_json_posts_valid_span_to_local_collector() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv = thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let _ = sock.set_read_timeout(Some(Duration::from_secs(3)));
            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];
            loop {
                match sock.read(&mut tmp) {
                    Ok(0) => break,
                    Ok(n) => {
                        buf.extend_from_slice(&tmp[..n]);
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            let hdr = String::from_utf8_lossy(&buf[..pos]);
                            let cl: usize = hdr
                                .lines()
                                .find_map(|l| {
                                    let (k, v) = l.split_once(':')?;
                                    k.eq_ignore_ascii_case("content-length")
                                        .then(|| v.trim().parse().ok())
                                        .flatten()
                                })
                                .unwrap_or(0);
                            if buf.len() >= pos + 4 + cl {
                                let _ = sock.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}");
                                return String::from_utf8_lossy(&buf[pos + 4..pos + 4 + cl]).into_owned();
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
            String::new()
        });

        let ep = parse_otlp_http_url(&format!("http://127.0.0.1:{port}/v1/traces")).unwrap();
        let payload = build_otlp_payload(
            &[SpanRecord {
                trace_id: "4bf92f3577b34da6a3ce929d0e0e4736".into(),
                span_id: "1122334455667788".into(),
                parent_span_id: Some("00f067aa0ba902b7".into()),
                name: "POST /v1/chat/completions".into(),
                start_unix_ns: 1000,
                end_unix_ns: 2000,
                status_ok: true,
                error_message: None,
                model: "test-model".into(),
                vendor: "cpu".into(),
                backend: "cpu-simd".into(),
                queue_wait_ms: 0.4,
                prefill_ms: 5.2,
                decode_ms: 12.8,
                prompt_tokens: 48,
                prefix_tokens_reused: 32,
                completion_tokens: 16,
                finish_reason: "stop".into(),
            }],
            "airlith-server",
        );
        post_otlp_batch(&ep, &payload).unwrap();
        let received = srv.join().unwrap();
        let parsed: Value = serde_json::from_str(&received).unwrap();
        assert_eq!(
            parsed["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["traceId"],
            "4bf92f3577b34da6a3ce929d0e0e4736"
        );
    }
}
