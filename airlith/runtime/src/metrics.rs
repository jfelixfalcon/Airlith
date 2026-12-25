//! Lock-Free Prometheus Metrics Registry (`/metrics` exposition, v0.6.0).

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

const TTFT_BOUNDS: [f64; 10] = [0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0];
const TPOT_BOUNDS: [f64; 8] = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5];

pub struct PrometheusMetrics {
    pub requests_ok: AtomicU64,
    pub requests_err: AtomicU64,
    pub requests_rejected: AtomicU64,
    pub prompt_tokens_total: AtomicU64,
    pub generation_tokens_total: AtomicU64,

    pub active_requests: AtomicUsize,
    pub queued_requests: AtomicUsize,
    pub max_observed_batch: AtomicUsize,
    pub total_batches: AtomicU64,

    pub prefix_cache_hits: AtomicU64,
    pub prefix_tokens_reused: AtomicU64,
    pub kv_blocks_total: AtomicUsize,
    pub kv_blocks_active: AtomicUsize,
    pub kv_blocks_cached: AtomicUsize,
    pub kv_blocks_pinned: AtomicUsize,
    pub kv_shared_refs: AtomicUsize,

    pub vram_used_bytes: AtomicU64,
    pub vram_total_bytes: AtomicU64,

    ttft_buckets: [AtomicU64; 11],
    ttft_sum_us: AtomicU64,
    ttft_count: AtomicU64,

    tpot_buckets: [AtomicU64; 9],
    tpot_sum_us: AtomicU64,
    tpot_count: AtomicU64,
}

impl Default for PrometheusMetrics {
    fn default() -> Self {
        Self {
            requests_ok: AtomicU64::new(0),
            requests_err: AtomicU64::new(0),
            requests_rejected: AtomicU64::new(0),
            prompt_tokens_total: AtomicU64::new(0),
            generation_tokens_total: AtomicU64::new(0),
            active_requests: AtomicUsize::new(0),
            queued_requests: AtomicUsize::new(0),
            max_observed_batch: AtomicUsize::new(0),
            total_batches: AtomicU64::new(0),
            prefix_cache_hits: AtomicU64::new(0),
            prefix_tokens_reused: AtomicU64::new(0),
            kv_blocks_total: AtomicUsize::new(0),
            kv_blocks_active: AtomicUsize::new(0),
            kv_blocks_cached: AtomicUsize::new(0),
            kv_blocks_pinned: AtomicUsize::new(0),
            kv_shared_refs: AtomicUsize::new(0),
            vram_used_bytes: AtomicU64::new(0),
            vram_total_bytes: AtomicU64::new(0),
            ttft_buckets: Default::default(),
            ttft_sum_us: AtomicU64::new(0),
            ttft_count: AtomicU64::new(0),
            tpot_buckets: Default::default(),
            tpot_sum_us: AtomicU64::new(0),
            tpot_count: AtomicU64::new(0),
        }
    }
}

impl PrometheusMetrics {
    pub fn observe_ttft(&self, secs: f64) {
        for (i, &b) in TTFT_BOUNDS.iter().enumerate() {
            if secs <= b {
                self.ttft_buckets[i].fetch_add(1, Ordering::Relaxed);
            }
        }
        self.ttft_buckets[TTFT_BOUNDS.len()].fetch_add(1, Ordering::Relaxed);
        self.ttft_sum_us
            .fetch_add((secs * 1_000_000.0) as u64, Ordering::Relaxed);
        self.ttft_count.fetch_add(1, Ordering::Relaxed);
    }

    pub fn observe_tpot(&self, secs: f64) {
        for (i, &b) in TPOT_BOUNDS.iter().enumerate() {
            if secs <= b {
                self.tpot_buckets[i].fetch_add(1, Ordering::Relaxed);
            }
        }
        self.tpot_buckets[TPOT_BOUNDS.len()].fetch_add(1, Ordering::Relaxed);
        self.tpot_sum_us
            .fetch_add((secs * 1_000_000.0) as u64, Ordering::Relaxed);
        self.tpot_count.fetch_add(1, Ordering::Relaxed);
    }

    pub fn render_prometheus(&self, model: &str, vendor: &str, backend: &str) -> String {
        let lbl = format!("model=\"{model}\",vendor=\"{vendor}\",backend=\"{backend}\"");
        let total_blks = self.kv_blocks_total.load(Ordering::Relaxed);
        let active_blks = self.kv_blocks_active.load(Ordering::Relaxed);
        let cached_blks = self.kv_blocks_cached.load(Ordering::Relaxed);
        let usage_ratio = if total_blks > 0 {
            (active_blks as f64) / (total_blks as f64)
        } else {
            0.0
        };

        let mut out = String::with_capacity(4096);
        out.push_str("# HELP airlith_requests_total Total inference requests by status\n");
        out.push_str("# TYPE airlith_requests_total counter\n");
        out.push_str(&format!(
            "airlith_requests_total{{{lbl},status=\"ok\"}} {}\n",
            self.requests_ok.load(Ordering::Relaxed)
        ));
        out.push_str(&format!(
            "airlith_requests_total{{{lbl},status=\"error\"}} {}\n",
            self.requests_err.load(Ordering::Relaxed)
        ));
        out.push_str(&format!(
            "airlith_requests_total{{{lbl},status=\"rejected\"}} {}\n",
            self.requests_rejected.load(Ordering::Relaxed)
        ));

        out.push_str("# HELP airlith_prompt_tokens_total Total prompt tokens processed\n");
        out.push_str("# TYPE airlith_prompt_tokens_total counter\n");
        out.push_str(&format!(
            "airlith_prompt_tokens_total{{{lbl}}} {}\n",
            self.prompt_tokens_total.load(Ordering::Relaxed)
        ));
        out.push_str("# HELP airlith_generation_tokens_total Total generated tokens\n");
        out.push_str("# TYPE airlith_generation_tokens_total counter\n");
        out.push_str(&format!(
            "airlith_generation_tokens_total{{{lbl}}} {}\n",
            self.generation_tokens_total.load(Ordering::Relaxed)
        ));

        out.push_str("# HELP airlith_active_requests Currently running requests\n");
        out.push_str("# TYPE airlith_active_requests gauge\n");
        out.push_str(&format!(
            "airlith_active_requests{{{lbl}}} {}\n",
            self.active_requests.load(Ordering::Relaxed)
        ));
        out.push_str("# HELP airlith_queued_requests Requests waiting in scheduler queue\n");
        out.push_str("# TYPE airlith_queued_requests gauge\n");
        out.push_str(&format!(
            "airlith_queued_requests{{{lbl}}} {}\n",
            self.queued_requests.load(Ordering::Relaxed)
        ));
        out.push_str("# HELP airlith_batches_total Total GPU forward batches executed\n");
        out.push_str("# TYPE airlith_batches_total counter\n");
        out.push_str(&format!(
            "airlith_batches_total{{{lbl}}} {}\n",
            self.total_batches.load(Ordering::Relaxed)
        ));

        out.push_str("# HELP airlith_kv_cache_blocks_total Total physical BF16 KV cache blocks\n");
        out.push_str("# TYPE airlith_kv_cache_blocks_total gauge\n");
        out.push_str(&format!("airlith_kv_cache_blocks_total{{{lbl}}} {total_blks}\n"));
        out.push_str("# HELP airlith_kv_cache_blocks_active Currently active KV cache blocks\n");
        out.push_str("# TYPE airlith_kv_cache_blocks_active gauge\n");
        out.push_str(&format!("airlith_kv_cache_blocks_active{{{lbl}}} {active_blks}\n"));
        out.push_str("# HELP airlith_kv_cache_blocks_cached Cached Radix prefix blocks (ref_count=0)\n");
        out.push_str("# TYPE airlith_kv_cache_blocks_cached gauge\n");
        out.push_str(&format!("airlith_kv_cache_blocks_cached{{{lbl}}} {cached_blks}\n"));
        out.push_str("# HELP airlith_kv_cache_blocks_pinned Protected pinned Radix prefix blocks\n");
        out.push_str("# TYPE airlith_kv_cache_blocks_pinned gauge\n");
        out.push_str(&format!(
            "airlith_kv_cache_blocks_pinned{{{lbl}}} {}\n",
            self.kv_blocks_pinned.load(Ordering::Relaxed)
        ));
        out.push_str("# HELP airlith_vram_used_bytes Device VRAM (or CPU backend RAM) bytes used\n");
        out.push_str("# TYPE airlith_vram_used_bytes gauge\n");
        out.push_str(&format!(
            "airlith_vram_used_bytes{{{lbl}}} {}\n",
            self.vram_used_bytes.load(Ordering::Relaxed)
        ));
        out.push_str("# HELP airlith_vram_total_bytes Total device VRAM (or host RAM) bytes available\n");
        out.push_str("# TYPE airlith_vram_total_bytes gauge\n");
        out.push_str(&format!(
            "airlith_vram_total_bytes{{{lbl}}} {}\n",
            self.vram_total_bytes.load(Ordering::Relaxed)
        ));
        out.push_str("# HELP airlith_kv_cache_shared_refs Copy-on-Write shared KV block references\n");
        out.push_str("# TYPE airlith_kv_cache_shared_refs gauge\n");
        out.push_str(&format!(
            "airlith_kv_cache_shared_refs{{{lbl}}} {}\n",
            self.kv_shared_refs.load(Ordering::Relaxed)
        ));
        out.push_str("# HELP airlith_kv_cache_usage_ratio Ratio of active KV blocks to total blocks\n");
        out.push_str("# TYPE airlith_kv_cache_usage_ratio gauge\n");
        out.push_str(&format!("airlith_kv_cache_usage_ratio{{{lbl}}} {usage_ratio:.6}\n"));

        out.push_str("# HELP airlith_prefix_cache_hits_total Radix prefix cache block hits\n");
        out.push_str("# TYPE airlith_prefix_cache_hits_total counter\n");
        out.push_str(&format!(
            "airlith_prefix_cache_hits_total{{{lbl}}} {}\n",
            self.prefix_cache_hits.load(Ordering::Relaxed)
        ));
        out.push_str("# HELP airlith_prefix_tokens_reused_total Prompt tokens served directly from Radix KV cache\n");
        out.push_str("# TYPE airlith_prefix_tokens_reused_total counter\n");
        out.push_str(&format!(
            "airlith_prefix_tokens_reused_total{{{lbl}}} {}\n",
            self.prefix_tokens_reused.load(Ordering::Relaxed)
        ));

        out.push_str("# HELP airlith_ttft_seconds Time to first token histogram\n");
        out.push_str("# TYPE airlith_ttft_seconds histogram\n");
        for (i, &b) in TTFT_BOUNDS.iter().enumerate() {
            out.push_str(&format!(
                "airlith_ttft_seconds_bucket{{{lbl},le=\"{b}\"}} {}\n",
                self.ttft_buckets[i].load(Ordering::Relaxed)
            ));
        }
        out.push_str(&format!(
            "airlith_ttft_seconds_bucket{{{lbl},le=\"+Inf\"}} {}\n",
            self.ttft_buckets[TTFT_BOUNDS.len()].load(Ordering::Relaxed)
        ));
        out.push_str(&format!(
            "airlith_ttft_seconds_sum{{{lbl}}} {:.6}\n",
            (self.ttft_sum_us.load(Ordering::Relaxed) as f64) / 1_000_000.0
        ));
        out.push_str(&format!(
            "airlith_ttft_seconds_count{{{lbl}}} {}\n",
            self.ttft_count.load(Ordering::Relaxed)
        ));

        out.push_str("# HELP airlith_tpot_seconds Time per output token histogram\n");
        out.push_str("# TYPE airlith_tpot_seconds histogram\n");
        for (i, &b) in TPOT_BOUNDS.iter().enumerate() {
            out.push_str(&format!(
                "airlith_tpot_seconds_bucket{{{lbl},le=\"{b}\"}} {}\n",
                self.tpot_buckets[i].load(Ordering::Relaxed)
            ));
        }
        out.push_str(&format!(
            "airlith_tpot_seconds_bucket{{{lbl},le=\"+Inf\"}} {}\n",
            self.tpot_buckets[TPOT_BOUNDS.len()].load(Ordering::Relaxed)
        ));
        out.push_str(&format!(
            "airlith_tpot_seconds_sum{{{lbl}}} {:.6}\n",
            (self.tpot_sum_us.load(Ordering::Relaxed) as f64) / 1_000_000.0
        ));
        out.push_str(&format!(
            "airlith_tpot_seconds_count{{{lbl}}} {}\n",
            self.tpot_count.load(Ordering::Relaxed)
        ));
        out
    }
}
