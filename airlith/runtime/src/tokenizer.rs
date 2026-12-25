//! Universal Pure-Rust HuggingFace BPE Tokenizer (`tokenizer.json` loader).
//!
//! Supports BOTH:
//!   - ByteLevel BPE (Qwen2 / Qwen2.5 / Qwen3 / Llama 3 / SmolLM / Phi-4 / DeepSeek / GPT-2)
//!   - Metaspace / SentencePiece BPE with `<0xXX>` byte fallback (Gemma 2 / Gemma 3 / Gemma 4 / Mistral / Llama 2)
//! Plus universal multi-family chat templates (`chatml`, `gemma4`, `gemma`, `llama3`, `phi3`, `mistral`, `raw`).
//! Zero external C++/Rust tokenizer dependencies — keeps total container < 7 MB.

use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerMode {
    ByteLevel,
    Metaspace,
    WordPiece,
}

pub struct BpeTokenizer {
    mode: TokenizerMode,
    vocab: HashMap<String, u32>,
    id_to_token: HashMap<u32, String>,
    special_tokens: Vec<(String, u32)>,
    special_ids: HashSet<u32>,
    /// Fast ID-indexed merge table: (left_id, right_id) -> (rank, merged_id)
    merges: HashMap<(u32, u32), (usize, u32)>,
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
    add_prefix_space: bool,
    byte_fallback_ids: [Option<u32>; 256],
    wp_lowercase: bool,
    wp_prefix: String,
    wp_unk_id: u32,
}

fn build_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u16..=255u16 {
        let byte = b as u8;
        if !bs.contains(&byte) {
            bs.push(byte);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut enc = ['\0'; 256];
    let mut dec = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        let ch = char::from_u32(c).unwrap();
        enc[b as usize] = ch;
        dec.insert(ch, b);
    }
    (enc, dec)
}

fn detect_tokenizer_mode(root: &Value) -> (TokenizerMode, bool) {
    let model_type = root
        .pointer("/model/type")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if model_type.eq_ignore_ascii_case("WordPiece")
        || root.pointer("/model/continuing_subword_prefix").is_some()
    {
        return (TokenizerMode::WordPiece, false);
    }
    let dec_str = root.get("decoder").map(|v| v.to_string()).unwrap_or_default();
    let norm_str = root.get("normalizer").map(|v| v.to_string()).unwrap_or_default();
    let pre_str = root.get("pre_tokenizer").map(|v| v.to_string()).unwrap_or_default();

    let is_metaspace = dec_str.contains("Metaspace")
        || dec_str.contains('\u{2581}')
        || norm_str.contains('\u{2581}')
        || pre_str.contains("Metaspace");

    if is_metaspace {
        let add_prefix = norm_str.contains("Prepend") || pre_str.contains("\"prepend_scheme\":\"always\"");
        (TokenizerMode::Metaspace, add_prefix)
    } else {
        (TokenizerMode::ByteLevel, false)
    }
}

fn parse_byte_token(tok: &str) -> Option<u8> {
    if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
        u8::from_str_radix(&tok[3..5], 16).ok()
    } else {
        None
    }
}

impl BpeTokenizer {
    pub fn load(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("Read tokenizer {}: {e}", path.display()))?;
        Self::from_str(&raw)
    }

    pub fn from_str(raw: &str) -> Result<Self, String> {
        let root: Value =
            serde_json::from_str(raw).map_err(|e| format!("Parse tokenizer.json: {e}"))?;

        let (mode, add_prefix_space) = detect_tokenizer_mode(&root);

        let mut vocab = HashMap::new();
        let mut id_to_token = HashMap::new();
        let mut byte_fallback_ids = [None; 256];

        if let Some(vobj) = root.pointer("/model/vocab").and_then(|v| v.as_object()) {
            vocab.reserve(vobj.len());
            id_to_token.reserve(vobj.len());
            for (tok, id_val) in vobj {
                if let Some(id) = id_val.as_u64() {
                    let id = id as u32;
                    if let Some(b) = parse_byte_token(tok) {
                        byte_fallback_ids[b as usize] = Some(id);
                    }
                    vocab.insert(tok.clone(), id);
                    id_to_token.insert(id, tok.clone());
                }
            }
        } else if let Some(varr) = root.pointer("/model/vocab").and_then(|v| v.as_array()) {
            // Unigram array format: [[piece, score], ...]
            vocab.reserve(varr.len());
            id_to_token.reserve(varr.len());
            for (idx, item) in varr.iter().enumerate() {
                if let Some(tok) = item.get(0).and_then(|v| v.as_str()) {
                    let id = idx as u32;
                    if let Some(b) = parse_byte_token(tok) {
                        byte_fallback_ids[b as usize] = Some(id);
                    }
                    vocab.insert(tok.to_string(), id);
                    id_to_token.insert(id, tok.to_string());
                }
            }
        }

        let mut special_tokens = Vec::new();
        let mut special_ids = HashSet::new();
        if let Some(arr) = root.get("added_tokens").and_then(|v| v.as_array()) {
            for item in arr {
                if let (Some(content), Some(id)) = (
                    item.get("content").and_then(|v| v.as_str()),
                    item.get("id").and_then(|v| v.as_u64()),
                ) {
                    let id = id as u32;
                    let is_special = item.get("special").and_then(|v| v.as_bool()).unwrap_or(true);
                    vocab.insert(content.to_string(), id);
                    id_to_token.insert(id, content.to_string());
                    special_tokens.push((content.to_string(), id));
                    if is_special {
                        special_ids.insert(id);
                    }
                }
            }
        }
        // Sort longest special token first for greedy matching
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut merges = HashMap::new();
        if let Some(marr) = root.pointer("/model/merges").and_then(|v| v.as_array()) {
            merges.reserve(marr.len());
            let mut merged_buf = String::with_capacity(64);
            for (rank, entry) in marr.iter().enumerate() {
                let pair = if let Some(s) = entry.as_str() {
                    s.split_once(' ')
                } else if let Some(arr) = entry.as_array() {
                    if arr.len() == 2 {
                        arr[0].as_str().zip(arr[1].as_str())
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some((a, b)) = pair {
                    if let (Some(&ia), Some(&ib)) = (vocab.get(a), vocab.get(b)) {
                        merged_buf.clear();
                        merged_buf.push_str(a);
                        merged_buf.push_str(b);
                        if let Some(&im) = vocab.get(&merged_buf) {
                            merges.insert((ia, ib), (rank, im));
                        }
                    }
                }
            }
        }

        let (byte_encoder, byte_decoder) = build_byte_tables();
        let wp_lowercase = root
            .pointer("/normalizer/lowercase")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let wp_prefix = root
            .pointer("/model/continuing_subword_prefix")
            .and_then(|v| v.as_str())
            .unwrap_or("##")
            .to_string();
        let unk_tok = root
            .pointer("/model/unk_token")
            .and_then(|v| v.as_str())
            .unwrap_or("[UNK]");
        let wp_unk_id = vocab.get(unk_tok).copied().unwrap_or(0);

        eprintln!(
            "[airlith-tok] Loaded {:?} tokenizer: vocab={}, merges={}, specials={}",
            mode,
            vocab.len(),
            merges.len(),
            special_tokens.len()
        );
        Ok(Self {
            mode,
            vocab,
            id_to_token,
            special_tokens,
            special_ids,
            merges,
            byte_encoder,
            byte_decoder,
            add_prefix_space,
            byte_fallback_ids,
            wp_lowercase,
            wp_prefix,
            wp_unk_id,
        })
    }

    #[allow(dead_code)]
    pub fn mode(&self) -> TokenizerMode {
        self.mode
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        let mut is_first_chunk = true;
        while !rest.is_empty() {
            let mut matched_special = false;
            for (tok, id) in &self.special_tokens {
                if !tok.is_empty() && rest.starts_with(tok.as_str()) {
                    out.push(*id);
                    rest = &rest[tok.len()..];
                    matched_special = true;
                    is_first_chunk = false;
                    break;
                }
            }
            if matched_special {
                continue;
            }
            let mut next_special = rest.len();
            for (tok, _) in &self.special_tokens {
                if !tok.is_empty() {
                    if let Some(idx) = rest.find(tok.as_str()) {
                        if idx < next_special {
                            next_special = idx;
                        }
                    }
                }
            }
            let chunk = &rest[..next_special];
            self.encode_plain(chunk, is_first_chunk, &mut out);
            is_first_chunk = false;
            rest = &rest[next_special..];
        }
        out
    }

    fn encode_plain(&self, text: &str, is_first: bool, out: &mut Vec<u32>) {
        match self.mode {
            TokenizerMode::WordPiece => {
                let norm = if self.wp_lowercase {
                    text.to_lowercase()
                } else {
                    text.to_string()
                };
                let mut words: Vec<String> = Vec::new();
                let mut cur = String::new();
                for ch in norm.chars() {
                    if ch.is_whitespace() {
                        if !cur.is_empty() {
                            words.push(std::mem::take(&mut cur));
                        }
                    } else if ch.is_ascii_punctuation() || (!ch.is_alphanumeric() && ch != '_') {
                        if !cur.is_empty() {
                            words.push(std::mem::take(&mut cur));
                        }
                        words.push(ch.to_string());
                    } else {
                        cur.push(ch);
                    }
                }
                if !cur.is_empty() {
                    words.push(cur);
                }
                let mut cand = String::with_capacity(64);
                for word in words {
                    if word.len() > 200 {
                        out.push(self.wp_unk_id);
                        continue;
                    }
                    let mut start = 0usize;
                    let mut word_ids: Vec<u32> = Vec::new();
                    let mut bad = false;
                    while start < word.len() {
                        let mut end = word.len();
                        let mut matched: Option<u32> = None;
                        while start < end {
                            cand.clear();
                            if start > 0 {
                                cand.push_str(&self.wp_prefix);
                            }
                            cand.push_str(&word[start..end]);
                            if let Some(&id) = self.vocab.get(&cand) {
                                matched = Some(id);
                                break;
                            }
                            let prev = word[..end]
                                .char_indices()
                                .last()
                                .map(|(i, _)| i)
                                .unwrap_or(start);
                            end = prev;
                        }
                        if let Some(id) = matched {
                            word_ids.push(id);
                            start = end;
                        } else {
                            bad = true;
                            break;
                        }
                    }
                    if bad || word_ids.is_empty() {
                        out.push(self.wp_unk_id);
                    } else {
                        out.extend_from_slice(&word_ids);
                    }
                }
            }
            TokenizerMode::Metaspace => {
                // Gemma 2/3/4 & SentencePiece BPE: replace ' ' with '▁', split preserving boundaries, run ID-BPE!
                let mut normalized = String::with_capacity(text.len() + 4);
                if is_first && self.add_prefix_space && !text.starts_with(' ') && !text.starts_with('\n') {
                    normalized.push('\u{2581}');
                }
                for ch in text.chars() {
                    if ch == ' ' {
                        normalized.push('\u{2581}');
                    } else {
                        normalized.push(ch);
                    }
                }
                // Split on newlines so BPE doesn't merge across turn newlines; keep '▁' attached to following word
                let mut cur = String::new();
                for ch in normalized.chars() {
                    if ch == '\n' || ch == '\r' {
                        if !cur.is_empty() {
                            self.encode_metaspace_piece(&cur, out);
                            cur.clear();
                        }
                        self.encode_metaspace_piece(&ch.to_string(), out);
                    } else if ch == '\u{2581}' {
                        if !cur.is_empty() {
                            self.encode_metaspace_piece(&cur, out);
                            cur.clear();
                        }
                        cur.push(ch);
                    } else {
                        cur.push(ch);
                    }
                }
                if !cur.is_empty() {
                    self.encode_metaspace_piece(&cur, out);
                }
            }
            TokenizerMode::ByteLevel => {
                let mut pieces: Vec<String> = Vec::new();
                let mut cur = String::new();
                let chars: Vec<char> = text.chars().collect();
                let mut i = 0;
                while i < chars.len() {
                    let ch = chars[i];
                    if ch == '\n' || ch == '\r' {
                        if !cur.is_empty() {
                            pieces.push(std::mem::take(&mut cur));
                        }
                        while i < chars.len() && (chars[i] == '\n' || chars[i] == '\r') {
                            cur.push(chars[i]);
                            i += 1;
                        }
                        pieces.push(std::mem::take(&mut cur));
                    } else if ch == ' ' {
                        if !cur.is_empty() {
                            pieces.push(std::mem::take(&mut cur));
                        }
                        cur.push(ch);
                        i += 1;
                        if i < chars.len() && chars[i].is_alphabetic() {
                            while i < chars.len() && chars[i].is_alphabetic() {
                                cur.push(chars[i]);
                                i += 1;
                            }
                            pieces.push(std::mem::take(&mut cur));
                        }
                    } else if ch.is_alphabetic() {
                        if !cur.is_empty() && cur != " " {
                            pieces.push(std::mem::take(&mut cur));
                        }
                        while i < chars.len() && chars[i].is_alphabetic() {
                            cur.push(chars[i]);
                            i += 1;
                        }
                        pieces.push(std::mem::take(&mut cur));
                    } else if ch.is_ascii_digit() {
                        if !cur.is_empty() {
                            pieces.push(std::mem::take(&mut cur));
                        }
                        pieces.push(ch.to_string());
                        i += 1;
                    } else {
                        if !cur.is_empty() && cur != " " {
                            pieces.push(std::mem::take(&mut cur));
                        }
                        cur.push(ch);
                        pieces.push(std::mem::take(&mut cur));
                        i += 1;
                    }
                }
                if !cur.is_empty() {
                    pieces.push(cur);
                }
                for piece in pieces {
                    let mut ids = Vec::with_capacity(piece.len());
                    let mut tmp = [0u8; 4];
                    for &b in piece.as_bytes() {
                        let s = self.byte_encoder[b as usize].encode_utf8(&mut tmp);
                        if let Some(&id) = self.vocab.get(s) {
                            ids.push(id);
                        }
                    }
                    self.bpe_ids(&mut ids);
                    out.extend_from_slice(&ids);
                }
            }
        }
    }

    fn encode_metaspace_piece(&self, piece: &str, out: &mut Vec<u32>) {
        // Fast path: if entire piece is directly in vocab and there are no merges (e.g. Unigram)
        if self.merges.is_empty() {
            if let Some(&id) = self.vocab.get(piece) {
                out.push(id);
                return;
            }
            // Greedy longest match fallback for Unigram-style vocab
            let mut rest = piece;
            while !rest.is_empty() {
                let mut found = None;
                for (end, _) in rest.char_indices().rev() {
                    let slice = &rest[..end + rest[end..].chars().next().unwrap().len_utf8()];
                    if let Some(&id) = self.vocab.get(slice) {
                        found = Some((slice.len(), id));
                        break;
                    }
                }
                if let Some((len, id)) = found {
                    out.push(id);
                    rest = &rest[len..];
                } else {
                    let ch = rest.chars().next().unwrap();
                    for &b in ch.to_string().as_bytes() {
                        if let Some(bid) = self.byte_fallback_ids[b as usize] {
                            out.push(bid);
                        }
                    }
                    rest = &rest[ch.len_utf8()..];
                }
            }
            return;
        }

        let mut ids = Vec::with_capacity(piece.len());
        let mut tmp = [0u8; 4];
        for ch in piece.chars() {
            let s = ch.encode_utf8(&mut tmp);
            if let Some(&id) = self.vocab.get(s) {
                ids.push(id);
            } else {
                for &b in s.as_bytes() {
                    if let Some(bid) = self.byte_fallback_ids[b as usize] {
                        ids.push(bid);
                    }
                }
            }
        }
        self.bpe_ids(&mut ids);
        out.extend_from_slice(&ids);
    }

    fn bpe_ids(&self, ids: &mut Vec<u32>) {
        if ids.len() <= 1 || self.merges.is_empty() {
            return;
        }
        loop {
            let mut best_rank = usize::MAX;
            let mut best_pos = usize::MAX;
            let mut best_merged = 0u32;
            for i in 0..ids.len() - 1 {
                if let Some(&(rank, merged)) = self.merges.get(&(ids[i], ids[i + 1])) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pos = i;
                        best_merged = merged;
                    }
                }
            }
            if best_pos == usize::MAX {
                break;
            }
            let a = ids[best_pos];
            let b = ids[best_pos + 1];
            let mut w = 0usize;
            let mut r = 0usize;
            while r < ids.len() {
                if r + 1 < ids.len() && ids[r] == a && ids[r + 1] == b {
                    ids[w] = best_merged;
                    w += 1;
                    r += 2;
                } else {
                    ids[w] = ids[r];
                    w += 1;
                    r += 1;
                }
            }
            ids.truncate(w);
            if ids.len() <= 1 {
                break;
            }
        }
    }

    pub fn token_id(&self, tok: &str) -> Option<u32> {
        self.vocab.get(tok).copied()
    }

    pub fn decode_token(&self, id: u32) -> String {
        if self.special_ids.contains(&id) {
            return String::new();
        }
        let Some(tok) = self.id_to_token.get(&id) else {
            return String::new();
        };
        match self.mode {
            TokenizerMode::WordPiece => {
                if let Some(rest) = tok.strip_prefix(&self.wp_prefix) {
                    rest.to_string()
                } else {
                    format!(" {tok}")
                }
            }
            TokenizerMode::Metaspace => {
                if let Some(b) = parse_byte_token(tok) {
                    return String::from_utf8_lossy(&[b]).into_owned();
                }
                tok.replace('\u{2581}', " ")
            }
            TokenizerMode::ByteLevel => {
                let bytes: Vec<u8> = tok
                    .chars()
                    .filter_map(|c| self.byte_decoder.get(&c).copied())
                    .collect();
                String::from_utf8_lossy(&bytes).into_owned()
            }
        }
    }

    /// Universal multi-architecture chat prompt formatter driven by `.airgraph` `chat_template`!
    /// Supports `enable_thinking` (Gemma 4 `<|think|>` / Qwen3 open `<think>`).
    pub fn format_messages(
        &self,
        messages: &[(String, String)],
        template: &str,
        add_bos: bool,
        bos_id: u32,
        enable_thinking: bool,
    ) -> Vec<u32> {
        let mut prompt = String::new();
        match template {
            "gemma4" => {
                // Official Google Gemma 4 turn template (`enable_thinking` injects `<|think|>` in system turn!)
                let mut rest = messages;
                if enable_thinking || messages.first().map(|(r, _)| r == "system" || r == "developer").unwrap_or(false) {
                    prompt.push_str("<|turn>system\n");
                    if enable_thinking {
                        prompt.push_str("<|think|>\n");
                    }
                    if let Some((r, c)) = messages.first() {
                        if r == "system" || r == "developer" {
                            prompt.push_str(c.trim());
                            rest = &messages[1..];
                        }
                    }
                    prompt.push_str("<turn|>\n");
                }
                for (role, content) in rest {
                    let r = match role.as_str() {
                        "assistant" => "model",
                        "developer" => "system",
                        other => other,
                    };
                    prompt.push_str("<|turn>");
                    prompt.push_str(r);
                    prompt.push('\n');
                    prompt.push_str(content.trim());
                    prompt.push_str("<turn|>\n");
                }
                prompt.push_str("<|turn>model\n");
            }
            "gemma" => {
                // Gemma 2 / Gemma 3 turn template
                for (role, content) in messages {
                    let r = if role == "assistant" { "model" } else { "user" };
                    prompt.push_str("<start_of_turn>");
                    prompt.push_str(r);
                    prompt.push('\n');
                    prompt.push_str(content.trim());
                    prompt.push_str("<end_of_turn>\n");
                }
                prompt.push_str("<start_of_turn>model\n");
            }
            "llama3" => {
                for (role, content) in messages {
                    let r = if role == "developer" { "system" } else { role.as_str() };
                    prompt.push_str("<|start_header_id|>");
                    prompt.push_str(r);
                    prompt.push_str("<|end_header_id|>\n\n");
                    prompt.push_str(content.trim());
                    prompt.push_str("<|eot_id|>");
                }
                prompt.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            }
            "phi3" => {
                for (role, content) in messages {
                    let r = if role == "developer" { "system" } else { role.as_str() };
                    prompt.push_str("<|");
                    prompt.push_str(r);
                    prompt.push_str("|>\n");
                    prompt.push_str(content.trim());
                    prompt.push_str("<|end|>\n");
                }
                prompt.push_str("<|assistant|>\n");
            }
            "mistral" => {
                prompt.push_str("[INST] ");
                for (idx, (_, content)) in messages.iter().enumerate() {
                    if idx > 0 {
                        prompt.push_str("\n\n");
                    }
                    prompt.push_str(content.trim());
                }
                prompt.push_str(" [/INST]");
            }
            "raw" => {
                for (_, content) in messages {
                    prompt.push_str(content);
                }
            }
            _ => {
                // Default "chatml" (Qwen2 / Qwen2.5 / Qwen3 / SmolLM / Yi)
                for (role, content) in messages {
                    let r = if role == "developer" { "system" } else { role.as_str() };
                    prompt.push_str("<|im_start|>");
                    prompt.push_str(r);
                    prompt.push('\n');
                    prompt.push_str(content);
                    prompt.push_str("<|im_end|>\n");
                }
                prompt.push_str("<|im_start|>assistant\n");
                if template == "qwen3" && !enable_thinking {
                    prompt.push_str("<think>\n\n</think>\n\n");
                }
            }
        }

        let mut ids = Vec::new();
        if add_bos {
            ids.push(bos_id);
        }
        ids.extend(self.encode(&prompt));
        ids
    }

    /// Formats a text input for embedding models (wraps `[CLS]`/`[SEP]` for WordPiece/BERT,
    /// `<s>`/`</s>` or `<bos>`/`<eos>` for SentencePiece/Gemma, or appends EOS for Qwen3-Embedding).
    pub fn encode_for_embedding(
        &self,
        text: &str,
        add_bos: bool,
        bos_id: u32,
        eos_id: Option<u32>,
        bidirectional: bool,
    ) -> Vec<u32> {
        let mut ids = Vec::new();
        if self.mode == TokenizerMode::WordPiece {
            if let Some(cls) = self.token_id("[CLS]").or_else(|| Some(bos_id)) {
                ids.push(cls);
            }
            ids.extend(self.encode(text));
            if let Some(sep) = self.token_id("[SEP]").or(eos_id) {
                ids.push(sep);
            }
            return ids;
        }
        if add_bos {
            ids.push(bos_id);
        }
        ids.extend(self.encode(text));
        if let Some(eid) = eos_id {
            if !bidirectional || self.mode == TokenizerMode::Metaspace {
                if ids.last() != Some(&eid) {
                    ids.push(eid);
                }
            }
        }
        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wordpiece_tokenizer_splits_subwords_and_wraps_cls_sep() {
        let tj = r###"{
            "normalizer": {"type": "BertNormalizer", "lowercase": true},
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "vocab": {
                    "[PAD]": 0, "[UNK]": 100, "[CLS]": 101, "[SEP]": 102,
                    "air": 200, "##lith": 201, "alert": 202, "##s": 203, "!": 204
                }
            },
            "added_tokens": [
                {"id": 100, "content": "[UNK]", "special": true},
                {"id": 101, "content": "[CLS]", "special": true},
                {"id": 102, "content": "[SEP]", "special": true}
            ]
        }"###;
        let tok = BpeTokenizer::from_str(tj).unwrap();
        assert_eq!(tok.mode(), TokenizerMode::WordPiece);
        let ids = tok.encode_for_embedding("Airlith Alerts!", false, 101, Some(102), true);
        assert_eq!(ids, vec![101, 200, 201, 202, 203, 204, 102]);
    }
}
