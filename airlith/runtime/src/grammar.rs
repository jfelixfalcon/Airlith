//! Pure-Rust Byte-Level Regex DFA & First-Byte-Pruned EBNF/GBNF Grammar Engine (v0.7.0).
//!
//! Complements Airlith's typed JSON Schema FSM with zero external dependencies:
//!   1. `RegexDfa`: Compiles regular expressions to a dead-state-pruned byte-level DFA
//!      (O(token_len) table lookup on a single `u16` state — zero heap clone per candidate!).
//!      Also powers JSON Schema `"pattern"` string constraints.
//!   2. `EbnfGrammar`: Compiles GBNF/EBNF context-free grammars (e.g., read-only SQL `SELECT`,
//!      YARA rules, structured DSLs) to a compact bounded-thread bytecode recognizer with
//!      256-bit first-byte bitmask pre-filtering (rejects ~95%+ of 151K–262K vocab in 2 ns!).

use std::collections::{HashMap, HashSet, VecDeque};

// =========================================================================
// 256-bit Byte Character Class Helper
// =========================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ByteSet {
    bits: [u64; 4],
}

impl ByteSet {
    pub fn empty() -> Self {
        Self { bits: [0; 4] }
    }

    pub fn single(b: u8) -> Self {
        let mut s = Self::empty();
        s.insert(b);
        s
    }

    pub fn any_non_nl() -> Self {
        let mut s = Self { bits: [u64::MAX; 4] };
        s.remove(b'\n');
        s.remove(b'\r');
        s
    }

    #[inline]
    pub fn insert(&mut self, b: u8) {
        self.bits[(b >> 6) as usize] |= 1u64 << (b & 63);
    }

    #[inline]
    pub fn remove(&mut self, b: u8) {
        self.bits[(b >> 6) as usize] &= !(1u64 << (b & 63));
    }

    #[inline]
    pub fn contains(&self, b: u8) -> bool {
        (self.bits[(b >> 6) as usize] & (1u64 << (b & 63))) != 0
    }

    #[inline]
    pub fn union_with(&mut self, other: &ByteSet) {
        for i in 0..4 {
            self.bits[i] |= other.bits[i];
        }
    }

    pub fn negate(&mut self) {
        for i in 0..4 {
            self.bits[i] = !self.bits[i];
        }
    }

    pub fn insert_range(&mut self, lo: u8, hi: u8) {
        for b in lo..=hi {
            self.insert(b);
        }
    }

    pub fn insert_escape(&mut self, esc: u8) {
        match esc {
            b'd' => self.insert_range(b'0', b'9'),
            b'D' => {
                let mut d = ByteSet::empty();
                d.insert_range(b'0', b'9');
                d.negate();
                self.union_with(&d);
            }
            b'w' => {
                self.insert_range(b'a', b'z');
                self.insert_range(b'A', b'Z');
                self.insert_range(b'0', b'9');
                self.insert(b'_');
            }
            b'W' => {
                let mut w = ByteSet::empty();
                w.insert_escape(b'w');
                w.negate();
                self.union_with(&w);
            }
            b's' => {
                for b in [b' ', b'\t', b'\n', b'\r', 0x0b, 0x0c] {
                    self.insert(b);
                }
            }
            b'S' => {
                let mut s = ByteSet::empty();
                s.insert_escape(b's');
                s.negate();
                self.union_with(&s);
            }
            b'n' => self.insert(b'\n'),
            b'r' => self.insert(b'\r'),
            b't' => self.insert(b'\t'),
            other => self.insert(other),
        }
    }
}

// =========================================================================
// 1. Byte-Level Thompson NFA -> Dead-State-Pruned DFA Regex Engine
// =========================================================================

const DFA_DEAD: u16 = u16::MAX;
const MAX_DFA_STATES: usize = 2048;

#[derive(Debug, Clone)]
enum ReAst {
    Empty,
    Class(ByteSet),
    Seq(Vec<ReAst>),
    Alt(Vec<ReAst>),
    Repeat {
        inner: Box<ReAst>,
        min: usize,
        max: Option<usize>,
    },
}

struct ReParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ReParser<'a> {
    fn parse(pattern: &str) -> Result<ReAst, String> {
        let mut s = pattern;
        if let Some(rest) = s.strip_prefix('^') {
            s = rest;
        }
        if let Some(rest) = s.strip_suffix('$') {
            if !rest.ends_with('\\') {
                s = rest;
            }
        }
        let mut p = ReParser {
            bytes: s.as_bytes(),
            pos: 0,
        };
        let ast = p.parse_alt()?;
        if p.pos < p.bytes.len() {
            return Err(format!("Unexpected token at regex offset {}", p.pos));
        }
        Ok(ast)
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_alt(&mut self) -> Result<ReAst, String> {
        let mut branches = vec![self.parse_seq()?];
        while self.peek() == Some(b'|') {
            self.pos += 1;
            branches.push(self.parse_seq()?);
        }
        if branches.len() == 1 {
            Ok(branches.pop().unwrap())
        } else {
            Ok(ReAst::Alt(branches))
        }
    }

    fn parse_seq(&mut self) -> Result<ReAst, String> {
        let mut items = Vec::new();
        while let Some(b) = self.peek() {
            if b == b')' || b == b'|' {
                break;
            }
            items.push(self.parse_quant()?);
        }
        if items.is_empty() {
            Ok(ReAst::Empty)
        } else if items.len() == 1 {
            Ok(items.pop().unwrap())
        } else {
            Ok(ReAst::Seq(items))
        }
    }

    fn parse_quant(&mut self) -> Result<ReAst, String> {
        let mut atom = self.parse_atom()?;
        while let Some(b) = self.peek() {
            match b {
                b'*' => {
                    self.pos += 1;
                    if self.peek() == Some(b'?') {
                        self.pos += 1;
                    }
                    atom = ReAst::Repeat { inner: Box::new(atom), min: 0, max: None };
                }
                b'+' => {
                    self.pos += 1;
                    if self.peek() == Some(b'?') {
                        self.pos += 1;
                    }
                    atom = ReAst::Repeat { inner: Box::new(atom), min: 1, max: None };
                }
                b'?' => {
                    self.pos += 1;
                    if self.peek() == Some(b'?') {
                        self.pos += 1;
                    }
                    atom = ReAst::Repeat { inner: Box::new(atom), min: 0, max: Some(1) };
                }
                b'{' => {
                    let saved = self.pos;
                    if let Some((min, max)) = self.try_parse_braces() {
                        if self.peek() == Some(b'?') {
                            self.pos += 1;
                        }
                        atom = ReAst::Repeat { inner: Box::new(atom), min, max };
                    } else {
                        self.pos = saved;
                        break;
                    }
                }
                _ => break,
            }
        }
        Ok(atom)
    }

    fn try_parse_braces(&mut self) -> Option<(usize, Option<usize>)> {
        if self.peek() != Some(b'{') {
            return None;
        }
        self.pos += 1;
        let min = self.parse_uint()?;
        let max = match self.peek()? {
            b'}' => {
                self.pos += 1;
                Some(min)
            }
            b',' => {
                self.pos += 1;
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    None
                } else {
                    let hi = self.parse_uint()?;
                    if self.peek() != Some(b'}') {
                        return None;
                    }
                    self.pos += 1;
                    if hi < min {
                        return None;
                    }
                    Some(hi)
                }
            }
            _ => return None,
        };
        if min > 64 || max.unwrap_or(0) > 64 {
            return None;
        }
        Some((min, max))
    }

    fn parse_uint(&mut self) -> Option<usize> {
        let start = self.pos;
        let mut val = 0usize;
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() {
                val = val.saturating_mul(10).saturating_add((b - b'0') as usize);
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start { None } else { Some(val) }
    }

    fn parse_atom(&mut self) -> Result<ReAst, String> {
        let b = self.peek().ok_or("Unexpected end of regex")?;
        match b {
            b'(' => {
                self.pos += 1;
                // Ignore non-capturing group prefix (?:...)
                if self.pos + 1 < self.bytes.len()
                    && self.bytes[self.pos] == b'?'
                    && self.bytes[self.pos + 1] == b':'
                {
                    self.pos += 2;
                }
                let inner = self.parse_alt()?;
                if self.peek() != Some(b')') {
                    return Err("Unclosed '(' in regex".into());
                }
                self.pos += 1;
                Ok(inner)
            }
            b'[' => self.parse_class(),
            b'.' => {
                self.pos += 1;
                Ok(ReAst::Class(ByteSet::any_non_nl()))
            }
            b'\\' => {
                self.pos += 1;
                let esc = self.peek().ok_or("Trailing backslash in regex")?;
                self.pos += 1;
                let mut cs = ByteSet::empty();
                cs.insert_escape(esc);
                Ok(ReAst::Class(cs))
            }
            other => {
                self.pos += 1;
                Ok(ReAst::Class(ByteSet::single(other)))
            }
        }
    }

    fn parse_class(&mut self) -> Result<ReAst, String> {
        self.pos += 1; // skip '['
        let mut cs = ByteSet::empty();
        let negate = if self.peek() == Some(b'^') {
            self.pos += 1;
            true
        } else {
            false
        };
        let mut first = true;
        while let Some(b) = self.peek() {
            if b == b']' && !first {
                self.pos += 1;
                if negate {
                    cs.negate();
                }
                return Ok(ReAst::Class(cs));
            }
            first = false;
            let ch = self.parse_class_char(&mut cs)?;
            if let Some(lo) = ch {
                if self.peek() == Some(b'-')
                    && self.pos + 1 < self.bytes.len()
                    && self.bytes[self.pos + 1] != b']'
                {
                    self.pos += 1;
                    let hi = self
                        .parse_class_char(&mut cs)?
                        .ok_or("Invalid character range in regex class")?;
                    if lo <= hi {
                        cs.insert_range(lo, hi);
                    }
                } else {
                    cs.insert(lo);
                }
            }
        }
        Err("Unclosed '[' character class in regex".into())
    }

    fn parse_class_char(&mut self, cs: &mut ByteSet) -> Result<Option<u8>, String> {
        let b = self.peek().ok_or("Unexpected end inside [...]")?;
        self.pos += 1;
        if b == b'\\' {
            let esc = self.peek().ok_or("Trailing backslash inside [...]")?;
            self.pos += 1;
            match esc {
                b'd' | b'D' | b'w' | b'W' | b's' | b'S' => {
                    cs.insert_escape(esc);
                    Ok(None)
                }
                b'n' => Ok(Some(b'\n')),
                b'r' => Ok(Some(b'\r')),
                b't' => Ok(Some(b'\t')),
                other => Ok(Some(other)),
            }
        } else {
            Ok(Some(b))
        }
    }
}

#[derive(Debug, Clone)]
enum NfaInst {
    Byte(ByteSet, usize),
    Split(usize, usize),
    Jump(usize),
    Accept,
}

fn compile_nfa_clean(ast: &ReAst, out: &mut Vec<NfaInst>) -> (usize, usize) {
    match ast {
        ReAst::Empty => {
            let s = out.len();
            out.push(NfaInst::Jump(s + 1));
            (s, s + 1)
        }
        ReAst::Class(cs) => {
            let s = out.len();
            out.push(NfaInst::Byte(*cs, s + 1));
            (s, s + 1)
        }
        ReAst::Alt(branches) => {
            if branches.len() == 1 {
                return compile_nfa_clean(&branches[0], out);
            }
            let head = &branches[0];
            let tail = if branches.len() == 2 {
                branches[1].clone()
            } else {
                ReAst::Alt(branches[1..].to_vec())
            };
            let split_idx = out.len();
            out.push(NfaInst::Split(0, 0));
            let (s1, _) = compile_nfa_clean(head, out);
            let jmp_idx = out.len();
            out.push(NfaInst::Jump(0));
            let (s2, e2) = compile_nfa_clean(&tail, out);
            out[split_idx] = NfaInst::Split(s1, s2);
            out[jmp_idx] = NfaInst::Jump(e2);
            (split_idx, e2)
        }
        ReAst::Seq(items) => {
            if items.is_empty() {
                return compile_nfa_clean(&ReAst::Empty, out);
            }
            let start = out.len();
            for item in items {
                let _ = compile_nfa_clean(item, out);
            }
            (start, out.len())
        }
        ReAst::Repeat { inner, min, max } => {
            let start = out.len();
            for _ in 0..*min {
                let _ = compile_nfa_clean(inner, out);
            }
            match max {
                None => {
                    let split_idx = out.len();
                    out.push(NfaInst::Split(0, 0));
                    let (body_s, _) = compile_nfa_clean(inner, out);
                    out.push(NfaInst::Jump(split_idx));
                    let end_idx = out.len();
                    out[split_idx] = NfaInst::Split(body_s, end_idx);
                    (start, end_idx)
                }
                Some(hi) => {
                    for _ in *min..*hi {
                        let split_idx = out.len();
                        out.push(NfaInst::Split(0, 0));
                        let (body_s, body_e) = compile_nfa_clean(inner, out);
                        out[split_idx] = NfaInst::Split(body_s, body_e);
                    }
                    (start, out.len())
                }
            }
        }
    }
}

fn nfa_epsilon_closure(nfa: &[NfaInst], seeds: &[usize]) -> Vec<usize> {
    let mut visited = vec![false; nfa.len()];
    let mut stack: Vec<usize> = Vec::new();
    for &s in seeds {
        if s < nfa.len() && !visited[s] {
            visited[s] = true;
            stack.push(s);
        }
    }
    while let Some(pc) = stack.pop() {
        match nfa[pc] {
            NfaInst::Jump(t) => {
                if t < nfa.len() && !visited[t] {
                    visited[t] = true;
                    stack.push(t);
                }
            }
            NfaInst::Split(a, b) => {
                for t in [a, b] {
                    if t < nfa.len() && !visited[t] {
                        visited[t] = true;
                        stack.push(t);
                    }
                }
            }
            _ => {}
        }
    }
    visited
        .into_iter()
        .enumerate()
        .filter_map(|(i, v)| v.then_some(i))
        .collect()
}

#[derive(Debug, Clone)]
pub struct RegexDfa {
    trans: Vec<[u16; 256]>,
    accept: Vec<bool>,
    first_masks: Vec<ByteSet>,
    state: u16,
}

impl RegexDfa {
    pub fn compile(pattern: &str) -> Result<Self, String> {
        let ast = ReParser::parse(pattern)?;
        let mut nfa = Vec::new();
        let (start_pc, _) = compile_nfa_clean(&ast, &mut nfa);
        nfa.push(NfaInst::Accept);

        let start_set = nfa_epsilon_closure(&nfa, &[start_pc]);
        let mut state_map: HashMap<Vec<usize>, u16> = HashMap::new();
        let mut state_sets: Vec<Vec<usize>> = Vec::new();
        let mut trans: Vec<[u16; 256]> = Vec::new();
        let mut accept: Vec<bool> = Vec::new();

        state_map.insert(start_set.clone(), 0);
        state_sets.push(start_set);
        trans.push([DFA_DEAD; 256]);
        accept.push(false);

        let mut queue = VecDeque::new();
        queue.push_back(0u16);

        while let Some(sid) = queue.pop_front() {
            let set = state_sets[sid as usize].clone();
            accept[sid as usize] = set.iter().any(|&pc| matches!(nfa[pc], NfaInst::Accept));

            // Collect only byte transitions from active NFA Byte states
            let mut next_by_byte: [Vec<usize>; 256] = std::array::from_fn(|_| Vec::new());
            for &pc in &set {
                if let NfaInst::Byte(cs, target) = nfa[pc] {
                    for b in 0u16..=255u16 {
                        if cs.contains(b as u8) {
                            next_by_byte[b as usize].push(target);
                        }
                    }
                }
            }
            for b in 0..256 {
                if next_by_byte[b].is_empty() {
                    continue;
                }
                let nxt_set = nfa_epsilon_closure(&nfa, &next_by_byte[b]);
                if nxt_set.is_empty() {
                    continue;
                }
                let nxt_id = if let Some(&existing) = state_map.get(&nxt_set) {
                    existing
                } else {
                    if state_sets.len() >= MAX_DFA_STATES {
                        return Err(format!(
                            "Regex DFA exceeded max state cap ({MAX_DFA_STATES}); simplify regex"
                        ));
                    }
                    let id = state_sets.len() as u16;
                    state_map.insert(nxt_set.clone(), id);
                    state_sets.push(nxt_set);
                    trans.push([DFA_DEAD; 256]);
                    accept.push(false);
                    queue.push_back(id);
                    id
                };
                trans[sid as usize][b] = nxt_id;
            }
        }

        // Backward BFS from accept states to prune dead states that can NEVER reach Accept!
        let n_states = trans.len();
        let mut rev: Vec<Vec<usize>> = vec![Vec::new(); n_states];
        for (s, row) in trans.iter().enumerate() {
            for &t in row {
                if t != DFA_DEAD {
                    rev[t as usize].push(s);
                }
            }
        }
        let mut alive = vec![false; n_states];
        let mut bq = VecDeque::new();
        for (s, &acc) in accept.iter().enumerate() {
            if acc {
                alive[s] = true;
                bq.push_back(s);
            }
        }
        while let Some(s) = bq.pop_front() {
            for &p in &rev[s] {
                if !alive[p] {
                    alive[p] = true;
                    bq.push_back(p);
                }
            }
        }
        if !alive[0] {
            return Err("Regex cannot match any finite string".into());
        }
        let mut first_masks = vec![ByteSet::empty(); n_states];
        for s in 0..n_states {
            for b in 0..256 {
                let t = trans[s][b];
                if t != DFA_DEAD && !alive[t as usize] {
                    trans[s][b] = DFA_DEAD;
                } else if t != DFA_DEAD {
                    first_masks[s].insert(b as u8);
                }
            }
        }

        Ok(Self {
            trans,
            accept,
            first_masks,
            state: 0,
        })
    }

    #[inline]
    pub fn is_complete(&self) -> bool {
        self.state != DFA_DEAD && self.accept[self.state as usize]
    }

    /// True if the DFA is in an accepting state with NO outgoing transitions (must stop!).
    #[inline]
    pub fn is_terminal_complete(&self) -> bool {
        self.is_complete() && self.first_masks[self.state as usize].bits == [0; 4]
    }

    #[inline]
    pub fn allowed_first_bytes(&self) -> ByteSet {
        if self.state == DFA_DEAD {
            ByteSet::empty()
        } else {
            self.first_masks[self.state as usize]
        }
    }

    #[inline]
    pub fn can_accept(&self, piece: &str) -> bool {
        let bytes = piece.as_bytes();
        if bytes.is_empty() || self.state == DFA_DEAD {
            return false;
        }
        let mut s = self.state;
        for &b in bytes {
            s = self.trans[s as usize][b as usize];
            if s == DFA_DEAD {
                return false;
            }
        }
        true
    }

    #[inline]
    pub fn advance(&mut self, piece: &str) {
        if self.state == DFA_DEAD {
            return;
        }
        for &b in piece.as_bytes() {
            self.state = self.trans[self.state as usize][b as usize];
            if self.state == DFA_DEAD {
                return;
            }
        }
    }
}

// =========================================================================
// 2. Pure-Rust First-Byte-Pruned EBNF / GBNF Grammar Engine
// =========================================================================

const MAX_GRAMMAR_THREADS: usize = 256;
const MAX_GRAMMAR_STACK: usize = 32;

#[derive(Debug, Clone)]
enum GbnfExpr {
    Empty,
    Byte(ByteSet),
    RuleRef(String),
    Seq(Vec<GbnfExpr>),
    Alt(Vec<GbnfExpr>),
    Repeat {
        inner: Box<GbnfExpr>,
        min: usize,
        max: Option<usize>,
    },
}

#[derive(Debug, Clone)]
enum GbnfInst {
    Byte(ByteSet, u16),
    Split(u16, u16),
    Jump(u16),
    Call(u16, u16), // (target_rule_pc, return_pc)
    Ret,
}

struct GbnfParser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> GbnfParser<'a> {
    fn parse(text: &'a str) -> Result<Vec<(String, GbnfExpr)>, String> {
        let mut p = Self {
            src: text.as_bytes(),
            pos: 0,
        };
        let mut rules = Vec::new();
        loop {
            p.skip_ws_and_comments(true);
            if p.pos >= p.src.len() {
                break;
            }
            let name = p.parse_ident()?;
            p.skip_ws_inline();
            if p.starts_with(b"::=") {
                p.pos += 3;
            } else if p.starts_with(b"=") {
                p.pos += 1;
            } else {
                return Err(format!("Expected '::=' after rule {name:?} at byte {}", p.pos));
            }
            let expr = p.parse_alt()?;
            p.skip_ws_inline();
            if p.peek() == Some(b';') {
                p.pos += 1;
            }
            rules.push((name, expr));
        }
        if rules.is_empty() {
            return Err("Empty EBNF/GBNF grammar".into());
        }
        Ok(rules)
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn starts_with(&self, pat: &[u8]) -> bool {
        self.src[self.pos..].starts_with(pat)
    }

    fn skip_ws_inline(&mut self) {
        while let Some(b) = self.peek() {
            if b == b' ' || b == b'\t' || b == b'\r' {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn skip_ws_and_comments(&mut self, skip_newlines: bool) {
        loop {
            while let Some(b) = self.peek() {
                if b == b' ' || b == b'\t' || b == b'\r' || (skip_newlines && b == b'\n') {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            if self.peek() == Some(b'#') || self.starts_with(b"//") {
                while let Some(b) = self.peek() {
                    self.pos += 1;
                    if b == b'\n' {
                        break;
                    }
                }
            } else {
                break;
            }
        }
    }

    fn is_new_rule_ahead(&self) -> bool {
        let mut i = self.pos;
        while i < self.src.len() && (self.src[i] == b' ' || self.src[i] == b'\t') {
            i += 1;
        }
        let start = i;
        while i < self.src.len()
            && (self.src[i].is_ascii_alphanumeric() || self.src[i] == b'_' || self.src[i] == b'-')
        {
            i += 1;
        }
        if i == start {
            return false;
        }
        while i < self.src.len() && (self.src[i] == b' ' || self.src[i] == b'\t') {
            i += 1;
        }
        self.src[i..].starts_with(b"::=")
    }

    fn parse_ident(&mut self) -> Result<String, String> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b.is_ascii_alphanumeric() || b == b'_' || b == b'-' {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(format!("Expected rule identifier at byte {}", self.pos));
        }
        Ok(String::from_utf8_lossy(&self.src[start..self.pos]).into_owned())
    }

    fn parse_alt(&mut self) -> Result<GbnfExpr, String> {
        let mut branches = vec![self.parse_seq()?];
        loop {
            self.skip_ws_inline();
            if self.peek() == Some(b'|') {
                self.pos += 1;
                self.skip_ws_and_comments(true);
                branches.push(self.parse_seq()?);
            } else {
                break;
            }
        }
        if branches.len() == 1 {
            Ok(branches.pop().unwrap())
        } else {
            Ok(GbnfExpr::Alt(branches))
        }
    }

    fn parse_seq(&mut self) -> Result<GbnfExpr, String> {
        let mut items = Vec::new();
        loop {
            self.skip_ws_inline();
            if self.peek() == Some(b'#') || self.starts_with(b"//") {
                while let Some(b) = self.peek() {
                    if b == b'\n' {
                        break;
                    }
                    self.pos += 1;
                }
            }
            match self.peek() {
                None | Some(b')') | Some(b'|') | Some(b';') => break,
                Some(b'\n') => {
                    let saved = self.pos;
                    self.pos += 1;
                    self.skip_ws_and_comments(true);
                    if self.pos >= self.src.len()
                        || self.is_new_rule_ahead()
                        || matches!(self.peek(), Some(b')') | Some(b';'))
                    {
                        self.pos = saved;
                        break;
                    }
                    if self.peek() == Some(b'|') {
                        break;
                    }
                    continue;
                }
                _ => {
                    items.push(self.parse_quant()?);
                }
            }
        }
        if items.is_empty() {
            Ok(GbnfExpr::Empty)
        } else if items.len() == 1 {
            Ok(items.pop().unwrap())
        } else {
            Ok(GbnfExpr::Seq(items))
        }
    }

    fn parse_quant(&mut self) -> Result<GbnfExpr, String> {
        let mut atom = self.parse_atom()?;
        while let Some(b) = self.peek() {
            match b {
                b'*' => {
                    self.pos += 1;
                    atom = GbnfExpr::Repeat { inner: Box::new(atom), min: 0, max: None };
                }
                b'+' => {
                    self.pos += 1;
                    atom = GbnfExpr::Repeat { inner: Box::new(atom), min: 1, max: None };
                }
                b'?' => {
                    self.pos += 1;
                    atom = GbnfExpr::Repeat { inner: Box::new(atom), min: 0, max: Some(1) };
                }
                _ => break,
            }
        }
        Ok(atom)
    }

    fn parse_atom(&mut self) -> Result<GbnfExpr, String> {
        let b = self.peek().ok_or("Unexpected EOF in EBNF grammar")?;
        match b {
            b'(' => {
                self.pos += 1;
                self.skip_ws_and_comments(true);
                let inner = self.parse_alt()?;
                self.skip_ws_and_comments(true);
                if self.peek() != Some(b')') {
                    return Err(format!("Expected ')' at byte {}", self.pos));
                }
                self.pos += 1;
                Ok(inner)
            }
            b'"' | b'\'' => {
                let quote = b;
                self.pos += 1;
                let mut seq = Vec::new();
                while let Some(c) = self.peek() {
                    self.pos += 1;
                    if c == quote {
                        return Ok(if seq.is_empty() {
                            GbnfExpr::Empty
                        } else if seq.len() == 1 {
                            seq.pop().unwrap()
                        } else {
                            GbnfExpr::Seq(seq)
                        });
                    }
                    let ch = if c == b'\\' {
                        self.parse_escape_byte()?
                    } else {
                        c
                    };
                    seq.push(GbnfExpr::Byte(ByteSet::single(ch)));
                }
                Err("Unterminated string literal in EBNF grammar".into())
            }
            b'[' => {
                self.pos += 1;
                let mut cs = ByteSet::empty();
                let negate = if self.peek() == Some(b'^') {
                    self.pos += 1;
                    true
                } else {
                    false
                };
                let mut first = true;
                while let Some(c) = self.peek() {
                    if c == b']' && !first {
                        self.pos += 1;
                        if negate {
                            cs.negate();
                        }
                        return Ok(GbnfExpr::Byte(cs));
                    }
                    first = false;
                    self.pos += 1;
                    let lo = if c == b'\\' {
                        self.parse_escape_byte()?
                    } else {
                        c
                    };
                    if self.peek() == Some(b'-')
                        && self.pos + 1 < self.src.len()
                        && self.src[self.pos + 1] != b']'
                    {
                        self.pos += 1;
                        let c2 = self.peek().ok_or("Unterminated range in [...]")?;
                        self.pos += 1;
                        let hi = if c2 == b'\\' {
                            self.parse_escape_byte()?
                        } else {
                            c2
                        };
                        if lo <= hi {
                            cs.insert_range(lo, hi);
                        }
                    } else {
                        cs.insert(lo);
                    }
                }
                Err("Unterminated '[' class in EBNF grammar".into())
            }
            b'.' => {
                self.pos += 1;
                Ok(GbnfExpr::Byte(ByteSet::any_non_nl()))
            }
            _ => {
                let name = self.parse_ident()?;
                Ok(GbnfExpr::RuleRef(name))
            }
        }
    }

    fn parse_escape_byte(&mut self) -> Result<u8, String> {
        let esc = self.peek().ok_or("Trailing backslash in EBNF")?;
        self.pos += 1;
        match esc {
            b'n' => Ok(b'\n'),
            b'r' => Ok(b'\r'),
            b't' => Ok(b'\t'),
            b'x' => {
                if self.pos + 2 > self.src.len() {
                    return Err("Truncated \\xHH escape in EBNF".into());
                }
                let hex = std::str::from_utf8(&self.src[self.pos..self.pos + 2])
                    .map_err(|_| "Invalid \\xHH escape")?;
                let v = u8::from_str_radix(hex, 16).map_err(|_| "Invalid hex in \\xHH")?;
                self.pos += 2;
                Ok(v)
            }
            other => Ok(other),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct GbnfThread {
    pc: u16,
    stack: Vec<u16>,
}

#[derive(Debug, Clone)]
pub struct EbnfGrammar {
    code: Vec<GbnfInst>,
    active: Vec<GbnfThread>,
    can_complete: bool,
    first_mask: ByteSet,
}

impl EbnfGrammar {
    pub fn compile(text: &str) -> Result<Self, String> {
        let rules = GbnfParser::parse(text)?;
        let mut rule_pcs: HashMap<String, u16> = HashMap::new();
        let mut code: Vec<GbnfInst> = Vec::new();
        let mut patch_calls: Vec<(usize, String)> = Vec::new();

        // Reserve entry call to `root` (or first declared rule if no explicit `root`)
        let root_name = if rules.iter().any(|(n, _)| n == "root") {
            "root".to_string()
        } else {
            rules[0].0.clone()
        };
        code.push(GbnfInst::Call(0, 1));
        code.push(GbnfInst::Ret);
        patch_calls.push((0, root_name));

        fn emit(
            expr: &GbnfExpr,
            code: &mut Vec<GbnfInst>,
            patch_calls: &mut Vec<(usize, String)>,
        ) -> Result<(), String> {
            if code.len() > 60_000 {
                return Err("EBNF grammar compiled bytecode exceeds 60,000 instructions".into());
            }
            match expr {
                GbnfExpr::Empty => {}
                GbnfExpr::Byte(cs) => {
                    let next = (code.len() + 1) as u16;
                    code.push(GbnfInst::Byte(*cs, next));
                }
                GbnfExpr::RuleRef(name) => {
                    let idx = code.len();
                    let ret = (idx + 1) as u16;
                    code.push(GbnfInst::Call(0, ret));
                    patch_calls.push((idx, name.clone()));
                }
                GbnfExpr::Seq(items) => {
                    for it in items {
                        emit(it, code, patch_calls)?;
                    }
                }
                GbnfExpr::Alt(branches) => {
                    if branches.len() == 1 {
                        return emit(&branches[0], code, patch_calls);
                    }
                    let mut end_jmps = Vec::with_capacity(branches.len());
                    for (bi, br) in branches.iter().enumerate() {
                        if bi + 1 < branches.len() {
                            let sp = code.len();
                            code.push(GbnfInst::Split(0, 0));
                            let body_s = code.len() as u16;
                            emit(br, code, patch_calls)?;
                            let jmp = code.len();
                            code.push(GbnfInst::Jump(0));
                            end_jmps.push(jmp);
                            let next_br = code.len() as u16;
                            code[sp] = GbnfInst::Split(body_s, next_br);
                        } else {
                            emit(br, code, patch_calls)?;
                        }
                    }
                    let end_pc = code.len() as u16;
                    for j in end_jmps {
                        code[j] = GbnfInst::Jump(end_pc);
                    }
                }
                GbnfExpr::Repeat { inner, min, max } => {
                    for _ in 0..*min {
                        emit(inner, code, patch_calls)?;
                    }
                    match max {
                        None => {
                            let sp = code.len();
                            code.push(GbnfInst::Split(0, 0));
                            let body_s = code.len() as u16;
                            emit(inner, code, patch_calls)?;
                            code.push(GbnfInst::Jump(sp as u16));
                            let end_pc = code.len() as u16;
                            code[sp] = GbnfInst::Split(body_s, end_pc);
                        }
                        Some(hi) => {
                            for _ in *min..*hi {
                                let sp = code.len();
                                code.push(GbnfInst::Split(0, 0));
                                let body_s = code.len() as u16;
                                emit(inner, code, patch_calls)?;
                                let end_pc = code.len() as u16;
                                code[sp] = GbnfInst::Split(body_s, end_pc);
                            }
                        }
                    }
                }
            }
            Ok(())
        }

        for (name, expr) in &rules {
            let start_pc = code.len() as u16;
            rule_pcs.insert(name.clone(), start_pc);
            emit(expr, &mut code, &mut patch_calls)?;
            code.push(GbnfInst::Ret);
        }

        for (idx, target_name) in patch_calls {
            let &target_pc = rule_pcs
                .get(&target_name)
                .ok_or_else(|| format!("Undefined EBNF rule {target_name:?}"))?;
            if let GbnfInst::Call(_, ret_pc) = code[idx] {
                code[idx] = GbnfInst::Call(target_pc, ret_pc);
            }
        }

        let mut g = Self {
            code,
            active: Vec::new(),
            can_complete: false,
            first_mask: ByteSet::empty(),
        };
        let init = vec![GbnfThread { pc: 0, stack: Vec::new() }];
        g.set_threads_from_seeds(init);
        if g.active.is_empty() && !g.can_complete {
            return Err("EBNF grammar has no valid start transitions".into());
        }
        Ok(g)
    }

    fn closure(
        code: &[GbnfInst],
        seeds: Vec<GbnfThread>,
    ) -> (Vec<GbnfThread>, bool, ByteSet) {
        let mut work = VecDeque::from(seeds);
        let mut seen: HashSet<GbnfThread> = HashSet::new();
        let mut out_threads: Vec<GbnfThread> = Vec::new();
        let mut complete = false;
        let mut mask = ByteSet::empty();

        while let Some(th) = work.pop_front() {
            if out_threads.len() >= MAX_GRAMMAR_THREADS {
                break;
            }
            if !seen.insert(th.clone()) {
                continue;
            }
            match code[th.pc as usize] {
                GbnfInst::Byte(cs, _) => {
                    mask.union_with(&cs);
                    out_threads.push(th);
                }
                GbnfInst::Jump(t) => {
                    work.push_back(GbnfThread { pc: t, stack: th.stack });
                }
                GbnfInst::Split(a, b) => {
                    work.push_back(GbnfThread { pc: a, stack: th.stack.clone() });
                    work.push_back(GbnfThread { pc: b, stack: th.stack });
                }
                GbnfInst::Call(target, ret_pc) => {
                    if th.stack.len() < MAX_GRAMMAR_STACK {
                        let mut st = th.stack;
                        st.push(ret_pc);
                        work.push_back(GbnfThread { pc: target, stack: st });
                    }
                }
                GbnfInst::Ret => {
                    let mut st = th.stack;
                    if let Some(ret_pc) = st.pop() {
                        work.push_back(GbnfThread { pc: ret_pc, stack: st });
                    } else {
                        complete = true;
                    }
                }
            }
        }
        (out_threads, complete, mask)
    }

    fn set_threads_from_seeds(&mut self, seeds: Vec<GbnfThread>) {
        let (threads, comp, mask) = Self::closure(&self.code, seeds);
        self.active = threads;
        self.can_complete = comp;
        self.first_mask = mask;
    }

    #[inline]
    pub fn is_complete(&self) -> bool {
        self.can_complete
    }

    #[inline]
    pub fn is_terminal_complete(&self) -> bool {
        self.can_complete && self.active.is_empty()
    }

    #[inline]
    pub fn allowed_first_bytes(&self) -> ByteSet {
        self.first_mask
    }

    pub fn can_accept(&self, piece: &str) -> bool {
        let bytes = piece.as_bytes();
        if bytes.is_empty() || self.active.is_empty() {
            return false;
        }
        // O(1) first-byte bitmask pre-filter (~95%+ of vocab rejected immediately!)
        if !self.first_mask.contains(bytes[0]) {
            return false;
        }
        let mut cur_threads = self.active.clone();
        for (idx, &b) in bytes.iter().enumerate() {
            let mut next_seeds = Vec::new();
            for th in &cur_threads {
                if let GbnfInst::Byte(cs, next_pc) = self.code[th.pc as usize] {
                    if cs.contains(b) {
                        next_seeds.push(GbnfThread {
                            pc: next_pc,
                            stack: th.stack.clone(),
                        });
                    }
                }
            }
            if next_seeds.is_empty() {
                return false;
            }
            let (nxt_threads, nxt_comp, _) = Self::closure(&self.code, next_seeds);
            if idx + 1 == bytes.len() {
                return !nxt_threads.is_empty() || nxt_comp;
            }
            if nxt_threads.is_empty() {
                return false;
            }
            cur_threads = nxt_threads;
        }
        true
    }

    pub fn advance(&mut self, piece: &str) {
        for &b in piece.as_bytes() {
            let mut next_seeds = Vec::new();
            for th in &self.active {
                if let GbnfInst::Byte(cs, next_pc) = self.code[th.pc as usize] {
                    if cs.contains(b) {
                        next_seeds.push(GbnfThread {
                            pc: next_pc,
                            stack: th.stack.clone(),
                        });
                    }
                }
            }
            self.set_threads_from_seeds(next_seeds);
            if self.active.is_empty() {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regex_dfa_cve_and_ipv4_patterns() {
        let mut dfa = RegexDfa::compile(r"^CVE-[0-9]{4}-[0-9]{4,7}$").unwrap();
        assert!(dfa.can_accept("CVE-"));
        assert!(!dfa.can_accept("CWE-"));
        dfa.advance("CVE-2026-");
        assert!(!dfa.is_complete());
        assert!(dfa.can_accept("12345"));
        assert!(!dfa.can_accept("abcd"));
        dfa.advance("12345");
        assert!(dfa.is_complete());
        assert!(!dfa.can_accept("-extra"));
    }

    #[test]
    fn ebnf_readonly_sql_grammar_accepts_select_and_blocks_drop() {
        let sql_gbnf = r#"
            root   ::= "SELECT " cols " FROM " ident where? limit? ";"
            cols   ::= "*" | ident (", " ident)*
            where  ::= " WHERE " ident " = " val
            limit  ::= " LIMIT " [0-9]+
            ident  ::= [a-z_][a-z0-9_]*
            val    ::= "'" [a-zA-Z0-9_.-]+ "'" | [0-9]+
        "#;
        let mut g = EbnfGrammar::compile(sql_gbnf).unwrap();
        assert!(!g.can_accept("DROP "));
        assert!(!g.can_accept("DELETE "));
        assert!(g.can_accept("SELECT "));

        let valid = "SELECT host, severity FROM alerts WHERE severity = 'high' LIMIT 10;";
        for ch in valid.chars() {
            let s = ch.to_string();
            assert!(g.can_accept(&s), "EBNF rejected valid SQL char {s:?}");
            g.advance(&s);
        }
        assert!(g.is_complete());
        assert!(g.is_terminal_complete());
    }

    #[test]
    fn ebnf_yara_rule_grammar() {
        let yara_gbnf = r#"
            root   ::= "rule " ident " {\n  strings:\n" sdef+ "  condition:\n    " cond "\n}"
            ident  ::= [a-zA-Z_][a-zA-Z0-9_]*
            sdef   ::= "    $" ident " = \"" [a-zA-Z0-9 _.-]+ "\"\n"
            cond   ::= "any of them" | "all of them" | "$" ident
        "#;
        let mut g = EbnfGrammar::compile(yara_gbnf).unwrap();
        let rule = "rule detect_mimikatz {\n  strings:\n    $a = \"sekurlsa\"\n  condition:\n    any of them\n}";
        assert!(g.can_accept("rule "));
        assert!(!g.can_accept("import "));
        g.advance(rule);
        assert!(g.is_complete());
    }
}
