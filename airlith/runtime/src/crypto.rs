//! Cryptographic Integrity & Asymmetric Signing Utilities (v0.7.0).
//!
//! - Streaming FIPS 180-4 SHA-256 & RFC 2104 HMAC-SHA256 (pure Rust)
//! - RFC 8032 Ed25519 signing & multi-key verification (via audited `ed25519-dalek`, zero `rand` dep)
//! - PEM (PKCS#8 private / SPKI public) & raw hex key parsing + base64 codec

use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::Read;
use std::path::Path;

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// Streaming FIPS 180-4 SHA-256 hasher (constant memory for multi-GB model/bundle hashing).
pub struct Sha256Hasher {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Sha256Hasher {
    pub fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    fn compress(h: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            let take = data.len().min(need);
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                Self::compress(&mut self.h, &blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let blk: [u8; 64] = data[..64].try_into().unwrap();
            Self::compress(&mut self.h, &blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for b in &mut self.buf[self.buf_len..64] {
                *b = 0;
            }
            let blk = self.buf;
            Self::compress(&mut self.h, &blk);
            self.buf_len = 0;
        }
        for b in &mut self.buf[self.buf_len..56] {
            *b = 0;
        }
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let blk = self.buf;
        Self::compress(&mut self.h, &blk);

        let mut out = [0u8; 32];
        for (i, word) in self.h.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    pub fn finalize_hex(self) -> String {
        to_hex(&self.finalize())
    }
}

pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256Hasher::new();
    h.update(data);
    h.finalize()
}

pub fn sha256_file(path: &Path) -> Result<String, String> {
    let mut f = File::open(path).map_err(|e| format!("open {} for sha256: {e}", path.display()))?;
    let mut h = Sha256Hasher::new();
    let mut buf = vec![0u8; 65536];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("read {} for sha256: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize_hex())
}

pub fn to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xf) as usize] as char);
    }
    s
}

pub fn from_hex(s: &str) -> Result<Vec<u8>, String> {
    let s = s.trim();
    if s.len() % 2 != 0 {
        return Err("Hex string must have even length".into());
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    let bytes = s.as_bytes();
    for i in (0..bytes.len()).step_by(2) {
        let hi = hex_val(bytes[i]).ok_or_else(|| format!("Invalid hex char at {i}"))?;
        let lo = hex_val(bytes[i + 1]).ok_or_else(|| format!("Invalid hex char at {}", i + 1))?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

pub fn sha256_hex(data: &[u8]) -> String {
    to_hex(&sha256(data))
}

pub fn hmac_sha256_hex(key: &[u8], msg: &[u8]) -> String {
    let mut k_block = [0u8; 64];
    if key.len() > 64 {
        let h = sha256(key);
        k_block[..32].copy_from_slice(&h);
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }
    let mut i_pad = Vec::with_capacity(64 + msg.len());
    let mut o_pad = Vec::with_capacity(64 + 32);
    for &b in &k_block {
        i_pad.push(b ^ 0x36);
        o_pad.push(b ^ 0x5c);
    }
    i_pad.extend_from_slice(msg);
    let inner = sha256(&i_pad);
    o_pad.extend_from_slice(&inner);
    to_hex(&sha256(&o_pad))
}

pub fn ct_eq_str(a: &str, b: &str) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.as_bytes().iter().zip(b.as_bytes().iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

// =========================================================================
// Base64 (RFC 4648) — used for PEM key parsing & OpenAI base64 embeddings
// =========================================================================

pub fn base64_encode(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(((data.len() + 2) / 3) * 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

pub fn base64_decode(s: &str) -> Result<Vec<u8>, String> {
    let mut vals = Vec::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            vals.push(0xFFu8);
            continue;
        }
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return Err(format!("Invalid base64 byte: 0x{b:02x}")),
        };
        vals.push(v);
    }
    if vals.len() % 4 != 0 {
        return Err("Invalid base64 length".into());
    }
    let mut out = Vec::with_capacity((vals.len() / 4) * 3);
    for chunk in vals.chunks_exact(4) {
        if chunk[0] == 0xFF || chunk[1] == 0xFF {
            return Err("Invalid base64 padding".into());
        }
        let a = chunk[0] as u32;
        let b = chunk[1] as u32;
        out.push(((a << 2) | (b >> 4)) as u8);
        if chunk[2] != 0xFF {
            let c = chunk[2] as u32;
            out.push((((b & 0x0f) << 4) | (c >> 2)) as u8);
            if chunk[3] != 0xFF {
                let d = chunk[3] as u32;
                out.push((((c & 0x03) << 6) | d) as u8);
            }
        }
    }
    Ok(out)
}

// =========================================================================
// Asymmetric Ed25519 Signing & Multi-Key Trust Verification (RFC 8032/8410)
// =========================================================================

/// RFC 8410 DER prefix for Ed25519 SubjectPublicKeyInfo (SPKI)
const ED25519_SPKI_PREFIX: [u8; 12] = [
    0x30, 0x2a, 0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, 0x03, 0x21, 0x00,
];
/// RFC 8410 DER prefix for Ed25519 PKCS#8 PrivateKeyInfo
const ED25519_PKCS8_PREFIX: [u8; 16] = [
    0x30, 0x2e, 0x02, 0x01, 0x00, 0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, 0x04, 0x22, 0x04, 0x20,
];

#[derive(Debug, Clone)]
pub struct TrustedEd25519Key {
    pub kid: Option<String>,
    pub pubkey: [u8; 32],
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Ed25519SignatureEntry {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kid: Option<String>,
    pub sig: String,
}

fn parse_pem_body(pem: &str) -> Result<Vec<u8>, String> {
    let mut b64 = String::new();
    for line in pem.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with("-----") {
            continue;
        }
        b64.push_str(t);
    }
    base64_decode(&b64)
}

pub fn decode_ed25519_pubkey_bytes(raw: &[u8]) -> Result<[u8; 32], String> {
    if raw.len() == 32 {
        let mut k = [0u8; 32];
        k.copy_from_slice(raw);
        let _ = VerifyingKey::from_bytes(&k).map_err(|e| format!("Invalid Ed25519 pubkey: {e}"))?;
        return Ok(k);
    }
    if raw.len() == 44 && raw.starts_with(&ED25519_SPKI_PREFIX) {
        let mut k = [0u8; 32];
        k.copy_from_slice(&raw[12..44]);
        let _ = VerifyingKey::from_bytes(&k).map_err(|e| format!("Invalid Ed25519 SPKI key: {e}"))?;
        return Ok(k);
    }
    if let Ok(text) = std::str::from_utf8(raw) {
        let t = text.trim();
        if t.contains("-----BEGIN PUBLIC KEY-----") {
            let der = parse_pem_body(t)?;
            return decode_ed25519_pubkey_bytes(&der);
        }
        let hex_part = t.split_once(':').map(|(_, rhs)| rhs.trim()).unwrap_or(t);
        if hex_part.len() == 64 {
            let decoded = from_hex(hex_part)?;
            return decode_ed25519_pubkey_bytes(&decoded);
        }
    }
    Err("Unrecognized Ed25519 public key format (expected 64-hex, 32 raw bytes, or SPKI PEM)".into())
}

/// Parses a trusted Ed25519 public key spec:
/// - `kid:<64-hex>`
/// - `<64-hex>`
/// - `kid:/path/to/pub.pem` or `/path/to/pub.pem`
/// - inline `-----BEGIN PUBLIC KEY-----...`
pub fn parse_ed25519_pubkey_spec(spec: &str) -> Result<TrustedEd25519Key, String> {
    let s = spec.trim();
    if s.is_empty() {
        return Err("Empty Ed25519 public key spec".into());
    }
    if s.contains("-----BEGIN PUBLIC KEY-----") {
        let pk = decode_ed25519_pubkey_bytes(s.as_bytes())?;
        return Ok(TrustedEd25519Key { kid: None, pubkey: pk });
    }
    let (kid, value) = if let Some((k, v)) = s.split_once(':') {
        if !k.is_empty() && !k.contains('/') && !k.contains('\\') {
            (Some(k.trim().to_string()), v.trim())
        } else {
            (None, s)
        }
    } else {
        (None, s)
    };

    let path = Path::new(value);
    if path.is_file() {
        let raw = std::fs::read(path)
            .map_err(|e| format!("Read Ed25519 pubkey file {}: {e}", path.display()))?;
        let inferred_kid = kid.or_else(|| {
            path.file_stem()
                .and_then(|s| s.to_str())
                .map(|s| s.to_string())
        });
        let pk = decode_ed25519_pubkey_bytes(&raw)?;
        return Ok(TrustedEd25519Key {
            kid: inferred_kid,
            pubkey: pk,
        });
    }

    let pk = decode_ed25519_pubkey_bytes(value.as_bytes())?;
    Ok(TrustedEd25519Key { kid, pubkey: pk })
}

pub fn load_ed25519_trust_keys(
    specs: &[String],
    trust_dir: Option<&Path>,
) -> Result<Vec<TrustedEd25519Key>, String> {
    let mut keys = Vec::new();
    for raw in specs {
        // Support inline PEM blocks as-is, or comma/newline-separated key lists
        if raw.contains("-----BEGIN PUBLIC KEY-----") {
            keys.push(parse_ed25519_pubkey_spec(raw)?);
        } else {
            for part in raw.split(|c| c == ',' || c == '\n' || c == ';') {
                let p = part.trim();
                if !p.is_empty() {
                    keys.push(parse_ed25519_pubkey_spec(p)?);
                }
            }
        }
    }
    if let Some(dir) = trust_dir {
        let rd = std::fs::read_dir(dir)
            .map_err(|e| format!("Read Ed25519 trust dir {}: {e}", dir.display()))?;
        let mut entries: Vec<_> = rd.filter_map(|e| e.ok()).map(|e| e.path()).collect();
        entries.sort();
        for p in entries {
            if !p.is_file() {
                continue;
            }
            let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("");
            if matches!(ext, "pub" | "pem" | "key" | "hex") {
                let raw = std::fs::read(&p)
                    .map_err(|e| format!("Read trust key {}: {e}", p.display()))?;
                let kid = p.file_stem().and_then(|s| s.to_str()).map(|s| s.to_string());
                let pubkey = decode_ed25519_pubkey_bytes(&raw)?;
                keys.push(TrustedEd25519Key { kid, pubkey });
            }
        }
    }
    Ok(keys)
}

pub fn load_ed25519_private_key(path: &Path) -> Result<[u8; 32], String> {
    let raw = std::fs::read(path)
        .map_err(|e| format!("Read Ed25519 private key {}: {e}", path.display()))?;
    if raw.len() == 32 {
        let mut seed = [0u8; 32];
        seed.copy_from_slice(&raw);
        return Ok(seed);
    }
    if raw.len() == 48 && raw.starts_with(&ED25519_PKCS8_PREFIX) {
        let mut seed = [0u8; 32];
        seed.copy_from_slice(&raw[16..48]);
        return Ok(seed);
    }
    if let Ok(text) = std::str::from_utf8(&raw) {
        let t = text.trim();
        if t.contains("-----BEGIN PRIVATE KEY-----") {
            let der = parse_pem_body(t)?;
            if der.len() == 48 && der.starts_with(&ED25519_PKCS8_PREFIX) {
                let mut seed = [0u8; 32];
                seed.copy_from_slice(&der[16..48]);
                return Ok(seed);
            }
            return Err("Invalid Ed25519 PKCS#8 PEM payload".into());
        }
        if t.len() == 64 {
            let bytes = from_hex(t)?;
            let mut seed = [0u8; 32];
            seed.copy_from_slice(&bytes);
            return Ok(seed);
        }
    }
    Err("Unrecognized Ed25519 private key format (expected PKCS#8 PEM, 64-hex, or 32-byte seed)".into())
}

pub fn ed25519_pubkey_from_seed(seed: &[u8; 32]) -> [u8; 32] {
    SigningKey::from_bytes(seed).verifying_key().to_bytes()
}

pub fn ed25519_sign_hex(seed: &[u8; 32], msg: &[u8]) -> String {
    let sk = SigningKey::from_bytes(seed);
    let sig: Signature = sk.sign(msg);
    to_hex(&sig.to_bytes())
}

pub fn ed25519_verify_any(
    trusted: &[TrustedEd25519Key],
    sigs: &[Ed25519SignatureEntry],
    msg: &[u8],
) -> Result<Option<String>, String> {
    if trusted.is_empty() {
        return Err("No trusted Ed25519 public keys configured".into());
    }
    if sigs.is_empty() {
        return Err("Artifact contains no Ed25519 signatures".into());
    }
    for entry in sigs {
        let Ok(sig_bytes) = from_hex(&entry.sig) else {
            continue;
        };
        if sig_bytes.len() != 64 {
            continue;
        }
        let mut sig_arr = [0u8; 64];
        sig_arr.copy_from_slice(&sig_bytes);
        let sig = Signature::from_bytes(&sig_arr);
        for key in trusted {
            if let (Some(sk), Some(kk)) = (&entry.kid, &key.kid) {
                if sk != kk {
                    continue;
                }
            }
            if let Ok(vk) = VerifyingKey::from_bytes(&key.pubkey) {
                if vk.verify(msg, &sig).is_ok() {
                    return Ok(key.kid.clone().or_else(|| entry.kid.clone()));
                }
            }
        }
    }
    Err("Ed25519 signature verification failed against all trusted public keys".into())
}

pub fn generate_ed25519_keypair(out_prefix: &Path) -> Result<(String, String), String> {
    let mut seed = [0u8; 32];
    let mut rng = File::open("/dev/urandom")
        .map_err(|e| format!("Failed to open /dev/urandom for Ed25519 keygen: {e}"))?;
    rng.read_exact(&mut seed)
        .map_err(|e| format!("Failed to read entropy from /dev/urandom: {e}"))?;

    let pub_bytes = ed25519_pubkey_from_seed(&seed);

    let mut pkcs8_der = Vec::with_capacity(48);
    pkcs8_der.extend_from_slice(&ED25519_PKCS8_PREFIX);
    pkcs8_der.extend_from_slice(&seed);
    let priv_pem = format!(
        "-----BEGIN PRIVATE KEY-----\n{}\n-----END PRIVATE KEY-----\n",
        base64_encode(&pkcs8_der)
    );

    let mut spki_der = Vec::with_capacity(44);
    spki_der.extend_from_slice(&ED25519_SPKI_PREFIX);
    spki_der.extend_from_slice(&pub_bytes);
    let pub_pem = format!(
        "-----BEGIN PUBLIC KEY-----\n{}\n-----END PUBLIC KEY-----\n",
        base64_encode(&spki_der)
    );

    let priv_path = format!("{}.key.pem", out_prefix.display());
    let pub_pem_path = format!("{}.pub.pem", out_prefix.display());
    let pub_hex_path = format!("{}.pub", out_prefix.display());

    std::fs::write(&priv_path, &priv_pem)
        .map_err(|e| format!("Write private key {priv_path}: {e}"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&priv_path, std::fs::Permissions::from_mode(0o600));
    }
    std::fs::write(&pub_pem_path, &pub_pem)
        .map_err(|e| format!("Write public key {pub_pem_path}: {e}"))?;
    let pub_hex = to_hex(&pub_bytes);
    std::fs::write(&pub_hex_path, format!("{pub_hex}\n"))
        .map_err(|e| format!("Write public hex {pub_hex_path}: {e}"))?;

    Ok((priv_path, pub_hex))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        // Streaming multi-chunk parity
        let mut h = Sha256Hasher::new();
        h.update(b"a");
        h.update(b"b");
        h.update(b"c");
        assert_eq!(
            h.finalize_hex(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn hmac_sha256_rfc4231_vector() {
        assert_eq!(
            hmac_sha256_hex(b"Jefe", b"what do ya want for nothing?"),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
    }

    #[test]
    fn constant_time_compare() {
        assert!(ct_eq_str("secret-token-123", "secret-token-123"));
        assert!(!ct_eq_str("secret-token-123", "secret-token-124"));
        assert!(!ct_eq_str("short", "longer"));
    }

    #[test]
    fn ed25519_rfc8032_vector_and_multikey_rotation() {
        // RFC 8032 Test Vector 1 (empty message)
        let seed_bytes = from_hex(
            "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
        )
        .unwrap();
        let mut seed_a = [0u8; 32];
        seed_a.copy_from_slice(&seed_bytes);
        let pub_a = ed25519_pubkey_from_seed(&seed_a);
        assert_eq!(
            to_hex(&pub_a),
            "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"
        );
        let sig_empty = ed25519_sign_hex(&seed_a, b"");
        assert_eq!(
            sig_empty,
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
        );

        // Multi-key zero-downtime rotation: dual-signed artifact verifies with key A, key B, or both
        let seed_b = [0x42u8; 32];
        let pub_b = ed25519_pubkey_from_seed(&seed_b);
        let msg = b"airlith-manifest-v2";
        let sigs = vec![
            Ed25519SignatureEntry {
                kid: Some("key-2026-a".into()),
                sig: ed25519_sign_hex(&seed_a, msg),
            },
            Ed25519SignatureEntry {
                kid: Some("key-2026-b".into()),
                sig: ed25519_sign_hex(&seed_b, msg),
            },
        ];

        let trust_a = vec![parse_ed25519_pubkey_spec(&format!("key-2026-a:{}", to_hex(&pub_a))).unwrap()];
        let trust_b = vec![parse_ed25519_pubkey_spec(&format!("key-2026-b:{}", to_hex(&pub_b))).unwrap()];
        let trust_wrong = vec![TrustedEd25519Key {
            kid: Some("key-other".into()),
            pubkey: ed25519_pubkey_from_seed(&[0x99u8; 32]),
        }];

        assert_eq!(ed25519_verify_any(&trust_a, &sigs, msg).unwrap().as_deref(), Some("key-2026-a"));
        assert_eq!(ed25519_verify_any(&trust_b, &sigs, msg).unwrap().as_deref(), Some("key-2026-b"));
        assert!(ed25519_verify_any(&trust_wrong, &sigs, msg).is_err());
        assert!(ed25519_verify_any(&trust_a, &sigs, b"tampered").is_err());
    }

    #[test]
    fn base64_roundtrip() {
        let data = b"Airlith Zero-SDK Ed25519 & Embeddings!";
        let enc = base64_encode(data);
        let dec = base64_decode(&enc).unwrap();
        assert_eq!(dec, data);
    }
}
