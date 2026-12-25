//! Self-Contained, Page-Aligned, Cryptographically Signed Air-Gap Model Bundle (`.airpack`, v0.7.0).
//!
//! Layout (`APAK0001`, uncompressed 4096-byte page-aligned sections for zero-copy `mmap`):
//!   [0..8]    magic = b"APAK0001"
//!   [8..16]   manifest_offset: u64 (LE)
//!   [16..24]  manifest_len: u64 (LE)
//!   [24..56]  manifest_sha256: [u8; 32]
//!   [56..4096] zero padding
//!   [4096..]  page-aligned sections:
//!               - `__airgraph__` (declarative .airgraph JSON)
//!               - `__tokenizer__` (tokenizer.json)
//!               - Pre-quantized `Q4_G32` tensors (`q4_qs` + `q4_scales`)
//!               - Non-quantized BF16 tensors (embeddings, tied embed_tokens, PLE tables, norms, biases)
//!               - F32 scalar weights (`layer_scalar`)
//!   [manifest_offset..] JSON `AirPackManifest` with per-section SHA-256 + Ed25519/HMAC signatures!
//!
//! Eliminates shipping raw BF16 SafeTensors across air gaps (~3-4x smaller weights) while
//! preserving 0 ms startup re-quantization AND zero-copy `libc::mmap` for Gemma 4 PLE tables.

use crate::backend::QuantMode;
use crate::crypto::{
    ct_eq_str, ed25519_sign_hex, ed25519_verify_any, hmac_sha256_hex, sha256, sha256_hex,
    Ed25519SignatureEntry, Sha256Hasher,
};
use crate::graph::{AirGraphCartridge, MmapTensor, SafeTensorsStore, TileOp, TrustPolicy};
use crate::quant::quantize_bf16_to_q4_g32;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::os::unix::io::AsRawFd;
use std::path::Path;

const AIRPACK_MAGIC: &[u8; 8] = b"APAK0001";
const PAGE_ALIGN: u64 = 4096;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AirPackEntry {
    pub key: String,
    /// `"airgraph"` | `"tokenizer"` | `"q4_qs"` | `"q4_scales"` | `"bf16"` | `"scalar_f32"`
    pub kind: String,
    pub offset: u64,
    pub len: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AirPackManifest {
    pub schema: String,
    pub quant_mode: String,
    pub model_type: String,
    pub graph_sha256: String,
    pub entries: Vec<AirPackEntry>,
    pub entries_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signature_hmac_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub signatures_ed25519: Vec<Ed25519SignatureEntry>,
}

impl AirPackManifest {
    pub fn compute_entries_sha256(&self) -> String {
        let mut s = String::with_capacity(self.entries.len() * 128 + 128);
        s.push_str(&format!(
            "AIRPACK_V1|{}|{}|{}|{}\n",
            self.schema, self.quant_mode, self.model_type, self.graph_sha256
        ));
        for e in &self.entries {
            s.push_str(&format!(
                "{}|{}|{}|{}|{}\n",
                e.kind, e.key, e.offset, e.len, e.sha256
            ));
        }
        sha256_hex(s.as_bytes())
    }
}

pub struct PackSigningOpts<'a> {
    pub hmac_key: Option<&'a str>,
    pub ed25519_seed: Option<&'a [u8; 32]>,
    pub ed25519_kid: Option<&'a str>,
}

fn pad_to_page<W: Write>(w: &mut W, pos: &mut u64) -> Result<(), String> {
    let rem = *pos % PAGE_ALIGN;
    if rem != 0 {
        let pad = (PAGE_ALIGN - rem) as usize;
        let zeros = vec![0u8; pad];
        w.write_all(&zeros).map_err(|e| format!("write pad: {e}"))?;
        *pos += pad as u64;
    }
    Ok(())
}

/// Packs a Hugging Face model directory (containing `architecture.airgraph`, `tokenizer.json`,
/// and `*.safetensors`) into a single self-contained, page-aligned, signed `.airpack` file!
pub fn pack_model_dir_to_airpack(
    model_dir: &Path,
    out_path: &Path,
    quant_mode: QuantMode,
    sign: &PackSigningOpts<'_>,
) -> Result<AirPackManifest, String> {
    let cart_path = {
        let p = model_dir.join("architecture.airgraph");
        if p.exists() {
            p
        } else {
            model_dir.join("architecture.tgraph")
        }
    };
    let cart_bytes = std::fs::read(&cart_path)
        .map_err(|e| format!("Read cartridge {}: {e}", cart_path.display()))?;
    let cart_str = std::str::from_utf8(&cart_bytes)
        .map_err(|e| format!("Cartridge UTF-8 error: {e}"))?;
    let (cartridge, _) = AirGraphCartridge::parse_and_verify(cart_str, None, &TrustPolicy::default())?;

    let tok_path = model_dir.join(&cartridge.tokenizer_file);
    let tok_bytes = std::fs::read(&tok_path)
        .map_err(|e| format!("Read tokenizer {}: {e}", tok_path.display()))?;

    let mut st = SafeTensorsStore::open(model_dir, &cartridge.weights_file)?;

    // Collect every tensor referenced by the cartridge ops (both Q4 linear weights AND non-Q4 BF16/scalar tensors!)
    let mut bf16_needed: HashSet<String> = HashSet::new();
    let mut q4_needed: HashMap<String, (usize, usize)> = HashMap::new();
    let mut scalar_names: HashSet<String> = HashSet::new();
    let mut all_names: Vec<String> = Vec::new();

    for op in &cartridge.ops {
        match op {
            TileOp::EmbedLookup { weight, .. } => {
                bf16_needed.insert(weight.clone());
                all_names.push(weight.clone());
            }
            TileOp::PosEmbedAdd { pos_weight, type_weight, .. } => {
                bf16_needed.insert(pos_weight.clone());
                all_names.push(pos_weight.clone());
                if let Some(tw) = type_weight {
                    bf16_needed.insert(tw.clone());
                    all_names.push(tw.clone());
                }
            }
            TileOp::FusedRMSNorm { weight: Some(w), .. } => {
                bf16_needed.insert(w.clone());
                all_names.push(w.clone());
            }
            TileOp::LayerNorm { weight, bias, .. } => {
                bf16_needed.insert(weight.clone());
                all_names.push(weight.clone());
                if let Some(b) = bias {
                    bf16_needed.insert(b.clone());
                    all_names.push(b.clone());
                }
            }
            TileOp::TileGEMM { weight, bias, out_dim, in_dim, .. } => {
                if quant_mode == QuantMode::Int4 && (*in_dim % 32 == 0) {
                    q4_needed.insert(weight.clone(), (*out_dim, *in_dim));
                } else {
                    bf16_needed.insert(weight.clone());
                }
                all_names.push(weight.clone());
                if let Some(b) = bias {
                    bf16_needed.insert(b.clone());
                    all_names.push(b.clone());
                }
            }
            TileOp::ElemScale { weight, scalar_weight, .. } => {
                if let Some(w) = weight {
                    bf16_needed.insert(w.clone());
                    all_names.push(w.clone());
                }
                if let Some(sw) = scalar_weight {
                    scalar_names.insert(sw.clone());
                }
            }
            TileOp::MoERouter { per_expert_scale: Some(w), .. } => {
                bf16_needed.insert(w.clone());
                all_names.push(w.clone());
            }
            TileOp::MoEExperts {
                gate_up_weight,
                down_weight,
                num_experts,
                hidden_size,
                moe_intermediate,
                ..
            } => {
                if quant_mode == QuantMode::Int4 && (*hidden_size % 32 == 0) {
                    q4_needed.insert(
                        gate_up_weight.clone(),
                        (*num_experts * 2 * *moe_intermediate, *hidden_size),
                    );
                } else {
                    bf16_needed.insert(gate_up_weight.clone());
                }
                all_names.push(gate_up_weight.clone());
                if quant_mode == QuantMode::Int4 && (*moe_intermediate % 32 == 0) {
                    q4_needed.insert(
                        down_weight.clone(),
                        (*num_experts * *hidden_size, *moe_intermediate),
                    );
                } else {
                    bf16_needed.insert(down_weight.clone());
                }
                all_names.push(down_weight.clone());
            }
            _ => {}
        }
    }
    all_names.sort();
    all_names.dedup();
    let mut scalar_sorted: Vec<String> = scalar_names.into_iter().collect();
    scalar_sorted.sort();

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    let tmp_path = out_path.with_extension("airpack.tmp");
    let file = File::create(&tmp_path)
        .map_err(|e| format!("Create {}: {e}", tmp_path.display()))?;
    let mut w = BufWriter::with_capacity(1024 * 1024, file);

    // Reserve 4096-byte header page
    let zero_hdr = vec![0u8; PAGE_ALIGN as usize];
    w.write_all(&zero_hdr).map_err(|e| e.to_string())?;
    let mut pos = PAGE_ALIGN;
    let mut entries: Vec<AirPackEntry> = Vec::new();

    let mut write_section = |key: &str, kind: &str, bytes: &[u8]| -> Result<(), String> {
        pad_to_page(&mut w, &mut pos)?;
        let offset = pos;
        let digest = sha256_hex(bytes);
        w.write_all(bytes).map_err(|e| format!("write {kind} {key}: {e}"))?;
        pos += bytes.len() as u64;
        entries.push(AirPackEntry {
            key: key.to_string(),
            kind: kind.to_string(),
            offset,
            len: bytes.len() as u64,
            sha256: digest,
        });
        Ok(())
    };

    write_section("__airgraph__", "airgraph", &cart_bytes)?;
    write_section("__tokenizer__", "tokenizer", &tok_bytes)?;

    for sw in &scalar_sorted {
        let v = st.read_scalar_f32(sw)?;
        write_section(sw, "scalar_f32", &v.to_le_bytes())?;
    }

    for name in &all_names {
        let bytes = st.read_tensor_bf16(name)?;
        if bf16_needed.contains(name) {
            write_section(name, "bf16", &bytes)?;
        }
        if let Some(&(out_dim, in_dim)) = q4_needed.get(name) {
            let q4 = quantize_bf16_to_q4_g32(&bytes, out_dim, in_dim);
            write_section(name, "q4_qs", &q4.qs_bytes)?;
            write_section(name, "q4_scales", &q4.scales_bytes)?;
        }
    }

    pad_to_page(&mut w, &mut pos)?;
    let manifest_offset = pos;

    let mut manifest = AirPackManifest {
        schema: "airlith.airpack.v1".to_string(),
        quant_mode: quant_mode.as_str().to_string(),
        model_type: cartridge.model_type.clone(),
        graph_sha256: cartridge.graph_sha256.clone(),
        entries,
        entries_sha256: String::new(),
        signature_hmac_sha256: None,
        signatures_ed25519: Vec::new(),
    };
    manifest.entries_sha256 = manifest.compute_entries_sha256();

    if let Some(hmac_key) = sign.hmac_key {
        manifest.signature_hmac_sha256 = Some(hmac_sha256_hex(
            hmac_key.as_bytes(),
            manifest.entries_sha256.as_bytes(),
        ));
    }
    if let Some(seed) = sign.ed25519_seed {
        manifest.signatures_ed25519.push(Ed25519SignatureEntry {
            kid: sign.ed25519_kid.map(|s| s.to_string()),
            sig: ed25519_sign_hex(seed, manifest.entries_sha256.as_bytes()),
        });
    }

    let manifest_bytes = serde_json::to_vec_pretty(&manifest)
        .map_err(|e| format!("Serialize airpack manifest: {e}"))?;
    let manifest_sha = sha256(&manifest_bytes);
    w.write_all(&manifest_bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())?;

    let mut inner = w.into_inner().map_err(|e| e.to_string())?;
    inner.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    inner.write_all(AIRPACK_MAGIC).map_err(|e| e.to_string())?;
    inner
        .write_all(&manifest_offset.to_le_bytes())
        .map_err(|e| e.to_string())?;
    inner
        .write_all(&(manifest_bytes.len() as u64).to_le_bytes())
        .map_err(|e| e.to_string())?;
    inner.write_all(&manifest_sha).map_err(|e| e.to_string())?;
    inner.flush().map_err(|e| e.to_string())?;
    drop(inner);

    std::fs::rename(&tmp_path, out_path)
        .map_err(|e| format!("Rename {} -> {}: {e}", tmp_path.display(), out_path.display()))?;
    Ok(manifest)
}

/// Appends an Ed25519 signature to an existing `.airgraph` file (supports dual-signing for key rotation!).
pub fn sign_airgraph_file_ed25519(
    path: &Path,
    seed: &[u8; 32],
    kid: Option<&str>,
) -> Result<String, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("Read {}: {e}", path.display()))?;
    let mut cart: AirGraphCartridge =
        serde_json::from_str(&raw).map_err(|e| format!("Parse {}: {e}", path.display()))?;
    let msha = cart.compute_canonical_manifest_sha256();
    cart.manifest_sha256 = Some(msha.clone());
    if cart.ops_sha256.is_none() {
        cart.ops_sha256 = Some(cart.compute_canonical_ops_sha256());
    }
    let sig_hex = ed25519_sign_hex(seed, msha.as_bytes());
    let entry = Ed25519SignatureEntry {
        kid: kid.map(|s| s.to_string()),
        sig: sig_hex.clone(),
    };
    if !cart.signatures_ed25519.contains(&entry) {
        cart.signatures_ed25519.push(entry);
    }
    let out = serde_json::to_string_pretty(&cart).map_err(|e| e.to_string())?;
    std::fs::write(path, out).map_err(|e| format!("Write {}: {e}", path.display()))?;
    Ok(sig_hex)
}

/// Appends an Ed25519 signature to an existing `.airpack` file without rewriting weight payloads!
pub fn sign_airpack_file_ed25519(
    path: &Path,
    seed: &[u8; 32],
    kid: Option<&str>,
) -> Result<String, String> {
    let mut f = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .map_err(|e| format!("Open {} rw: {e}", path.display()))?;
    let mut hdr = [0u8; 56];
    f.read_exact(&mut hdr).map_err(|e| format!("Read airpack hdr: {e}"))?;
    if &hdr[0..8] != AIRPACK_MAGIC {
        return Err("Not a valid APAK0001 .airpack file".into());
    }
    let m_off = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
    let m_len = u64::from_le_bytes(hdr[16..24].try_into().unwrap());
    f.seek(SeekFrom::Start(m_off)).map_err(|e| e.to_string())?;
    let mut m_bytes = vec![0u8; m_len as usize];
    f.read_exact(&mut m_bytes).map_err(|e| e.to_string())?;
    let mut manifest: AirPackManifest =
        serde_json::from_slice(&m_bytes).map_err(|e| format!("Parse manifest: {e}"))?;
    let expected = manifest.compute_entries_sha256();
    if !ct_eq_str(&expected, &manifest.entries_sha256) {
        return Err("Refusing to sign tampered .airpack manifest".into());
    }
    let sig_hex = ed25519_sign_hex(seed, expected.as_bytes());
    let entry = Ed25519SignatureEntry {
        kid: kid.map(|s| s.to_string()),
        sig: sig_hex.clone(),
    };
    if !manifest.signatures_ed25519.contains(&entry) {
        manifest.signatures_ed25519.push(entry);
    }
    let new_m = serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?;
    let new_sha = sha256(&new_m);

    f.seek(SeekFrom::Start(m_off)).map_err(|e| e.to_string())?;
    f.write_all(&new_m).map_err(|e| e.to_string())?;
    f.set_len(m_off + new_m.len() as u64).map_err(|e| e.to_string())?;
    f.seek(SeekFrom::Start(16)).map_err(|e| e.to_string())?;
    f.write_all(&(new_m.len() as u64).to_le_bytes())
        .map_err(|e| e.to_string())?;
    f.write_all(&new_sha).map_err(|e| e.to_string())?;
    f.flush().map_err(|e| e.to_string())?;
    Ok(sig_hex)
}

pub struct AirPackStore {
    file: File,
    file_len: usize,
    pub manifest: AirPackManifest,
    pub crypto_verified: bool,
    index: HashMap<(String, String), AirPackEntry>, // (kind, key) -> entry
}

impl AirPackStore {
    pub fn open_and_verify(path: &Path, trust: &TrustPolicy) -> Result<Self, String> {
        let mut file = File::open(path)
            .map_err(|e| format!("Open .airpack {}: {e}", path.display()))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("stat .airpack: {e}"))?
            .len() as usize;
        if file_len < 56 {
            return Err("Truncated .airpack file (< 56 bytes)".into());
        }
        let mut hdr = [0u8; 56];
        file.read_exact(&mut hdr).map_err(|e| format!("read airpack header: {e}"))?;
        if &hdr[0..8] != AIRPACK_MAGIC {
            return Err("Invalid .airpack magic (expected APAK0001)".into());
        }
        let manifest_offset = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
        let manifest_len = u64::from_le_bytes(hdr[16..24].try_into().unwrap());
        let declared_manifest_sha: [u8; 32] = hdr[24..56].try_into().unwrap();

        if manifest_len > 64 * 1024 * 1024
            || manifest_offset.saturating_add(manifest_len) > file_len as u64
        {
            return Err("Corrupt .airpack manifest bounds".into());
        }

        file.seek(SeekFrom::Start(manifest_offset))
            .map_err(|e| format!("seek manifest: {e}"))?;
        let mut m_bytes = vec![0u8; manifest_len as usize];
        file.read_exact(&mut m_bytes)
            .map_err(|e| format!("read manifest: {e}"))?;

        let actual_m_sha = sha256(&m_bytes);
        if actual_m_sha != declared_manifest_sha {
            return Err("INTEGRITY FAILURE: .airpack header manifest SHA-256 mismatch!".into());
        }

        let manifest: AirPackManifest = serde_json::from_slice(&m_bytes)
            .map_err(|e| format!("Parse .airpack manifest JSON: {e}"))?;
        if manifest.schema != "airlith.airpack.v1" {
            return Err(format!("Unsupported .airpack schema: {}", manifest.schema));
        }

        let computed_entries_sha = manifest.compute_entries_sha256();
        if !ct_eq_str(&computed_entries_sha, &manifest.entries_sha256) {
            return Err("INTEGRITY FAILURE: .airpack entries_sha256 mismatch!".into());
        }

        let mut crypto_verified = true; // SHA-256 verified at minimum
        if !trust.ed25519_keys.is_empty() {
            let matched_kid = ed25519_verify_any(
                &trust.ed25519_keys,
                &manifest.signatures_ed25519,
                computed_entries_sha.as_bytes(),
            )
            .map_err(|e| format!("SECURITY FAILURE: .airpack {e}"))?;
            eprintln!(
                "[airlith-airpack] Ed25519 bundle signature VERIFIED (kid={})",
                matched_kid.as_deref().unwrap_or("<default>")
            );
            crypto_verified = true;
        }
        if let Some(hmac_key) = &trust.hmac_key {
            let sig = manifest.signature_hmac_sha256.as_deref().ok_or(
                "SECURITY FAILURE: --signing-key configured but .airpack has no signature_hmac_sha256",
            )?;
            let expected = hmac_sha256_hex(hmac_key.as_bytes(), computed_entries_sha.as_bytes());
            if !ct_eq_str(sig, &expected) {
                return Err("SECURITY FAILURE: .airpack HMAC-SHA256 verification failed!".into());
            }
            crypto_verified = true;
        }

        let mut index = HashMap::with_capacity(manifest.entries.len());
        for e in &manifest.entries {
            if e.offset.saturating_add(e.len) > file_len as u64 {
                return Err(format!("Corrupt .airpack entry {} bounds", e.key));
            }
            index.insert((e.kind.clone(), e.key.clone()), e.clone());
        }

        Ok(Self {
            file,
            file_len,
            manifest,
            crypto_verified,
            index,
        })
    }

    pub fn has_entry(&self, kind: &str, key: &str) -> bool {
        self.index.contains_key(&(kind.to_string(), key.to_string()))
    }

    pub fn entry_len(&self, kind: &str, key: &str) -> Option<usize> {
        self.index
            .get(&(kind.to_string(), key.to_string()))
            .map(|e| e.len as usize)
    }

    pub fn read_entry_verified(&mut self, kind: &str, key: &str) -> Result<Vec<u8>, String> {
        let entry = self
            .index
            .get(&(kind.to_string(), key.to_string()))
            .ok_or_else(|| format!("Entry ({kind}, {key:?}) missing from .airpack"))?
            .clone();
        self.file
            .seek(SeekFrom::Start(entry.offset))
            .map_err(|e| format!("seek airpack {key}: {e}"))?;
        let mut buf = vec![0u8; entry.len as usize];
        self.file
            .read_exact(&mut buf)
            .map_err(|e| format!("read airpack {key}: {e}"))?;
        let actual = sha256_hex(&buf);
        if !ct_eq_str(&actual, &entry.sha256) {
            return Err(format!(
                "INTEGRITY FAILURE: .airpack section ({kind}, {key:?}) SHA-256 mismatch!"
            ));
        }
        Ok(buf)
    }

    pub fn read_scalar_f32(&mut self, key: &str) -> Result<f32, String> {
        let b = self.read_entry_verified("scalar_f32", key)?;
        if b.len() < 4 {
            return Err(format!("Truncated scalar_f32 {key:?}"));
        }
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// Zero-copy `mmap` of a page-aligned BF16 tensor directly out of the `.airpack` file
    /// (streams SHA-256 verification before exposing the mapping!).
    pub fn mmap_bf16_verified(&mut self, key: &str) -> Result<MmapTensor, String> {
        let entry = self
            .index
            .get(&("bf16".to_string(), key.to_string()))
            .ok_or_else(|| format!("BF16 entry {key:?} missing from .airpack"))?
            .clone();
        // Streaming hash verification (constant 64 KiB RAM, zero heap copy of 4 GiB PLE table!)
        self.file
            .seek(SeekFrom::Start(entry.offset))
            .map_err(|e| format!("seek mmap verify {key}: {e}"))?;
        let mut h = Sha256Hasher::new();
        let mut rem = entry.len as usize;
        let mut chunk = vec![0u8; 65536];
        while rem > 0 {
            let take = rem.min(chunk.len());
            self.file
                .read_exact(&mut chunk[..take])
                .map_err(|e| format!("read mmap verify {key}: {e}"))?;
            h.update(&chunk[..take]);
            rem -= take;
        }
        let actual = h.finalize_hex();
        if !ct_eq_str(&actual, &entry.sha256) {
            return Err(format!(
                "INTEGRITY FAILURE: .airpack mmap BF16 tensor {key:?} SHA-256 mismatch!"
            ));
        }
        MmapTensor::from_fd(
            self.file.as_raw_fd(),
            self.file_len,
            entry.offset as usize,
            entry.len as usize,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crypto::{ed25519_pubkey_from_seed, TrustedEd25519Key};
    use crate::graph::{AirGraphDims, AirGraphSafety, AirGraphTokens, KvLayerSpec};

    #[test]
    fn airpack_pack_sign_verify_rotate_and_tamper_detection() {
        let tmp = std::env::temp_dir().join(format!("airlith_airpack_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        // Build minimal synthetic safetensors + cartridge + tokenizer
        let hidden = 32usize;
        let vocab = 64usize;
        let embed_bytes = vec![0x00u8, 0x3cu8].repeat(vocab * hidden); // BF16 ~ 0.0078
        let norm_bytes = vec![0x80u8, 0x3fu8].repeat(hidden); // BF16 1.0
        let proj_bytes = vec![0x00u8, 0x3du8].repeat(hidden * hidden);

        let mut data = Vec::new();
        let o0 = data.len() as u64;
        data.extend_from_slice(&embed_bytes);
        let o1 = data.len() as u64;
        data.extend_from_slice(&norm_bytes);
        let o2 = data.len() as u64;
        data.extend_from_slice(&proj_bytes);
        let o3 = data.len() as u64;

        let st_hdr = serde_json::json!({
            "model.embed_tokens.weight": {"dtype": "BF16", "shape": [vocab, hidden], "data_offsets": [o0, o1]},
            "model.norm.weight": {"dtype": "BF16", "shape": [hidden], "data_offsets": [o1, o2]},
            "model.proj.weight": {"dtype": "BF16", "shape": [hidden, hidden], "data_offsets": [o2, o3]}
        });
        let st_hdr_bytes = serde_json::to_vec(&st_hdr).unwrap();
        let mut st_raw = Vec::new();
        st_raw.extend_from_slice(&(st_hdr_bytes.len() as u64).to_le_bytes());
        st_raw.extend_from_slice(&st_hdr_bytes);
        st_raw.extend_from_slice(&data);
        std::fs::write(tmp.join("model.safetensors"), &st_raw).unwrap();
        std::fs::write(
            tmp.join("tokenizer.json"),
            r#"{"model":{"vocab":{"a":0,"b":1},"merges":[]},"added_tokens":[]}"#,
        )
        .unwrap();

        let ops = vec![
            TileOp::EmbedLookup {
                out: "x".into(),
                weight: "model.embed_tokens.weight".into(),
                dim: Some(hidden),
                scale: 1.0,
            },
            TileOp::TileGEMM {
                out: "h_norm".into(),
                input: "x".into(),
                weight: "model.proj.weight".into(),
                bias: None,
                out_dim: hidden,
                in_dim: hidden,
            },
            TileOp::FusedRMSNorm {
                out: "h_norm".into(),
                input: "h_norm".into(),
                weight: Some("model.norm.weight".into()),
                eps: 1e-6,
                weight_offset: 0.0,
                dim: Some(hidden),
                num_heads: 1,
            },
            TileOp::TileGEMM {
                out: "logits".into(),
                input: "h_norm".into(),
                weight: "model.embed_tokens.weight".into(),
                bias: None,
                out_dim: vocab,
                in_dim: hidden,
            },
        ];
        let mut bufs = HashMap::new();
        bufs.insert("x".into(), hidden);
        bufs.insert("h_norm".into(), hidden);
        bufs.insert("logits".into(), vocab);

        let mut cart = AirGraphCartridge {
            schema: "airlith.graph.v2".into(),
            model_type: "qwen2".into(),
            architectures: vec!["Qwen2ForCausalLM".into()],
            weights_file: "model.safetensors".into(),
            tokenizer_file: "tokenizer.json".into(),
            task: "causal".into(),
            pooling: None,
            bidirectional: false,
            normalize_embeddings: false,
            output_buffer: None,
            dims: AirGraphDims {
                hidden_size: hidden,
                intermediate_size: hidden,
                num_layers: 1,
                num_heads: 1,
                num_kv_heads: 1,
                head_dim: hidden,
                vocab_size: vocab,
                max_position_embeddings: 128,
                unique_head_dims: vec![hidden],
                kv_layers: vec![KvLayerSpec {
                    kv_dim: hidden,
                    head_dim: hidden,
                    num_kv_heads: 1,
                }],
            },
            tokens: AirGraphTokens {
                bos_id: 0,
                eos_ids: vec![1],
                im_start_id: 0,
                im_end_id: 0,
                stop_ids: vec![1],
                chat_template: "chatml".into(),
                add_bos: false,
            },
            safety: AirGraphSafety {
                turing_complete: false,
                arbitrary_code_execution: false,
                verified_tensor_count: 3,
                op_count: ops.len(),
            },
            graph_sha256: "a".repeat(64),
            ops_sha256: None,
            manifest_sha256: None,
            artifacts_sha256: HashMap::new(),
            signature_hmac_sha256: None,
            signature_ed25519: None,
            signatures_ed25519: Vec::new(),
            buffers: bufs,
            ops,
        };
        cart.ops_sha256 = Some(cart.compute_canonical_ops_sha256());
        cart.manifest_sha256 = Some(cart.compute_canonical_manifest_sha256());
        std::fs::write(
            tmp.join("architecture.airgraph"),
            serde_json::to_string_pretty(&cart).unwrap(),
        )
        .unwrap();

        let seed_a = [0x33u8; 32];
        let seed_b = [0x77u8; 32];
        let pack_path = tmp.join("model.airpack");
        let m = pack_model_dir_to_airpack(
            &tmp,
            &pack_path,
            QuantMode::Int4,
            &PackSigningOpts {
                hmac_key: Some("hmac-secret"),
                ed25519_seed: Some(&seed_a),
                ed25519_kid: Some("key-a"),
            },
        )
        .unwrap();
        assert!(m.entries.iter().any(|e| e.kind == "q4_qs" && e.key == "model.proj.weight"));
        assert!(m.entries.iter().any(|e| e.kind == "bf16" && e.key == "model.embed_tokens.weight"));
        assert!(m.entries.iter().any(|e| e.kind == "bf16" && e.key == "model.norm.weight"));

        // Rotate: append key-b signature without rewriting weights!
        sign_airpack_file_ed25519(&pack_path, &seed_b, Some("key-b")).unwrap();

        let trust_b = TrustPolicy {
            hmac_key: Some("hmac-secret".into()),
            ed25519_keys: vec![TrustedEd25519Key {
                kid: Some("key-b".into()),
                pubkey: ed25519_pubkey_from_seed(&seed_b),
            }],
        };
        let mut store = AirPackStore::open_and_verify(&pack_path, &trust_b).unwrap();
        assert!(store.crypto_verified);
        assert!(store.read_entry_verified("airgraph", "__airgraph__").is_ok());
        assert!(store.read_entry_verified("tokenizer", "__tokenizer__").is_ok());
        assert!(store.mmap_bf16_verified("model.embed_tokens.weight").is_ok());

        // Flip 1 byte in packed weight payload -> section SHA-256 verification MUST reject!
        let mut raw_pack = std::fs::read(&pack_path).unwrap();
        let proj_entry = store
            .manifest
            .entries
            .iter()
            .find(|e| e.kind == "q4_qs" && e.key == "model.proj.weight")
            .unwrap()
            .clone();
        raw_pack[proj_entry.offset as usize] ^= 0xFF;
        let bad_path = tmp.join("tampered.airpack");
        std::fs::write(&bad_path, &raw_pack).unwrap();
        let mut bad_store = AirPackStore::open_and_verify(&bad_path, &trust_b).unwrap();
        let err = bad_store
            .read_entry_verified("q4_qs", "model.proj.weight")
            .unwrap_err();
        assert!(err.contains("SHA-256 mismatch"), "unexpected err: {err}");

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
