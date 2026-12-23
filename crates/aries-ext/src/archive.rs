// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Zero-copy memory-mapped `.mxqpack` (`MXQP` v1) archive reader and integrity verifier.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use aries_mxq::{BlobKind, MxqArchive};
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{ExtRuntimeError, Result};
use crate::schema::XyloExt;

pub const MXQP_MAGIC: [u8; 4] = *b"MXQP";
pub const MXQP_VERSION: u16 = 1;
/// Extended MXQP container version required when `required_features` is non-empty
/// (e.g., `hadamard_block_v1` Walsh-Hadamard rotated weights).
pub const MXQP_VERSION_EXTENDED: u16 = 2;
pub const MXQP_HEADER_SIZE: usize = 64;
pub const TOC_ENTRY_SIZE: usize = 72;
pub const PAYLOAD_ALIGN: u64 = 4096;
pub const MAX_STREAM_CHUNK_BYTES: u64 = 64 * 1024 * 1024;

pub const FLAG_HAS_STREAM_CHUNKS: u16 = 1 << 0;
pub const FLAG_HAS_EXPERT_TABLE: u16 = 1 << 1;
pub const FLAG_HAS_XYLO_EXT: u16 = 1 << 2;
pub const FLAG_COMPRESSED_CHUNKS: u16 = 1 << 3;
/// Header flag set on MXQP v2 bundles requiring block Walsh-Hadamard input rotation.
pub const FLAG_HAS_HADAMARD_ROTATION: u16 = 1 << 4;
/// Header flag set on MXQP v2 bundles containing 16-bit `PL_HL_S8S8` activation/output subgraphs.
pub const FLAG_HAS_A16_ACTIVATIONS: u16 = 1 << 5;
/// Header flag set on MXQP v2 bundles containing dual-variant MXQv8 batched prefill subgraphs.
pub const FLAG_HAS_BATCHED_PREFILL: u16 = 1 << 6;

/// Manifest `required_features` token for orthogonal block Walsh-Hadamard activation rotation.
pub const FEATURE_HADAMARD_BLOCK_V1: &str = "hadamard_block_v1";
/// Manifest `required_features` token for 16-bit `PL_HL_S8S8` input/output activations.
pub const FEATURE_A16_S8S8_V1: &str = "a16_s8s8_v1";
/// Manifest `required_features` token for dual-variant MXQv8 batched prefill GEMM subgraphs.
pub const FEATURE_BATCHED_GEMM_V1: &str = "batched_gemm_v1";
/// Manifest `required_features` token for W6-plane projections: a W4 and a W2 weight plane
/// concatenated along `K`, fed host-written A16 input `[4q ; q]` with `|q| <= 8159`.
pub const FEATURE_W6_PLANES_V1: &str = "w6_planes_v1";
/// Manifest `required_features` token for ONNX packs whose graph plan has version 2.
pub const FEATURE_ONNX_PLAN_V2: &str = "onnx_plan_v2";
/// `required_features` token for ONNX packs whose graph plan has version 3.
pub const FEATURE_ONNX_PLAN_V3: &str = "onnx_plan_v3";

/// The token that a pack with an ONNX graph plan of `version` requires. Version 1 needs none.
pub fn onnx_plan_feature(version: u32) -> Option<&'static str> {
    match version {
        2 => Some(FEATURE_ONNX_PLAN_V2),
        3 => Some(FEATURE_ONNX_PLAN_V3),
        _ => None,
    }
}
/// W4-plane weight of a W6 projection this runtime executes.
pub(crate) const W6_PLANE_FACTOR: u32 = 4;
/// A16 input code limit of a W6 projection this runtime executes (`4 * 8159 <= 32639`).
pub(crate) const W6_A16_CODE_MAX: u32 = 8159;

/// Check a subgraph's `@MMA.mxcc_sim.w6_planes_v1` record against what this runtime executes:
/// the W6 feature, A16 input, factor 4, code limit 8159, `K` a multiple of 128 and an input of
/// exactly `2K` channels. The record, never the blob sizes, marks a W6 subgraph.
fn validate_w6_planes(name: &str, archive: &MxqArchive<'_>, allow_w6: bool) -> Result<()> {
    let Some(w6) = archive.graph.w6_planes else {
        return Ok(());
    };
    if !allow_w6 {
        return Err(ExtRuntimeError::Validation(format!(
            "{name}: W6-plane subgraphs require MXQP v2 feature {FEATURE_W6_PLANES_V1}"
        )));
    }
    if archive.graph.in_act_bits != 16 {
        return Err(ExtRuntimeError::Validation(format!(
            "{name}: W6-plane subgraphs need in_act_bits=16"
        )));
    }
    if w6.factor != W6_PLANE_FACTOR || w6.a16_code_max != W6_A16_CODE_MAX {
        return Err(ExtRuntimeError::Validation(format!(
            "{name}: unsupported W6 planes factor={} a16_code_max={} (this runtime executes factor={W6_PLANE_FACTOR}, a16_code_max={W6_A16_CODE_MAX})",
            w6.factor, w6.a16_code_max
        )));
    }
    if !w6.k.is_multiple_of(128) {
        return Err(ExtRuntimeError::Validation(format!(
            "{name}: W6 planes need K to be a multiple of 128, got {}",
            w6.k
        )));
    }
    for bundle in &archive.bundles {
        for tensor in &bundle.inputs {
            if tensor.checked_logical_elements() != Some(2 * w6.k) {
                return Err(ExtRuntimeError::Validation(format!(
                    "{name}: W6 planes with K={} need a {}-channel input, tensor '{}' has {:?}",
                    w6.k,
                    2 * w6.k,
                    tensor.name,
                    tensor.logical_shape
                )));
            }
        }
    }
    Ok(())
}

pub(crate) fn validate_subgraph_activations(
    name: &str,
    archive: &MxqArchive<'_>,
    allow_a16: bool,
    allow_batched: bool,
    allow_w6: bool,
) -> Result<()> {
    let in_bits = archive.graph.in_act_bits;
    let out_bits = archive.graph.out_act_bits;
    if (in_bits == 16 || out_bits == 16) && !allow_a16 {
        return Err(ExtRuntimeError::Validation(format!(
            "{name}: A16/O16 subgraphs require MXQP v2 feature {FEATURE_A16_S8S8_V1}"
        )));
    }
    validate_w6_planes(name, archive, allow_w6)?;
    if let Some(ref gv) = archive.graph.gemm_variants {
        if !allow_batched {
            return Err(ExtRuntimeError::Validation(format!(
                "{name}: batched GEMM variants require MXQP v2 feature {FEATURE_BATCHED_GEMM_V1}"
            )));
        }
        if archive.header.format_version < 8 {
            return Err(ExtRuntimeError::Validation(format!(
                "{name}: gemm_variants_v1 requires MXQv8 container, got v{}",
                archive.header.format_version
            )));
        }
        if !gv.variants.iter().any(|v| v.rows == 1) {
            return Err(ExtRuntimeError::Validation(format!(
                "{name}: gemm_variants_v1 must include a decode (rows=1) variant"
            )));
        }
        let bundle = archive
            .bundles
            .first()
            .ok_or_else(|| ExtRuntimeError::Validation(format!("{name}: empty bundle")))?;
        if bundle.instruction_blobs.is_empty() || bundle.variant_tables.is_empty() {
            return Err(ExtRuntimeError::Validation(format!(
                "{name}: gemm_variants_v1 requires @INB and @IVG sections"
            )));
        }
        const MIN_IMEM_BOOT_BYTES: usize = 64;
        const MAX_IMEM_BOOT_BYTES: usize = 16 * 1024;
        for v in &gv.variants {
            let mut ivg_matches = 0usize;
            for vt in &bundle.variant_tables {
                let mut mode_hits = 0usize;
                for iv in &vt.variants {
                    if iv.variant_idx == v.id {
                        mode_hits += 1;
                        ivg_matches += 1;
                        let has_exact_row_cond = iv.conditions.iter().any(|c| {
                            c.cond_type == 3
                                && c.axis == 8193
                                && c.op == 5
                                && c.value == v.rows as u64
                        });
                        if !has_exact_row_cond {
                            return Err(ExtRuntimeError::Validation(format!(
                                "{name}: @IVG variant id={} does not match gemm_variants_v1 rows={}",
                                v.id, v.rows
                            )));
                        }
                    }
                }
                if mode_hits > 1 {
                    return Err(ExtRuntimeError::Validation(format!(
                        "{name}: duplicate @IVG entry for variant id={} in mode table 0x{:x}",
                        v.id, vt.mode_id
                    )));
                }
            }
            if ivg_matches == 0 {
                return Err(ExtRuntimeError::Validation(format!(
                    "{name}: gemm_variants_v1 variant id={} (rows={}) missing from @IVG",
                    v.id, v.rows
                )));
            }
            let mut has_inst = false;
            let mut has_boot = false;
            for b in &bundle.instruction_blobs {
                if b.variant_id != Some(v.id) {
                    continue;
                }
                if b.kind == BlobKind::Instruction && b.data_len > 0 {
                    has_inst = true;
                }
                if b.kind == BlobKind::ImemBootstrap {
                    if b.data_len < MIN_IMEM_BOOT_BYTES
                        || (b.data_len & 7) != 0
                        || b.data_len > MAX_IMEM_BOOT_BYTES
                    {
                        return Err(ExtRuntimeError::Validation(format!(
                            "{name}: gemm_variants_v1 variant id={} has invalid IMEM bootstrap length {} B",
                            v.id, b.data_len
                        )));
                    }
                    has_boot = true;
                }
            }
            if !has_inst || !has_boot {
                return Err(ExtRuntimeError::Validation(format!(
                    "{name}: gemm_variants_v1 variant id={} (rows={}) requires non-empty instruction and IMEM bootstrap @INB blobs",
                    v.id, v.rows
                )));
            }
        }
    }

    for bundle in &archive.bundles {
        for (key, bits, tensors) in [
            ("in_act_bits", in_bits, &bundle.inputs),
            ("out_act_bits", out_bits, &bundle.outputs),
        ] {
            for tensor in tensors {
                let has_s8s8_layout = tensor.checked_s8s8_bytes().is_some();
                if bits == 16 && !has_s8s8_layout {
                    return Err(ExtRuntimeError::Validation(format!(
                        "{name}: {key}=16 requires a 1×1×C byte tensor with 128 padded bytes per 64-channel tile (tensor '{}')",
                        tensor.name
                    )));
                }
                if bits == 8 && has_s8s8_layout {
                    return Err(ExtRuntimeError::Validation(format!(
                        "{name}: double-width tensor '{}' requires explicit {key}=16 and MXQP v2 feature {FEATURE_A16_S8S8_V1}",
                        tensor.name
                    )));
                }
            }
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CompressionKind {
    #[default]
    None,
    Lz4,
    Zstd,
}

impl CompressionKind {
    pub fn from_code(code: u16) -> Result<Self> {
        match code {
            0 => Ok(Self::None),
            1 => Ok(Self::Lz4),
            2 => Ok(Self::Zstd),
            other => Err(ExtRuntimeError::UnknownCompression(other)),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EntryKind {
    MxqSubgraph,
    HostTensor,
    Tokenizer,
    ChatTemplate,
    Config,
    MoEExpert,
    StreamChunk,
    Custom,
}

impl EntryKind {
    pub fn from_code(code: u16) -> Result<Self> {
        match code {
            0 => Ok(Self::MxqSubgraph),
            1 => Ok(Self::HostTensor),
            2 => Ok(Self::Tokenizer),
            3 => Ok(Self::ChatTemplate),
            4 => Ok(Self::Config),
            5 => Ok(Self::MoEExpert),
            6 => Ok(Self::StreamChunk),
            7 => Ok(Self::Custom),
            other => Err(ExtRuntimeError::UnknownEntryKind(other)),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HostTensorDtype {
    Fp32,
    Fp16,
    Bf16,
    Q8,
    Q4,
    RawBytes,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MxqPackHeader {
    pub magic: [u8; 4],
    pub version: u16,
    pub flags: u16,
    pub manifest_offset: u64,
    pub manifest_size: u64,
    pub manifest_crc32: u32,
    pub toc_count: u32,
    pub toc_offset: u64,
    pub payload_offset: u64,
    pub total_size: u64,
    pub reserved: u32,
    pub header_crc32: u32,
}

impl MxqPackHeader {
    /// Parse an MXQP v1 or v2 header, verifying magic and CRC-32.
    pub fn parse(buf: &[u8]) -> Result<Self> {
        Self::parse_with_max_version(buf, MXQP_VERSION_EXTENDED)
    }

    /// Strict MXQP v1 parser that rejects v2+ extended bundles.
    pub fn parse_v1_strict(buf: &[u8]) -> Result<Self> {
        Self::parse_with_max_version(buf, MXQP_VERSION)
    }

    fn parse_with_max_version(buf: &[u8], max_version: u16) -> Result<Self> {
        if buf.len() < MXQP_HEADER_SIZE {
            return Err(ExtRuntimeError::Truncated {
                offset: 0,
                needed: MXQP_HEADER_SIZE as u64,
                total: buf.len() as u64,
            });
        }
        let magic = [buf[0], buf[1], buf[2], buf[3]];
        if magic != MXQP_MAGIC {
            return Err(ExtRuntimeError::InvalidMagic(magic));
        }
        let version = u16::from_le_bytes([buf[4], buf[5]]);
        if version < MXQP_VERSION || version > max_version {
            return Err(ExtRuntimeError::UnsupportedVersion(version));
        }
        let header_crc32 = u32::from_le_bytes([buf[0x3C], buf[0x3D], buf[0x3E], buf[0x3F]]);
        let computed = crc32fast::hash(&buf[0x00..0x3C]);
        if header_crc32 != computed {
            return Err(ExtRuntimeError::Crc32Mismatch {
                context: "MXQP header".into(),
                expected: header_crc32,
                computed,
            });
        }
        Ok(Self {
            magic,
            version,
            flags: u16::from_le_bytes([buf[6], buf[7]]),
            manifest_offset: u64::from_le_bytes(buf[0x08..0x10].try_into().expect("8B")),
            manifest_size: u64::from_le_bytes(buf[0x10..0x18].try_into().expect("8B")),
            manifest_crc32: u32::from_le_bytes(buf[0x18..0x1C].try_into().expect("4B")),
            toc_count: u32::from_le_bytes(buf[0x1C..0x20].try_into().expect("4B")),
            toc_offset: u64::from_le_bytes(buf[0x20..0x28].try_into().expect("8B")),
            payload_offset: u64::from_le_bytes(buf[0x28..0x30].try_into().expect("8B")),
            total_size: u64::from_le_bytes(buf[0x30..0x38].try_into().expect("8B")),
            reserved: u32::from_le_bytes(buf[0x38..0x3C].try_into().expect("4B")),
            header_crc32,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TocEntry {
    pub entry_id: u32,
    pub kind: EntryKind,
    pub compression: CompressionKind,
    pub file_offset: u64,
    pub stored_len: u64,
    pub raw_len: u64,
    pub stored_crc32: u32,
    pub raw_crc32: u32,
    pub raw_sha256: [u8; 32],
}

impl TocEntry {
    pub fn parse(buf: &[u8]) -> Result<Self> {
        if buf.len() < TOC_ENTRY_SIZE {
            return Err(ExtRuntimeError::Truncated {
                offset: 0,
                needed: TOC_ENTRY_SIZE as u64,
                total: buf.len() as u64,
            });
        }
        let mut raw_sha256 = [0u8; 32];
        raw_sha256.copy_from_slice(&buf[0x28..0x48]);
        Ok(Self {
            entry_id: u32::from_le_bytes(buf[0x00..0x04].try_into().expect("4B")),
            kind: EntryKind::from_code(u16::from_le_bytes([buf[0x04], buf[0x05]]))?,
            compression: CompressionKind::from_code(u16::from_le_bytes([buf[0x06], buf[0x07]]))?,
            file_offset: u64::from_le_bytes(buf[0x08..0x10].try_into().expect("8B")),
            stored_len: u64::from_le_bytes(buf[0x10..0x18].try_into().expect("8B")),
            raw_len: u64::from_le_bytes(buf[0x18..0x20].try_into().expect("8B")),
            stored_crc32: u32::from_le_bytes(buf[0x20..0x24].try_into().expect("4B")),
            raw_crc32: u32::from_le_bytes(buf[0x24..0x28].try_into().expect("4B")),
            raw_sha256,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundleEntryMeta {
    pub toc_index: u32,
    pub name: String,
    pub kind: EntryKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dtype: Option<HostTensorDtype>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shape: Vec<u64>,
    pub compression: CompressionKind,
    pub raw_len: u64,
    pub stored_len: u64,
    pub crc32: u32,
    pub sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chunk_range: Option<[u32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub npu_ddr_addr: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamChunkDesc {
    pub chunk_index: u32,
    pub toc_index: u32,
    pub entry_name: String,
    pub logical_offset: u64,
    pub file_offset: u64,
    pub comp_len: u64,
    pub raw_len: u64,
    pub compression: CompressionKind,
    pub crc32: u32,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamChunkTable {
    pub max_chunk_bytes: u64,
    pub chunks: Vec<StreamChunkDesc>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertEntry {
    pub layer_idx: u32,
    pub expert_idx: u32,
    pub toc_index: u32,
    pub file_offset: u64,
    pub comp_len: u64,
    pub raw_len: u64,
    pub npu_ddr_size: u64,
    pub compression: CompressionKind,
    pub crc32: u32,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertTable {
    pub num_layers: u32,
    pub num_experts_per_layer: u32,
    pub hot_ddr_budget_bytes: u64,
    pub slot_stride_bytes: u64,
    pub experts: Vec<ExpertEntry>,
}

impl ExpertTable {
    pub fn find(&self, layer_idx: u32, expert_idx: u32) -> Option<&ExpertEntry> {
        self.experts
            .iter()
            .find(|e| e.layer_idx == layer_idx && e.expert_idx == expert_idx)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MxqPackManifest {
    pub format_version: u16,
    pub bundle_name: String,
    pub default_chunk_bytes: u64,
    pub xylo_ext: XyloExt,
    pub entries: Vec<BundleEntryMeta>,
    pub stream_chunks: StreamChunkTable,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert_table: Option<ExpertTable>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub required_features: Vec<String>,
}

impl MxqPackManifest {
    pub fn has_required_feature(&self, feature: &str) -> bool {
        self.required_features.iter().any(|f| f == feature)
    }

    pub fn find_entry(&self, name: &str) -> Option<&BundleEntryMeta> {
        self.entries.iter().find(|e| e.name == name)
    }

    pub fn chunks_for_entry(&self, name: &str) -> Vec<&StreamChunkDesc> {
        let Some(meta) = self.find_entry(name) else {
            return Vec::new();
        };
        if let Some([start, count]) = meta.chunk_range {
            let s = start as usize;
            let e = s
                .saturating_add(count as usize)
                .min(self.stream_chunks.chunks.len());
            self.stream_chunks
                .chunks
                .get(s..e)
                .unwrap_or_default()
                .iter()
                .collect()
        } else {
            self.stream_chunks
                .chunks
                .iter()
                .filter(|c| c.entry_name == name)
                .collect()
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundleVerifyReport {
    pub toc_entries_verified: usize,
    pub chunks_verified: usize,
    pub experts_verified: usize,
    pub entries_verified: usize,
    pub total_raw_bytes: u64,
    pub total_stored_bytes: u64,
}

enum ArchiveBacking {
    Mmap(Mmap),
    Owned(Vec<u8>),
}

impl ArchiveBacking {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Mmap(m) => m,
            Self::Owned(v) => v,
        }
    }
}

/// The manifest field read before the rest of the manifest, so that a pack made for a newer runtime
/// is refused by version even when its other fields have changed.
#[derive(Deserialize)]
struct MinRuntimeVersion {
    #[serde(default)]
    min_runtime_version: Option<String>,
}

/// `MAJOR.MINOR.PATCH` as numbers; `None` for anything else.
fn parse_release_version(text: &str) -> Option<[u64; 3]> {
    let mut parts = text.split('.');
    let mut out = [0u64; 3];
    for slot in &mut out {
        let part = parts.next()?;
        if part.is_empty() || !part.bytes().all(|c| c.is_ascii_digit()) {
            return None;
        }
        *slot = part.parse().ok()?;
    }
    parts.next().is_none().then_some(out)
}

/// Refuse a pack whose optional manifest field `min_runtime_version` is above `running`. A
/// manifest without the field passes. A pre-release of version X counts as X.
fn check_min_runtime_version(manifest: &[u8], running: &str) -> Result<()> {
    let MinRuntimeVersion {
        min_runtime_version: Some(min),
    } = serde_json::from_slice(manifest)?
    else {
        return Ok(());
    };
    let Some(needed) = parse_release_version(&min) else {
        return Err(ExtRuntimeError::Validation(format!(
            "MXQP manifest min_runtime_version {min:?} is not MAJOR.MINOR.PATCH"
        )));
    };
    let release = running.split(['-', '+']).next().unwrap_or(running);
    if parse_release_version(release).is_none_or(|have| have < needed) {
        return Err(ExtRuntimeError::RuntimeTooOld {
            needed: min,
            running: running.to_owned(),
        });
    }
    Ok(())
}

/// Zero-copy `mmap`-backed `.mxqpack` (`MXQP` v1/v2) bundle reader.
pub struct MxqPackArchive {
    path: Option<PathBuf>,
    backing: ArchiveBacking,
    header: MxqPackHeader,
    toc: Vec<TocEntry>,
    manifest: MxqPackManifest,
    head_fingerprint: OnceLock<[u8; 32]>,
}

/// Bytes hashed by [`MxqPackArchive::head_fingerprint`]: the header, TOC and manifest of every
/// published pack lie inside them.
pub const HEAD_FINGERPRINT_BYTES: usize = 1 << 20;

impl MxqPackArchive {
    /// Open and memory-map a `.mxqpack` file from disk, verifying header and manifest CRC-32.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        Self::open_checked(path, |_| Ok(()))
    }

    /// [`Self::open`], with a check of the mapped file before anything in it is parsed.
    pub fn open_checked<P: AsRef<Path>>(
        path: P,
        check: impl FnOnce(&[u8]) -> Result<()>,
    ) -> Result<Self> {
        let path_buf = path.as_ref().to_path_buf();
        let file = File::open(&path_buf)?;
        // SAFETY: The file is opened read-only and the Mmap lives for the lifetime of Self.
        #[allow(unsafe_code)]
        let mmap = unsafe { Mmap::map(&file)? };
        check(&mmap)?;
        Self::from_backing(Some(path_buf), ArchiveBacking::Mmap(mmap))
    }

    /// Construct an archive from an in-memory byte buffer.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::from_backing(None, ArchiveBacking::Owned(bytes))
    }

    fn from_backing(path: Option<PathBuf>, backing: ArchiveBacking) -> Result<Self> {
        let raw = backing.as_slice();
        let header = MxqPackHeader::parse(raw)?;
        if header.total_size != raw.len() as u64 {
            return Err(ExtRuntimeError::TotalSizeMismatch {
                header: header.total_size,
                actual: raw.len() as u64,
            });
        }
        if !header.payload_offset.is_multiple_of(PAYLOAD_ALIGN) {
            return Err(ExtRuntimeError::UnalignedOffset {
                context: "payload_offset".into(),
                offset: header.payload_offset,
            });
        }

        let m_start = header.manifest_offset as usize;
        let m_end = header
            .manifest_offset
            .checked_add(header.manifest_size)
            .ok_or(ExtRuntimeError::Truncated {
                offset: header.manifest_offset,
                needed: header.manifest_size,
                total: raw.len() as u64,
            })? as usize;
        if m_end > raw.len() {
            return Err(ExtRuntimeError::Truncated {
                offset: header.manifest_offset,
                needed: header.manifest_size,
                total: raw.len() as u64,
            });
        }
        let manifest_slice = &raw[m_start..m_end];
        let m_crc = crc32fast::hash(manifest_slice);
        if m_crc != header.manifest_crc32 {
            return Err(ExtRuntimeError::Crc32Mismatch {
                context: "MXQP manifest".into(),
                expected: header.manifest_crc32,
                computed: m_crc,
            });
        }
        check_min_runtime_version(manifest_slice, env!("CARGO_PKG_VERSION"))?;
        let manifest: MxqPackManifest = serde_json::from_slice(manifest_slice)?;
        for entry in &manifest.entries {
            if let Some([start, count]) = entry.chunk_range
                && u64::from(start) + u64::from(count) > manifest.stream_chunks.chunks.len() as u64
            {
                return Err(ExtRuntimeError::Validation(format!(
                    "{}: chunk range exceeds the chunk table",
                    entry.name,
                )));
            }
        }
        if manifest.format_version != header.version {
            return Err(ExtRuntimeError::Validation(format!(
                "MXQP manifest format_version {} does not match header version {}",
                manifest.format_version, header.version
            )));
        }
        if header.version == MXQP_VERSION {
            if (header.flags
                & (FLAG_HAS_HADAMARD_ROTATION
                    | FLAG_HAS_A16_ACTIVATIONS
                    | FLAG_HAS_BATCHED_PREFILL))
                != 0
                || !manifest.required_features.is_empty()
            {
                return Err(ExtRuntimeError::Validation(
                    "MXQP v1 bundle must not declare extended required_features or v2 feature flags"
                        .into(),
                ));
            }
        } else {
            if manifest.required_features.is_empty() {
                return Err(ExtRuntimeError::Validation(format!(
                    "MXQP v{} bundle must declare non-empty required_features",
                    header.version
                )));
            }
            for feat in &manifest.required_features {
                if feat != FEATURE_HADAMARD_BLOCK_V1
                    && feat != FEATURE_A16_S8S8_V1
                    && feat != FEATURE_BATCHED_GEMM_V1
                    && feat != FEATURE_W6_PLANES_V1
                    && feat != FEATURE_ONNX_PLAN_V2
                    && feat != FEATURE_ONNX_PLAN_V3
                {
                    return Err(ExtRuntimeError::Validation(format!(
                        "unsupported MXQP required_feature '{feat}'"
                    )));
                }
            }
            let has_had_feat = manifest.has_required_feature(FEATURE_HADAMARD_BLOCK_V1);
            let has_had_flag = (header.flags & FLAG_HAS_HADAMARD_ROTATION) != 0;
            if has_had_feat && !has_had_flag {
                return Err(ExtRuntimeError::Validation(
                    "MXQP bundle declares hadamard_block_v1 without FLAG_HAS_HADAMARD_ROTATION"
                        .into(),
                ));
            }
            if has_had_flag && !has_had_feat {
                return Err(ExtRuntimeError::Validation(
                    "MXQP bundle sets FLAG_HAS_HADAMARD_ROTATION without hadamard_block_v1 in required_features"
                        .into(),
                ));
            }
            let has_a16_feat = manifest.has_required_feature(FEATURE_A16_S8S8_V1);
            let has_a16_flag = (header.flags & FLAG_HAS_A16_ACTIVATIONS) != 0;
            if has_a16_feat && !has_a16_flag {
                return Err(ExtRuntimeError::Validation(
                    "MXQP bundle declares a16_s8s8_v1 without FLAG_HAS_A16_ACTIVATIONS".into(),
                ));
            }
            if has_a16_flag && !has_a16_feat {
                return Err(ExtRuntimeError::Validation(
                    "MXQP bundle sets FLAG_HAS_A16_ACTIVATIONS without a16_s8s8_v1 in required_features"
                        .into(),
                ));
            }
            let has_batched_feat = manifest.has_required_feature(FEATURE_BATCHED_GEMM_V1);
            let has_batched_flag = (header.flags & FLAG_HAS_BATCHED_PREFILL) != 0;
            if has_batched_feat && !has_batched_flag {
                return Err(ExtRuntimeError::Validation(
                    "MXQP bundle declares batched_gemm_v1 without FLAG_HAS_BATCHED_PREFILL".into(),
                ));
            }
            if has_batched_flag && !has_batched_feat {
                return Err(ExtRuntimeError::Validation(
                    "MXQP bundle sets FLAG_HAS_BATCHED_PREFILL without batched_gemm_v1 in required_features"
                        .into(),
                ));
            }
        }

        let toc_total = (header.toc_count as u64) * (TOC_ENTRY_SIZE as u64);
        let t_start = header.toc_offset as usize;
        let t_end = header
            .toc_offset
            .checked_add(toc_total)
            .ok_or(ExtRuntimeError::Truncated {
                offset: header.toc_offset,
                needed: toc_total,
                total: raw.len() as u64,
            })? as usize;
        if t_end > raw.len() {
            return Err(ExtRuntimeError::Truncated {
                offset: header.toc_offset,
                needed: toc_total,
                total: raw.len() as u64,
            });
        }

        let mut toc = Vec::with_capacity(header.toc_count as usize);
        for i in 0..(header.toc_count as usize) {
            let off = t_start + i * TOC_ENTRY_SIZE;
            toc.push(TocEntry::parse(&raw[off..off + TOC_ENTRY_SIZE])?);
        }

        Ok(Self {
            path,
            backing,
            header,
            toc,
            manifest,
            head_fingerprint: OnceLock::new(),
        })
    }

    /// SHA-256 of the first MiB of the bundle (all of it when shorter). It covers the header,
    /// TOC and manifest with their CRCs, so it names a published file without hashing it whole.
    pub fn head_fingerprint(&self) -> [u8; 32] {
        *self.head_fingerprint.get_or_init(|| {
            let raw = self.backing.as_slice();
            Sha256::digest(&raw[..raw.len().min(HEAD_FINGERPRINT_BYTES)]).into()
        })
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub fn header(&self) -> &MxqPackHeader {
        &self.header
    }

    pub fn has_required_feature(&self, feature: &str) -> bool {
        self.manifest.has_required_feature(feature)
    }

    pub fn toc(&self) -> &[TocEntry] {
        &self.toc
    }

    pub fn manifest(&self) -> &MxqPackManifest {
        &self.manifest
    }

    pub fn xylo_ext(&self) -> &XyloExt {
        &self.manifest.xylo_ext
    }

    pub fn primary_mxq_name(&self) -> Option<&str> {
        self.manifest
            .entries
            .iter()
            .find(|e| e.kind == EntryKind::MxqSubgraph)
            .map(|e| e.name.as_str())
    }

    pub fn toc_stored_slice(&self, toc_index: usize) -> Result<&[u8]> {
        let entry = self.toc.get(toc_index).ok_or_else(|| {
            ExtRuntimeError::Validation(format!("TOC index {toc_index} out of bounds"))
        })?;
        let raw = self.backing.as_slice();
        let start = entry.file_offset as usize;
        let end =
            entry
                .file_offset
                .checked_add(entry.stored_len)
                .ok_or(ExtRuntimeError::Truncated {
                    offset: entry.file_offset,
                    needed: entry.stored_len,
                    total: raw.len() as u64,
                })? as usize;
        if end > raw.len() {
            return Err(ExtRuntimeError::Truncated {
                offset: entry.file_offset,
                needed: entry.stored_len,
                total: raw.len() as u64,
            });
        }
        Ok(&raw[start..end])
    }

    /// Return a zero-copy slice directly into the `mmap` if the entry is uncompressed and single-span.
    pub fn entry_zero_copy_slice(&self, name: &str) -> Result<Option<&[u8]>> {
        let meta = self
            .manifest
            .find_entry(name)
            .ok_or_else(|| ExtRuntimeError::EntryNotFound(name.to_owned()))?;
        let single_span = meta
            .chunk_range
            .map(|[_, count]| count == 1)
            .unwrap_or(true);
        if single_span && meta.compression == CompressionKind::None {
            Ok(Some(self.toc_stored_slice(meta.toc_index as usize)?))
        } else {
            Ok(None)
        }
    }

    /// The bytes of an uncompressed entry in the `mmap`, also when it is split into chunks, as long
    /// as the chunks follow each other in the file. The compiler writes them that way because its
    /// chunk size is a multiple of [`PAYLOAD_ALIGN`]. `None` for every other entry. No CRC is
    /// checked.
    pub(crate) fn entry_contiguous_slice(&self, name: &str) -> Option<&[u8]> {
        let meta = self.manifest.find_entry(name)?;
        let chunks = self.manifest.chunks_for_entry(name);
        let toc_indices: Vec<u32> = if chunks.is_empty() {
            vec![meta.toc_index]
        } else {
            chunks.iter().map(|c| c.toc_index).collect()
        };
        let mut span: Option<(u64, u64)> = None;
        for index in toc_indices {
            let toc = self.toc.get(index as usize)?;
            let end = toc.file_offset.checked_add(toc.stored_len)?;
            if toc.compression != CompressionKind::None {
                return None;
            }
            span = match span {
                None => Some((toc.file_offset, end)),
                Some((start, prev_end)) if prev_end == toc.file_offset => Some((start, end)),
                Some(_) => return None,
            };
        }
        let (start, end) = span?;
        if end - start != meta.raw_len {
            return None;
        }
        self.backing
            .as_slice()
            .get(usize::try_from(start).ok()?..usize::try_from(end).ok()?)
    }

    /// Read and transparently decompress one streaming chunk, checking its CRC-32.
    pub fn read_chunk(&self, chunk: &StreamChunkDesc) -> Result<Vec<u8>> {
        let stored = self.toc_stored_slice(chunk.toc_index as usize)?;
        let raw = decompress_bytes(stored, chunk.raw_len as usize, chunk.compression)?;
        let crc = crc32fast::hash(&raw);
        if crc != chunk.crc32 {
            return Err(ExtRuntimeError::Crc32Mismatch {
                context: format!("chunk[{}] ({})", chunk.chunk_index, chunk.entry_name),
                expected: chunk.crc32,
                computed: crc,
            });
        }
        Ok(raw)
    }

    /// Read, reassemble, and decompress a named entry across all its chunks.
    pub fn read_entry(&self, name: &str) -> Result<Vec<u8>> {
        let meta = self
            .manifest
            .find_entry(name)
            .ok_or_else(|| ExtRuntimeError::EntryNotFound(name.to_owned()))?;
        let chunks = self.manifest.chunks_for_entry(name);
        if chunks.is_empty() {
            let toc_entry = self
                .toc
                .get(meta.toc_index as usize)
                .ok_or_else(|| ExtRuntimeError::Validation("invalid entry toc_index".into()))?;
            let stored = self.toc_stored_slice(meta.toc_index as usize)?;
            let raw = decompress_bytes(stored, toc_entry.raw_len as usize, toc_entry.compression)?;
            let crc = crc32fast::hash(&raw);
            for expected in [toc_entry.raw_crc32, meta.crc32] {
                if crc != expected {
                    return Err(ExtRuntimeError::Crc32Mismatch {
                        context: format!("entry '{name}'"),
                        expected,
                        computed: crc,
                    });
                }
            }
            return Ok(raw);
        }
        let expected = usize::try_from(meta.raw_len)
            .map_err(|e| ExtRuntimeError::Validation(format!("{name}: {e}")))?;
        let mut out = Vec::new();
        out.try_reserve_exact(expected)
            .map_err(|e| ExtRuntimeError::Validation(format!("{name}: {e}")))?;
        for ch in chunks {
            let raw = self.read_chunk(ch)?;
            if raw.len() > expected - out.len() {
                return Err(ExtRuntimeError::Validation(format!(
                    "{name}: decoded chunks exceed declared length {expected}",
                )));
            }
            out.extend_from_slice(&raw);
        }
        if out.len() != expected {
            return Err(ExtRuntimeError::Validation(format!(
                "{name}: decoded {} bytes, expected {expected}",
                out.len(),
            )));
        }
        let crc = crc32fast::hash(&out);
        if crc != meta.crc32 {
            return Err(ExtRuntimeError::Crc32Mismatch {
                context: format!("entry '{name}'"),
                expected: meta.crc32,
                computed: crc,
            });
        }
        Ok(out)
    }

    /// Read a packed MXQ subgraph and validate its activation metadata and layout.
    pub fn read_mxq_subgraph(&self, name: &str) -> Result<Vec<u8>> {
        let data = self.read_entry(name)?;
        validate_subgraph_activations(
            name,
            &MxqArchive::parse(&data)?,
            self.has_required_feature(FEATURE_A16_S8S8_V1),
            self.has_required_feature(FEATURE_BATCHED_GEMM_V1),
            self.has_required_feature(FEATURE_W6_PLANES_V1),
        )?;
        Ok(data)
    }

    /// Read and decompress a specific MoE expert blob `(layer_idx, expert_idx)`.
    pub fn read_expert(&self, layer_idx: u32, expert_idx: u32) -> Result<Vec<u8>> {
        let et = self
            .manifest
            .expert_table
            .as_ref()
            .ok_or(ExtRuntimeError::ExpertNotFound {
                layer: layer_idx,
                expert: expert_idx,
            })?;
        let ex = et
            .find(layer_idx, expert_idx)
            .ok_or(ExtRuntimeError::ExpertNotFound {
                layer: layer_idx,
                expert: expert_idx,
            })?;
        let stored = self.toc_stored_slice(ex.toc_index as usize)?;
        let raw = decompress_bytes(stored, ex.raw_len as usize, ex.compression)?;
        let crc = crc32fast::hash(&raw);
        if crc != ex.crc32 {
            return Err(ExtRuntimeError::Crc32Mismatch {
                context: format!("expert L{layer_idx}_E{expert_idx}"),
                expected: ex.crc32,
                computed: crc,
            });
        }
        Ok(raw)
    }

    /// Verify TOC entries, checksums, chunk bounds, experts, and embedded MXQ activation layouts.
    pub fn verify_all(&self) -> Result<BundleVerifyReport> {
        if self.manifest.stream_chunks.max_chunk_bytes == 0
            || self.manifest.stream_chunks.max_chunk_bytes > MAX_STREAM_CHUNK_BYTES
        {
            return Err(ExtRuntimeError::InvalidChunkSize {
                bytes: self.manifest.stream_chunks.max_chunk_bytes,
                max: MAX_STREAM_CHUNK_BYTES,
            });
        }

        let mut total_raw_bytes = 0u64;
        let mut total_stored_bytes = 0u64;

        for (idx, toc) in self.toc.iter().enumerate() {
            if !toc.file_offset.is_multiple_of(PAYLOAD_ALIGN) {
                return Err(ExtRuntimeError::UnalignedOffset {
                    context: format!("TOC[{idx}]"),
                    offset: toc.file_offset,
                });
            }
            if toc.file_offset < self.header.payload_offset {
                return Err(ExtRuntimeError::Validation(format!(
                    "TOC[{idx}] offset 0x{:x} precedes payload_offset 0x{:x}",
                    toc.file_offset, self.header.payload_offset
                )));
            }
            let stored = self.toc_stored_slice(idx)?;
            let stored_crc = crc32fast::hash(stored);
            if stored_crc != toc.stored_crc32 {
                return Err(ExtRuntimeError::Crc32Mismatch {
                    context: format!("TOC[{idx}] stored"),
                    expected: toc.stored_crc32,
                    computed: stored_crc,
                });
            }
            let raw = decompress_bytes(stored, toc.raw_len as usize, toc.compression)?;
            let raw_crc = crc32fast::hash(&raw);
            if raw_crc != toc.raw_crc32 {
                return Err(ExtRuntimeError::Crc32Mismatch {
                    context: format!("TOC[{idx}] raw"),
                    expected: toc.raw_crc32,
                    computed: raw_crc,
                });
            }
            let sha = sha256_bytes(&raw);
            if sha != toc.raw_sha256 {
                return Err(ExtRuntimeError::Sha256Mismatch {
                    context: format!("TOC[{idx}] raw"),
                    expected: hex_encode(&toc.raw_sha256),
                    computed: hex_encode(&sha),
                });
            }
            total_raw_bytes = total_raw_bytes.saturating_add(toc.raw_len);
            total_stored_bytes = total_stored_bytes.saturating_add(toc.stored_len);
        }

        for ch in &self.manifest.stream_chunks.chunks {
            if ch.raw_len > MAX_STREAM_CHUNK_BYTES {
                return Err(ExtRuntimeError::InvalidChunkSize {
                    bytes: ch.raw_len,
                    max: MAX_STREAM_CHUNK_BYTES,
                });
            }
            let toc = self.toc.get(ch.toc_index as usize).ok_or_else(|| {
                ExtRuntimeError::Validation("chunk toc_index out of bounds".into())
            })?;
            if toc.file_offset != ch.file_offset
                || toc.stored_len != ch.comp_len
                || toc.raw_len != ch.raw_len
                || toc.raw_crc32 != ch.crc32
            {
                return Err(ExtRuntimeError::Validation(format!(
                    "chunk[{}] manifest/TOC mismatch",
                    ch.chunk_index
                )));
            }
            let expected_sha = hex_encode(&toc.raw_sha256);
            if !expected_sha.eq_ignore_ascii_case(&ch.sha256) {
                return Err(ExtRuntimeError::Sha256Mismatch {
                    context: format!("chunk[{}]", ch.chunk_index),
                    expected: ch.sha256.clone(),
                    computed: expected_sha,
                });
            }
        }

        let allow_a16 = self.has_required_feature(FEATURE_A16_S8S8_V1);
        let allow_batched = self.has_required_feature(FEATURE_BATCHED_GEMM_V1);
        let allow_w6 = self.has_required_feature(FEATURE_W6_PLANES_V1);
        for ent in &self.manifest.entries {
            let data = self.read_entry(&ent.name)?;
            let sha = hex_encode(&sha256_bytes(&data));
            if !sha.eq_ignore_ascii_case(&ent.sha256) {
                return Err(ExtRuntimeError::Sha256Mismatch {
                    context: format!("entry '{}'", ent.name),
                    expected: ent.sha256.clone(),
                    computed: sha,
                });
            }
            if ent.kind == EntryKind::MxqSubgraph {
                validate_subgraph_activations(
                    &ent.name,
                    &MxqArchive::parse(&data)?,
                    allow_a16,
                    allow_batched,
                    allow_w6,
                )?;
            }
        }

        let mut experts_verified = 0usize;
        if let Some(et) = &self.manifest.expert_table {
            for ex in &et.experts {
                let toc = self.toc.get(ex.toc_index as usize).ok_or_else(|| {
                    ExtRuntimeError::Validation("expert toc_index out of bounds".into())
                })?;
                if toc.file_offset != ex.file_offset
                    || toc.stored_len != ex.comp_len
                    || toc.raw_len != ex.raw_len
                    || toc.raw_crc32 != ex.crc32
                {
                    return Err(ExtRuntimeError::Validation(format!(
                        "expert L{}_E{} manifest/TOC mismatch",
                        ex.layer_idx, ex.expert_idx
                    )));
                }
                let expected_sha = hex_encode(&toc.raw_sha256);
                if !expected_sha.eq_ignore_ascii_case(&ex.sha256) {
                    return Err(ExtRuntimeError::Sha256Mismatch {
                        context: format!("expert L{}_E{}", ex.layer_idx, ex.expert_idx),
                        expected: ex.sha256.clone(),
                        computed: expected_sha,
                    });
                }
                experts_verified += 1;
            }
        }

        Ok(BundleVerifyReport {
            toc_entries_verified: self.toc.len(),
            chunks_verified: self.manifest.stream_chunks.chunks.len(),
            experts_verified,
            entries_verified: self.manifest.entries.len(),
            total_raw_bytes,
            total_stored_bytes,
        })
    }
}

pub fn crc32_hash(data: &[u8]) -> u32 {
    crc32fast::hash(data)
}

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let digest = Sha256::digest(data);
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

pub fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

pub fn decompress_bytes(stored: &[u8], raw_len: usize, kind: CompressionKind) -> Result<Vec<u8>> {
    match kind {
        CompressionKind::None => {
            if stored.len() != raw_len {
                return Err(ExtRuntimeError::Validation(format!(
                    "uncompressed payload length mismatch: stored {}, expected {raw_len}",
                    stored.len()
                )));
            }
            Ok(stored.to_vec())
        }
        CompressionKind::Lz4 => {
            if raw_len == 0 && stored.is_empty() {
                return Ok(Vec::new());
            }
            let mut out = Vec::new();
            out.try_reserve_exact(raw_len).map_err(|e| {
                ExtRuntimeError::Validation(format!("LZ4 decoded length {raw_len}: {e}"))
            })?;
            out.resize(raw_len, 0);
            let len = lz4_flex::block::decompress_into(stored, &mut out).map_err(|e| {
                ExtRuntimeError::Decompression {
                    codec: "lz4",
                    message: e.to_string(),
                }
            })?;
            if len != raw_len {
                return Err(ExtRuntimeError::Validation(format!(
                    "LZ4 decoded {len} bytes, expected {raw_len}",
                )));
            }
            Ok(out)
        }
        CompressionKind::Zstd => {
            let out = zstd::bulk::decompress(stored, raw_len.max(1)).map_err(|e| {
                ExtRuntimeError::Decompression {
                    codec: "zstd",
                    message: e.to_string(),
                }
            })?;
            if out.len() != raw_len {
                return Err(ExtRuntimeError::Decompression {
                    codec: "zstd",
                    message: format!("expected {raw_len} decoded bytes, got {}", out.len()),
                });
            }
            Ok(out)
        }
    }
}

#[cfg(test)]
mod mxqp_v2_tests {
    use super::*;
    use crate::schema::XyloExt;

    #[test]
    fn lz4_decoded_length_must_fit_and_match() {
        let data = lz4_flex::block::compress(b"abc");
        assert_eq!(
            decompress_bytes(&data, 3, CompressionKind::Lz4).unwrap(),
            b"abc"
        );
        for len in [4, usize::MAX] {
            assert!(matches!(
                decompress_bytes(&data, len, CompressionKind::Lz4),
                Err(ExtRuntimeError::Validation(_))
            ));
        }
    }

    fn build_minimal_pack(
        version: u16,
        flags: u16,
        manifest_version: u16,
        feats: Vec<&str>,
    ) -> Vec<u8> {
        build_minimal_pack_with(version, flags, manifest_version, feats, |_| {})
    }

    /// [`build_minimal_pack`] with `edit` applied to the manifest JSON.
    fn build_minimal_pack_with(
        version: u16,
        flags: u16,
        manifest_version: u16,
        feats: Vec<&str>,
        edit: impl FnOnce(&mut serde_json::Value),
    ) -> Vec<u8> {
        let manifest = MxqPackManifest {
            format_version: manifest_version,
            bundle_name: "v2-unit".into(),
            default_chunk_bytes: 64 * 1024 * 1024,
            xylo_ext: XyloExt::default(),
            entries: Vec::new(),
            stream_chunks: StreamChunkTable {
                max_chunk_bytes: 64 * 1024 * 1024,
                chunks: Vec::new(),
            },
            expert_table: None,
            required_features: feats.into_iter().map(str::to_owned).collect(),
        };
        let mut manifest = serde_json::to_value(&manifest).expect("manifest json");
        edit(&mut manifest);
        let mb = serde_json::to_vec(&manifest).expect("manifest json");
        let manifest_off = MXQP_HEADER_SIZE as u64;
        let toc_off = (manifest_off + mb.len() as u64).div_ceil(8) * 8;
        let payload_off = toc_off.div_ceil(PAYLOAD_ALIGN) * PAYLOAD_ALIGN;
        let total_size = payload_off;

        let mut hdr = [0u8; MXQP_HEADER_SIZE];
        hdr[0..4].copy_from_slice(&MXQP_MAGIC);
        hdr[4..6].copy_from_slice(&version.to_le_bytes());
        hdr[6..8].copy_from_slice(&flags.to_le_bytes());
        hdr[8..16].copy_from_slice(&manifest_off.to_le_bytes());
        hdr[16..24].copy_from_slice(&(mb.len() as u64).to_le_bytes());
        hdr[24..28].copy_from_slice(&crc32_hash(&mb).to_le_bytes());
        hdr[28..32].copy_from_slice(&0u32.to_le_bytes());
        hdr[32..40].copy_from_slice(&toc_off.to_le_bytes());
        hdr[40..48].copy_from_slice(&payload_off.to_le_bytes());
        hdr[48..56].copy_from_slice(&total_size.to_le_bytes());
        let hcrc = crc32_hash(&hdr[0..0x3C]);
        hdr[0x3C..0x40].copy_from_slice(&hcrc.to_le_bytes());

        let mut buf = vec![0u8; total_size as usize];
        buf[0..MXQP_HEADER_SIZE].copy_from_slice(&hdr);
        buf[manifest_off as usize..manifest_off as usize + mb.len()].copy_from_slice(&mb);
        buf
    }

    #[test]
    fn contiguous_slice_joins_adjacent_uncompressed_chunks_only() {
        let toc = |entry_id: u32, file_offset: u64, compression| TocEntry {
            entry_id,
            kind: EntryKind::StreamChunk,
            compression,
            file_offset,
            stored_len: 4,
            raw_len: 4,
            stored_crc32: 0,
            raw_crc32: 0,
            raw_sha256: [0; 32],
        };
        let open = |second_offset: u64, compression, raw_len: u64| {
            let bytes = build_minimal_pack(MXQP_VERSION, 0, MXQP_VERSION, vec![]);
            let mut pack = MxqPackArchive::from_bytes(bytes).unwrap();
            pack.backing = ArchiveBacking::Owned((0..32).collect());
            pack.toc = vec![
                toc(0, 8, CompressionKind::None),
                toc(1, second_offset, compression),
            ];
            pack.manifest.entries = vec![BundleEntryMeta {
                toc_index: 0,
                name: "e".into(),
                kind: EntryKind::MxqSubgraph,
                dtype: None,
                shape: Vec::new(),
                compression,
                raw_len,
                stored_len: 8,
                crc32: 0,
                sha256: String::new(),
                chunk_range: Some([0, 2]),
                npu_ddr_addr: None,
            }];
            pack.manifest.stream_chunks.chunks = (0..2)
                .map(|i| StreamChunkDesc {
                    chunk_index: i,
                    toc_index: i,
                    entry_name: "e".into(),
                    logical_offset: u64::from(i) * 4,
                    file_offset: 0,
                    comp_len: 4,
                    raw_len: 4,
                    compression,
                    crc32: 0,
                    sha256: String::new(),
                })
                .collect();
            pack
        };
        let joined = open(12, CompressionKind::None, 8);
        assert_eq!(
            joined.entry_contiguous_slice("e"),
            Some(&[8u8, 9, 10, 11, 12, 13, 14, 15][..])
        );
        assert_eq!(joined.entry_contiguous_slice("missing"), None);
        for pack in [
            open(16, CompressionKind::None, 8),
            open(12, CompressionKind::Lz4, 8),
            open(12, CompressionKind::None, 9),
            open(30, CompressionKind::None, 8),
        ] {
            assert_eq!(pack.entry_contiguous_slice("e"), None);
        }
    }

    #[test]
    fn min_runtime_version_is_checked_before_the_rest_of_the_manifest() {
        let pack = |edit: &dyn Fn(&mut serde_json::Value)| {
            MxqPackArchive::from_bytes(build_minimal_pack_with(
                MXQP_VERSION,
                0,
                MXQP_VERSION,
                vec![],
                edit,
            ))
        };
        let with_min = |min: serde_json::Value| pack(&|m| m["min_runtime_version"] = min.clone());
        let running = env!("CARGO_PKG_VERSION");

        // An absent or null field changes nothing, and the running version is enough for itself.
        pack(&|_| {}).expect("no field");
        with_min(serde_json::Value::Null).expect("null field");
        with_min("0.0.1".into()).expect("older minimum");
        with_min(running.into()).expect("same version");

        // A newer minimum is reported even when this version cannot read the rest.
        let err = pack(&|m| {
            m["min_runtime_version"] = "999.0.0".into();
            m["entries"] = "a layout this version does not know".into();
        })
        .err()
        .expect("newer minimum must be refused");
        assert!(
            matches!(err, ExtRuntimeError::RuntimeTooOld { .. }),
            "{err}"
        );
        let text = err.to_string();
        assert!(text.contains("999.0.0") && text.contains(running), "{text}");

        for bad in ["", "1", "1.2", "1.2.3.4", "v1.2.3", "1.+2.3", "1.2.3-rc1"] {
            let err = with_min(bad.into()).err().expect(bad).to_string();
            assert!(err.contains("MAJOR.MINOR.PATCH"), "{bad:?}: {err}");
        }
        assert!(with_min(1.into()).is_err());
    }

    #[test]
    fn min_runtime_version_compares_numbers() {
        let check = |min: &str, running: &str| {
            let manifest = serde_json::json!({ "min_runtime_version": min }).to_string();
            check_min_runtime_version(manifest.as_bytes(), running).is_ok()
        };
        assert!(check("0.1.9", "0.1.10"));
        assert!(!check("0.1.10", "0.1.9"));
        assert!(check("0.9.9", "1.0.0"));
        assert!(!check("1.0.0", "0.9.9"));
        assert!(check("0.2.0", "0.2.0-rc1"));
        assert!(!check("0.2.1", "0.2.0+local"));
    }

    #[test]
    fn mxqp_v1_and_v2_hadamard_roundtrip_and_fail_closed() {
        let v1 = build_minimal_pack(MXQP_VERSION, 0, MXQP_VERSION, vec![]);
        let r1 = MxqPackArchive::from_bytes(v1.clone()).expect("v1 open");
        assert_eq!(r1.header().version, MXQP_VERSION);
        assert!(!r1.has_required_feature(FEATURE_HADAMARD_BLOCK_V1));
        assert!(MxqPackHeader::parse_v1_strict(&v1).is_ok());

        let v2 = build_minimal_pack(
            MXQP_VERSION_EXTENDED,
            FLAG_HAS_HADAMARD_ROTATION,
            MXQP_VERSION_EXTENDED,
            vec![FEATURE_HADAMARD_BLOCK_V1],
        );
        assert!(matches!(
            MxqPackHeader::parse_v1_strict(&v2),
            Err(ExtRuntimeError::UnsupportedVersion(MXQP_VERSION_EXTENDED))
        ));
        let r2 = MxqPackArchive::from_bytes(v2).expect("v2 hadamard open");
        assert_eq!(r2.header().version, MXQP_VERSION_EXTENDED);
        assert!(r2.has_required_feature(FEATURE_HADAMARD_BLOCK_V1));

        // v1 with Hadamard flag or feature must fail closed
        let bad_v1_flag = build_minimal_pack(
            MXQP_VERSION,
            FLAG_HAS_HADAMARD_ROTATION,
            MXQP_VERSION,
            vec![],
        );
        assert!(MxqPackArchive::from_bytes(bad_v1_flag).is_err());
        let bad_v1_feat = build_minimal_pack(
            MXQP_VERSION,
            0,
            MXQP_VERSION,
            vec![FEATURE_HADAMARD_BLOCK_V1],
        );
        assert!(MxqPackArchive::from_bytes(bad_v1_feat).is_err());

        // v2 with empty features, unknown feature, missing flag, or version mismatch must fail closed
        let bad_v2_empty =
            build_minimal_pack(MXQP_VERSION_EXTENDED, 0, MXQP_VERSION_EXTENDED, vec![]);
        assert!(MxqPackArchive::from_bytes(bad_v2_empty).is_err());
        let bad_v2_unknown = build_minimal_pack(
            MXQP_VERSION_EXTENDED,
            FLAG_HAS_HADAMARD_ROTATION,
            MXQP_VERSION_EXTENDED,
            vec![FEATURE_HADAMARD_BLOCK_V1, "future_feature_v9"],
        );
        assert!(MxqPackArchive::from_bytes(bad_v2_unknown).is_err());
        let bad_v2_noflag = build_minimal_pack(
            MXQP_VERSION_EXTENDED,
            0,
            MXQP_VERSION_EXTENDED,
            vec![FEATURE_HADAMARD_BLOCK_V1],
        );
        assert!(MxqPackArchive::from_bytes(bad_v2_noflag).is_err());
        let bad_mismatch = build_minimal_pack(
            MXQP_VERSION_EXTENDED,
            FLAG_HAS_HADAMARD_ROTATION,
            MXQP_VERSION,
            vec![FEATURE_HADAMARD_BLOCK_V1],
        );
        assert!(MxqPackArchive::from_bytes(bad_mismatch).is_err());

        // v3 must fail closed with UnsupportedVersion(3)
        let bad_v3 = build_minimal_pack(
            3,
            FLAG_HAS_HADAMARD_ROTATION,
            3,
            vec![FEATURE_HADAMARD_BLOCK_V1],
        );
        assert!(matches!(
            MxqPackArchive::from_bytes(bad_v3),
            Err(ExtRuntimeError::UnsupportedVersion(3))
        ));

        // v2 with a16_s8s8_v1 standalone and combined with hadamard_block_v1
        let v2_a16 = build_minimal_pack(
            MXQP_VERSION_EXTENDED,
            FLAG_HAS_A16_ACTIVATIONS,
            MXQP_VERSION_EXTENDED,
            vec![FEATURE_A16_S8S8_V1],
        );
        assert!(matches!(
            MxqPackHeader::parse_v1_strict(&v2_a16),
            Err(ExtRuntimeError::UnsupportedVersion(MXQP_VERSION_EXTENDED))
        ));
        let r_a16 = MxqPackArchive::from_bytes(v2_a16).expect("v2 a16 open");
        assert!(r_a16.has_required_feature(FEATURE_A16_S8S8_V1));
        assert!(!r_a16.has_required_feature(FEATURE_HADAMARD_BLOCK_V1));

        let v2_both = build_minimal_pack(
            MXQP_VERSION_EXTENDED,
            FLAG_HAS_HADAMARD_ROTATION | FLAG_HAS_A16_ACTIVATIONS,
            MXQP_VERSION_EXTENDED,
            vec![FEATURE_A16_S8S8_V1, FEATURE_HADAMARD_BLOCK_V1],
        );
        let r_both = MxqPackArchive::from_bytes(v2_both).expect("v2 both open");
        assert!(r_both.has_required_feature(FEATURE_A16_S8S8_V1));
        assert!(r_both.has_required_feature(FEATURE_HADAMARD_BLOCK_V1));

        // Fail closed on v1 with A16 flag or v2 with A16 flag/feature mismatch
        let bad_v1_a16_flag =
            build_minimal_pack(MXQP_VERSION, FLAG_HAS_A16_ACTIVATIONS, MXQP_VERSION, vec![]);
        assert!(MxqPackArchive::from_bytes(bad_v1_a16_flag).is_err());
        let bad_v2_a16_noflag = build_minimal_pack(
            MXQP_VERSION_EXTENDED,
            0,
            MXQP_VERSION_EXTENDED,
            vec![FEATURE_A16_S8S8_V1],
        );
        assert!(MxqPackArchive::from_bytes(bad_v2_a16_noflag).is_err());
        let bad_v2_a16_nofeat = build_minimal_pack(
            MXQP_VERSION_EXTENDED,
            FLAG_HAS_HADAMARD_ROTATION | FLAG_HAS_A16_ACTIVATIONS,
            MXQP_VERSION_EXTENDED,
            vec![FEATURE_HADAMARD_BLOCK_V1],
        );
        assert!(MxqPackArchive::from_bytes(bad_v2_a16_nofeat).is_err());

        // v2 with batched_gemm_v1 standalone and combined with A16 + Hadamard
        let v2_batched = build_minimal_pack(
            MXQP_VERSION_EXTENDED,
            FLAG_HAS_BATCHED_PREFILL,
            MXQP_VERSION_EXTENDED,
            vec![FEATURE_BATCHED_GEMM_V1],
        );
        let r_batched = MxqPackArchive::from_bytes(v2_batched).expect("v2 batched open");
        assert!(r_batched.has_required_feature(FEATURE_BATCHED_GEMM_V1));
        assert!(!r_batched.has_required_feature(FEATURE_A16_S8S8_V1));

        let v2_all = build_minimal_pack(
            MXQP_VERSION_EXTENDED,
            FLAG_HAS_HADAMARD_ROTATION | FLAG_HAS_A16_ACTIVATIONS | FLAG_HAS_BATCHED_PREFILL,
            MXQP_VERSION_EXTENDED,
            vec![
                FEATURE_HADAMARD_BLOCK_V1,
                FEATURE_A16_S8S8_V1,
                FEATURE_BATCHED_GEMM_V1,
            ],
        );
        let r_all = MxqPackArchive::from_bytes(v2_all).expect("v2 all features open");
        assert!(r_all.has_required_feature(FEATURE_BATCHED_GEMM_V1));
        assert!(r_all.has_required_feature(FEATURE_A16_S8S8_V1));
        assert!(r_all.has_required_feature(FEATURE_HADAMARD_BLOCK_V1));

        // Fail closed on v1 with batched flag/feature or v2 with flag/feature mismatch
        let bad_v1_batched_flag =
            build_minimal_pack(MXQP_VERSION, FLAG_HAS_BATCHED_PREFILL, MXQP_VERSION, vec![]);
        assert!(MxqPackArchive::from_bytes(bad_v1_batched_flag).is_err());
        let bad_v2_batched_noflag = build_minimal_pack(
            MXQP_VERSION_EXTENDED,
            FLAG_HAS_A16_ACTIVATIONS,
            MXQP_VERSION_EXTENDED,
            vec![FEATURE_A16_S8S8_V1, FEATURE_BATCHED_GEMM_V1],
        );
        assert!(MxqPackArchive::from_bytes(bad_v2_batched_noflag).is_err());
        let bad_v2_batched_nofeat = build_minimal_pack(
            MXQP_VERSION_EXTENDED,
            FLAG_HAS_A16_ACTIVATIONS | FLAG_HAS_BATCHED_PREFILL,
            MXQP_VERSION_EXTENDED,
            vec![FEATURE_A16_S8S8_V1],
        );
        assert!(MxqPackArchive::from_bytes(bad_v2_batched_nofeat).is_err());
    }
}
