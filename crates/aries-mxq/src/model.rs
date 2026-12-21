// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Typed data model for Mobilint ARIES `.mxq` v7/v8 containers.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const MXQ_MAGIC: [u8; 4] = *b".MXQ";
pub const MXQ_SENTINEL: [u8; 4] = [0x12, 0x34, 0x56, 0x78];

pub const ARIES_INTERNAL_START: u64 = 0x1_0000_0000;
pub const ARIES_INTERNAL_END: u64 = 0x1_2000_0000;
pub const ARIES_DRAM_BASE: u64 = 0x8_0000_0000;
pub const ARIES_DRAM_BANK_BYTES: u64 = 1u64 << 32;
pub const ARIES_MAX_DDR_BANKS: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CoreMode {
    Single,
    Multi,
    Global4,
    Global8,
}

impl CoreMode {
    pub fn from_mode_nibble(nibble: u32) -> Option<Self> {
        match nibble & 0x0f {
            0 => Some(Self::Single),
            1 => Some(Self::Multi),
            3 => Some(Self::Global4),
            4 => Some(Self::Global8),
            _ => None,
        }
    }

    pub fn from_str_name(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "single" | "singlecore" => Some(Self::Single),
            "multi" | "multicore" => Some(Self::Multi),
            "global4" => Some(Self::Global4),
            "global8" => Some(Self::Global8),
            _ => None,
        }
    }

    pub fn ivg_mode_id(self) -> u32 {
        match self {
            Self::Single => 0x80,
            Self::Multi => 0x81,
            Self::Global4 => 0x83,
            Self::Global8 => 0x84,
        }
    }

    pub fn mode_nibble(self) -> u32 {
        match self {
            Self::Single => 0,
            Self::Multi => 1,
            Self::Global4 => 3,
            Self::Global8 => 4,
        }
    }
}

impl std::fmt::Display for CoreMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Single => f.write_str("single"),
            Self::Multi => f.write_str("multi"),
            Self::Global4 => f.write_str("global4"),
            Self::Global8 => f.write_str("global8"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BuildComponent {
    pub name: String,
    pub git_rev: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MxqHeader {
    pub format_version: u16,
    pub target_arch: u32,
    pub compiler_major: u8,
    pub compiler_minor: u8,
    pub compiler_patch: u16,
    pub flags: u32,
    pub model_tag_id: u32,
    pub components: Vec<BuildComponent>,
}

impl MxqHeader {
    pub fn compiler_version_string(&self) -> String {
        format!(
            "{}.{}.{}",
            self.compiler_major, self.compiler_minor, self.compiler_patch
        )
    }

    pub fn target_arch_name(&self) -> &'static str {
        match self.target_arch {
            3 => "aries-rb",
            _ => "unknown",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubgraphMeta {
    pub name: String,
    pub layer_type: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub bundle_index: Option<u64>,
    pub is_unsupported: bool,
}

/// Host DDR input activation packing layout for batched GEMM variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GemmInputLayout {
    RowMajor,
    PlanarTileMajor,
    ParityChunkRow,
    TileMajor,
}

impl GemmInputLayout {
    pub fn from_str_name(s: &str) -> Option<Self> {
        match s {
            "row_major" => Some(Self::RowMajor),
            "planar_tile_major" => Some(Self::PlanarTileMajor),
            "parity_chunk_row" => Some(Self::ParityChunkRow),
            "tile_major" => Some(Self::TileMajor),
            _ => None,
        }
    }
}

/// Host DDR output activation packing layout for batched GEMM variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GemmOutputLayout {
    #[default]
    RowMajor,
    PlanarPerOcTile,
}

impl GemmOutputLayout {
    pub fn from_str_name(s: &str) -> Option<Self> {
        match s {
            "row_major" => Some(Self::RowMajor),
            "planar_per_oc_tile" => Some(Self::PlanarPerOcTile),
            _ => None,
        }
    }
}

/// Metadata for one `@IVG` GEMM batch-size variant inside `@MMA.mxcc_sim.gemm_variants_v1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GemmVariantMeta {
    pub id: u32,
    pub rows: usize,
    pub input_layout: GemmInputLayout,
    #[serde(default)]
    pub output_layout: GemmOutputLayout,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k_super_lim: Option<usize>,
    /// Optional per-variant execution core mode override (e.g. `"global4"` for 1-doorbell
    /// 4-core decode sharing a 4-bank `Global8` container's weights).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub core_mode: Option<String>,
}

/// Optional multi-variant batched GEMM metadata emitted by `aries-open-compiler`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GemmVariantsMeta {
    pub max_rows: usize,
    #[serde(default = "default_k_super_lim")]
    pub k_super_lim: usize,
    pub variants: Vec<GemmVariantMeta>,
}

fn default_k_super_lim() -> usize {
    32
}

/// W6-plane projection metadata inside `@MMA.mxcc_sim.w6_planes_v1`: the weights are a W4 plane
/// and a W2 plane concatenated along `K`, so the subgraph input holds `2k` A16 channels
/// `[factor * q ; q]` with `|q| <= a16_code_max`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct W6PlanesMeta {
    /// Logical input channels of the projection (the subgraph input has `2k`).
    pub k: usize,
    /// Weight of the W4 plane.
    pub factor: u32,
    /// Largest A16 input code `q` the host may write.
    pub a16_code_max: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelGraphMetadata {
    pub source_framework: String,
    pub opset: Option<u64>,
    pub target_device: Option<String>,
    pub layer_order: Vec<String>,
    pub model_inputs: Vec<String>,
    pub model_outputs: Vec<String>,
    pub subgraphs: Vec<SubgraphMeta>,
    pub tensor_shapes: BTreeMap<String, Vec<i64>>,
    pub raw_provenance: serde_json::Value,
    #[serde(default = "default_activation_bits")]
    pub in_act_bits: u8,
    #[serde(default = "default_activation_bits")]
    pub out_act_bits: u8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gemm_variants: Option<GemmVariantsMeta>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub w6_planes: Option<W6PlanesMeta>,
}

fn default_activation_bits() -> u8 {
    8
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoreConfigEntry {
    pub core_id: i16,
    pub cluster_id: u16,
    pub mode_mask: u32,
}

impl CoreConfigEntry {
    pub fn core_mode(&self) -> Option<CoreMode> {
        CoreMode::from_mode_nibble(self.mode_mask)
    }

    pub fn is_global(&self) -> bool {
        self.core_id == -2
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TargetLocation {
    pub core_id: i16,
    pub cluster_id: u16,
    pub mode_mask: u32,
    pub mem_flags: u32,
    pub reserved: u32,
    pub npu_addr: u64,
}

impl TargetLocation {
    pub fn core_mode(&self) -> Option<CoreMode> {
        CoreMode::from_mode_nibble(self.mode_mask)
    }

    pub fn is_ddr(&self) -> bool {
        self.npu_addr >= ARIES_DRAM_BASE
    }

    pub fn is_internal_imem(&self) -> bool {
        self.npu_addr >= ARIES_INTERNAL_START && self.npu_addr < ARIES_INTERNAL_END
    }

    pub fn is_global(&self) -> bool {
        self.core_id == -2
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScatterGatherMap {
    pub src_offsets: Vec<u32>,
    pub lengths: Vec<u32>,
    pub dst_offsets: Vec<u32>,
}

impl ScatterGatherMap {
    pub fn max_src_end(&self) -> usize {
        self.src_offsets
            .iter()
            .zip(self.lengths.iter())
            .map(|(&s, &l)| (s as usize).saturating_add(l as usize))
            .max()
            .unwrap_or(0)
    }

    pub fn max_dst_end(&self) -> usize {
        self.dst_offsets
            .iter()
            .zip(self.lengths.iter())
            .map(|(&d, &l)| (d as usize).saturating_add(l as usize))
            .max()
            .unwrap_or(0)
    }

    /// Copy slices from `src` to `dst` using `(src_offsets, lengths, dst_offsets)`.
    pub fn apply(&self, src: &[u8], dst: &mut [u8]) {
        for ((&so, &len), &doff) in self
            .src_offsets
            .iter()
            .zip(self.lengths.iter())
            .zip(self.dst_offsets.iter())
        {
            let s = so as usize;
            let d = doff as usize;
            let l = len as usize;
            if s.saturating_add(l) <= src.len() && d.saturating_add(l) <= dst.len() {
                dst[d..d + l].copy_from_slice(&src[s..s + l]);
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorDesc {
    pub name: String,
    pub locations: Vec<TargetLocation>,
    pub tensor_flags: u32,
    pub dtype_code: u16,
    pub layout_ver: u16,
    pub orig_shape: [u32; 3],
    pub logical_shape: [u32; 3],
    pub padded_shape: [u32; 3],
    pub dynamic_axes: [i32; 3],
    pub quant_mode: u32,
    pub scales: Vec<f32>,
    pub zero_point: i32,
    pub sg_map: Option<ScatterGatherMap>,
}

impl TensorDesc {
    /// Signed 8-bit integer tensor element encoding (`0x0007`).
    pub const DTYPE_INT8: u16 = 0x0007;
    /// IEEE-754 binary16 (FP16) tensor element encoding (`0x8003`, e.g. multimodal encoder
    /// outputs and decoder `inputs_embeds`).
    pub const DTYPE_FP16: u16 = 0x8003;

    pub fn is_fp16(&self) -> bool {
        self.dtype_code == Self::DTYPE_FP16
    }

    pub fn elem_bytes(&self) -> usize {
        if self.is_fp16() { 2 } else { 1 }
    }

    pub fn num_elements(&self) -> usize {
        self.orig_shape
            .into_iter()
            .fold(1usize, |n, d| n.saturating_mul(d as usize))
    }

    pub fn logical_elements(&self) -> usize {
        self.logical_shape
            .into_iter()
            .fold(1usize, |n, d| n.saturating_mul(d as usize))
    }

    pub fn padded_elements(&self) -> usize {
        self.padded_shape
            .into_iter()
            .fold(1usize, |n, d| n.saturating_mul(d as usize))
    }

    pub fn checked_num_elements(&self) -> Option<usize> {
        self.orig_shape
            .into_iter()
            .try_fold(1usize, |n, d| n.checked_mul(d as usize))
    }

    pub fn checked_logical_elements(&self) -> Option<usize> {
        self.logical_shape
            .into_iter()
            .try_fold(1usize, |n, d| n.checked_mul(d as usize))
    }

    pub fn checked_padded_elements(&self) -> Option<usize> {
        self.padded_shape
            .into_iter()
            .try_fold(1usize, |n, d| n.checked_mul(d as usize))
    }

    /// Validate a planar S8S8 tensor layout and return its padded byte length.
    /// The declared activation width comes from the graph metadata.
    pub fn checked_s8s8_bytes(&self) -> Option<usize> {
        let [rows, 1, channels] = self.logical_shape else {
            return None;
        };
        if self.elem_bytes() != 1 || rows == 0 || channels == 0 {
            return None;
        }
        let expected = (rows as usize)
            .checked_mul((channels as usize).div_ceil(64))?
            .checked_mul(128)?;
        self.checked_padded_elements()
            .filter(|&size| size == expected)
    }

    pub fn has_dynamic_axis(&self) -> bool {
        self.dynamic_axes.iter().any(|&a| a >= 0)
    }

    pub fn addr_for_mode(&self, mode: CoreMode) -> Option<u64> {
        self.locations
            .iter()
            .find(|l| l.core_mode() == Some(mode))
            .or_else(|| self.locations.first())
            .map(|l| l.npu_addr)
    }

    pub fn addrs_for_mode(&self, mode: CoreMode) -> Vec<u64> {
        let matched: Vec<u64> = self
            .locations
            .iter()
            .filter(|l| l.core_mode() == Some(mode))
            .map(|l| l.npu_addr)
            .collect();
        if matched.is_empty() {
            self.locations
                .first()
                .map(|l| l.npu_addr)
                .into_iter()
                .collect()
        } else {
            matched
        }
    }

    pub fn addr_for_mode_and_core(&self, mode: CoreMode, core_seq: usize) -> Option<u64> {
        let cluster_id = (core_seq / 5 + 1) as u16;
        let core_id = if core_seq.is_multiple_of(5) {
            -2i16
        } else {
            (core_seq % 5) as i16
        };
        self.locations
            .iter()
            .find(|l| {
                l.core_mode() == Some(mode) && l.cluster_id == cluster_id && l.core_id == core_id
            })
            .map(|l| l.npu_addr)
            .or_else(|| self.addr_for_mode(mode))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BlobKind {
    Weights,
    Descriptor,
    ActivationLut,
    Instruction,
    ImemBootstrap,
    Unknown(u32),
}

impl BlobKind {
    pub fn from_id(id: u32) -> Self {
        match id {
            0xFF4C => Self::Weights,
            0xFF44 => Self::Descriptor,
            0xFF48 => Self::ActivationLut,
            0xFF40 => Self::Instruction,
            0xFF14 => Self::ImemBootstrap,
            other => Self::Unknown(other),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RelocRegion {
    pub addr: u64,
    pub size: u64,
    pub kind: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RelocPatch {
    pub base_addr: u64,
    pub offset_lists: [Vec<u32>; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RelocBlobRef {
    pub blob_addr: u64,
    pub blob_slot: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RelocGroup {
    pub regions: Vec<RelocRegion>,
    pub patches: Vec<RelocPatch>,
    pub target_blobs: Vec<RelocBlobRef>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlobDesc {
    pub blob_id: u32,
    pub kind: BlobKind,
    pub locations: Vec<TargetLocation>,
    pub data_offset: usize,
    pub data_len: usize,
    pub stored_checksum: u32,
    pub inline_reloc: Option<RelocGroup>,
    pub variant_id: Option<u32>,
}

impl BlobDesc {
    pub fn addr_for_mode(&self, mode: CoreMode) -> Option<u64> {
        self.locations
            .iter()
            .find(|l| l.core_mode() == Some(mode))
            .map(|l| l.npu_addr)
    }

    pub fn addrs_for_mode(&self, mode: CoreMode) -> Vec<u64> {
        self.locations
            .iter()
            .filter(|l| l.core_mode() == Some(mode))
            .map(|l| l.npu_addr)
            .collect()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RmiEntry {
    pub id: u32,
    pub index: u32,
    pub scale: f32,
    pub zero_point: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheBufferDesc {
    pub kind: u32,
    pub name: String,
    pub byte_size: u64,
    pub slots: u32,
    pub locations: Vec<TargetLocation>,
}

impl CacheBufferDesc {
    pub fn addr_for_mode(&self, mode: CoreMode) -> Option<u64> {
        self.locations
            .iter()
            .find(|l| l.core_mode() == Some(mode))
            .map(|l| l.npu_addr)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VariantCondition {
    pub cond_type: u32,
    pub axis: u32,
    pub op: u32,
    pub value: u64,
}

impl VariantCondition {
    /// Evaluate an `@IVG` variant condition against `(seq_len, cache_len)`.
    /// Observed MXQv8 encoding across `Qwen2.5`, `Qwen3`, and `Llama-3.x`:
    /// - `cond_type == 3` (`axis == 0x2001`): fixed token-count specialization (`op=5` matches
    ///   exact `seq_len == value`: `decode` = 1, `prefill_128_*` = 128; other sequence lengths
    ///   fall through to the dynamic `prefill_cache_le_*` variants).
    /// - `cond_type == 8` (`axis == 2`): bounded `cache_len <op> value` (`op=5` is `<=`).
    pub fn matches(&self, seq_len: u64, cache_len: u64) -> bool {
        match self.cond_type {
            3 => match self.op {
                1 | 5 => seq_len == self.value,
                2 => seq_len != self.value,
                3 => seq_len < self.value,
                4 => seq_len > self.value,
                6 => seq_len >= self.value,
                _ => false,
            },
            8 => match self.op {
                1 => cache_len == self.value,
                2 => cache_len != self.value,
                3 => cache_len < self.value,
                4 => cache_len > self.value,
                5 => cache_len <= self.value,
                6 => cache_len >= self.value,
                _ => false,
            },
            _ => false,
        }
    }
}

/// Select the matching `(variant_idx, name)` from `@IVG` tables for `(mode, seq_len, cache_len)`.
pub fn select_variant_from_tables(
    tables: &[ModeVariantTable],
    mode: CoreMode,
    seq_len: u64,
    cache_len: u64,
) -> Option<(u32, String)> {
    let table = tables.iter().find(|t| t.mode == Some(mode))?;
    let var = table.select(seq_len, cache_len)?;
    Some((var.variant_idx, var.name.clone()))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstructionVariant {
    pub name: String,
    pub variant_idx: u32,
    pub conditions: Vec<VariantCondition>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModeVariantTable {
    pub mode_id: u32,
    pub mode: Option<CoreMode>,
    pub variants: Vec<InstructionVariant>,
}

impl ModeVariantTable {
    /// Conditions are ordered by compiler priority. A missing match is not a default.
    pub fn select(&self, seq_len: u64, cache_len: u64) -> Option<&InstructionVariant> {
        self.variants.iter().find(|variant| {
            variant
                .conditions
                .iter()
                .all(|c| c.matches(seq_len, cache_len))
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubgraphBundle {
    pub core_configs: Vec<CoreConfigEntry>,
    pub inputs: Vec<TensorDesc>,
    pub outputs: Vec<TensorDesc>,
    pub has_dynamic_seq: bool,
    pub static_blobs: Vec<BlobDesc>,
    pub rmi_entries: Vec<RmiEntry>,
    pub kv_cache_buffers: Vec<CacheBufferDesc>,
    pub reloc_groups: Vec<RelocGroup>,
    pub instruction_blobs: Vec<BlobDesc>,
    pub variant_tables: Vec<ModeVariantTable>,
}

impl SubgraphBundle {
    /// Look up the BAR4 dynamic parameter slot index for an `@RMI` parameter id.
    pub fn rmi_slot(&self, param_id: u32) -> Option<u32> {
        self.rmi_entries
            .iter()
            .find(|e| e.id == param_id)
            .map(|e| e.index)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MxqSummary {
    pub file_size: usize,
    pub format_version: u16,
    pub target_arch: String,
    pub compiler_version: String,
    pub model_tag_id: u32,
    pub source_framework: String,
    pub supported_modes: Vec<CoreMode>,
    pub inputs: Vec<TensorSummary>,
    pub outputs: Vec<TensorSummary>,
    pub static_blob_count: usize,
    pub static_blob_bytes: u64,
    pub instruction_blob_count: usize,
    pub instruction_blob_bytes: u64,
    pub kv_cache_count: usize,
    pub kv_cache_total_bytes: u64,
    pub reloc_group_count: usize,
    pub variants: Vec<String>,
    pub ddr_required_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorSummary {
    pub name: String,
    pub shape: [u32; 3],
    pub padded_shape: [u32; 3],
    pub dynamic: bool,
    pub scale_count: usize,
    pub first_scale: Option<f32>,
}
