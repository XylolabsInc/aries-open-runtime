// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Declarative `@MMA` `"xylo_ext"` metadata schema (wire-compatible with `mxcc-ext`).

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Current `@MMA` `"xylo_ext"` schema revision.
pub const XYLO_EXT_SCHEMA_VERSION: u32 = 1;

/// Top-level key stored inside the `@MMA` MessagePack map.
pub const XYLO_EXT_MMA_KEY: &str = "xylo_ext";

/// Default MLA100 Cluster 0 BAR4 dynamic parameter base address.
pub const ARIES_C0_DYN_PARAM_BASE: u64 = 0x1_08c0_0000;

/// Default MLA100 Cluster 1 BAR4 dynamic parameter base address.
pub const ARIES_C1_DYN_PARAM_BASE: u64 = 0x1_18c0_0000;

/// Default MLA100 per-card DDR capacity (16 GiB).
pub const ARIES_DEFAULT_CARD_DDR_BYTES: u64 = 16 * 1024 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct XyloExt {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xylo_dyn_params: Option<XyloDynParams>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xylo_arch: Option<XyloArch>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xylo_io_hints: Option<XyloIoHints>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xylo_quant: Option<XyloQuant>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xylo_mesh: Option<XyloMesh>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xylo_hybrid: Option<XyloHybridGraph>,
}

fn default_schema_version() -> u32 {
    XYLO_EXT_SCHEMA_VERSION
}

impl Default for XyloExt {
    fn default() -> Self {
        Self {
            schema_version: XYLO_EXT_SCHEMA_VERSION,
            xylo_dyn_params: None,
            xylo_arch: None,
            xylo_io_hints: None,
            xylo_quant: None,
            xylo_mesh: None,
            xylo_hybrid: None,
        }
    }
}

impl XyloExt {
    pub fn is_empty(&self) -> bool {
        self.xylo_dyn_params.is_none()
            && self.xylo_arch.is_none()
            && self.xylo_io_hints.is_none()
            && self.xylo_quant.is_none()
            && self.xylo_mesh.is_none()
            && self.xylo_hybrid.is_none()
    }
}

// ---------------------------------------------------------------------------
// 1. xylo_dyn_params
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DynParamCluster {
    pub cluster_id: u32,
    pub bar4_base: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DynParamBinding {
    InDelta,
    OutDelta,
    SeqLen,
    CacheSizePlusSeqLen,
    CachePos,
    Const(u32),
    Named(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DynParamSlot {
    pub name: String,
    pub offset: u32,
    pub binding: DynParamBinding,
    #[serde(default = "default_cluster_mask")]
    pub cluster_mask: u32,
}

fn default_cluster_mask() -> u32 {
    0x3
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct XyloDynParams {
    pub clusters: Vec<DynParamCluster>,
    pub slots: Vec<DynParamSlot>,
}

impl XyloDynParams {
    pub fn aries_mla100_default() -> Self {
        Self {
            clusters: vec![
                DynParamCluster {
                    cluster_id: 0,
                    bar4_base: ARIES_C0_DYN_PARAM_BASE,
                },
                DynParamCluster {
                    cluster_id: 1,
                    bar4_base: ARIES_C1_DYN_PARAM_BASE,
                },
            ],
            slots: vec![
                DynParamSlot {
                    name: "in_delta".into(),
                    offset: 0x00,
                    binding: DynParamBinding::InDelta,
                    cluster_mask: 0x3,
                },
                DynParamSlot {
                    name: "out_delta".into(),
                    offset: 0x04,
                    binding: DynParamBinding::OutDelta,
                    cluster_mask: 0x3,
                },
                DynParamSlot {
                    name: "seq_len".into(),
                    offset: 0x08,
                    binding: DynParamBinding::SeqLen,
                    cluster_mask: 0x3,
                },
                DynParamSlot {
                    name: "cache_end".into(),
                    offset: 0x0c,
                    binding: DynParamBinding::CacheSizePlusSeqLen,
                    cluster_mask: 0x3,
                },
            ],
        }
    }

    pub fn with_named_slot(
        mut self,
        name: impl Into<String>,
        offset: u32,
        cluster_mask: u32,
    ) -> Self {
        let key = name.into();
        self.slots.push(DynParamSlot {
            name: key.clone(),
            offset,
            binding: DynParamBinding::Named(key),
            cluster_mask,
        });
        self
    }
}

// ---------------------------------------------------------------------------
// 2. xylo_arch
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ArchFamily {
    Qwen2_5,
    Qwen3,
    Qwen3_5,
    Qwen4MoE,
    Llama3,
    Gemma4,
    Mistral,
    Whisper,
    SenseVoice,
    Vlm,
    Yolo,
    DepthAnything,
    DinoV2,
    Classifier,
    OnnxGraph,
    Raon1Nano,
    MuseGlimmer,
    MiniCpm5MoE,
    NemotronH,
    Inkling2Loop,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArchComponentRef {
    pub name: String,
    pub role: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub input_shape: Vec<i64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub output_shape: Vec<i64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct XyloArch {
    pub family: ArchFamily,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hidden_size: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intermediate_size: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vocab_size: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_hidden_layers: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_attention_heads: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_key_value_heads: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_dim: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_position_embeddings: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_theta: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rms_norm_eps: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bos_token_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub eos_token_ids: Vec<u32>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_chunk_size: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_experts: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_experts_per_tok: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_template: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub components: Vec<ArchComponentRef>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra: BTreeMap<String, serde_json::Value>,
}

impl XyloArch {
    pub fn new(family: ArchFamily) -> Self {
        Self {
            family,
            model_name: None,
            hidden_size: None,
            intermediate_size: None,
            vocab_size: None,
            num_hidden_layers: None,
            num_attention_heads: None,
            num_key_value_heads: None,
            head_dim: None,
            max_position_embeddings: None,
            rope_theta: None,
            rms_norm_eps: None,
            bos_token_id: None,
            eos_token_ids: Vec::new(),
            tie_word_embeddings: false,
            prefill_chunk_size: None,
            num_experts: None,
            num_experts_per_tok: None,
            chat_template: None,
            components: Vec::new(),
            extra: BTreeMap::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// 3. xylo_io_hints
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum TensorLayout {
    #[default]
    Nhwc,
    Nchw,
    SeqHidden,
    AudioMel,
    Raw,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RgbNormalizeHint {
    pub mean: [f32; 3],
    pub std: [f32; 3],
    #[serde(default = "default_rgb_scale")]
    pub scale: f32,
    #[serde(default)]
    pub bgr_order: bool,
    #[serde(default)]
    pub letterbox: bool,
    pub target_hw: [u32; 2],
}

fn default_rgb_scale() -> f32 {
    1.0 / 255.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct YoloDecodeHint {
    pub num_classes: u32,
    pub conf_threshold: f32,
    pub iou_threshold: f32,
    pub max_detections: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub strides: Vec<u32>,
    #[serde(default)]
    pub reg_max: u32,
    #[serde(default = "default_true")]
    pub anchor_free: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClassificationHint {
    #[serde(default = "default_true")]
    pub apply_softmax: bool,
    #[serde(default = "default_top_k")]
    pub top_k: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub labels: Vec<String>,
}

fn default_top_k() -> u32 {
    5
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioMelHint {
    pub sample_rate: u32,
    pub n_fft: u32,
    pub hop_length: u32,
    pub n_mels: u32,
    pub f_min: f32,
    pub f_max: f32,
    #[serde(default = "default_true")]
    pub log_mel: bool,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct XyloIoHints {
    #[serde(default)]
    pub input_layout: TensorLayout,
    #[serde(default)]
    pub output_layout: TensorLayout,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tile_alignment: Option<[u32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simd_stride_bytes: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rgb_normalize: Option<RgbNormalizeHint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub yolo_decode: Option<YoloDecodeHint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub classification: Option<ClassificationHint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_mel: Option<AudioMelHint>,
}

// ---------------------------------------------------------------------------
// 4. xylo_quant
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum QuantScheme {
    W8A8,
    W4A8,
    W4A16,
    Int8,
    MixedBit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum QuantMethodTag {
    MinMax,
    Mse,
    SmoothQuant,
    Gptq,
    Awq,
    Mixed,
}

/// W6-plane layout of one projection (`LayerQuantMeta.weight_bits = 6`): a W4 plane and a W2
/// plane concatenated along `K`, so every subgraph of the projection takes `2k` A16 input
/// channels `[factor * q ; q]` with `|q| <= a16_code_max`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct W6PlanesMeta {
    pub k: u32,
    pub factor: u32,
    pub a16_code_max: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerQuantMeta {
    pub name: String,
    pub weight_bits: u8,
    pub act_bits: u8,
    pub group_size: u32,
    pub method: QuantMethodTag,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scales: Vec<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub zero_points: Vec<i32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub smooth_scales: Vec<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outlier_channels: Vec<u32>,
    /// Present only on W6-plane projections (`weight_bits = 6`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub w6_planes: Option<W6PlanesMeta>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct XyloQuant {
    pub scheme: QuantScheme,
    pub default_weight_bits: u8,
    pub default_act_bits: u8,
    pub default_group_size: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub layers: Vec<LayerQuantMeta>,
}

// ---------------------------------------------------------------------------
// 5. xylo_mesh
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CollectiveOp {
    AllReduceSum,
    AllReduceAvg,
    AllGather,
    SendRecv,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeshCollectiveSpec {
    pub stage_name: String,
    pub op: CollectiveOp,
    pub participating_cards: Vec<u32>,
    pub tensor_elements: u64,
    pub dtype_bytes: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CardMemoryBudget {
    pub card_index: u32,
    pub ddr_total_bytes: u64,
    pub weights_bytes: u64,
    pub kv_cache_bytes: u64,
    pub scratch_bytes: u64,
    pub assigned_layers: [u32; 2],
}

impl CardMemoryBudget {
    pub fn total_used_bytes(&self) -> u64 {
        self.weights_bytes
            .saturating_add(self.kv_cache_bytes)
            .saturating_add(self.scratch_bytes)
    }

    pub fn fits_in_ddr(&self) -> bool {
        self.total_used_bytes() <= self.ddr_total_bytes
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct XyloMesh {
    pub cards: u32,
    pub tp: u32,
    pub pp: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub device_paths: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub collectives: Vec<MeshCollectiveSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub per_card_budgets: Vec<CardMemoryBudget>,
}

// ---------------------------------------------------------------------------
// 6. xylo_hybrid
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HostOpKind {
    RmsNorm,
    LayerNorm,
    RoPE,
    SwiGLU,
    GeGLU,
    Softmax,
    TopK,
    YoloNms,
    RgbNormalize,
    MelSpectrogram,
    RouterTopK,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum HybridNodeKind {
    NpuSubgraph {
        component: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        entry_point: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        core_mode: Option<String>,
    },
    HostOp {
        op: HostOpKind,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        attrs: BTreeMap<String, serde_json::Value>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HybridNode {
    pub id: String,
    pub node: HybridNodeKind,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct XyloHybridGraph {
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub nodes: Vec<HybridNode>,
}
