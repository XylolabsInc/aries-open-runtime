// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Generalized `.mxqpack` multimodal sidecar loaders (`--vision-pack` / `--audio-pack`) and
//! prompt-embedding / 3D M-RoPE splicers supporting models beyond Gemma 4:
//!
//! - `Qwen3-VL-2B-Instruct` (and 4B/8B): 2D-RoPE patch ViT, bilinear `pos_embed` interpolation,
//!   2x2 spatial merger + 3 DeepStack visual streams, and interleaved 3D M-RoPE (`[24, 20, 20]`).
//! - `Qwen2.5-VL`: window-partitioned 2D-RoPE patch ViT (`window_size = 112`), exact
//!   `reverse_index` merger un-shuffling, and contiguous 3D M-RoPE (`[16, 24, 24]`).
//! - `Qwen2-VL`: static-grid CLIP-normalized patch ViT + merger.
//! - `Qwen3-ASR`: cached SIMD 128-bin Whisper log-mel spectrogram extraction, chunked NPU audio
//!   encoder dispatch, and exact stride-2 conv-stem tail-token trimming.

use std::collections::hash_map::RandomState;
use std::fs::OpenOptions;
use std::hash::{BuildHasher, Hasher};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use aries_mxq::CoreMode;
use aries_rt::asr::{
    AudioWaveform, extract_whisper_log_mel_chunks_with_frames, qwen3_asr_tail_tokens,
};
use aries_rt::llm::parse_dyn_reg_writes;
use aries_rt::quant::unpack_f16_to_f32_into;
use aries_rt::qwen3_vl::{
    MRoPECache, Qwen3VlMropePlan, build_vision_rotate_tensor, fold_qwen3_vl_patches,
    interpolate_vision_pos_embed, smart_resize,
};
use aries_rt::qwen25_vl::{
    Qwen25VlWindowPlan, build_qwen25_vl_vision_rope, fold_qwen25_vl_patches,
};
use aries_rt::safetensors::unpack_bf16_to_f32_into;
use aries_rt::vlm::{Qwen2VlPreprocessConfig, RgbImage};
use aries_rt::{AriesRuntime, LoadedModel};
use serde::{Deserialize, Serialize};

use crate::archive::{EntryKind, HostTensorDtype, MxqPackArchive};
use crate::error::{ExtRuntimeError, Result};
use crate::schema::ArchFamily;

static NEXT_SIDECAR_TMP_ID: AtomicU64 = AtomicU64::new(1);

const QWEN3_VL_MEAN: [f32; 3] = [0.5, 0.5, 0.5];
const QWEN3_VL_STD: [f32; 3] = [0.5, 0.5, 0.5];
const CLIP_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
const CLIP_STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];

/// Supported non-Gemma multimodal `.mxqpack` sidecar architectures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MultimodalPackFamily {
    Qwen3VlVision,
    Qwen25VlVision,
    Qwen2VlVision,
    Qwen3AsrAudio,
}

impl MultimodalPackFamily {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Qwen3VlVision => "qwen3_vl",
            Self::Qwen25VlVision => "qwen2_5_vl",
            Self::Qwen2VlVision => "qwen2_vl",
            Self::Qwen3AsrAudio => "qwen3_asr",
        }
    }

    /// Parse an explicit structured `multimodal_family` / `vision_variant` tag.
    pub fn parse_tag(tag: &str) -> Option<Self> {
        match tag.trim().to_ascii_lowercase().as_str() {
            "qwen3_vl" | "qwen3-vl" => Some(Self::Qwen3VlVision),
            "qwen2_5_vl" | "qwen2.5-vl" | "qwen25_vl" | "qwen25-vl" => Some(Self::Qwen25VlVision),
            "qwen2_vl" | "qwen2-vl" => Some(Self::Qwen2VlVision),
            "qwen3_asr" | "qwen3-asr" | "whisper" => Some(Self::Qwen3AsrAudio),
            _ => None,
        }
    }
}

/// Match canonical hyphen/underscore-delimited model family tokens (e.g. `["qwen3", "vl"]`)
/// rather than matching arbitrary substrings inside unrelated names.
fn has_token_seq(tokens: &[&str], pattern: &[&str]) -> bool {
    !pattern.is_empty() && tokens.windows(pattern.len()).any(|w| w == pattern)
}

fn family_from_model_name_tokens(raw_name: &str) -> Option<MultimodalPackFamily> {
    let lower = raw_name.to_ascii_lowercase();
    let tokens: Vec<&str> = lower
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '.')
        .filter(|t| !t.is_empty())
        .collect();
    if has_token_seq(&tokens, &["qwen3", "asr"]) || tokens.contains(&"whisper") {
        return Some(MultimodalPackFamily::Qwen3AsrAudio);
    }
    if has_token_seq(&tokens, &["qwen3", "vl"]) {
        return Some(MultimodalPackFamily::Qwen3VlVision);
    }
    if has_token_seq(&tokens, &["qwen2.5", "vl"])
        || has_token_seq(&tokens, &["qwen2", "5", "vl"])
        || has_token_seq(&tokens, &["qwen25", "vl"])
    {
        return Some(MultimodalPackFamily::Qwen25VlVision);
    }
    if has_token_seq(&tokens, &["qwen2", "vl"]) {
        return Some(MultimodalPackFamily::Qwen2VlVision);
    }
    None
}

/// Detect the multimodal sidecar family from a `.mxqpack` archive's structured `xylo_ext`
/// metadata first (`xylo_arch.extra["multimodal_family"]`, `xylo_arch.family`, `xylo_io_hints`,
/// and TOC entries), falling back to token-delimited `model_name`/`bundle_name` matching only
/// when explicit metadata fields are absent.
pub fn detect_multimodal_pack_family(archive: &MxqPackArchive) -> Option<MultimodalPackFamily> {
    let man = archive.manifest();
    let arch = man.xylo_ext.xylo_arch.as_ref();

    // 1. Explicit structured tag takes strict precedence over names/heuristics.
    if let Some(tag) = arch
        .and_then(|a| {
            a.extra
                .get("multimodal_family")
                .or_else(|| a.extra.get("vision_variant"))
        })
        .and_then(serde_json::Value::as_str)
        && let Some(fam) = MultimodalPackFamily::parse_tag(tag)
    {
        return Some(fam);
    }

    // 2. Structured architecture family & I/O hints.
    if matches!(
        arch.map(|a| a.family),
        Some(ArchFamily::Whisper | ArchFamily::SenseVoice)
    ) || man
        .xylo_ext
        .xylo_io_hints
        .as_ref()
        .is_some_and(|h| h.audio_mel.is_some())
    {
        return Some(MultimodalPackFamily::Qwen3AsrAudio);
    }

    // 3. Token-delimited model/bundle name (never arbitrary substring `.contains()`).
    let raw_name = arch
        .and_then(|a| a.model_name.as_deref())
        .unwrap_or(&man.bundle_name);
    if let Some(fam) = family_from_model_name_tokens(raw_name) {
        return Some(fam);
    }

    // 4. Structured TOC fallback for audio subgraphs or VLM family packs without a model tag.
    if man.entries.iter().any(|e| {
        e.kind == EntryKind::MxqSubgraph
            && e.name
                .to_ascii_lowercase()
                .split(|c: char| !c.is_ascii_alphanumeric())
                .any(|tok| tok == "audio")
    }) {
        return Some(MultimodalPackFamily::Qwen3AsrAudio);
    }
    if matches!(arch.map(|a| a.family), Some(ArchFamily::Vlm)) {
        // Distinguish Qwen3-VL (ships pos_embed tensor) from Qwen2.5-VL (windowed ViT).
        let has_pos_embed = man
            .entries
            .iter()
            .any(|e| e.kind == EntryKind::HostTensor && e.name == "pos_embed");
        let has_window = arch.and_then(|a| a.extra.get("window_size")).is_some();
        return Some(if has_pos_embed {
            MultimodalPackFamily::Qwen3VlVision
        } else if has_window {
            MultimodalPackFamily::Qwen25VlVision
        } else {
            MultimodalPackFamily::Qwen2VlVision
        });
    }
    None
}

/// Output of `VisionPackEncoder::encode_image`, carrying merged embeddings, optional DeepStack
/// streams (Qwen3-VL), and 3D M-RoPE geometry for prompt splicing.
#[derive(Debug, Clone)]
pub struct EncodedVisionOutput {
    pub family: MultimodalPackFamily,
    pub grid_t: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    pub merge_size: usize,
    pub num_tokens: usize,
    pub hidden_size: usize,
    /// Flattened `[num_tokens, hidden_size]` FP32 visual embeddings.
    pub merged_embeddings: Vec<f32>,
    /// Three `[num_tokens, hidden_size]` DeepStack intermediate tensors for Qwen3-VL (empty otherwise).
    pub deepstack: Vec<Vec<f32>>,
    /// M-RoPE `[T, H, W]` frequency section split (`[24, 20, 20]` for Qwen3-VL, `[16, 24, 24]` for Qwen2.5-VL).
    pub mrope_section: Vec<usize>,
    pub mrope_interleaved: bool,
    pub vision_ms: f64,
}

/// Output of `AudioPackEncoder::encode_waveform` / `encode_audio_file`.
#[derive(Debug, Clone)]
pub struct EncodedAudioOutput {
    pub family: MultimodalPackFamily,
    pub num_tokens: usize,
    pub hidden_size: usize,
    pub audio_duration_secs: f64,
    pub num_chunks: usize,
    /// Flattened `[num_tokens, hidden_size]` FP32 audio embeddings.
    pub embeddings: Vec<f32>,
    pub audio_ms: f64,
}

struct TempMxqGuard(PathBuf);

impl Drop for TempMxqGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn read_host_tensor_f32(
    archive: &MxqPackArchive,
    name: &str,
) -> Result<Option<(Vec<f32>, Vec<u64>)>> {
    let Some(entry) = archive
        .manifest()
        .entries
        .iter()
        .find(|e| e.kind == EntryKind::HostTensor && (e.name == name || e.name.contains(name)))
    else {
        return Ok(None);
    };
    let raw = archive.read_entry(&entry.name)?;
    let dtype = entry.dtype.unwrap_or(HostTensorDtype::Fp32);
    let shape = entry.shape.clone();
    let vals = match dtype {
        HostTensorDtype::Fp32 => {
            let mut v = Vec::with_capacity(raw.len() / 4);
            for chunk in raw.as_chunks::<4>().0 {
                v.push(f32::from_le_bytes(*chunk));
            }
            v
        }
        HostTensorDtype::Fp16 => {
            let mut v = vec![0.0f32; raw.len() / 2];
            unpack_f16_to_f32_into(&raw, &mut v);
            v
        }
        HostTensorDtype::Bf16 => {
            let mut v = vec![0.0f32; raw.len() / 2];
            unpack_bf16_to_f32_into(&raw, &mut v);
            v
        }
        other => {
            return Err(ExtRuntimeError::Validation(format!(
                "unsupported host tensor dtype {other:?} for '{}'",
                entry.name
            )));
        }
    };
    Ok(Some((vals, shape)))
}

fn create_unique_sidecar_tmp(bytes: &[u8], tag: &str) -> Result<TempMxqGuard> {
    let dir = std::env::temp_dir();
    let pid = std::process::id();
    let safe_tag: String = tag
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .take(24)
        .collect();
    for _ in 0..32 {
        let uid = NEXT_SIDECAR_TMP_ID.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let mut hasher = RandomState::new().build_hasher();
        hasher.write_u32(pid);
        hasher.write_u64(uid);
        hasher.write_u128(nanos);
        let nonce = hasher.finish();
        let tmp_path = dir.join(format!("aries_mm_{safe_tag}_{pid}_{uid}_{nonce:016x}.mxq"));
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        match opts.open(&tmp_path) {
            Ok(mut file) => {
                // Arm guard immediately so even a partial write error removes the file.
                let guard = TempMxqGuard(tmp_path);
                file.write_all(bytes)?;
                file.flush()?;
                return Ok(guard);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    }
    Err(ExtRuntimeError::Io(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "failed to create unique sidecar temp file after 32 attempts",
    )))
}

fn load_subgraph_from_archive(
    rt: &AriesRuntime,
    archive: &MxqPackArchive,
    preferred_keyword: &str,
    mode: Option<CoreMode>,
) -> Result<(Arc<LoadedModel>, TempMxqGuard)> {
    let entry_name = archive
        .manifest()
        .entries
        .iter()
        .find(|e| {
            e.kind == EntryKind::MxqSubgraph
                && e.name.to_ascii_lowercase().contains(preferred_keyword)
        })
        .or_else(|| {
            archive
                .manifest()
                .entries
                .iter()
                .find(|e| e.kind == EntryKind::MxqSubgraph)
        })
        .map(|e| e.name.clone())
        .ok_or_else(|| ExtRuntimeError::Validation("missing MxqSubgraph entry".into()))?;

    let bytes = archive.read_mxq_subgraph(&entry_name)?;
    let guard = create_unique_sidecar_tmp(&bytes, preferred_keyword)?;
    let model = rt.load_mxq(&guard.0, mode)?;
    Ok((model, guard))
}

/// Generalized `--vision-pack <.mxqpack>` encoder supporting `Qwen3-VL-2B-Instruct` (and 4B/8B),
/// `Qwen2.5-VL`, and `Qwen2-VL`.
pub struct VisionPackEncoder {
    family: MultimodalPackFamily,
    model: Arc<LoadedModel>,
    _tmp_guard: TempMxqGuard,
    patch_size: usize,
    merge_size: usize,
    temporal_patch_size: usize,
    window_size: usize,
    vis_head_dim: usize,
    image_mean: [f32; 3],
    image_std: [f32; 3],
    default_max_pixels: usize,
    pos_embed: Option<(Vec<f32>, usize, usize)>, // (table, side, dim)
}

impl VisionPackEncoder {
    /// Open and load a vision `.mxqpack` sidecar onto `rt` (`LinuxDevice` or `MockDevice`).
    pub fn load<P: AsRef<Path>>(
        rt: &AriesRuntime,
        pack_path: P,
        mode: Option<CoreMode>,
    ) -> Result<Self> {
        let archive = MxqPackArchive::open(pack_path.as_ref())?;
        if archive.has_required_feature(crate::archive::FEATURE_HADAMARD_BLOCK_V1) {
            return Err(ExtRuntimeError::Validation(
                "VisionPackEncoder does not support hadamard_block_v1 rotated bundles".into(),
            ));
        }
        if archive.has_required_feature(crate::archive::FEATURE_A16_S8S8_V1) {
            return Err(ExtRuntimeError::Validation(
                "VisionPackEncoder does not support a16_s8s8_v1 bundles".into(),
            ));
        }
        if archive.has_required_feature(crate::archive::FEATURE_BATCHED_GEMM_V1) {
            return Err(ExtRuntimeError::Validation(
                "VisionPackEncoder does not support batched_gemm_v1 bundles".into(),
            ));
        }
        let family = detect_multimodal_pack_family(&archive).ok_or_else(|| {
            ExtRuntimeError::Validation(format!(
                "cannot identify vision family from {}",
                pack_path.as_ref().display()
            ))
        })?;
        if family == MultimodalPackFamily::Qwen3AsrAudio {
            return Err(ExtRuntimeError::Validation(
                "pack is an audio sidecar; pass --audio-pack instead of --vision-pack".into(),
            ));
        }

        let (model, tmp_guard) = load_subgraph_from_archive(rt, &archive, "vision", mode)?;
        let ext = archive.xylo_ext();
        let arch = ext.xylo_arch.as_ref();
        let rgb_hint = ext
            .xylo_io_hints
            .as_ref()
            .and_then(|h| h.rgb_normalize.as_ref());

        let (default_patch, default_mean, default_std, default_max_px) = match family {
            MultimodalPackFamily::Qwen3VlVision => (16usize, QWEN3_VL_MEAN, QWEN3_VL_STD, 262_144),
            MultimodalPackFamily::Qwen25VlVision => (14usize, CLIP_MEAN, CLIP_STD, 200_704),
            MultimodalPackFamily::Qwen2VlVision => (14usize, CLIP_MEAN, CLIP_STD, 50_176),
            MultimodalPackFamily::Qwen3AsrAudio => unreachable!(),
        };

        let patch_size = arch
            .and_then(|a| a.extra.get("patch_size"))
            .and_then(serde_json::Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(default_patch);
        let merge_size = arch
            .and_then(|a| a.extra.get("spatial_merge_size"))
            .and_then(serde_json::Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(2);
        let temporal_patch_size = arch
            .and_then(|a| a.extra.get("temporal_patch_size"))
            .and_then(serde_json::Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(2);
        let window_size = arch
            .and_then(|a| a.extra.get("window_size"))
            .and_then(serde_json::Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(112);
        let vis_head_dim =
            arch.and_then(|a| a.head_dim)
                .map(|v| v as usize)
                .unwrap_or(match family {
                    MultimodalPackFamily::Qwen3VlVision => 64,
                    _ => 80,
                });
        let default_max_pixels = arch
            .and_then(|a| a.extra.get("max_pixels"))
            .and_then(serde_json::Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(default_max_px);

        let image_mean = rgb_hint.map(|h| h.mean).unwrap_or(default_mean);
        let image_std = rgb_hint.map(|h| h.std).unwrap_or(default_std);

        let pos_embed = if let Some((table, shape)) = read_host_tensor_f32(&archive, "pos_embed")? {
            let (rows, dim) = if shape.len() == 2 {
                (shape[0] as usize, shape[1] as usize)
            } else {
                let d = arch
                    .and_then(|a| a.hidden_size)
                    .map(|v| v as usize)
                    .unwrap_or(1024);
                (table.len() / d.max(1), d)
            };
            let side = (rows as f64).sqrt().round() as usize;
            if side * side == rows && dim > 0 {
                Some((table, side, dim))
            } else {
                None
            }
        } else {
            None
        };

        Ok(Self {
            family,
            model,
            _tmp_guard: tmp_guard,
            patch_size,
            merge_size,
            temporal_patch_size,
            window_size,
            vis_head_dim,
            image_mean,
            image_std,
            default_max_pixels,
            pos_embed,
        })
    }

    pub fn family(&self) -> MultimodalPackFamily {
        self.family
    }

    pub fn model(&self) -> &Arc<LoadedModel> {
        &self.model
    }

    /// Load a `.ppm` or `.bmp` image from disk and encode it through the NPU vision sidecar.
    pub fn encode_image_file<P: AsRef<Path>>(
        &self,
        path: P,
        max_pixels_override: Option<usize>,
    ) -> Result<EncodedVisionOutput> {
        let img = RgbImage::from_file(path.as_ref())?;
        self.encode_image(&img, max_pixels_override)
    }

    /// Encode an in-memory `RgbImage` through the vision `.mxqpack` sidecar.
    pub fn encode_image(
        &self,
        img: &RgbImage,
        max_pixels_override: Option<usize>,
    ) -> Result<EncodedVisionOutput> {
        let start = Instant::now();
        let factor = self.patch_size * self.merge_size;
        let min_pixels = factor * factor * 4;
        let max_pixels = max_pixels_override
            .unwrap_or(self.default_max_pixels)
            .max(min_pixels);

        match self.family {
            MultimodalPackFamily::Qwen3VlVision => {
                let (th, tw) = smart_resize(img.height, img.width, factor, min_pixels, max_pixels)?;
                let grid_h = th / self.patch_size;
                let grid_w = tw / self.patch_size;
                let num_patches = grid_h * grid_w;
                let num_tokens = (grid_h / self.merge_size) * (grid_w / self.merge_size);

                let folded = fold_qwen3_vl_patches(
                    img,
                    grid_h,
                    grid_w,
                    self.patch_size,
                    self.merge_size,
                    self.temporal_patch_size,
                    self.image_mean,
                    self.image_std,
                );

                let res = if self.model.input_descs().len() >= 3 {
                    let pos_dim = self.model.input_descs()[1].logical_shape[2] as usize;
                    let pos_embed = if let Some((ref table, side, dim)) = self.pos_embed {
                        interpolate_vision_pos_embed(
                            table,
                            side,
                            dim,
                            grid_h,
                            grid_w,
                            self.merge_size,
                        )
                    } else {
                        vec![0.0f32; num_patches * pos_dim]
                    };
                    let pe_size = self.model.input_descs()[2].logical_shape[2] as usize;
                    let rope = build_vision_rotate_tensor(
                        grid_h,
                        grid_w,
                        self.merge_size,
                        self.vis_head_dim,
                        pe_size,
                    );
                    let regs = parse_dyn_reg_writes(
                        self.model.mode(),
                        self.model.rmi_entries(),
                        num_patches as u32,
                        0,
                    );
                    self.model.infer_multi_f32_with_regs(
                        &[&folded, &pos_embed, &rope],
                        None,
                        None,
                        &regs,
                        Some(num_tokens),
                    )?
                } else {
                    let in_desc = &self.model.input_descs()[0];
                    let inp_slice = if in_desc.has_dynamic_axis() {
                        &folded[..]
                    } else {
                        let need = in_desc.logical_elements();
                        &folded[..need.min(folded.len())]
                    };
                    self.model.infer_f32(inp_slice, None, None)?
                };

                let merged = res.outputs.first().cloned().unwrap_or_default();
                let deepstack = if res.outputs.len() >= 4 {
                    vec![
                        res.outputs[1].clone(),
                        res.outputs[2].clone(),
                        res.outputs[3].clone(),
                    ]
                } else {
                    Vec::new()
                };
                let hidden_size = merged.len().checked_div(num_tokens).unwrap_or(0);

                Ok(EncodedVisionOutput {
                    family: self.family,
                    grid_t: 1,
                    grid_h,
                    grid_w,
                    merge_size: self.merge_size,
                    num_tokens,
                    hidden_size,
                    merged_embeddings: merged,
                    deepstack,
                    mrope_section: vec![24, 20, 20],
                    mrope_interleaved: true,
                    vision_ms: start.elapsed().as_secs_f64() * 1000.0,
                })
            }
            MultimodalPackFamily::Qwen25VlVision => {
                let (th, tw) = smart_resize(img.height, img.width, factor, min_pixels, max_pixels)?;
                let grid_h = th / self.patch_size;
                let grid_w = tw / self.patch_size;
                let plan = Qwen25VlWindowPlan::build(
                    1,
                    grid_h,
                    grid_w,
                    self.patch_size,
                    self.merge_size,
                    self.window_size,
                )?;
                let folded = fold_qwen25_vl_patches(
                    img,
                    &plan,
                    self.temporal_patch_size,
                    self.image_mean,
                    self.image_std,
                );
                let num_tokens = plan.num_merged_tokens();

                let res = if self.model.input_descs().len() >= 2 {
                    let pe_size = self.model.input_descs()[1].logical_shape[2] as usize;
                    let rope = build_qwen25_vl_vision_rope(&plan, self.vis_head_dim, pe_size);
                    self.model.infer_multi_f32_with_regs(
                        &[&folded, &rope],
                        None,
                        None,
                        &[],
                        Some(num_tokens),
                    )?
                } else {
                    let in_desc = &self.model.input_descs()[0];
                    let inp_slice = if in_desc.has_dynamic_axis() {
                        &folded[..]
                    } else {
                        let need = in_desc.logical_elements();
                        &folded[..need.min(folded.len())]
                    };
                    self.model.infer_f32(inp_slice, None, None)?
                };

                let raw_merged = res.outputs.first().cloned().unwrap_or_default();
                let hidden_size = raw_merged.len().checked_div(num_tokens).unwrap_or(0);
                let merged = if hidden_size > 0 && raw_merged.len() >= num_tokens * hidden_size {
                    plan.unshuffle_merged(&raw_merged, hidden_size)?
                } else {
                    raw_merged
                };

                Ok(EncodedVisionOutput {
                    family: self.family,
                    grid_t: 1,
                    grid_h,
                    grid_w,
                    merge_size: self.merge_size,
                    num_tokens,
                    hidden_size,
                    merged_embeddings: merged,
                    deepstack: Vec::new(),
                    mrope_section: vec![16, 24, 24],
                    mrope_interleaved: false,
                    vision_ms: start.elapsed().as_secs_f64() * 1000.0,
                })
            }
            MultimodalPackFamily::Qwen2VlVision => {
                let in_shape = self.model.input_descs()[0].logical_shape;
                let pre = Qwen2VlPreprocessConfig::from_hf(None, in_shape)?;
                let packed = pre.pack_image(img);
                let res = self.model.infer_f32(&packed, None, None)?;
                let merged = res.outputs.first().cloned().unwrap_or_default();
                let num_tokens = pre.num_merged_tokens();
                let hidden_size = merged.len().checked_div(num_tokens).unwrap_or(0);
                Ok(EncodedVisionOutput {
                    family: self.family,
                    grid_t: 1,
                    grid_h: pre.grid_h,
                    grid_w: pre.grid_w,
                    merge_size: pre.merge_size,
                    num_tokens,
                    hidden_size,
                    merged_embeddings: merged,
                    deepstack: Vec::new(),
                    mrope_section: vec![16, 24, 24],
                    mrope_interleaved: false,
                    vision_ms: start.elapsed().as_secs_f64() * 1000.0,
                })
            }
            MultimodalPackFamily::Qwen3AsrAudio => Err(ExtRuntimeError::Validation(
                "audio pack cannot run VisionPackEncoder".into(),
            )),
        }
    }
}

/// Generalized `--audio-pack <.mxqpack>` encoder supporting `Qwen3-ASR` / Whisper-mel audio sidecars.
pub struct AudioPackEncoder {
    family: MultimodalPackFamily,
    model: Arc<LoadedModel>,
    _tmp_guard: TempMxqGuard,
    n_mels: usize,
    n_fft: usize,
    hop_length: usize,
    chunk_frames: usize,
    tokens_per_chunk: usize,
    hidden_size: usize,
}

impl AudioPackEncoder {
    pub fn load<P: AsRef<Path>>(
        rt: &AriesRuntime,
        pack_path: P,
        mode: Option<CoreMode>,
    ) -> Result<Self> {
        let archive = MxqPackArchive::open(pack_path.as_ref())?;
        if archive.has_required_feature(crate::archive::FEATURE_HADAMARD_BLOCK_V1) {
            return Err(ExtRuntimeError::Validation(
                "AudioPackEncoder does not support hadamard_block_v1 rotated bundles".into(),
            ));
        }
        if archive.has_required_feature(crate::archive::FEATURE_A16_S8S8_V1) {
            return Err(ExtRuntimeError::Validation(
                "AudioPackEncoder does not support a16_s8s8_v1 bundles".into(),
            ));
        }
        if archive.has_required_feature(crate::archive::FEATURE_BATCHED_GEMM_V1) {
            return Err(ExtRuntimeError::Validation(
                "AudioPackEncoder does not support batched_gemm_v1 bundles".into(),
            ));
        }
        let (model, tmp_guard) = load_subgraph_from_archive(rt, &archive, "audio", mode)?;
        let mel_hint = archive
            .xylo_ext()
            .xylo_io_hints
            .as_ref()
            .and_then(|h| h.audio_mel.as_ref());

        let in_shape = model
            .input_descs()
            .first()
            .map(|d| d.logical_shape)
            .unwrap_or([128, 100, 1]);
        let out_shape = model
            .output_descs()
            .first()
            .map(|d| d.logical_shape)
            .unwrap_or([1, 13, 2048]);

        let n_mels = mel_hint
            .map(|m| m.n_mels as usize)
            .unwrap_or(in_shape[0].max(1) as usize);
        let n_fft = mel_hint.map(|m| m.n_fft as usize).unwrap_or(400);
        let hop_length = mel_hint.map(|m| m.hop_length as usize).unwrap_or(160);
        let chunk_frames = in_shape[1].max(1) as usize;
        let tokens_per_chunk = (out_shape[0].max(1) * out_shape[1].max(1)) as usize;
        let hidden_size = out_shape[2].max(1) as usize;

        Ok(Self {
            family: MultimodalPackFamily::Qwen3AsrAudio,
            model,
            _tmp_guard: tmp_guard,
            n_mels,
            n_fft,
            hop_length,
            chunk_frames,
            tokens_per_chunk,
            hidden_size,
        })
    }

    pub fn family(&self) -> MultimodalPackFamily {
        self.family
    }

    pub fn model(&self) -> &Arc<LoadedModel> {
        &self.model
    }

    pub fn encode_audio_file<P: AsRef<Path>>(&self, path: P) -> Result<EncodedAudioOutput> {
        let wf = AudioWaveform::from_wav_file(path.as_ref())?;
        self.encode_waveform(&wf)
    }

    pub fn encode_waveform(&self, wf: &AudioWaveform) -> Result<EncodedAudioOutput> {
        let start = Instant::now();
        let (chunks, total_frames) = extract_whisper_log_mel_chunks_with_frames(
            &wf.samples,
            self.n_mels,
            self.n_fft,
            self.hop_length,
            self.chunk_frames,
        );
        let num_chunks = chunks.len();
        let mut all_embs =
            Vec::with_capacity(num_chunks * self.tokens_per_chunk * self.hidden_size);
        let mut total_tokens = 0usize;

        for (ci, chunk) in chunks.iter().enumerate() {
            let res = self.model.infer_f32(chunk, None, None)?;
            let raw_out = res.outputs.first().ok_or_else(|| {
                ExtRuntimeError::Validation("audio encoder produced no output tensor".into())
            })?;
            let keep_tokens = if ci + 1 == num_chunks {
                let tail_frames = total_frames - ci * self.chunk_frames;
                qwen3_asr_tail_tokens(tail_frames).clamp(1, self.tokens_per_chunk)
            } else {
                self.tokens_per_chunk
            };
            let take_elems = (keep_tokens * self.hidden_size).min(raw_out.len());
            all_embs.extend_from_slice(&raw_out[..take_elems]);
            total_tokens += take_elems / self.hidden_size.max(1);
        }

        Ok(EncodedAudioOutput {
            family: self.family,
            num_tokens: total_tokens,
            hidden_size: self.hidden_size,
            audio_duration_secs: wf.samples.len() as f64 / wf.sample_rate.max(1) as f64,
            num_chunks,
            embeddings: all_embs,
            audio_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

/// Token IDs, 3D M-RoPE coordinates, spliced `[seq_len, hidden_size]` embeddings, and optional
/// DeepStack residual streams produced by `splice_multimodal_prompt`.
#[derive(Debug, Clone)]
pub struct MultimodalPromptSplice {
    pub prompt_tokens: Vec<u32>,
    pub pos_t: Vec<u32>,
    pub pos_h: Vec<u32>,
    pub pos_w: Vec<u32>,
    pub next_pos: u32,
    pub embeddings: Vec<f32>,
    pub deepstack: Vec<Vec<f32>>,
    pub vision_spans: Vec<(usize, usize)>,
    pub audio_spans: Vec<(usize, usize)>,
}

impl MultimodalPromptSplice {
    /// Materialize the `[seq_len, pe_size]` 3D M-RoPE `rotateTensor` for prefill.
    pub fn build_mrope_tensor(
        &self,
        head_dim: usize,
        pe_size: usize,
        rope_theta: f64,
        mrope_section: &[usize],
        interleaved: bool,
    ) -> Vec<f32> {
        let cache = MRoPECache::new(head_dim, pe_size, rope_theta, mrope_section, interleaved);
        cache.build_sequence(&self.pos_t, &self.pos_h, &self.pos_w)
    }
}

/// Token IDs for vision/audio pad boundaries (defaulting to standard Qwen2.5-VL / Qwen3-VL /
/// Qwen3-ASR special token IDs).
#[derive(Debug, Clone, Copy)]
pub struct MultimodalSpecialTokens {
    pub vision_start_id: u32,
    pub vision_end_id: u32,
    pub image_pad_id: u32,
    pub audio_start_id: u32,
    pub audio_end_id: u32,
    pub audio_pad_id: u32,
}

impl Default for MultimodalSpecialTokens {
    fn default() -> Self {
        Self {
            vision_start_id: 151_652,
            vision_end_id: 151_653,
            image_pad_id: 151_655,
            audio_start_id: 151_669,
            audio_end_id: 151_670,
            audio_pad_id: 151_676,
        }
    }
}

/// Build multimodal prompt tokens, 3D M-RoPE `(pos_t, pos_h, pos_w)` coordinates, spliced text +
/// vision/audio embeddings, and optional DeepStack streams for any combination of vision and/or
/// audio sidecar outputs.
pub fn splice_multimodal_prompt<F>(
    prefix_ids: &[u32],
    suffix_ids: &[u32],
    vision: Option<&EncodedVisionOutput>,
    audio: Option<&EncodedAudioOutput>,
    hidden_size: usize,
    special: MultimodalSpecialTokens,
    lookup_text_embeds: F,
) -> Result<MultimodalPromptSplice>
where
    F: FnOnce(&[u32]) -> Result<Vec<f32>>,
{
    let mut prompt_tokens = Vec::new();
    let mut pos_t = Vec::new();
    let mut pos_h = Vec::new();
    let mut pos_w = Vec::new();
    let mut next_pos = 0u32;
    let mut vision_spans = Vec::new();
    let mut audio_spans = Vec::new();

    // If only vision is present, delegate grid placement directly to Qwen3VlMropePlan.
    if let Some(vis) = vision
        && audio.is_none()
    {
        let plan = Qwen3VlMropePlan::build(
            prefix_ids,
            &[(vis.grid_t, vis.grid_h, vis.grid_w)],
            vis.merge_size,
            suffix_ids,
            special.vision_start_id,
            special.vision_end_id,
            special.image_pad_id,
        );
        prompt_tokens = plan.prompt_tokens;
        pos_t = plan.pos_t;
        pos_h = plan.pos_h;
        pos_w = plan.pos_w;
        next_pos = plan.next_pos;
        vision_spans = plan.image_spans;
    } else {
        let push_1d = |ids: &[u32],
                       pt: &mut Vec<u32>,
                       ph: &mut Vec<u32>,
                       pw: &mut Vec<u32>,
                       toks: &mut Vec<u32>,
                       cur: &mut u32| {
            for &id in ids {
                toks.push(id);
                pt.push(*cur);
                ph.push(*cur);
                pw.push(*cur);
                *cur += 1;
            }
        };

        push_1d(
            prefix_ids,
            &mut pos_t,
            &mut pos_h,
            &mut pos_w,
            &mut prompt_tokens,
            &mut next_pos,
        );

        if let Some(vis) = vision {
            push_1d(
                &[special.vision_start_id],
                &mut pos_t,
                &mut pos_h,
                &mut pos_w,
                &mut prompt_tokens,
                &mut next_pos,
            );
            let span_start = prompt_tokens.len();
            let ms = vis.merge_size.max(1);
            let gt_m = vis.grid_t.max(1);
            let gh_m = vis.grid_h / ms;
            let gw_m = vis.grid_w / ms;
            let base_p = next_pos;
            for bt in 0..gt_m {
                for bh in 0..gh_m {
                    for bw in 0..gw_m {
                        prompt_tokens.push(special.image_pad_id);
                        pos_t.push(base_p + bt as u32);
                        pos_h.push(base_p + bh as u32);
                        pos_w.push(base_p + bw as u32);
                    }
                }
            }
            vision_spans.push((span_start, gt_m * gh_m * gw_m));
            next_pos = base_p + (gt_m.max(gh_m).max(gw_m) as u32);
            push_1d(
                &[special.vision_end_id],
                &mut pos_t,
                &mut pos_h,
                &mut pos_w,
                &mut prompt_tokens,
                &mut next_pos,
            );
        }

        if let Some(aud) = audio {
            push_1d(
                &[special.audio_start_id],
                &mut pos_t,
                &mut pos_h,
                &mut pos_w,
                &mut prompt_tokens,
                &mut next_pos,
            );
            let span_start = prompt_tokens.len();
            for _ in 0..aud.num_tokens {
                prompt_tokens.push(special.audio_pad_id);
                pos_t.push(next_pos);
                pos_h.push(next_pos);
                pos_w.push(next_pos);
                next_pos += 1;
            }
            audio_spans.push((span_start, aud.num_tokens));
            push_1d(
                &[special.audio_end_id],
                &mut pos_t,
                &mut pos_h,
                &mut pos_w,
                &mut prompt_tokens,
                &mut next_pos,
            );
        }

        push_1d(
            suffix_ids,
            &mut pos_t,
            &mut pos_h,
            &mut pos_w,
            &mut prompt_tokens,
            &mut next_pos,
        );
    }

    let seq_total = prompt_tokens.len();
    let mut embeddings = lookup_text_embeds(&prompt_tokens)?;
    if embeddings.len() != seq_total * hidden_size {
        return Err(ExtRuntimeError::Validation(format!(
            "text embedding lookup returned {} floats, expected {}",
            embeddings.len(),
            seq_total * hidden_size
        )));
    }

    let mut deepstack = if vision.is_some_and(|v| !v.deepstack.is_empty()) {
        let count = vision.unwrap().deepstack.len();
        vec![vec![0.0f32; seq_total * hidden_size]; count]
    } else {
        Vec::new()
    };

    if let (Some(vis), Some(&(span_start, span_len))) = (vision, vision_spans.first()) {
        if vis.hidden_size != hidden_size {
            return Err(ExtRuntimeError::Validation(format!(
                "vision pack hidden_size {} != LLM hidden_size {hidden_size}",
                vis.hidden_size
            )));
        }
        let off = span_start * hidden_size;
        let len = (span_len * hidden_size).min(vis.merged_embeddings.len());
        embeddings[off..off + len].copy_from_slice(&vis.merged_embeddings[..len]);
        for (l, ds_src) in vis.deepstack.iter().enumerate() {
            let ds_len = len.min(ds_src.len());
            deepstack[l][off..off + ds_len].copy_from_slice(&ds_src[..ds_len]);
        }
    }

    if let (Some(aud), Some(&(span_start, span_len))) = (audio, audio_spans.first()) {
        if aud.hidden_size != hidden_size {
            return Err(ExtRuntimeError::Validation(format!(
                "audio pack hidden_size {} != LLM hidden_size {hidden_size}",
                aud.hidden_size
            )));
        }
        let off = span_start * hidden_size;
        let len = (span_len * hidden_size).min(aud.embeddings.len());
        embeddings[off..off + len].copy_from_slice(&aud.embeddings[..len]);
    }

    Ok(MultimodalPromptSplice {
        prompt_tokens,
        pos_t,
        pos_h,
        pos_w,
        next_pos,
        embeddings,
        deepstack,
        vision_spans,
        audio_spans,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sidecar_temp_file_is_unique_private_and_cleaned_on_drop() {
        let g1 = create_unique_sidecar_tmp(b"mxq-payload-1", "vision").expect("tmp 1");
        let g2 = create_unique_sidecar_tmp(b"mxq-payload-2", "vision").expect("tmp 2");
        let p1 = g1.0.clone();
        let p2 = g2.0.clone();
        assert_ne!(p1, p2, "sidecar temp paths must be unique");
        assert!(p1.exists() && p2.exists());
        assert_eq!(std::fs::read(&p1).unwrap(), b"mxq-payload-1");
        drop(g1);
        drop(g2);
        assert!(
            !p1.exists() && !p2.exists(),
            "temp files must be removed on drop"
        );
    }

    #[test]
    fn family_token_parser_avoids_loose_substring_matches() {
        assert_eq!(
            family_from_model_name_tokens("Qwen3-VL-2B-Instruct"),
            Some(MultimodalPackFamily::Qwen3VlVision)
        );
        assert_eq!(
            family_from_model_name_tokens("Qwen2.5-VL-3B-Instruct"),
            Some(MultimodalPackFamily::Qwen25VlVision)
        );
        assert_eq!(
            family_from_model_name_tokens("Qwen3-ASR-1.7B"),
            Some(MultimodalPackFamily::Qwen3AsrAudio)
        );
        // Unrelated words containing substrings must not accidentally route.
        assert_eq!(family_from_model_name_tokens("mywhisperer-v1"), None);
        assert_eq!(family_from_model_name_tokens("notqwen3-vltest"), None);
        assert_eq!(
            MultimodalPackFamily::parse_tag("qwen3_vl"),
            Some(MultimodalPackFamily::Qwen3VlVision)
        );
    }
}
