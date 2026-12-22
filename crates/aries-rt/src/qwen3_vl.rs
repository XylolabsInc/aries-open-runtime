// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust dynamic-resolution Qwen3-VL (`2B / 4B / 8B`) Vision-Language runner for ARIES.
//!
//! Executes the 3-input / 4-output dynamic vision encoder (`*_vision-W4V8.mxq`: folded patches,
//! bilinearly interpolated `pos_embed`, 2D `rotateTensor` -> `merger + 3 DeepStack tensors`)
//! and the 5-input / 1-output text decoder (`*_text-W4V8.mxq`: spliced `inputs_embeds`,
//! 3 split DeepStack residual streams, interleaved 3-D M-RoPE `rotateTensor` -> logits)
//! natively on MLA100 NPU silicon across single-bank (`2B / 4B`) and multi-bank (`8B`) DDR.

use crate::engine::{AriesRuntime, LoadedModel};
use crate::error::{Result, RuntimeError};
use crate::llm::{
    DynRegPlan, GenerationParams, KV_CLEAR_CHUNK_BYTES, KvRegion, LlmGenerationResult,
    LlmStepTrace, parse_dyn_reg_writes, sample_next_token,
};
use crate::memory::PinnedHostBuffer;
use crate::safetensors::SafeTensorsReader;
use crate::simd_ops::weighted_blend4_into;
use crate::tokenizer::SimpleTokenizer;
use crate::vlm::{RgbImage, VlmGenerationResult};
use aries_ioctl::{AriesDevice, DmaDirection};
use aries_mxq::{CoreMode, HfAriesConfig, HfPreprocessorConfig, HfVisionConfig, MxqPackage};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

fn invalid(msg: impl Into<String>) -> RuntimeError {
    RuntimeError::InvalidConfig(msg.into())
}

/// Output of one NPU Qwen3-VL vision encoding pass for a single image `(1, grid_h, grid_w)`.
#[derive(Debug, Clone)]
pub struct Qwen3VlImageFeatures {
    pub grid_t: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    /// Merged vision embeddings `[num_tokens, text_hidden]`.
    pub merged: Vec<f32>,
    /// Three DeepStack intermediate visual embeddings, each `[num_tokens, text_hidden]`.
    pub deepstack: Vec<Vec<f32>>,
}

impl Qwen3VlImageFeatures {
    pub fn num_tokens(&self, merge_size: usize) -> usize {
        self.grid_t * (self.grid_h / merge_size) * (self.grid_w / merge_size)
    }
}

/// Compute dynamic `(target_h, target_w)` multiples of `patch_size * merge_size` preserving aspect
/// ratio within `[min_pixels, max_pixels]` (matching Qwen3-VL `smart_resize`).
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize)> {
    if height == 0 || width == 0 || factor == 0 {
        return Err(invalid("zero image dimension or resize factor"));
    }
    let mut h_bar = ((height as f64 / factor as f64).round() as usize).max(1) * factor;
    let mut w_bar = ((width as f64 / factor as f64).round() as usize).max(1) * factor;
    if h_bar * w_bar > max_pixels {
        let beta = ((height * width) as f64 / max_pixels as f64).sqrt();
        h_bar = ((height as f64 / beta / factor as f64).floor() as usize).max(1) * factor;
        w_bar = ((width as f64 / beta / factor as f64).floor() as usize).max(1) * factor;
    } else if h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f64 / (height * width) as f64).sqrt();
        h_bar = ((height as f64 * beta / factor as f64).ceil() as usize).max(1) * factor;
        w_bar = ((width as f64 * beta / factor as f64).ceil() as usize).max(1) * factor;
    }
    Ok((h_bar, w_bar))
}

/// Build Qwen3-VL folded pixel patches `[T, C * pt * ph * pw]` in 2x2 spatial-merge traversal order.
#[allow(clippy::too_many_arguments)]
pub fn fold_qwen3_vl_patches(
    img: &RgbImage,
    grid_h: usize,
    grid_w: usize,
    patch_size: usize,
    merge_size: usize,
    temporal_patch_size: usize,
    mean: [f32; 3],
    std_dev: [f32; 3],
) -> Vec<f32> {
    let target_h = grid_h * patch_size;
    let target_w = grid_w * patch_size;
    let resized = img.resize_bilinear(target_w, target_h);
    let gh2 = grid_h / merge_size;
    let gw2 = grid_w / merge_size;
    let patch_dim = 3 * temporal_patch_size * patch_size * patch_size;
    let num_patches = grid_h * grid_w;
    let mut out = vec![0.0f32; num_patches * patch_dim];

    // Token order: (bh, bw, sh, sw), feature layout per patch: [C, T, ph, pw].
    let mut tok = 0usize;
    for bh in 0..gh2 {
        for bw in 0..gw2 {
            for sh in 0..merge_size {
                for sw in 0..merge_size {
                    let base = tok * patch_dim;
                    for c in 0..3 {
                        for t in 0..temporal_patch_size {
                            for py in 0..patch_size {
                                let y = (bh * merge_size + sh) * patch_size + py;
                                for px in 0..patch_size {
                                    let x = (bw * merge_size + sw) * patch_size + px;
                                    let norm = (resized.data[(y * target_w + x) * 3 + c] as f32
                                        / 255.0
                                        - mean[c])
                                        / std_dev[c];
                                    let idx = base
                                        + (((c * temporal_patch_size + t) * patch_size + py)
                                            * patch_size
                                            + px);
                                    out[idx] = norm;
                                }
                            }
                        }
                    }
                    tok += 1;
                }
            }
        }
    }
    out
}

/// Bilinearly interpolate Qwen3-VL's learned square `pos_embed` table `[side * side, dim]`
/// onto `(grid_h, grid_w)` in 2x2 merge traversal order, producing `[grid_h * grid_w, dim]`.
pub fn interpolate_vision_pos_embed(
    table: &[f32],
    side: usize,
    dim: usize,
    grid_h: usize,
    grid_w: usize,
    merge_size: usize,
) -> Vec<f32> {
    let mut grid = vec![0.0f32; grid_h * grid_w * dim];
    let h_denom = (grid_h.saturating_sub(1)).max(1) as f32;
    let w_denom = (grid_w.saturating_sub(1)).max(1) as f32;
    let max_idx = (side.saturating_sub(1)) as f32;

    for y in 0..grid_h {
        let fy_full = if grid_h > 1 {
            (y as f32) * max_idx / h_denom
        } else {
            0.0
        };
        let y0 = (fy_full.floor() as usize).min(side - 1);
        let y1 = (y0 + 1).min(side - 1);
        let dy = fy_full - y0 as f32;

        for x in 0..grid_w {
            let fx_full = if grid_w > 1 {
                (x as f32) * max_idx / w_denom
            } else {
                0.0
            };
            let x0 = (fx_full.floor() as usize).min(side - 1);
            let x1 = (x0 + 1).min(side - 1);
            let dx = fx_full - x0 as f32;

            let w00 = (1.0 - dy) * (1.0 - dx);
            let w01 = (1.0 - dy) * dx;
            let w10 = dy * (1.0 - dx);
            let w11 = dy * dx;

            let p00 = (y0 * side + x0) * dim;
            let p01 = (y0 * side + x1) * dim;
            let p10 = (y1 * side + x0) * dim;
            let p11 = (y1 * side + x1) * dim;
            let dst = (y * grid_w + x) * dim;
            weighted_blend4_into(
                &mut grid[dst..dst + dim],
                &table[p00..p00 + dim],
                &table[p01..p01 + dim],
                &table[p10..p10 + dim],
                &table[p11..p11 + dim],
                w00,
                w01,
                w10,
                w11,
            );
        }
    }

    // Reorder into 2x2 merge traversal order: (bh, bw, sh, sw)
    let gh2 = grid_h / merge_size;
    let gw2 = grid_w / merge_size;
    let mut out = vec![0.0f32; grid_h * grid_w * dim];
    let mut tok = 0usize;
    for bh in 0..gh2 {
        for bw in 0..gw2 {
            for sh in 0..merge_size {
                for sw in 0..merge_size {
                    let y = bh * merge_size + sh;
                    let x = bw * merge_size + sw;
                    let src = (y * grid_w + x) * dim;
                    let dst = tok * dim;
                    out[dst..dst + dim].copy_from_slice(&grid[src..src + dim]);
                    tok += 1;
                }
            }
        }
    }
    out
}

/// Build ARIES `rotateTensor` 2D vision RoPE `[grid_h * grid_w, pe_size]` (head_dim = vision_hidden / num_heads).
pub fn build_vision_rotate_tensor(
    grid_h: usize,
    grid_w: usize,
    merge_size: usize,
    head_dim: usize,
    pe_size: usize,
) -> Vec<f32> {
    let half_dim = head_dim / 2;
    let freq_dim = half_dim / 2; // per-axis frequencies (h and w)
    let theta = 10_000.0f32;
    let inv_freq: Vec<f32> = (0..freq_dim)
        .map(|i| 1.0 / theta.powf((2 * i) as f32 / half_dim as f32))
        .collect();

    let gh2 = grid_h / merge_size;
    let gw2 = grid_w / merge_size;
    let tgt_half = pe_size / 2;
    let mut out = vec![0.0f32; grid_h * grid_w * pe_size];
    let mut tok = 0usize;
    for bh in 0..gh2 {
        for bw in 0..gw2 {
            for sh in 0..merge_size {
                for sw in 0..merge_size {
                    let h = (bh * merge_size + sh) as f32;
                    let w = (bw * merge_size + sw) as f32;
                    let row = &mut out[tok * pe_size..(tok + 1) * pe_size];
                    // emb = cat(h_freqs, w_freqs, h_freqs, w_freqs) => half_dim = 2 * freq_dim
                    for fi in 0..half_dim {
                        let angle = if fi < freq_dim {
                            h * inv_freq[fi]
                        } else {
                            w * inv_freq[fi - freq_dim]
                        };
                        let c = angle.cos();
                        let s = angle.sin();
                        row[2 * fi] = c;
                        row[2 * fi + 1] = -s;
                        row[tgt_half + 2 * fi] = s;
                        row[tgt_half + 2 * fi + 1] = c;
                    }
                    tok += 1;
                }
            }
        }
    }
    out
}

/// Precomputed 3D M-RoPE inverse-frequency and axis table avoiding per-token `powf` and heap
/// allocation during autoregressive VLM decode.
#[derive(Debug, Clone)]
pub struct MRoPECache {
    half_dim: usize,
    pe_size: usize,
    freq_dim: Vec<usize>,
    inv_freq: Vec<f64>,
}

impl MRoPECache {
    pub fn new(
        head_dim: usize,
        pe_size: usize,
        rope_theta: f64,
        mrope_section: &[usize],
        interleaved: bool,
    ) -> Self {
        let half_dim = head_dim / 2;
        let mut freq_dim = vec![0usize; half_dim];
        if mrope_section.len() >= 3 {
            if interleaved {
                for (dim_idx, offset) in [(1usize, 1usize), (2usize, 2usize)] {
                    let limit = (mrope_section[dim_idx] * 3).min(half_dim);
                    let mut idx = offset;
                    while idx < limit {
                        freq_dim[idx] = dim_idx;
                        idx += 3;
                    }
                }
            } else {
                let t_end = mrope_section[0].min(half_dim);
                let h_end = (t_end + mrope_section[1]).min(half_dim);
                for slot in &mut freq_dim[t_end..h_end] {
                    *slot = 1;
                }
                for slot in &mut freq_dim[h_end..half_dim] {
                    *slot = 2;
                }
            }
        }
        let inv_freq: Vec<f64> = (0..half_dim)
            .map(|i| 1.0 / rope_theta.powf((2 * i) as f64 / head_dim.max(1) as f64))
            .collect();
        Self {
            half_dim,
            pe_size,
            freq_dim,
            inv_freq,
        }
    }

    pub fn pe_size(&self) -> usize {
        self.pe_size
    }

    /// Fill one `[pe_size]` `rotateTensor` row for `(t, h, w)` into `row` with zero heap allocation.
    #[inline]
    pub fn fill_step_into(&self, pos_t: u32, pos_h: u32, pos_w: u32, row: &mut [f32]) {
        let tgt_half = self.pe_size / 2;
        row[..self.pe_size].fill(0.0);
        let coords = [pos_t as f64, pos_h as f64, pos_w as f64];
        for fi in 0..self.half_dim {
            let angle = coords[self.freq_dim[fi]] * self.inv_freq[fi];
            let (s, c) = angle.sin_cos();
            let cf = c as f32;
            let sf = s as f32;
            row[2 * fi] = cf;
            row[2 * fi + 1] = -sf;
            row[tgt_half + 2 * fi] = sf;
            row[tgt_half + 2 * fi + 1] = cf;
        }
    }

    /// Build `[seq_len, pe_size]` `rotateTensor` across an entire multimodal prefill sequence.
    pub fn build_sequence(&self, pos_t: &[u32], pos_h: &[u32], pos_w: &[u32]) -> Vec<f32> {
        let seq_len = pos_t.len();
        let mut out = vec![0.0f32; seq_len * self.pe_size];
        for t in 0..seq_len {
            self.fill_step_into(
                pos_t[t],
                pos_h[t],
                pos_w[t],
                &mut out[t * self.pe_size..(t + 1) * self.pe_size],
            );
        }
        out
    }
}

/// Reusable 3D M-RoPE token & coordinate placement plan for Qwen3-VL / Qwen2.5-VL prompts
/// containing one or more `(grid_t, grid_h, grid_w)` visual grids.
#[derive(Debug, Clone)]
pub struct Qwen3VlMropePlan {
    pub prompt_tokens: Vec<u32>,
    pub pos_t: Vec<u32>,
    pub pos_h: Vec<u32>,
    pub pos_w: Vec<u32>,
    pub image_spans: Vec<(usize, usize)>,
    pub next_pos: u32,
}

impl Qwen3VlMropePlan {
    /// Place `prefix_ids`, each image's `<|vision_start|><|image_pad|>...<|vision_end|>` block
    /// with 3D `(t, h, w)` coordinates, and `suffix_ids`.
    pub fn build(
        prefix_ids: &[u32],
        image_grids: &[(usize, usize, usize)],
        merge_size: usize,
        suffix_ids: &[u32],
        vision_start_token_id: u32,
        vision_end_token_id: u32,
        image_token_id: u32,
    ) -> Self {
        let mut prompt_tokens = Vec::new();
        let mut pos_t = Vec::new();
        let mut pos_h = Vec::new();
        let mut pos_w = Vec::new();
        let mut next_pos = 0u32;

        let push_text = |ids: &[u32],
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

        push_text(
            prefix_ids,
            &mut pos_t,
            &mut pos_h,
            &mut pos_w,
            &mut prompt_tokens,
            &mut next_pos,
        );

        let mut image_spans = Vec::with_capacity(image_grids.len());
        let ms = merge_size.max(1);
        for &(gt, gh, gw) in image_grids {
            push_text(
                &[vision_start_token_id],
                &mut pos_t,
                &mut pos_h,
                &mut pos_w,
                &mut prompt_tokens,
                &mut next_pos,
            );
            let span_start = prompt_tokens.len();
            let gt_m = gt.max(1);
            let gh_m = gh / ms;
            let gw_m = gw / ms;
            let base_p = next_pos;
            for bt in 0..gt_m {
                for bh in 0..gh_m {
                    for bw in 0..gw_m {
                        prompt_tokens.push(image_token_id);
                        pos_t.push(base_p + bt as u32);
                        pos_h.push(base_p + bh as u32);
                        pos_w.push(base_p + bw as u32);
                    }
                }
            }
            let span_len = gt_m * gh_m * gw_m;
            image_spans.push((span_start, span_len));
            next_pos = base_p + (gt_m.max(gh_m).max(gw_m) as u32);
            push_text(
                &[vision_end_token_id],
                &mut pos_t,
                &mut pos_h,
                &mut pos_w,
                &mut prompt_tokens,
                &mut next_pos,
            );
        }

        push_text(
            suffix_ids,
            &mut pos_t,
            &mut pos_h,
            &mut pos_w,
            &mut prompt_tokens,
            &mut next_pos,
        );

        Self {
            prompt_tokens,
            pos_t,
            pos_h,
            pos_w,
            image_spans,
            next_pos,
        }
    }
}

/// Build ARIES `rotateTensor` interleaved 3-D M-RoPE `[seq_len, pe_size]` for Qwen3-VL text decoder.
pub fn build_text_mrope_rotate_tensor(
    pos_t: &[u32],
    pos_h: &[u32],
    pos_w: &[u32],
    head_dim: usize,
    pe_size: usize,
    rope_theta: f64,
    mrope_section: &[usize],
) -> Vec<f32> {
    let cache = MRoPECache::new(head_dim, pe_size, rope_theta, mrope_section, true);
    cache.build_sequence(pos_t, pos_h, pos_w)
}

/// Dynamic-resolution, multi-image Qwen3-VL runner (`2B / 4B / 8B`) on ARIES NPU silicon.
pub struct Qwen3VlRunner {
    device: Arc<dyn AriesDevice>,
    vision_model: Arc<LoadedModel>,
    text_model: Arc<LoadedModel>,
    embeddings: SafeTensorsReader,
    embedding_name: String,
    pos_embed_table: Vec<f32>,
    pos_embed_side: usize,
    pos_embed_dim: usize,
    tokenizer: SimpleTokenizer,
    eos_ids: Vec<u32>,
    /// Keep decoding past end-of-sequence ids until `max_new_tokens` (fixed-length benchmarks).
    ignore_eos: bool,
    vision_cfg: HfVisionConfig,
    text_cfg: HfAriesConfig,
    image_mean: [f32; 3],
    image_std: [f32; 3],
    vision_start_token_id: u32,
    vision_end_token_id: u32,
    image_token_id: u32,
    vision_input_slots: [usize; 3],  // [folded, pos, rope]
    vision_output_order: [usize; 4], // [merger, ds0, ds1, ds2]
    kv_regions: Vec<KvRegion>,
    max_seq_len: usize,
    seen_tokens: usize,
    cache_dirty: bool,
}

impl Qwen3VlRunner {
    pub fn load<P: AsRef<Path>>(
        runtime: &AriesRuntime,
        bundle_dir: P,
        mode_override: Option<CoreMode>,
    ) -> Result<Self> {
        let package = MxqPackage::open(bundle_dir.as_ref())?;
        let top_cfg = package
            .config
            .clone()
            .ok_or_else(|| invalid("missing config.json"))?;
        let vision_cfg = top_cfg
            .vision_config
            .clone()
            .ok_or_else(|| invalid("missing vision_config in config.json"))?;
        let text_cfg = top_cfg.effective_text_config();
        let vision_path = package
            .vision_mxq_path
            .clone()
            .ok_or_else(|| invalid("missing vision_config.mxq_path"))?;

        let pre_cfg = match &package.preprocessor_config {
            Some(path) => Some(serde_json::from_slice::<HfPreprocessorConfig>(
                &std::fs::read(path)?,
            )?),
            None => None,
        };
        let image_mean = pre_cfg
            .as_ref()
            .and_then(|p| p.image_mean)
            .unwrap_or([0.5, 0.5, 0.5]);
        let image_std = pre_cfg
            .as_ref()
            .and_then(|p| p.image_std)
            .unwrap_or([0.5, 0.5, 0.5]);

        let embeddings = SafeTensorsReader::open(
            package
                .embedding_safetensors
                .as_ref()
                .ok_or_else(|| invalid("missing model.safetensors"))?,
        )?;
        let embedding_name = embeddings
            .find_embedding_tensor()
            .ok_or_else(|| invalid("missing embed_tokens tensor in model.safetensors"))?
            .to_owned();
        let pos_meta = embeddings
            .tensor_meta("model.visual.pos_embed.weight")
            .ok_or_else(|| invalid("missing model.visual.pos_embed.weight in model.safetensors"))?
            .clone();
        if pos_meta.shape.len() != 2 {
            return Err(invalid("expected 2D model.visual.pos_embed.weight"));
        }
        let pos_embed_side = (pos_meta.shape[0] as f64).sqrt().round() as usize;
        if pos_embed_side * pos_embed_side != pos_meta.shape[0] {
            return Err(invalid("non-square model.visual.pos_embed.weight"));
        }
        let pos_embed_dim = pos_meta.shape[1];
        let pos_embed_table = embeddings.read_all_f32("model.visual.pos_embed.weight")?;

        let tokenizer = if let Some(ref tj) = package.tokenizer_json {
            SimpleTokenizer::from_hf_json(tj)?
        } else if let (Some(vj), Some(mt)) = (&package.vocab_json, &package.merges_txt) {
            SimpleTokenizer::from_vocab_and_merges(
                vj,
                mt,
                package.tokenizer_config_json.as_deref(),
            )?
        } else {
            return Err(invalid("missing tokenizer files"));
        };

        let mut eos_ids = Vec::new();
        if let Some(ref gen_path) = package.generation_config {
            let v: serde_json::Value = serde_json::from_slice(&std::fs::read(gen_path)?)?;
            match v.get("eos_token_id") {
                Some(serde_json::Value::Number(n)) => {
                    if let Some(id) = n.as_u64().and_then(|x| u32::try_from(x).ok()) {
                        eos_ids.push(id);
                    }
                }
                Some(serde_json::Value::Array(arr)) => {
                    for item in arr {
                        if let Some(id) = item.as_u64().and_then(|x| u32::try_from(x).ok())
                            && !eos_ids.contains(&id)
                        {
                            eos_ids.push(id);
                        }
                    }
                }
                _ => {}
            }
        }
        for id in text_cfg.eos_token_ids() {
            if !eos_ids.contains(&id) {
                eos_ids.push(id);
            }
        }

        let vision_mode = mode_override.or_else(|| {
            vision_cfg
                .core_mode
                .as_deref()
                .and_then(CoreMode::from_str_name)
        });
        let text_mode = mode_override.or_else(|| {
            text_cfg
                .core_mode
                .as_deref()
                .and_then(CoreMode::from_str_name)
        });

        let vision_model = runtime.load_mxq(&vision_path, vision_mode)?;
        if vision_model.input_descs().len() != 3 || vision_model.output_descs().len() != 4 {
            return Err(invalid(format!(
                "expected Qwen3-VL 3-input/4-output dynamic vision MXQ, got {}/{}",
                vision_model.input_descs().len(),
                vision_model.output_descs().len()
            )));
        }

        // Resolve vision input slots by channel width: folded=1536, pos=pos_embed_dim, rope=pe_size
        let patch_size = vision_cfg.patch_size.unwrap_or(16);
        let temporal = vision_cfg.temporal_patch_size.unwrap_or(2);
        let folded_ch = 3 * temporal * patch_size * patch_size;
        let mut slot_folded = None;
        let mut slot_pos = None;
        let mut slot_rope = None;
        for (i, d) in vision_model.input_descs().iter().enumerate() {
            let c = d.logical_shape[2] as usize;
            if c == folded_ch && slot_folded.is_none() {
                slot_folded = Some(i);
            } else if c == pos_embed_dim && slot_pos.is_none() {
                slot_pos = Some(i);
            } else if slot_rope.is_none() {
                slot_rope = Some(i);
            }
        }
        let vision_input_slots = [
            slot_folded.ok_or_else(|| invalid("missing folded pixel input in Qwen3-VL vision"))?,
            slot_pos.ok_or_else(|| invalid("missing pos_embed input in Qwen3-VL vision"))?,
            slot_rope.ok_or_else(|| invalid("missing rope input in Qwen3-VL vision"))?,
        ];

        let vision_output_order = match vision_cfg.vision_output_order.as_deref() {
            Some([m, d0, d1, d2]) => [*m, *d0, *d1, *d2],
            _ => [3, 0, 1, 2],
        };

        let (text_model, kv_regions) =
            runtime.load_checked(&package.mxq_path, text_mode, |archive, mode| {
                let bundle = archive
                    .bundles
                    .first()
                    .ok_or_else(|| invalid("empty text MXQ"))?;
                let mut regs = Vec::with_capacity(bundle.kv_cache_buffers.len());
                for c in &bundle.kv_cache_buffers {
                    let addr = c
                        .addr_for_mode(mode)
                        .ok_or_else(|| invalid(format!("missing @CAD location for {mode}")))?;
                    regs.push(KvRegion {
                        addr,
                        byte_size: c.byte_size,
                    });
                }
                Ok(regs)
            })?;
        if text_model.input_descs().len() != 5 || text_model.output_descs().is_empty() {
            return Err(invalid(format!(
                "expected Qwen3-VL 5-input text MXQ, got {} inputs",
                text_model.input_descs().len()
            )));
        }
        let kv_regions: Vec<KvRegion> = kv_regions
            .into_iter()
            .map(|r| KvRegion {
                addr: text_model.translate_addr(r.addr),
                byte_size: r.byte_size,
            })
            .collect();

        let max_seq_len = text_cfg.max_position_embeddings.unwrap_or(16_384);
        let mut runner = Self {
            device: runtime.device().clone(),
            vision_model,
            text_model,
            embeddings,
            embedding_name,
            pos_embed_table,
            pos_embed_side,
            pos_embed_dim,
            tokenizer,
            eos_ids,
            ignore_eos: false,
            vision_cfg,
            text_cfg,
            image_mean,
            image_std,
            vision_start_token_id: top_cfg.vision_start_token_id.unwrap_or(151_652),
            vision_end_token_id: top_cfg.vision_end_token_id.unwrap_or(151_653),
            image_token_id: top_cfg.image_token_id.unwrap_or(151_655),
            vision_input_slots,
            vision_output_order,
            kv_regions,
            max_seq_len,
            seen_tokens: 0,
            cache_dirty: true,
        };
        runner.reset_cache()?;
        Ok(runner)
    }

    pub fn text_model(&self) -> &Arc<LoadedModel> {
        &self.text_model
    }

    pub fn vision_model(&self) -> &Arc<LoadedModel> {
        &self.vision_model
    }

    pub fn reset_cache(&mut self) -> Result<()> {
        self.text_model
            .check_device_fault("clearing the KV cache")?;
        let zeros = PinnedHostBuffer::new(
            self.device.clone(),
            KV_CLEAR_CHUNK_BYTES,
            DmaDirection::ToDevice,
        )?;
        for reg in &self.kv_regions {
            reg.clear(&self.text_model, &zeros)?;
        }
        self.seen_tokens = 0;
        self.cache_dirty = false;
        Ok(())
    }

    /// Encode one dynamic-resolution RGB image on the NPU vision encoder (`[T, 1536/1024/128]` ->
    /// `merger + 3 DeepStack` outputs of shape `[T/4, text_hidden]`).
    pub fn encode_image(
        &self,
        img: &RgbImage,
        max_pixels: usize,
    ) -> Result<(Qwen3VlImageFeatures, f64)> {
        self.vision_model
            .check_device_fault("encoding a Qwen3-VL image")?;
        let start = Instant::now();
        let patch_size = self.vision_cfg.patch_size.unwrap_or(16);
        let merge_size = self.vision_cfg.spatial_merge_size.unwrap_or(2);
        let temporal = self.vision_cfg.temporal_patch_size.unwrap_or(2);
        let factor = patch_size * merge_size;
        let (h_px, w_px) = smart_resize(img.height, img.width, factor, 65_536, max_pixels)?;
        let grid_h = h_px / patch_size;
        let grid_w = w_px / patch_size;
        let num_patches = grid_h * grid_w;
        let num_merged = (grid_h / merge_size) * (grid_w / merge_size);

        let folded = fold_qwen3_vl_patches(
            img,
            grid_h,
            grid_w,
            patch_size,
            merge_size,
            temporal,
            self.image_mean,
            self.image_std,
        );
        let pos_embed = interpolate_vision_pos_embed(
            &self.pos_embed_table,
            self.pos_embed_side,
            self.pos_embed_dim,
            grid_h,
            grid_w,
            merge_size,
        );
        let vis_heads = self.vision_cfg.num_heads.unwrap_or(16);
        let vis_head_dim = self.pos_embed_dim / vis_heads;
        let pe_size =
            self.vision_model.input_descs()[self.vision_input_slots[2]].logical_shape[2] as usize;
        let rope = build_vision_rotate_tensor(grid_h, grid_w, merge_size, vis_head_dim, pe_size);

        let mut ordered_inputs: [&[f32]; 3] = [&[], &[], &[]];
        ordered_inputs[self.vision_input_slots[0]] = &folded;
        ordered_inputs[self.vision_input_slots[1]] = &pos_embed;
        ordered_inputs[self.vision_input_slots[2]] = &rope;

        let regs = parse_dyn_reg_writes(
            self.vision_model.mode(),
            self.vision_model.rmi_entries(),
            num_patches as u32,
            0,
        );
        let res = self.vision_model.infer_multi_f32_with_regs(
            &ordered_inputs,
            None,
            None,
            &regs,
            Some(num_merged),
        )?;
        let vision_ms = start.elapsed().as_secs_f64() * 1000.0;
        let [m_idx, d0, d1, d2] = self.vision_output_order;
        let merged = res.outputs[m_idx].clone();
        let deepstack = vec![
            res.outputs[d0].clone(),
            res.outputs[d1].clone(),
            res.outputs[d2].clone(),
        ];
        Ok((
            Qwen3VlImageFeatures {
                grid_t: 1,
                grid_h,
                grid_w,
                merged,
                deepstack,
            },
            vision_ms,
        ))
    }

    /// Run single- or multi-image Qwen3-VL generation on NPU silicon.
    /// Decode past end-of-sequence ids until `max_new_tokens` (fixed-length benchmarks).
    pub fn set_ignore_eos(&mut self, on: bool) {
        self.ignore_eos = on;
    }

    pub fn generate_multi_image(
        &mut self,
        images: &[RgbImage],
        prompt: &str,
        system_prompt: Option<&str>,
        params: &GenerationParams,
    ) -> Result<VlmGenerationResult> {
        self.text_model
            .check_device_fault("generating Qwen3-VL tokens")?;
        let start = Instant::now();
        let merge_size = self.vision_cfg.spatial_merge_size.unwrap_or(2);
        let hidden = self.text_cfg.hidden_size.unwrap_or(2048);
        let head_dim = self.text_cfg.head_dim.unwrap_or(128);
        let rope_theta = self.text_cfg.rope_theta.unwrap_or(5_000_000.0);
        let mrope_section: Vec<usize> = self
            .text_cfg
            .rope_scaling
            .as_ref()
            .map(|r| r.mrope_section.clone())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| vec![24, 20, 20]);
        let text_pe_size = self.text_model.input_descs()[4].logical_shape[2] as usize;

        // 1. Encode all images on the NPU vision encoder
        let mut vision_ms_total = 0.0;
        let mut encoded = Vec::with_capacity(images.len());
        let mut total_vis_tokens = 0usize;
        for img in images {
            let (feat, ms) = self.encode_image(img, 262_144)?; // default up to 512x512 dynamic
            vision_ms_total += ms;
            total_vis_tokens += feat.num_tokens(merge_size);
            encoded.push(feat);
        }

        // 2. Build chat prompt token IDs and 3-D M-RoPE (t, h, w) coordinates
        let sys = system_prompt.unwrap_or("You are a helpful assistant.");
        let prefix = format!("<|im_start|>system\n{sys}<|im_end|>\n<|im_start|>user\n");
        let suffix = format!("{prompt}<|im_end|>\n<|im_start|>assistant\n");

        let mut prompt_tokens = Vec::new();
        let mut pos_t = Vec::new();
        let mut pos_h = Vec::new();
        let mut pos_w = Vec::new();
        let mut next_pos = 0u32;

        let push_text = |ids: &[u32],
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

        let pre_ids = self.tokenizer.encode(&prefix)?;
        push_text(
            &pre_ids,
            &mut pos_t,
            &mut pos_h,
            &mut pos_w,
            &mut prompt_tokens,
            &mut next_pos,
        );

        let mut image_spans = Vec::with_capacity(encoded.len());
        for feat in &encoded {
            push_text(
                &[self.vision_start_token_id],
                &mut pos_t,
                &mut pos_h,
                &mut pos_w,
                &mut prompt_tokens,
                &mut next_pos,
            );
            let span_start = prompt_tokens.len();
            let gh_m = feat.grid_h / merge_size;
            let gw_m = feat.grid_w / merge_size;
            let base_p = next_pos;
            for bh in 0..gh_m {
                for bw in 0..gw_m {
                    prompt_tokens.push(self.image_token_id);
                    pos_t.push(base_p);
                    pos_h.push(base_p + bh as u32);
                    pos_w.push(base_p + bw as u32);
                }
            }
            image_spans.push(span_start);
            next_pos = base_p + (gh_m.max(gw_m) as u32);
            push_text(
                &[self.vision_end_token_id],
                &mut pos_t,
                &mut pos_h,
                &mut pos_w,
                &mut prompt_tokens,
                &mut next_pos,
            );
        }

        let suf_ids = self.tokenizer.encode(&suffix)?;
        push_text(
            &suf_ids,
            &mut pos_t,
            &mut pos_h,
            &mut pos_w,
            &mut prompt_tokens,
            &mut next_pos,
        );

        // 3. Splice vision embeddings + 3 DeepStack residual tensors
        let seq_total = prompt_tokens.len();
        let limit = params.max_new_tokens;
        if seq_total + limit > self.max_seq_len {
            return Err(invalid("Qwen3-VL prompt + max_new exceeds max_seq_len"));
        }
        if self.cache_dirty {
            self.reset_cache()?;
        }

        let mut embeds = self
            .embeddings
            .read_embedding_rows(&self.embedding_name, &prompt_tokens)?;
        let mut ds = [
            vec![0.0f32; seq_total * hidden],
            vec![0.0f32; seq_total * hidden],
            vec![0.0f32; seq_total * hidden],
        ];
        for (feat, &span_start) in encoded.iter().zip(&image_spans) {
            let n_tok = feat.num_tokens(merge_size);
            let elem_off = span_start * hidden;
            let elem_len = n_tok * hidden;
            embeds[elem_off..elem_off + elem_len].copy_from_slice(&feat.merged[..elem_len]);
            for l in 0..3 {
                ds[l][elem_off..elem_off + elem_len]
                    .copy_from_slice(&feat.deepstack[l][..elem_len]);
            }
        }

        let mrope_cache = MRoPECache::new(head_dim, text_pe_size, rope_theta, &mrope_section, true);
        let mrope = mrope_cache.build_sequence(&pos_t, &pos_h, &pos_w);

        let mut llm_res = LlmGenerationResult {
            prompt: prompt.into(),
            prompt_tokens,
            generated_tokens: Vec::with_capacity(limit),
            generated_text: String::new(),
            ttft_ms: 0.0,
            prefill_ms: 0.0,
            decode_ms: 0.0,
            decode_tok_per_sec: 0.0,
            core_mode: self.text_model.mode(),
            kv_cache_buffers: self.kv_regions.len(),
            steps: Vec::new(),
        };
        if limit == 0 {
            return Ok(VlmGenerationResult {
                vision_ms: vision_ms_total,
                num_vision_tokens: total_vis_tokens,
                vision_core_mode: self.vision_model.mode(),
                llm: llm_res,
            });
        }

        // 4. Chunked multimodal prefill with 5 inputs: [embeds, ds0, ds1, ds2, mrope]
        let dyn_regs = DynRegPlan::new(self.text_model.mode(), self.text_model.rmi_entries());
        let mut reg_scratch = Vec::with_capacity(16);
        dyn_regs.fill_into(1, 0, &mut reg_scratch);
        let session_lease = self.text_model.acquire_lease_for_registers(&reg_scratch)?;
        let greedy_fast = params.temperature <= 1e-5 && self.text_model.supports_greedy_i8_output();
        let vocab_out = self
            .text_model
            .output_descs()
            .first()
            .map(|d| d.logical_elements())
            .unwrap_or(0);
        let mut logits_buf = if greedy_fast {
            Vec::new()
        } else {
            vec![0.0f32; vocab_out]
        };
        let prefill_t0 = Instant::now();
        let chunk_size = self.text_cfg.prefill_chunk_size(self.text_model.mode());
        let mut cursor = 0usize;
        let mut last_greedy = None;
        while cursor < seq_total {
            let n = (seq_total - cursor).min(chunk_size);
            let e_s = &embeds[cursor * hidden..(cursor + n) * hidden];
            let d0_s = &ds[0][cursor * hidden..(cursor + n) * hidden];
            let d1_s = &ds[1][cursor * hidden..(cursor + n) * hidden];
            let d2_s = &ds[2][cursor * hidden..(cursor + n) * hidden];
            let r_s = &mrope[cursor * text_pe_size..(cursor + n) * text_pe_size];

            dyn_regs.fill_into(n as u32, self.seen_tokens as u32, &mut reg_scratch);
            self.cache_dirty = true;
            let is_last_chunk = cursor + n >= seq_total;
            let (lmin, lmax, elapsed_us) =
                if (greedy_fast || !is_last_chunk) && self.text_model.supports_greedy_i8_output() {
                    let g = self.text_model.infer_multi_greedy_i8_with_regs_leased(
                        &session_lease,
                        &[e_s, d0_s, d1_s, d2_s, r_s],
                        None,
                        &reg_scratch,
                    )?;
                    last_greedy = Some(g.token_id);
                    (g.logits_min, g.logits_max, g.elapsed_us)
                } else {
                    let us = self.text_model.infer_multi_f32_with_regs_leased_into(
                        &session_lease,
                        &[e_s, d0_s, d1_s, d2_s, r_s],
                        None,
                        &reg_scratch,
                        &mut logits_buf,
                    )?;
                    let (mn, mx) = logits_bounds(&logits_buf)?;
                    last_greedy = None;
                    (mn, mx, us)
                };
            llm_res.steps.push(LlmStepTrace {
                phase: "prefill".into(),
                seq_len: n,
                cache_pos: self.seen_tokens,
                variant: None,
                variant_idx: 0,
                logits_min: lmin,
                logits_max: lmax,
                elapsed_us,
            });
            self.seen_tokens += n;
            cursor += n;
        }
        llm_res.prefill_ms = prefill_t0.elapsed().as_secs_f64() * 1000.0;

        let mut rng_state = params.seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut next = last_greedy.unwrap_or_else(|| {
            sample_next_token(
                &logits_buf,
                params.temperature,
                params.top_k,
                params.top_p,
                &mut rng_state,
            )
        });
        llm_res.generated_tokens.push(next);
        let first_t = Instant::now();
        llm_res.ttft_ms = first_t.duration_since(start).as_secs_f64() * 1000.0;

        // 5. Autoregressive text decode (session CoreLease, zero-alloc mmap embeddings,
        // cached M-RoPE inverse frequencies, pre-pinned 5-input DMA pools, fused greedy i8 argmax)
        let zero_ds = vec![0.0f32; hidden];
        let mut tok_emb = Vec::with_capacity(hidden);
        let mut step_rope = vec![0.0f32; text_pe_size];
        while llm_res.generated_tokens.len() < limit
            && (self.ignore_eos || !self.eos_ids.contains(&next))
        {
            self.embeddings.read_embedding_rows_into(
                &self.embedding_name,
                &[next],
                &mut tok_emb,
            )?;
            mrope_cache.fill_step_into(next_pos, next_pos, next_pos, &mut step_rope);
            next_pos += 1;

            dyn_regs.fill_into(1, self.seen_tokens as u32, &mut reg_scratch);
            let (lmin, lmax, elapsed_us, tok) = if greedy_fast {
                let g = self.text_model.infer_multi_greedy_i8_with_regs_leased(
                    &session_lease,
                    &[&tok_emb, &zero_ds, &zero_ds, &zero_ds, &step_rope],
                    None,
                    &reg_scratch,
                )?;
                (g.logits_min, g.logits_max, g.elapsed_us, Some(g.token_id))
            } else {
                let us = self.text_model.infer_multi_f32_with_regs_leased_into(
                    &session_lease,
                    &[&tok_emb, &zero_ds, &zero_ds, &zero_ds, &step_rope],
                    None,
                    &reg_scratch,
                    &mut logits_buf,
                )?;
                let (mn, mx) = logits_bounds(&logits_buf)?;
                (mn, mx, us, None)
            };
            llm_res.steps.push(LlmStepTrace {
                phase: "decode".into(),
                seq_len: 1,
                cache_pos: self.seen_tokens,
                variant: None,
                variant_idx: 0,
                logits_min: lmin,
                logits_max: lmax,
                elapsed_us,
            });
            self.seen_tokens += 1;

            next = tok.unwrap_or_else(|| {
                sample_next_token(
                    &logits_buf,
                    params.temperature,
                    params.top_k,
                    params.top_p,
                    &mut rng_state,
                )
            });
            llm_res.generated_tokens.push(next);
        }
        drop(session_lease);

        let decoded = llm_res.generated_tokens.len().saturating_sub(1);
        if decoded > 0 {
            let secs = first_t.elapsed().as_secs_f64();
            llm_res.decode_ms = secs * 1000.0;
            if secs > 0.0 {
                llm_res.decode_tok_per_sec = decoded as f64 / secs;
            }
        }
        llm_res.generated_text = self.tokenizer.decode(&llm_res.generated_tokens)?;

        Ok(VlmGenerationResult {
            vision_ms: vision_ms_total,
            num_vision_tokens: total_vis_tokens,
            vision_core_mode: self.vision_model.mode(),
            llm: llm_res,
        })
    }
}

fn logits_bounds(logits: &[f32]) -> Result<(f32, f32)> {
    let (mut mn, mut mx) = (f32::INFINITY, f32::NEG_INFINITY);
    for &v in logits {
        if !v.is_finite() {
            return Err(invalid("non-finite Qwen3-VL decoder logits"));
        }
        mn = mn.min(v);
        mx = mx.max(v);
    }
    if mn >= mx {
        return Err(invalid("constant or empty Qwen3-VL decoder logits"));
    }
    Ok((mn, mx))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dma_fault_qwen3_vl_reset_cache() {
        use crate::tests::{
            Ax31Fixture, DmaFault, assert_kv_reset_dma_fault, assert_kv_reset_teardown,
        };
        let fixture = Ax31Fixture::new();
        let package = MxqPackage::open(&fixture.0).unwrap();
        for fault in DmaFault::CASES {
            let mock = Arc::new(aries_ioctl::MockDevice::with_strict_dma());
            let rt = AriesRuntime::from_device(mock.clone());
            let (text_model, regions) = rt
                .load_checked(&package.mxq_path, None, |archive, mode| {
                    Ok(archive.bundles[0]
                        .kv_cache_buffers
                        .iter()
                        .map(|r| KvRegion {
                            addr: r.addr_for_mode(mode).unwrap(),
                            byte_size: r.byte_size,
                        })
                        .collect::<Vec<_>>())
                })
                .unwrap();
            let kv_regions = regions
                .into_iter()
                .map(|r| KvRegion {
                    addr: text_model.translate_addr(r.addr),
                    byte_size: r.byte_size,
                })
                .collect();
            let mut runner = Qwen3VlRunner {
                device: mock.clone(),
                vision_model: text_model.clone(),
                text_model,
                embeddings: SafeTensorsReader::open(
                    package.embedding_safetensors.as_ref().unwrap(),
                )
                .unwrap(),
                embedding_name: String::new(),
                pos_embed_table: Vec::new(),
                pos_embed_side: 0,
                pos_embed_dim: 0,
                tokenizer: SimpleTokenizer::from_hf_json(package.tokenizer_json.as_ref().unwrap())
                    .unwrap(),
                eos_ids: Vec::new(),
                ignore_eos: false,
                vision_cfg: serde_json::from_str("{}").unwrap(),
                text_cfg: package.config.as_ref().unwrap().clone(),
                image_mean: [0.5; 3],
                image_std: [0.5; 3],
                vision_start_token_id: 0,
                vision_end_token_id: 0,
                image_token_id: 0,
                vision_input_slots: [0; 3],
                vision_output_order: [0; 4],
                kv_regions,
                max_seq_len: 1024,
                seen_tokens: 0,
                cache_dirty: true,
            };
            assert_kv_reset_dma_fault(&mock, fault, || runner.reset_cache());
            assert_eq!(rt.try_quiesce_quarantine(1).is_err(), fault.uncertain());
            drop(runner);
            assert_kv_reset_teardown(&mock, fault);
        }
    }

    #[test]
    fn qwen3_vl_smart_resize_pos_embed_and_mrope() {
        let (h, w) = smart_resize(480, 640, 32, 65_536, 262_144).unwrap();
        assert_eq!(h % 32, 0);
        assert_eq!(w % 32, 0);
        assert!(h * w <= 262_144 && h * w >= 65_536);

        let img = RgbImage::synthetic(256, 256);
        let folded = fold_qwen3_vl_patches(&img, 16, 16, 16, 2, 2, [0.5; 3], [0.5; 3]);
        assert_eq!(folded.len(), 256 * 1536);

        let table = vec![1.0f32; 48 * 48 * 1024];
        let pos = interpolate_vision_pos_embed(&table, 48, 1024, 16, 16, 2);
        assert_eq!(pos.len(), 256 * 1024);
        assert!((pos[0] - 1.0).abs() < 1e-5);

        let vrope = build_vision_rotate_tensor(16, 16, 2, 64, 128);
        assert_eq!(vrope.len(), 256 * 128);
        // Position (0, 0) => cos=1, sin=0 across all pairs
        assert!((vrope[0] - 1.0).abs() < 1e-6);
        assert!(vrope[1].abs() < 1e-6);

        // Qwen3-VL-8B vision head_dim=72 -> tgt_half=128, pe_size=256 with zero padding in [72..128)
        let vrope_8b = build_vision_rotate_tensor(16, 16, 2, 72, 256);
        assert_eq!(vrope_8b.len(), 256 * 256);
        assert!((vrope_8b[0] - 1.0).abs() < 1e-6);
        assert!(vrope_8b[72..128].iter().all(|&v| v == 0.0));
        assert!((vrope_8b[129] - 1.0).abs() < 1e-6);
        assert!(vrope_8b[200..256].iter().all(|&v| v == 0.0));

        let mrope = build_text_mrope_rotate_tensor(
            &[0, 5, 5],
            &[0, 5, 6],
            &[0, 5, 5],
            128,
            256,
            5_000_000.0,
            &[24, 20, 20],
        );
        assert_eq!(mrope.len(), 3 * 256);
        // Token 0 has all coords 0 => cos=1, sin=0
        assert!((mrope[0] - 1.0).abs() < 1e-6);
        assert!((mrope[129] - 1.0).abs() < 1e-6);
        // Token 2 differs from Token 1 at H-interleaved frequency index 1 (offset 2*1)
        assert!((mrope[256 + 2] - mrope[512 + 2]).abs() > 1e-4);
    }
}
