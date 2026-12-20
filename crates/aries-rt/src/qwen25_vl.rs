// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust dynamic-resolution `Qwen2.5-VL` Vision-Language runner and window-attention
//! frontend for Mobilint ARIES / MLA100.
//!
//! Implements Qwen2.5-VL's dynamic `smart_resize` (`factor = patch_size * merge_size = 28`),
//! window-partitioned ViT patch ordering (`window_size = 112`, `vit_merger_window_size = 4`),
//! exact `reverse_index` merger un-shuffling, 2D vision RoPE (`theta = 10_000`), and contiguous
//! 3D M-RoPE (`mrope_section = [16, 24, 24]`).

use crate::engine::{AriesRuntime, LoadedModel};
use crate::error::{Result, RuntimeError};
use crate::llm::{GenerationParams, LlmRunner};
use crate::qwen3_vl::{MRoPECache, Qwen3VlMropePlan, smart_resize};
use crate::vlm::{RgbImage, VlmGenerationResult};
use aries_mxq::{CoreMode, HfAriesConfig, HfPreprocessorConfig, HfVisionConfig, MxqPackage};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

const QWEN25_CLIP_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
const QWEN25_CLIP_STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];

fn invalid(msg: impl Into<String>) -> RuntimeError {
    RuntimeError::InvalidConfig(msg.into())
}

/// Window-attention partition and reverse un-shuffle index tables for one Qwen2.5-VL image/video
/// grid `(grid_t, grid_h, grid_w)`.
#[derive(Debug, Clone)]
pub struct Qwen25VlWindowPlan {
    pub grid_t: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    pub patch_size: usize,
    pub merge_size: usize,
    pub window_size: usize,
    /// Permutation mapping window-ordered merged token slot -> raster merged token index.
    pub window_index: Vec<usize>,
    /// Inverse permutation mapping raster merged token index -> window-ordered slot.
    pub reverse_index: Vec<usize>,
    /// Cumulative patch sequence boundaries per window (`cu_window_seqlens`, starting at 0).
    pub cu_window_seqlens: Vec<usize>,
}

impl Qwen25VlWindowPlan {
    /// Build exact window-attention index tables matching Qwen2.5-VL `get_window_index`.
    pub fn build(
        grid_t: usize,
        grid_h: usize,
        grid_w: usize,
        patch_size: usize,
        merge_size: usize,
        window_size: usize,
    ) -> Result<Self> {
        if grid_t == 0
            || grid_h == 0
            || grid_w == 0
            || patch_size == 0
            || merge_size == 0
            || !grid_h.is_multiple_of(merge_size)
            || !grid_w.is_multiple_of(merge_size)
        {
            return Err(invalid(format!(
                "invalid Qwen2.5-VL grid ({grid_t}, {grid_h}, {grid_w}) for patch={patch_size}, merge={merge_size}"
            )));
        }
        let llm_h = grid_h / merge_size;
        let llm_w = grid_w / merge_size;
        let vit_merger_win = (window_size / (patch_size * merge_size)).max(1);
        let num_win_h = llm_h.div_ceil(vit_merger_win);
        let num_win_w = llm_w.div_ceil(vit_merger_win);
        let total_merged = grid_t * llm_h * llm_w;
        let merge_unit = merge_size * merge_size;

        let mut window_index = Vec::with_capacity(total_merged);
        let mut cu_window_seqlens = Vec::with_capacity(grid_t * num_win_h * num_win_w + 1);
        cu_window_seqlens.push(0);
        let mut cur_patches = 0usize;

        for t in 0..grid_t {
            for wh in 0..num_win_h {
                let h0 = wh * vit_merger_win;
                let h1 = (h0 + vit_merger_win).min(llm_h);
                for ww in 0..num_win_w {
                    let w0 = ww * vit_merger_win;
                    let w1 = (w0 + vit_merger_win).min(llm_w);
                    let mut win_tokens = 0usize;
                    for mh in h0..h1 {
                        for mw in w0..w1 {
                            let raster_idx = (t * llm_h + mh) * llm_w + mw;
                            window_index.push(raster_idx);
                            win_tokens += 1;
                        }
                    }
                    cur_patches += win_tokens * merge_unit;
                    cu_window_seqlens.push(cur_patches);
                }
            }
        }

        let mut reverse_index = vec![0usize; total_merged];
        for (win_slot, &raster_idx) in window_index.iter().enumerate() {
            reverse_index[raster_idx] = win_slot;
        }

        Ok(Self {
            grid_t,
            grid_h,
            grid_w,
            patch_size,
            merge_size,
            window_size,
            window_index,
            reverse_index,
            cu_window_seqlens,
        })
    }

    pub fn num_merged_tokens(&self) -> usize {
        self.window_index.len()
    }

    pub fn num_patches(&self) -> usize {
        self.grid_t * self.grid_h * self.grid_w
    }

    /// Reorder window-partitioned ViT merger output `[num_merged, hidden]` back into exact
    /// raster spatial order `[num_merged, hidden]`.
    pub fn unshuffle_merged(&self, window_ordered: &[f32], hidden_size: usize) -> Result<Vec<f32>> {
        let n = self.num_merged_tokens();
        let need = n.saturating_mul(hidden_size);
        if window_ordered.len() < need {
            return Err(invalid(format!(
                "Qwen2.5-VL merged output {} < expected {need}",
                window_ordered.len()
            )));
        }
        let mut out = vec![0.0f32; need];
        for (raster_idx, &win_slot) in self.reverse_index.iter().enumerate() {
            let src = win_slot * hidden_size;
            let dst = raster_idx * hidden_size;
            out[dst..dst + hidden_size].copy_from_slice(&window_ordered[src..src + hidden_size]);
        }
        Ok(out)
    }
}

/// Fold an RGB image into Qwen2.5-VL patch vectors `[grid_h * grid_w, 3 * pt * ph * pw]` ordered
/// according to `plan.window_index` (each merged token expands into `merge_size^2` sub-patches).
pub fn fold_qwen25_vl_patches(
    img: &RgbImage,
    plan: &Qwen25VlWindowPlan,
    temporal_patch_size: usize,
    mean: [f32; 3],
    std_dev: [f32; 3],
) -> Vec<f32> {
    let ph = plan.patch_size;
    let ms = plan.merge_size;
    let target_h = plan.grid_h * ph;
    let target_w = plan.grid_w * ph;
    let resized = img.resize_bilinear(target_w, target_h);

    let llm_w = plan.grid_w / ms;
    let patch_dim = 3 * temporal_patch_size * ph * ph;
    let num_patches = plan.grid_h * plan.grid_w;
    let mut out = vec![0.0f32; num_patches * patch_dim];

    let mut patch_tok = 0usize;
    for &raster_merged in &plan.window_index {
        let bh = raster_merged / llm_w;
        let bw = raster_merged % llm_w;
        for sh in 0..ms {
            for sw in 0..ms {
                let base = patch_tok * patch_dim;
                for c in 0..3 {
                    let inv_std = 1.0 / std_dev[c];
                    for t in 0..temporal_patch_size {
                        for py in 0..ph {
                            let y = (bh * ms + sh) * ph + py;
                            for px in 0..ph {
                                let x = (bw * ms + sw) * ph + px;
                                let norm = (resized.data[(y * target_w + x) * 3 + c] as f32
                                    / 255.0
                                    - mean[c])
                                    * inv_std;
                                let idx =
                                    base + (((c * temporal_patch_size + t) * ph + py) * ph + px);
                                out[idx] = norm;
                            }
                        }
                    }
                }
                patch_tok += 1;
            }
        }
    }
    out
}

/// Build Qwen2.5-VL 2D vision RoPE `rotateTensor` `[num_patches, pe_size]` ordered identically
/// to `plan.window_index`.
pub fn build_qwen25_vl_vision_rope(
    plan: &Qwen25VlWindowPlan,
    head_dim: usize,
    pe_size: usize,
) -> Vec<f32> {
    let half_dim = head_dim / 2;
    let freq_dim = half_dim / 2;
    let theta = 10_000.0f32;
    let inv_freq: Vec<f32> = (0..freq_dim)
        .map(|i| 1.0 / theta.powf((2 * i) as f32 / half_dim.max(1) as f32))
        .collect();

    let ms = plan.merge_size;
    let llm_w = plan.grid_w / ms;
    let tgt_half = pe_size / 2;
    let mut out = vec![0.0f32; plan.num_patches() * pe_size];

    let mut patch_tok = 0usize;
    for &raster_merged in &plan.window_index {
        let bh = raster_merged / llm_w;
        let bw = raster_merged % llm_w;
        for sh in 0..ms {
            for sw in 0..ms {
                let h = (bh * ms + sh) as f32;
                let w = (bw * ms + sw) as f32;
                let row = &mut out[patch_tok * pe_size..(patch_tok + 1) * pe_size];
                for fi in 0..half_dim {
                    let angle = if fi < freq_dim {
                        h * inv_freq[fi]
                    } else {
                        w * inv_freq[fi - freq_dim]
                    };
                    let (s, c) = angle.sin_cos();
                    row[2 * fi] = c;
                    row[2 * fi + 1] = -s;
                    row[tgt_half + 2 * fi] = s;
                    row[tgt_half + 2 * fi + 1] = c;
                }
                patch_tok += 1;
            }
        }
    }
    out
}

/// Build Qwen2.5-VL contiguous 3D M-RoPE `[seq_len, pe_size]` (`mrope_section = [16, 24, 24]`).
pub fn build_qwen25_vl_mrope_rotate_tensor(
    pos_t: &[u32],
    pos_h: &[u32],
    pos_w: &[u32],
    head_dim: usize,
    pe_size: usize,
    rope_theta: f64,
    mrope_section: &[usize],
) -> Vec<f32> {
    let cache = MRoPECache::new(head_dim, pe_size, rope_theta, mrope_section, false);
    cache.build_sequence(pos_t, pos_h, pos_w)
}

/// Encoded output of one Qwen2.5-VL vision pass (already un-shuffled back to raster order).
#[derive(Debug, Clone)]
pub struct Qwen25VlImageFeatures {
    pub grid_t: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    pub merge_size: usize,
    pub merged: Vec<f32>,
}

impl Qwen25VlImageFeatures {
    pub fn num_tokens(&self) -> usize {
        self.grid_t * (self.grid_h / self.merge_size) * (self.grid_w / self.merge_size)
    }
}

/// Dynamic-resolution, window-attention Qwen2.5-VL Vision-Language runner on ARIES NPU silicon.
pub struct Qwen25VlRunner {
    vision_model: Arc<LoadedModel>,
    llm: LlmRunner,
    vision_cfg: HfVisionConfig,
    text_cfg: HfAriesConfig,
    image_mean: [f32; 3],
    image_std: [f32; 3],
    vision_start_token_id: u32,
    vision_end_token_id: u32,
    image_token_id: u32,
}

impl Qwen25VlRunner {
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
            .unwrap_or(QWEN25_CLIP_MEAN);
        let image_std = pre_cfg
            .as_ref()
            .and_then(|p| p.image_std)
            .unwrap_or(QWEN25_CLIP_STD);

        let vision_mode = match mode_override {
            Some(m) => Some(m),
            None => vision_cfg
                .core_mode
                .as_deref()
                .and_then(CoreMode::from_str_name),
        };
        let vision_model = runtime.load_mxq(&vision_path, vision_mode)?;
        let llm = LlmRunner::load(runtime, bundle_dir, mode_override)?;

        Ok(Self {
            vision_model,
            llm,
            vision_cfg,
            text_cfg,
            image_mean,
            image_std,
            vision_start_token_id: top_cfg.vision_start_token_id.unwrap_or(151_652),
            vision_end_token_id: top_cfg.vision_end_token_id.unwrap_or(151_653),
            image_token_id: top_cfg.image_token_id.unwrap_or(151_655),
        })
    }

    pub fn vision_model(&self) -> &Arc<LoadedModel> {
        &self.vision_model
    }

    pub fn llm(&self) -> &LlmRunner {
        &self.llm
    }

    pub fn text_config(&self) -> &HfAriesConfig {
        &self.text_cfg
    }

    /// Encode one image through the NPU Qwen2.5-VL vision encoder (with window-attention ordering
    /// and exact merger un-shuffling back into raster spatial order).
    pub fn encode_image(
        &self,
        img: &RgbImage,
        max_pixels: usize,
    ) -> Result<(Qwen25VlImageFeatures, f64)> {
        let start = Instant::now();
        let patch_size = self.vision_cfg.patch_size.unwrap_or(14);
        let merge_size = self.vision_cfg.spatial_merge_size.unwrap_or(2);
        let temporal = self.vision_cfg.temporal_patch_size.unwrap_or(2);
        let window_size = 112usize;
        let factor = patch_size * merge_size;
        let min_pixels = factor * factor * 4;
        let (target_h, target_w) = smart_resize(
            img.height,
            img.width,
            factor,
            min_pixels,
            max_pixels.max(min_pixels),
        )?;
        let grid_h = target_h / patch_size;
        let grid_w = target_w / patch_size;

        let plan =
            Qwen25VlWindowPlan::build(1, grid_h, grid_w, patch_size, merge_size, window_size)?;
        let folded = fold_qwen25_vl_patches(img, &plan, temporal, self.image_mean, self.image_std);

        let res = if self.vision_model.input_descs().len() >= 2 {
            let vis_heads = self.vision_cfg.num_heads.unwrap_or(16);
            let vis_hidden = self.vision_cfg.hidden_size.unwrap_or(1280);
            let pe_size = self.vision_model.input_descs()[1].logical_shape[2] as usize;
            let rope = build_qwen25_vl_vision_rope(&plan, vis_hidden / vis_heads.max(1), pe_size);
            self.vision_model.infer_multi_f32_with_regs(
                &[&folded, &rope],
                None,
                None,
                &[],
                Some(plan.num_merged_tokens()),
            )?
        } else {
            self.vision_model.infer_f32(&folded, None, None)?
        };

        let raw_merged = res
            .outputs
            .first()
            .ok_or_else(|| invalid("Qwen2.5-VL vision encoder returned no outputs"))?;
        let hidden = self.llm.hidden_size();
        let merged = plan.unshuffle_merged(raw_merged, hidden)?;
        let vision_ms = start.elapsed().as_secs_f64() * 1000.0;

        Ok((
            Qwen25VlImageFeatures {
                grid_t: 1,
                grid_h,
                grid_w,
                merge_size,
                merged,
            },
            vision_ms,
        ))
    }

    /// Run single- or multi-image Qwen2.5-VL multimodal generation on ARIES NPU silicon.
    /// Decode past end-of-sequence ids until `max_new_tokens` (fixed-length benchmarks).
    pub fn set_ignore_eos(&mut self, on: bool) {
        self.llm.set_ignore_eos(on);
    }

    pub fn generate_multi_image(
        &mut self,
        images: &[RgbImage],
        prompt: &str,
        system_prompt: Option<&str>,
        params: &GenerationParams,
    ) -> Result<VlmGenerationResult> {
        let mut vision_ms_total = 0.0;
        let mut encoded = Vec::with_capacity(images.len());
        let mut grids = Vec::with_capacity(images.len());
        let mut total_vis_tokens = 0usize;
        for img in images {
            let (feat, ms) = self.encode_image(img, 200_704)?;
            vision_ms_total += ms;
            total_vis_tokens += feat.num_tokens();
            grids.push((feat.grid_t, feat.grid_h, feat.grid_w));
            encoded.push(feat);
        }

        let sys = system_prompt.unwrap_or("You are a helpful assistant.");
        let prefix = format!("<|im_start|>system\n{sys}<|im_end|>\n<|im_start|>user\n");
        let suffix = format!("{prompt}<|im_end|>\n<|im_start|>assistant\n");
        let prefix_ids = self.llm.tokenizer().encode(&prefix)?;
        let suffix_ids = self.llm.tokenizer().encode(&suffix)?;
        let merge_size = self.vision_cfg.spatial_merge_size.unwrap_or(2);

        let plan = Qwen3VlMropePlan::build(
            &prefix_ids,
            &grids,
            merge_size,
            &suffix_ids,
            self.vision_start_token_id,
            self.vision_end_token_id,
            self.image_token_id,
        );

        let hidden = self.llm.hidden_size();
        let mut embeds = self.llm.lookup_embeddings(&plan.prompt_tokens)?;
        for (feat, &(span_start, span_len)) in encoded.iter().zip(&plan.image_spans) {
            let elem_off = span_start * hidden;
            let elem_len = span_len * hidden;
            embeds[elem_off..elem_off + elem_len].copy_from_slice(&feat.merged[..elem_len]);
        }

        let llm_res =
            self.llm
                .generate_from_embeddings(prompt, plan.prompt_tokens, &embeds, params)?;
        Ok(VlmGenerationResult {
            vision_ms: vision_ms_total,
            num_vision_tokens: total_vis_tokens,
            vision_core_mode: self.vision_model.mode(),
            llm: llm_res,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen25_vl_window_plan_bijection_unshuffle_and_mrope() {
        // Test both window-aligned (16x16 -> 8x8 merged -> 2x2 windows) and partial-edge (14x18 -> 7x9 merged)
        for &(gh, gw) in &[(16usize, 16usize), (14, 18), (8, 8)] {
            let plan = Qwen25VlWindowPlan::build(1, gh, gw, 14, 2, 112).unwrap();
            let n = (gh / 2) * (gw / 2);
            assert_eq!(plan.num_merged_tokens(), n);
            assert_eq!(*plan.cu_window_seqlens.last().unwrap(), gh * gw);

            // Verify exact bijection: reverse_index[window_index[s]] == s
            for (slot, &raster) in plan.window_index.iter().enumerate() {
                assert_eq!(plan.reverse_index[raster], slot);
            }

            // Verify unshuffle recovers exact raster sequence
            let hidden = 8usize;
            let mut win_out = vec![0.0f32; n * hidden];
            for (slot, &raster) in plan.window_index.iter().enumerate() {
                for d in 0..hidden {
                    win_out[slot * hidden + d] = (raster * 100 + d) as f32;
                }
            }
            let raster_out = plan.unshuffle_merged(&win_out, hidden).unwrap();
            for r in 0..n {
                for d in 0..hidden {
                    assert_eq!(raster_out[r * hidden + d], (r * 100 + d) as f32);
                }
            }
        }

        // Verify folded patches + 2D RoPE + contiguous [16, 24, 24] M-RoPE shapes & values
        let plan = Qwen25VlWindowPlan::build(1, 8, 8, 14, 2, 112).unwrap();
        let img = RgbImage::synthetic(112, 112);
        let folded = fold_qwen25_vl_patches(&img, &plan, 2, QWEN25_CLIP_MEAN, QWEN25_CLIP_STD);
        assert_eq!(folded.len(), 64 * (3 * 2 * 14 * 14));

        let vrope = build_qwen25_vl_vision_rope(&plan, 80, 160);
        assert_eq!(vrope.len(), 64 * 160);
        assert!((vrope[0] - 1.0).abs() < 1e-6);

        let mrope = build_qwen25_vl_mrope_rotate_tensor(
            &[0, 3, 3],
            &[0, 3, 4],
            &[0, 3, 3],
            128,
            256,
            1_000_000.0,
            &[16, 24, 24],
        );
        assert_eq!(mrope.len(), 3 * 256);
        // Contiguous section [16, 24, 24]: freq indices 0..16 use T (identical for tok 1 & 2),
        // while indices 16..40 use H (different for tok 1 & 2!).
        assert!((mrope[256] - mrope[512]).abs() < 1e-6);
        assert!((mrope[256 + 32] - mrope[512 + 32]).abs() > 1e-4);
    }
}
