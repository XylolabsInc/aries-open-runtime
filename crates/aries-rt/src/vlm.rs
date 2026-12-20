// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust Vision-Language Model (VLM) and Vision-Language-Action (VLA) runner for ARIES.
//!
//! Executes both the compiled vision encoder (`*_vision_transformer.mxq`) and text decoder
//! (`*_text_model.mxq`) directly on the NPU, splicing NPU-produced vision token embeddings into
//! `<|image_pad|>` slots before multimodal prefill and autoregressive decode.

use crate::engine::{AriesRuntime, LoadedModel};
use crate::error::{Result, RuntimeError};
use crate::llm::{GenerationParams, LlmGenerationResult, LlmRunner};
use aries_mxq::{CoreMode, HfPreprocessorConfig, MxqPackage};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

const DEFAULT_CLIP_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
const DEFAULT_CLIP_STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];

fn invalid(msg: impl Into<String>) -> RuntimeError {
    RuntimeError::InvalidConfig(msg.into())
}

/// Uncompressed 8-bit interleaved RGB image buffer (`[height, width, 3]`).
#[derive(Debug, Clone)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl RgbImage {
    pub fn new(width: usize, height: usize, data: Vec<u8>) -> Result<Self> {
        let expected = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| invalid("image dimensions overflow"))?;
        if width == 0 || height == 0 || data.len() != expected {
            return Err(invalid(format!(
                "invalid RGB image buffer: {}x{} requires {expected} bytes, got {}",
                width,
                height,
                data.len()
            )));
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// Generate a deterministic synthetic RGB test image (smooth color gradient).
    pub fn synthetic(width: usize, height: usize) -> Self {
        let mut data = vec![0u8; width * height * 3];
        for y in 0..height {
            for x in 0..width {
                let o = (y * width + x) * 3;
                data[o] = ((x * 255) / width.max(1)) as u8;
                data[o + 1] = ((y * 255) / height.max(1)) as u8;
                data[o + 2] = (((x + y) * 127) / (width + height).max(1)) as u8;
            }
        }
        Self {
            width,
            height,
            data,
        }
    }

    /// Load a binary PPM (`P6`) or uncompressed 24/32-bit BMP image from disk.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let bytes = std::fs::read(path.as_ref())?;
        if bytes.starts_with(b"P6") {
            return Self::from_ppm(&bytes);
        }
        if bytes.starts_with(b"BM") {
            return Self::from_bmp(&bytes);
        }
        Err(invalid(format!(
            "unsupported image format for '{}' (supported: P6 .ppm, uncompressed 24/32-bit .bmp)",
            path.as_ref().display()
        )))
    }

    /// Parse a binary PPM (`P6`) image buffer.
    pub fn from_ppm(bytes: &[u8]) -> Result<Self> {
        let mut i = 0usize;
        let next_tok = |pos: &mut usize| -> Result<String> {
            while *pos < bytes.len() {
                if bytes[*pos] == b'#' {
                    while *pos < bytes.len() && bytes[*pos] != b'\n' {
                        *pos += 1;
                    }
                } else if bytes[*pos].is_ascii_whitespace() {
                    *pos += 1;
                } else {
                    break;
                }
            }
            let start = *pos;
            while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() && bytes[*pos] != b'#' {
                *pos += 1;
            }
            if *pos == start {
                return Err(invalid("unexpected EOF in PPM header"));
            }
            String::from_utf8(bytes[start..*pos].to_vec())
                .map_err(|_| invalid("non-UTF8 token in PPM header"))
        };
        if next_tok(&mut i)? != "P6" {
            return Err(invalid("expected P6 binary PPM magic"));
        }
        let width: usize = next_tok(&mut i)?
            .parse()
            .map_err(|_| invalid("invalid PPM width"))?;
        let height: usize = next_tok(&mut i)?
            .parse()
            .map_err(|_| invalid("invalid PPM height"))?;
        let maxval: usize = next_tok(&mut i)?
            .parse()
            .map_err(|_| invalid("invalid PPM maxval"))?;
        if maxval != 255 {
            return Err(invalid(format!(
                "unsupported PPM maxval {maxval} (need 255)"
            )));
        }
        if i >= bytes.len() || !bytes[i].is_ascii_whitespace() {
            return Err(invalid("missing separator byte after PPM maxval"));
        }
        i += 1;
        let expected = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| invalid("PPM dimensions overflow"))?;
        if bytes.len().saturating_sub(i) < expected {
            return Err(invalid("truncated PPM pixel payload"));
        }
        Self::new(width, height, bytes[i..i + expected].to_vec())
    }

    /// Parse an uncompressed 24-bit or 32-bit Windows BMP image buffer.
    pub fn from_bmp(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 54 || &bytes[0..2] != b"BM" {
            return Err(invalid("invalid BMP header"));
        }
        let pixel_off = u32::from_le_bytes(bytes[10..14].try_into().unwrap()) as usize;
        let width = i32::from_le_bytes(bytes[18..22].try_into().unwrap());
        let height_raw = i32::from_le_bytes(bytes[22..26].try_into().unwrap());
        let bpp = u16::from_le_bytes(bytes[28..30].try_into().unwrap());
        let compression = u32::from_le_bytes(bytes[30..34].try_into().unwrap());
        if width <= 0 || height_raw == 0 || compression != 0 || !matches!(bpp, 24 | 32) {
            return Err(invalid(format!(
                "unsupported BMP ({width}x{height_raw}, bpp={bpp}, comp={compression})"
            )));
        }
        let top_down = height_raw < 0;
        let w = width as usize;
        let h = height_raw.unsigned_abs() as usize;
        let bytes_per_px = (bpp / 8) as usize;
        let row_stride = (w * bytes_per_px).div_ceil(4) * 4;
        if pixel_off + row_stride * h > bytes.len() {
            return Err(invalid("truncated BMP pixel payload"));
        }
        let mut out = vec![0u8; w * h * 3];
        for y in 0..h {
            let src_y = if top_down { y } else { h - 1 - y };
            let src_row = pixel_off + src_y * row_stride;
            for x in 0..w {
                let s = src_row + x * bytes_per_px;
                let d = (y * w + x) * 3;
                out[d] = bytes[s + 2]; // R
                out[d + 1] = bytes[s + 1]; // G
                out[d + 2] = bytes[s]; // B
            }
        }
        Self::new(w, h, out)
    }

    /// Resize the RGB image to `(target_w, target_h)` using half-pixel-centered bilinear sampling.
    pub fn resize_bilinear(&self, target_w: usize, target_h: usize) -> RgbImage {
        if self.width == target_w && self.height == target_h {
            return self.clone();
        }
        let mut out = vec![0u8; target_w * target_h * 3];
        let scale_x = self.width as f32 / target_w as f32;
        let scale_y = self.height as f32 / target_h as f32;
        let max_x = (self.width - 1) as f32;
        let max_y = (self.height - 1) as f32;

        for y in 0..target_h {
            let sy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, max_y);
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(self.height - 1);
            let fy = sy - y0 as f32;

            for x in 0..target_w {
                let sx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, max_x);
                let x0 = sx.floor() as usize;
                let x1 = (x0 + 1).min(self.width - 1);
                let fx = sx - x0 as f32;

                let p00 = (y0 * self.width + x0) * 3;
                let p01 = (y0 * self.width + x1) * 3;
                let p10 = (y1 * self.width + x0) * 3;
                let p11 = (y1 * self.width + x1) * 3;
                let dst = (y * target_w + x) * 3;

                for c in 0..3 {
                    let top =
                        self.data[p00 + c] as f32 * (1.0 - fx) + self.data[p01 + c] as f32 * fx;
                    let bot =
                        self.data[p10 + c] as f32 * (1.0 - fx) + self.data[p11 + c] as f32 * fx;
                    let val = top * (1.0 - fy) + bot * fy;
                    out[dst + c] = val.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        RgbImage {
            width: target_w,
            height: target_h,
            data: out,
        }
    }
}

/// Vision preprocessing parameters derived from `preprocessor_config.json` and the vision MXQ shape.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen2VlPreprocessConfig {
    pub patch_size: usize,
    pub merge_size: usize,
    pub temporal_patch_size: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
}

impl Qwen2VlPreprocessConfig {
    pub fn from_hf(pre: Option<&HfPreprocessorConfig>, vision_in_shape: [u32; 3]) -> Result<Self> {
        let patch_size = pre.and_then(|p| p.patch_size).unwrap_or(14);
        let merge_size = pre.and_then(|p| p.merge_size).unwrap_or(2);
        let temporal_patch_size = pre.and_then(|p| p.temporal_patch_size).unwrap_or(2);
        let image_mean = pre.and_then(|p| p.image_mean).unwrap_or(DEFAULT_CLIP_MEAN);
        let image_std = pre.and_then(|p| p.image_std).unwrap_or(DEFAULT_CLIP_STD);

        // Vision MXQ input layout: [gh2 * gw2 * patch_size, merge^2 * patch_size, temporal * 3]
        // Example for 224x224 Qwen2-VL-2B: [896, 56, 6] => 64 merged blocks (8x8), grid_h=16, grid_w=16.
        let h_in = vision_in_shape[0] as usize;
        let w_in = vision_in_shape[1] as usize;
        let c_in = vision_in_shape[2] as usize;
        if patch_size == 0
            || merge_size == 0
            || temporal_patch_size == 0
            || c_in != temporal_patch_size * 3
            || w_in != merge_size * merge_size * patch_size
            || !h_in.is_multiple_of(patch_size)
        {
            return Err(invalid(format!(
                "unsupported Qwen2-VL vision input shape {vision_in_shape:?} (patch={patch_size}, merge={merge_size}, pt={temporal_patch_size})"
            )));
        }
        let merged_blocks = h_in / patch_size;
        let side = (merged_blocks as f64).sqrt().round() as usize;
        if side * side != merged_blocks {
            return Err(invalid(format!(
                "non-square merged block count {merged_blocks} in Qwen2-VL vision input"
            )));
        }
        Ok(Self {
            patch_size,
            merge_size,
            temporal_patch_size,
            grid_h: side * merge_size,
            grid_w: side * merge_size,
            image_mean,
            image_std,
        })
    }

    pub fn num_merged_tokens(&self) -> usize {
        (self.grid_h / self.merge_size) * (self.grid_w / self.merge_size)
    }

    /// Resize, normalize, and pack an RGB image into the ARIES Qwen2-VL vision MXQ layout
    /// `[gh2 * gw2 * patch_size, merge_size^2 * patch_size, temporal_patch_size * 3]`.
    pub fn pack_image(&self, img: &RgbImage) -> Vec<f32> {
        let ph = self.patch_size;
        let pw = self.patch_size;
        let mh = self.merge_size;
        let mw = self.merge_size;
        let pt = self.temporal_patch_size;
        let gh2 = self.grid_h / mh;
        let gw2 = self.grid_w / mw;
        let target_h = self.grid_h * ph;
        let target_w = self.grid_w * pw;

        let resized = img.resize_bilinear(target_w, target_h);
        let out_h = gh2 * gw2 * ph;
        let out_w = mh * mw * pw;
        let out_c = pt * 3;
        let mut out = vec![0.0f32; out_h * out_w * out_c];

        for bh in 0..gh2 {
            for bw in 0..gw2 {
                let block_idx = bh * gw2 + bw;
                for py in 0..ph {
                    let out_row = block_idx * ph + py;
                    for sh in 0..mh {
                        let src_y = (bh * mh + sh) * ph + py;
                        for sw in 0..mw {
                            let sub_idx = sh * mw + sw;
                            for px in 0..pw {
                                let src_x = (bw * mw + sw) * pw + px;
                                let out_col = sub_idx * pw + px;
                                let src_off = (src_y * target_w + src_x) * 3;
                                let r = (resized.data[src_off] as f32 / 255.0 - self.image_mean[0])
                                    / self.image_std[0];
                                let g = (resized.data[src_off + 1] as f32 / 255.0
                                    - self.image_mean[1])
                                    / self.image_std[1];
                                let b = (resized.data[src_off + 2] as f32 / 255.0
                                    - self.image_mean[2])
                                    / self.image_std[2];
                                let dst_off = (out_row * out_w + out_col) * out_c;
                                for t in 0..pt {
                                    out[dst_off + t * 3] = r;
                                    out[dst_off + t * 3 + 1] = g;
                                    out[dst_off + t * 3 + 2] = b;
                                }
                            }
                        }
                    }
                }
            }
        }
        out
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VlmGenerationResult {
    pub vision_ms: f64,
    pub num_vision_tokens: usize,
    pub vision_core_mode: CoreMode,
    pub llm: LlmGenerationResult,
}

/// End-to-end pure-Rust Vision-Language Model runner on ARIES (vision `.mxq` + text `.mxq`).
pub struct VlmRunner {
    vision_model: Arc<LoadedModel>,
    preprocess: Qwen2VlPreprocessConfig,
    llm: LlmRunner,
    vision_start_token_id: u32,
    vision_end_token_id: u32,
    image_token_id: u32,
}

impl VlmRunner {
    pub fn load<P: AsRef<Path>>(
        runtime: &AriesRuntime,
        bundle_dir: P,
        mode_override: Option<CoreMode>,
    ) -> Result<Self> {
        let package = MxqPackage::open(bundle_dir.as_ref())?;
        let vision_path = package
            .vision_mxq_path
            .clone()
            .ok_or_else(|| invalid("bundle has no vision_config.mxq_path"))?;
        let config = package
            .config
            .clone()
            .ok_or_else(|| invalid("missing config.json"))?;
        let pre_cfg = match &package.preprocessor_config {
            Some(path) => Some(serde_json::from_slice::<HfPreprocessorConfig>(
                &std::fs::read(path)?,
            )?),
            None => None,
        };

        let vision_mode = match mode_override {
            Some(m) => Some(m),
            None => config
                .vision_config
                .as_ref()
                .and_then(|v| v.core_mode.as_deref())
                .and_then(CoreMode::from_str_name),
        };
        let vision_model = runtime.load_mxq(&vision_path, vision_mode)?;
        let vision_in = vision_model
            .input_descs()
            .first()
            .ok_or_else(|| invalid("vision model declares no inputs"))?;
        let vision_out = vision_model
            .output_descs()
            .first()
            .ok_or_else(|| invalid("vision model declares no outputs"))?;
        let preprocess =
            Qwen2VlPreprocessConfig::from_hf(pre_cfg.as_ref(), vision_in.logical_shape)?;

        let llm = LlmRunner::load(runtime, bundle_dir, mode_override)?;
        let expected_tokens = preprocess.num_merged_tokens();
        let expected_hidden = llm.hidden_size();
        if vision_out.logical_elements() != expected_tokens * expected_hidden {
            return Err(invalid(format!(
                "vision output elements {} != {} merged tokens x hidden {}",
                vision_out.logical_elements(),
                expected_tokens,
                expected_hidden
            )));
        }

        Ok(Self {
            vision_model,
            preprocess,
            llm,
            vision_start_token_id: config.vision_start_token_id.unwrap_or(151_652),
            vision_end_token_id: config.vision_end_token_id.unwrap_or(151_653),
            image_token_id: config.image_token_id.unwrap_or(151_655),
        })
    }

    pub fn vision_model(&self) -> &Arc<LoadedModel> {
        &self.vision_model
    }

    pub fn llm(&self) -> &LlmRunner {
        &self.llm
    }

    pub fn llm_mut(&mut self) -> &mut LlmRunner {
        &mut self.llm
    }

    pub fn preprocess_config(&self) -> &Qwen2VlPreprocessConfig {
        &self.preprocess
    }

    /// Encode an RGB image on the NPU vision transformer, returning `[num_vision_tokens, hidden]`.
    pub fn encode_image(&self, img: &RgbImage) -> Result<(Vec<f32>, f64)> {
        let start = Instant::now();
        let packed = self.preprocess.pack_image(img);
        let res = self.vision_model.infer_f32(&packed, None, None)?;
        let vision_ms = start.elapsed().as_secs_f64() * 1000.0;
        let out = res
            .outputs
            .into_iter()
            .next()
            .ok_or_else(|| invalid("vision encoder returned no output tensor"))?;
        Ok((out, vision_ms))
    }

    /// Build Qwen2-VL chat prompt token IDs with `num_vision_tokens` `<|image_pad|>` slots.
    pub fn build_prompt_tokens(
        &self,
        prompt: &str,
        system_prompt: Option<&str>,
    ) -> Result<Vec<u32>> {
        let sys = system_prompt.unwrap_or("You are a helpful assistant.");
        let tok = self.llm.tokenizer();
        let prefix = format!("<|im_start|>system\n{sys}<|im_end|>\n<|im_start|>user\n");
        let suffix = format!("{prompt}<|im_end|>\n<|im_start|>assistant\n");

        let mut ids = tok.encode(&prefix)?;
        ids.push(self.vision_start_token_id);
        let n_vis = self.preprocess.num_merged_tokens();
        ids.extend(std::iter::repeat_n(self.image_token_id, n_vis));
        ids.push(self.vision_end_token_id);
        ids.extend(tok.encode(&suffix)?);
        Ok(ids)
    }

    /// Run multimodal image encoding + embedding splice + autoregressive text generation on NPU.
    /// Decode past end-of-sequence ids until `max_new_tokens` (fixed-length benchmarks).
    pub fn set_ignore_eos(&mut self, on: bool) {
        self.llm.set_ignore_eos(on);
    }

    pub fn generate(
        &mut self,
        img: &RgbImage,
        prompt: &str,
        system_prompt: Option<&str>,
        params: &GenerationParams,
    ) -> Result<VlmGenerationResult> {
        let (vision_embeds, vision_ms) = self.encode_image(img)?;
        let prompt_tokens = self.build_prompt_tokens(prompt, system_prompt)?;
        let hidden = self.llm.hidden_size();
        let mut prompt_embeds = self.llm.lookup_embeddings(&prompt_tokens)?;

        // Splice NPU vision embeddings directly into `<|image_pad|>` positions.
        let mut vis_idx = 0usize;
        let n_vis = self.preprocess.num_merged_tokens();
        for (pos, &tid) in prompt_tokens.iter().enumerate() {
            if tid == self.image_token_id && vis_idx < n_vis {
                let dst = &mut prompt_embeds[pos * hidden..(pos + 1) * hidden];
                let src = &vision_embeds[vis_idx * hidden..(vis_idx + 1) * hidden];
                dst.copy_from_slice(src);
                vis_idx += 1;
            }
        }
        if vis_idx != n_vis {
            return Err(invalid(format!(
                "spliced {vis_idx} vision tokens, expected {n_vis}"
            )));
        }

        let llm_res =
            self.llm
                .generate_from_embeddings(prompt, prompt_tokens, &prompt_embeds, params)?;
        Ok(VlmGenerationResult {
            vision_ms,
            num_vision_tokens: n_vis,
            vision_core_mode: self.vision_model.mode(),
            llm: llm_res,
        })
    }
}

/// Decoded 7-DoF continuous robot action produced by a Vision-Language-Action (VLA) policy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VlaAction {
    /// Normalized actions in `[-1.0, 1.0]` across `[dx, dy, dz, droll, dpitch, dyaw, gripper]`.
    pub normalized: Vec<f32>,
    /// Unnormalized physical actions scaled by per-axis `[min, max]` bounds.
    pub unnormalized: Vec<f32>,
    /// Source action token IDs emitted by the VLM backbone.
    pub token_ids: Vec<u32>,
}

/// OpenVLA / RT-2 discrete action-bin decoder mapping the final `num_bins` vocabulary tokens
/// generated by a `VlmRunner` backbone to continuous robot control commands.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VlaActionDecoder {
    pub vocab_size: u32,
    pub num_bins: usize,
    pub action_bounds: Vec<(f32, f32)>,
}

impl VlaActionDecoder {
    pub fn default_7dof(vocab_size: u32) -> Self {
        Self {
            vocab_size,
            num_bins: 256,
            action_bounds: vec![(-1.0, 1.0); 7],
        }
    }

    /// Decode `action_bounds.len()` discrete action tokens from `[vocab_size - num_bins, vocab_size)`
    /// into normalized `[-1, 1]` and physical `[min, max]` continuous commands.
    pub fn decode_tokens(&self, tokens: &[u32]) -> Result<VlaAction> {
        let dof = self.action_bounds.len();
        if self.num_bins < 2 || u32::try_from(self.num_bins).is_err() {
            return Err(invalid("VLA num_bins must be >= 2"));
        }
        if tokens.len() < dof {
            return Err(invalid(format!(
                "VLA expected at least {dof} action tokens, got {}",
                tokens.len()
            )));
        }
        let bin_start = self
            .vocab_size
            .checked_sub(self.num_bins as u32)
            .ok_or_else(|| invalid("VLA num_bins exceeds vocab_size"))?;
        let denom = (self.num_bins - 1) as f32;
        let mut normalized = Vec::with_capacity(dof);
        let mut unnormalized = Vec::with_capacity(dof);
        for (&tid, &(lo, hi)) in tokens[..dof].iter().zip(&self.action_bounds) {
            if tid < bin_start || tid >= self.vocab_size {
                return Err(invalid(format!(
                    "token {tid} outside VLA action bin range [{bin_start}, {})",
                    self.vocab_size
                )));
            }
            // OpenVLA convention: highest vocab IDs map downwards or upwards linearly across [-1, 1].
            let bin = (self.vocab_size - 1 - tid) as f32;
            let norm = -1.0 + 2.0 * (bin / denom);
            let phys = lo + ((norm + 1.0) * 0.5) * (hi - lo);
            normalized.push(norm);
            unnormalized.push(phys);
        }
        Ok(VlaAction {
            normalized,
            unnormalized,
            token_ids: tokens[..dof].to_vec(),
        })
    }

    /// Encode continuous normalized `[-1.0, 1.0]` actions into discrete action token IDs.
    pub fn encode_normalized(&self, normalized: &[f32]) -> Result<Vec<u32>> {
        if self.num_bins < 2 || self.vocab_size < self.num_bins as u32 {
            return Err(invalid("invalid VLA bin configuration"));
        }
        let denom = (self.num_bins - 1) as f32;
        let mut tokens = Vec::with_capacity(normalized.len());
        for &v in normalized {
            let bin = (((v.clamp(-1.0, 1.0) + 1.0) * 0.5) * denom)
                .round()
                .clamp(0.0, denom) as u32;
            tokens.push(self.vocab_size - 1 - bin);
        }
        Ok(tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ppm_bmp_resize_and_qwen2_vl_patch_packing() {
        // 1) PPM roundtrip
        let mut ppm = b"P6\n# comment\n2 2\n255\n".to_vec();
        ppm.extend_from_slice(&[255, 0, 0, 0, 255, 0, 0, 0, 255, 128, 128, 128]);
        let img = RgbImage::from_ppm(&ppm).expect("ppm decode");
        assert_eq!((img.width, img.height), (2, 2));
        assert_eq!(&img.data[0..3], &[255, 0, 0]);

        // 2) Bilinear resize and Qwen2-VL [896, 56, 6] patch layout check
        let pre = Qwen2VlPreprocessConfig::from_hf(None, [896, 56, 6]).expect("preprocess config");
        assert_eq!(
            (pre.grid_h, pre.grid_w, pre.num_merged_tokens()),
            (16, 16, 64)
        );
        let full = RgbImage::synthetic(224, 224);
        let packed = pre.pack_image(&full);
        assert_eq!(packed.len(), 896 * 56 * 6);
        // Temporal frames 0 and 1 must be identical for a static image
        for px in 0..(896 * 56) {
            let o = px * 6;
            assert_eq!(&packed[o..o + 3], &packed[o + 3..o + 6]);
        }
        // Check exact mapping of block (bh=1, bw=2), sub-patch (sh=1, sw=0), pixel (py=3, px=5)
        let (bh, bw, sh, sw, py, px) = (1usize, 2usize, 1usize, 0usize, 3usize, 5usize);
        let src_y = (bh * 2 + sh) * 14 + py;
        let src_x = (bw * 2 + sw) * 14 + px;
        let out_row = (bh * 8 + bw) * 14 + py;
        let out_col = (sh * 2 + sw) * 14 + px;
        let dst_off = (out_row * 56 + out_col) * 6;
        let src_off = (src_y * 224 + src_x) * 3;
        let expected_r =
            (full.data[src_off] as f32 / 255.0 - DEFAULT_CLIP_MEAN[0]) / DEFAULT_CLIP_STD[0];
        assert!((packed[dst_off] - expected_r).abs() < 1e-6);
    }

    #[test]
    fn vla_action_bin_roundtrip() {
        let mut dec = VlaActionDecoder::default_7dof(151_936);
        dec.action_bounds[6] = (0.0, 1.0); // gripper [0, 1]
        let input = [-1.0, -0.5, 0.0, 0.25, 0.5, 1.0, 1.0];
        let toks = dec.encode_normalized(&input).expect("encode");
        assert_eq!(toks.len(), 7);
        let act = dec.decode_tokens(&toks).expect("decode");
        for (a, b) in act.normalized.iter().zip(input.iter()) {
            assert!((a - b).abs() < 0.01, "norm {a} vs {b}");
        }
        assert!((act.unnormalized[6] - 1.0).abs() < 0.01);
        assert!(dec.decode_tokens(&[0; 7]).is_err());
    }
}
