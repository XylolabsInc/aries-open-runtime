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
const PNG_MAGIC: [u8; 8] = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];
const JPEG_MAGIC: [u8; 3] = [0xFF, 0xD8, 0xFF];
const MAX_IMAGE_DIM: usize = 16_384;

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

    /// Load a PNG, JPEG, binary PPM (`P6`), or uncompressed 24/32-bit BMP image from disk.
    ///
    /// Format is detected from magic bytes. EXIF orientation is not applied.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        Self::from_file_within(path, usize::MAX)
    }

    /// [`Self::from_file`] for a caller that refuses images wider or higher than `limit`. PNG and
    /// JPEG are refused from their header, before memory for the pixels is allocated.
    pub fn from_file_within<P: AsRef<Path>>(path: P, limit: usize) -> Result<Self> {
        let bytes = std::fs::read(path.as_ref())?;
        if bytes.starts_with(&PNG_MAGIC) {
            return Self::decode_png(&bytes, limit.min(MAX_IMAGE_DIM));
        }
        if bytes.starts_with(&JPEG_MAGIC) {
            return Self::decode_jpeg(&bytes, limit.min(MAX_IMAGE_DIM));
        }
        if bytes.starts_with(b"P6") {
            return Self::from_ppm(&bytes)?.within(limit);
        }
        if bytes.starts_with(b"BM") {
            return Self::from_bmp(&bytes)?.within(limit);
        }
        Err(invalid(format!(
            "unsupported image format for '{}' (supported: .png, .jpg/.jpeg, P6 .ppm, uncompressed 24/32-bit .bmp)",
            path.as_ref().display()
        )))
    }

    fn within(self, limit: usize) -> Result<Self> {
        if self.width > limit || self.height > limit {
            return Err(invalid(format!(
                "image dimensions {}x{} exceed limit {limit}x{limit}",
                self.width, self.height
            )));
        }
        Ok(self)
    }

    /// Parse a PNG image buffer into 8-bit RGB.
    ///
    /// Expands palette and 1-, 2-, and 4-bit grayscale inputs to 8 bits, replicates grayscale
    /// to RGB, drops alpha without blending, and uses the default image for animated PNGs.
    /// Rejects 16-bit PNGs. EXIF orientation is not applied.
    pub fn from_png(bytes: &[u8]) -> Result<Self> {
        Self::decode_png(bytes, MAX_IMAGE_DIM)
    }

    fn decode_png(bytes: &[u8], limit: usize) -> Result<Self> {
        let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
        decoder.set_transformations(png::Transformations::EXPAND);
        let mut reader = decoder
            .read_info()
            .map_err(|e| invalid(format!("PNG decode failed: {e}")))?;

        let info = reader.info();
        let width = usize::try_from(info.width).map_err(|_| invalid("PNG dimensions overflow"))?;
        let height =
            usize::try_from(info.height).map_err(|_| invalid("PNG dimensions overflow"))?;
        if width == 0 || height == 0 {
            return Err(invalid(format!("invalid PNG dimensions {width}x{height}")));
        }
        if width > limit || height > limit {
            return Err(invalid(format!(
                "PNG dimensions {width}x{height} exceed limit {limit}x{limit}"
            )));
        }
        if info.bit_depth == png::BitDepth::Sixteen {
            return Err(invalid("unsupported 16-bit PNG image"));
        }

        let (out_color, out_depth) = reader.output_color_type();
        if out_depth != png::BitDepth::Eight {
            return Err(invalid(format!(
                "unsupported PNG output bit depth: {out_depth:?}"
            )));
        }
        let channels = match out_color {
            png::ColorType::Grayscale => 1usize,
            png::ColorType::GrayscaleAlpha => 2,
            png::ColorType::Rgb => 3,
            png::ColorType::Rgba => 4,
            png::ColorType::Indexed => {
                return Err(invalid("PNG decode failed: indexed color was not expanded"));
            }
        };
        let pixel_count = width
            .checked_mul(height)
            .ok_or_else(|| invalid("PNG dimensions overflow"))?;
        let expected_raw = pixel_count
            .checked_mul(channels)
            .ok_or_else(|| invalid("PNG dimensions overflow"))?;
        let expected_rgb = pixel_count
            .checked_mul(3)
            .ok_or_else(|| invalid("PNG dimensions overflow"))?;
        let max_buf = limit
            .checked_mul(limit)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| invalid("PNG dimensions overflow"))?;
        let buf_size = reader
            .output_buffer_size()
            .ok_or_else(|| invalid("PNG output buffer size overflow"))?;
        if buf_size < expected_raw || buf_size > max_buf {
            return Err(invalid(format!(
                "PNG decode failed: unexpected output buffer size {buf_size} for {width}x{height}"
            )));
        }

        let mut raw = vec![0u8; buf_size];
        let frame = reader
            .next_frame(&mut raw)
            .map_err(|e| invalid(format!("PNG decode failed: {e}")))?;
        let frame_w =
            usize::try_from(frame.width).map_err(|_| invalid("PNG frame dimensions overflow"))?;
        let frame_h =
            usize::try_from(frame.height).map_err(|_| invalid("PNG frame dimensions overflow"))?;
        if frame_w != width || frame_h != height {
            return Err(invalid(format!(
                "PNG decode failed: frame dimensions {frame_w}x{frame_h} do not match header {width}x{height}"
            )));
        }
        if frame.bit_depth != png::BitDepth::Eight {
            return Err(invalid(format!(
                "unsupported PNG frame bit depth: {:?}",
                frame.bit_depth
            )));
        }
        if frame.color_type != out_color {
            return Err(invalid(format!(
                "PNG decode failed: unexpected frame color type {:?}",
                frame.color_type
            )));
        }
        let frame_len = frame.buffer_size();
        if frame_len != expected_raw || frame_len > raw.len() {
            return Err(invalid(format!(
                "PNG decode failed: expected {expected_raw} bytes, got {frame_len}"
            )));
        }

        let rgb = match out_color {
            png::ColorType::Rgb => {
                raw.truncate(expected_rgb);
                raw
            }
            png::ColorType::Rgba => {
                let mut out = Vec::with_capacity(expected_rgb);
                for px in raw[..frame_len].as_chunks::<4>().0 {
                    out.extend_from_slice(&px[..3]);
                }
                out
            }
            png::ColorType::Grayscale => {
                let mut out = Vec::with_capacity(expected_rgb);
                for &g in &raw[..frame_len] {
                    out.extend_from_slice(&[g, g, g]);
                }
                out
            }
            png::ColorType::GrayscaleAlpha => {
                let mut out = Vec::with_capacity(expected_rgb);
                for px in raw[..frame_len].as_chunks::<2>().0 {
                    out.extend_from_slice(&[px[0], px[0], px[0]]);
                }
                out
            }
            png::ColorType::Indexed => {
                return Err(invalid("PNG decode failed: indexed color was not expanded"));
            }
        };
        Self::new(width, height, rgb)
    }

    /// Parse a JPEG image buffer into 8-bit RGB.
    ///
    /// Decodes color and grayscale images to RGB and rejects CMYK and YCCK inputs.
    /// EXIF orientation is not applied.
    pub fn from_jpeg(bytes: &[u8]) -> Result<Self> {
        Self::decode_jpeg(bytes, MAX_IMAGE_DIM)
    }

    fn decode_jpeg(bytes: &[u8], limit: usize) -> Result<Self> {
        use zune_jpeg::JpegDecoder;
        use zune_jpeg::zune_core::bytestream::ZCursor;
        use zune_jpeg::zune_core::colorspace::ColorSpace;
        use zune_jpeg::zune_core::options::DecoderOptions;

        let options = DecoderOptions::default()
            .set_max_width(limit)
            .set_max_height(limit)
            // without it a cut-off file decodes with the missing part filled in
            .set_strict_mode(true)
            .jpeg_set_out_colorspace(ColorSpace::RGB);
        let mut decoder = JpegDecoder::new_with_options(ZCursor::new(bytes), options);
        decoder
            .decode_headers()
            .map_err(|e| invalid(format!("JPEG decode failed: {e}")))?;
        let info = decoder
            .info()
            .ok_or_else(|| invalid("JPEG decode failed: missing image info"))?;
        let width = usize::from(info.width);
        let height = usize::from(info.height);
        if width == 0 || height == 0 {
            return Err(invalid(format!("invalid JPEG dimensions {width}x{height}")));
        }
        if width > limit || height > limit {
            return Err(invalid(format!(
                "JPEG dimensions {width}x{height} exceed limit {limit}x{limit}"
            )));
        }
        if matches!(
            decoder.input_colorspace(),
            Some(ColorSpace::CMYK | ColorSpace::YCCK)
        ) || info.components == 4
        {
            return Err(invalid("unsupported JPEG colorspace (CMYK/YCCK)"));
        }
        if info.components != 1 && info.components != 3 {
            return Err(invalid(format!(
                "unsupported JPEG component count {}",
                info.components
            )));
        }
        let pixel_count = width
            .checked_mul(height)
            .ok_or_else(|| invalid("JPEG dimensions overflow"))?;
        let expected_rgb = pixel_count
            .checked_mul(3)
            .ok_or_else(|| invalid("JPEG dimensions overflow"))?;

        let pixels = decoder
            .decode()
            .map_err(|e| invalid(format!("JPEG decode failed: {e}")))?;
        let rgb = if pixels.len() == expected_rgb {
            pixels
        } else if info.components == 1 && pixels.len() == pixel_count {
            let mut out = Vec::with_capacity(expected_rgb);
            for y in pixels {
                out.extend_from_slice(&[y, y, y]);
            }
            out
        } else {
            return Err(invalid(format!(
                "JPEG decode failed: unexpected output length {} for {width}x{height}",
                pixels.len()
            )));
        };
        Self::new(width, height, rgb)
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

    fn encode_test_png(
        width: u32,
        height: u32,
        color: png::ColorType,
        depth: png::BitDepth,
        data: &[u8],
    ) -> Vec<u8> {
        let mut out = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut out, width, height);
            encoder.set_color(color);
            encoder.set_depth(depth);
            let mut writer = encoder.write_header().expect("png header");
            writer.write_image_data(data).expect("png data");
            writer.finish().expect("png finish");
        }
        out
    }

    fn png_crc32(chunk_type: &[u8; 4], payload: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in chunk_type.iter().chain(payload.iter()) {
            crc ^= u32::from(b);
            for _ in 0..8 {
                if crc & 1 != 0 {
                    crc = (crc >> 1) ^ 0xEDB8_8320;
                } else {
                    crc >>= 1;
                }
            }
        }
        !crc
    }

    fn push_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], payload: &[u8]) {
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        out.extend_from_slice(chunk_type);
        out.extend_from_slice(payload);
        out.extend_from_slice(&png_crc32(chunk_type, payload).to_be_bytes());
    }

    /// Minimal valid 1x1 baseline grayscale JPEG (level-shifted DC 0 => pixel 128).
    fn minimal_1x1_gray_jpeg() -> Vec<u8> {
        let mut out = Vec::new();
        // SOI + JFIF APP0
        out.extend_from_slice(&[
            0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0x00, 0x01, 0x01, 0x00,
            0x00, 0x01, 0x00, 0x01, 0x00, 0x00,
        ]);
        // DQT table 0 (8-bit, all 1s)
        out.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
        out.extend_from_slice(&[1u8; 64]);
        // SOF0: 8-bit, 1x1, 1 component (id=1, 1x1, qtable=0)
        out.extend_from_slice(&[
            0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x01, 0x00, 0x01, 0x01, 0x01, 0x11, 0x00,
        ]);
        // DHT DC table 0: 1 code of length 1 (bit '0' => symbol 0x00)
        out.extend_from_slice(&[
            0xFF, 0xC4, 0x00, 0x14, 0x00, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00,
        ]);
        // DHT AC table 0: 1 code of length 1 (bit '0' => symbol 0x00 EOB)
        out.extend_from_slice(&[
            0xFF, 0xC4, 0x00, 0x14, 0x10, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00,
        ]);
        // SOS: 1 component (id=1, td=0, ta=0), Ss=0, Se=63, Ah=0, Al=0
        out.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00]);
        // Scan data: DC=0 ('0'), AC=EOB ('0'), 6 padding '1' bits => 0x3F; then EOI
        out.extend_from_slice(&[0x3F, 0xFF, 0xD9]);
        out
    }

    #[test]
    fn png_formats_and_16bit_rejection() {
        // RGB8
        let rgb = encode_test_png(
            2,
            1,
            png::ColorType::Rgb,
            png::BitDepth::Eight,
            &[10, 20, 30, 40, 50, 60],
        );
        let img = RgbImage::from_png(&rgb).expect("rgb8 png");
        assert_eq!((img.width, img.height), (2, 1));
        assert_eq!(img.data, [10, 20, 30, 40, 50, 60]);

        // RGBA8 drops alpha without blending
        let rgba = encode_test_png(
            2,
            1,
            png::ColorType::Rgba,
            png::BitDepth::Eight,
            &[11, 22, 33, 0, 44, 55, 66, 128],
        );
        let img = RgbImage::from_png(&rgba).expect("rgba8 png");
        assert_eq!(img.data, [11, 22, 33, 44, 55, 66]);

        // Grayscale 8-bit -> R = G = B
        let gray8 = encode_test_png(
            2,
            1,
            png::ColorType::Grayscale,
            png::BitDepth::Eight,
            &[7, 200],
        );
        let img = RgbImage::from_png(&gray8).expect("gray8 png");
        assert_eq!(img.data, [7, 7, 7, 200, 200, 200]);

        // GrayscaleAlpha 8-bit -> R = G = B, alpha dropped
        let ga8 = encode_test_png(
            2,
            1,
            png::ColorType::GrayscaleAlpha,
            png::BitDepth::Eight,
            &[90, 0, 180, 255],
        );
        let img = RgbImage::from_png(&ga8).expect("gray-alpha8 png");
        assert_eq!(img.data, [90, 90, 90, 180, 180, 180]);

        // 1-bit grayscale expands to 0 and 255
        let gray1 = encode_test_png(
            2,
            1,
            png::ColorType::Grayscale,
            png::BitDepth::One,
            &[0b1000_0000],
        );
        let img = RgbImage::from_png(&gray1).expect("gray1 png");
        assert_eq!(img.data, [255, 255, 255, 0, 0, 0]);

        // 16-bit PNG is refused
        let rgb16 = encode_test_png(
            1,
            1,
            png::ColorType::Rgb,
            png::BitDepth::Sixteen,
            &[0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC],
        );
        let err = RgbImage::from_png(&rgb16).expect_err("16-bit png must fail");
        let msg = err.to_string();
        assert!(
            msg.contains("PNG") && msg.contains("16-bit"),
            "unexpected error: {msg}"
        );
    }

    #[test]
    fn from_file_detects_magic_bytes() {
        let dir = std::env::temp_dir();
        let pid = std::process::id();

        let png_path = dir.join(format!("aries_rt_magic_png_{pid}.bin"));
        let jpg_path = dir.join(format!("aries_rt_magic_jpg_{pid}.bin"));
        let ppm_path = dir.join(format!("aries_rt_magic_ppm_{pid}.bin"));
        let bad_path = dir.join(format!("aries_rt_magic_bad_{pid}.bin"));

        let png_bytes = encode_test_png(
            1,
            1,
            png::ColorType::Rgb,
            png::BitDepth::Eight,
            &[12, 34, 56],
        );
        let jpg_bytes = minimal_1x1_gray_jpeg();
        let ppm_bytes = b"P6\n1 1\n255\n\x01\x02\x03";

        std::fs::write(&png_path, &png_bytes).expect("write png");
        std::fs::write(&jpg_path, &jpg_bytes).expect("write jpg");
        std::fs::write(&ppm_path, ppm_bytes).expect("write ppm");
        std::fs::write(&bad_path, b"NOT_AN_IMAGE").expect("write bad");

        let png_img = RgbImage::from_file(&png_path).expect("from_file png");
        assert_eq!((png_img.width, png_img.height), (1, 1));
        assert_eq!(png_img.data, [12, 34, 56]);

        let jpg_img = RgbImage::from_file(&jpg_path).expect("from_file jpg");
        assert_eq!((jpg_img.width, jpg_img.height), (1, 1));
        assert_eq!(jpg_img.data.len(), 3);
        assert_eq!(jpg_img.data[0], jpg_img.data[1]);
        assert_eq!(jpg_img.data[1], jpg_img.data[2]);

        let ppm_img = RgbImage::from_file(&ppm_path).expect("from_file ppm");
        assert_eq!(ppm_img.data, [1, 2, 3]);

        let err = RgbImage::from_file(&bad_path).expect_err("unknown magic must fail");
        let msg = err.to_string();
        assert!(
            msg.contains(".png") && msg.contains(".jpg"),
            "unexpected error: {msg}"
        );

        let _ = std::fs::remove_file(&png_path);
        let _ = std::fs::remove_file(&jpg_path);
        let _ = std::fs::remove_file(&ppm_path);
        let _ = std::fs::remove_file(&bad_path);
    }

    #[test]
    fn truncated_png_and_jpeg_fail() {
        let png_bytes = encode_test_png(
            4,
            4,
            png::ColorType::Rgb,
            png::BitDepth::Eight,
            &[42u8; 4 * 4 * 3],
        );
        let png_err = RgbImage::from_png(&png_bytes[..png_bytes.len() / 2])
            .expect_err("truncated png must fail");
        assert!(
            png_err.to_string().contains("PNG"),
            "unexpected error: {png_err}"
        );

        let jpg_bytes = minimal_1x1_gray_jpeg();
        let jpg_err = RgbImage::from_jpeg(&jpg_bytes[..jpg_bytes.len() - 3])
            .expect_err("truncated jpeg must fail");
        assert!(
            jpg_err.to_string().contains("JPEG"),
            "unexpected error: {jpg_err}"
        );

        let hdr_err = RgbImage::from_jpeg(&[0xFF, 0xD8, 0xFF, 0xE0, 0x00])
            .expect_err("truncated jpeg header must fail");
        assert!(
            hdr_err.to_string().contains("JPEG"),
            "unexpected error: {hdr_err}"
        );
    }

    #[test]
    fn oversized_png_header_is_refused() {
        // 1) Valid IHDR claiming 100000x100000 followed by an empty IDAT chunk (refused before alloc)
        let mut huge = PNG_MAGIC.to_vec();
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&100_000u32.to_be_bytes());
        ihdr.extend_from_slice(&100_000u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB, standard deflate/filter/non-interlaced
        push_png_chunk(&mut huge, b"IHDR", &ihdr);
        push_png_chunk(&mut huge, b"IDAT", &[]);
        push_png_chunk(&mut huge, b"IEND", &[]);

        let err = RgbImage::from_png(&huge).expect_err("huge PNG header must fail");
        let msg = err.to_string();
        assert!(msg.contains("PNG"), "unexpected error: {msg}");

        // 2) Valid encoded PNG just above the 16384 limit
        let over_width = encode_test_png(
            (MAX_IMAGE_DIM + 1) as u32,
            1,
            png::ColorType::Grayscale,
            png::BitDepth::Eight,
            &[0u8; MAX_IMAGE_DIM + 1],
        );
        let err = RgbImage::from_png(&over_width).expect_err("width > 16384 must fail");
        let msg = err.to_string();
        assert!(
            msg.contains("PNG") && msg.contains("16384"),
            "unexpected error: {msg}"
        );

        // 3) A caller's lower limit, for every format
        let gray = |w: u32| {
            let raw = vec![0u8; w as usize];
            encode_test_png(w, 1, png::ColorType::Grayscale, png::BitDepth::Eight, &raw)
        };
        let ppm = |w: usize| [format!("P6 {w} 1 255\n").as_bytes(), &vec![0u8; 3 * w]].concat();
        let path = std::env::temp_dir().join(format!("aries_vlm_limit_{}", std::process::id()));
        for (fits, over) in [(gray(100), gray(101)), (ppm(100), ppm(101))] {
            std::fs::write(&path, fits).unwrap();
            RgbImage::from_file_within(&path, 100).unwrap();
            std::fs::write(&path, over).unwrap();
            let err = RgbImage::from_file_within(&path, 100)
                .unwrap_err()
                .to_string();
            assert!(err.contains("exceed limit 100x100"), "{err}");
            RgbImage::from_file(&path).unwrap();
        }
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn cmyk_jpeg_is_refused() {
        let mut out = Vec::new();
        out.extend_from_slice(&[0xFF, 0xD8]);
        out.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
        out.extend_from_slice(&[1u8; 64]);
        // SOF0: 8-bit, 1x1, 4 components (CMYK)
        out.extend_from_slice(&[
            0xFF, 0xC0, 0x00, 0x14, 0x08, 0x00, 0x01, 0x00, 0x01, 0x04, 0x01, 0x11, 0x00, 0x02,
            0x11, 0x00, 0x03, 0x11, 0x00, 0x04, 0x11, 0x00,
        ]);
        out.extend_from_slice(&[
            0xFF, 0xC4, 0x00, 0x14, 0x00, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00,
        ]);
        out.extend_from_slice(&[
            0xFF, 0xC4, 0x00, 0x14, 0x10, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00,
        ]);
        out.extend_from_slice(&[
            0xFF, 0xDA, 0x00, 0x0E, 0x04, 0x01, 0x00, 0x02, 0x00, 0x03, 0x00, 0x04, 0x00, 0x00,
            0x3F, 0x00,
        ]);
        out.extend_from_slice(&[0x00, 0xFF, 0xD9]);

        let err = RgbImage::from_jpeg(&out).expect_err("CMYK JPEG must fail");
        let msg = err.to_string();
        assert!(
            msg.contains("JPEG") && msg.contains("CMYK"),
            "unexpected error: {msg}"
        );
    }

    #[test]
    fn reference_images_match_pillow() {
        #[derive(Deserialize)]
        struct ImageRefEntry {
            file: String,
            width: usize,
            height: usize,
        }

        let ref_dir = match std::env::var("ARIES_IMAGE_REFS") {
            Ok(v) if !v.is_empty() => std::path::PathBuf::from(v),
            _ => return,
        };
        let manifest_path = ref_dir.join("image_refs.json");
        let manifest_bytes = std::fs::read(&manifest_path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", manifest_path.display()));
        let entries: Vec<ImageRefEntry> = serde_json::from_slice(&manifest_bytes)
            .unwrap_or_else(|e| panic!("failed to parse {}: {e}", manifest_path.display()));
        assert!(!entries.is_empty(), "image_refs.json must not be empty");

        for entry in entries {
            let img_path = ref_dir.join(&entry.file);
            let rgb_path = ref_dir.join(format!("{}.rgb", entry.file));
            let decoded = RgbImage::from_file(&img_path)
                .unwrap_or_else(|e| panic!("failed to decode {}: {e}", entry.file));
            assert_eq!(
                (decoded.width, decoded.height),
                (entry.width, entry.height),
                "dimension mismatch for {}",
                entry.file
            );
            let expected = std::fs::read(&rgb_path)
                .unwrap_or_else(|e| panic!("failed to read {}: {e}", rgb_path.display()));
            assert_eq!(
                decoded.data.len(),
                expected.len(),
                "byte length mismatch for {}",
                entry.file
            );

            // every cut-off copy is refused, as Pillow does
            let whole = std::fs::read(&img_path).expect("reference file");
            for keep in [whole.len() / 3, whole.len() / 2, whole.len() * 9 / 10] {
                let cut = if entry.file.ends_with(".png") {
                    RgbImage::from_png(&whole[..keep])
                } else {
                    RgbImage::from_jpeg(&whole[..keep])
                };
                assert!(
                    cut.is_err(),
                    "{} cut to {keep} bytes was accepted",
                    entry.file
                );
            }

            let lower = entry.file.to_ascii_lowercase();
            if lower.ends_with(".png") {
                assert_eq!(
                    decoded.data, expected,
                    "PNG pixel mismatch for {}",
                    entry.file
                );
            } else if lower.ends_with(".jpg") || lower.ends_with(".jpeg") {
                let mut max_diff = 0u8;
                let mut sum_diff = 0u64;
                for (&a, &b) in decoded.data.iter().zip(expected.iter()) {
                    let diff = a.abs_diff(b);
                    if diff > max_diff {
                        max_diff = diff;
                    }
                    sum_diff += u64::from(diff);
                }
                let mean_diff = if expected.is_empty() {
                    0.0
                } else {
                    sum_diff as f64 / expected.len() as f64
                };
                println!(
                    "JPEG {}: max_abs_diff={}, mean_abs_diff={:.4}",
                    entry.file, max_diff, mean_diff
                );
                assert!(
                    max_diff <= 8,
                    "JPEG {} max absolute difference {} exceeds 8 (mean {:.4})",
                    entry.file,
                    max_diff,
                    mean_diff
                );
            } else {
                assert_eq!(decoded.data, expected, "pixel mismatch for {}", entry.file);
            }
        }
    }
}
