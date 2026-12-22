// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust Gemma 4 multimodal encoder runner (`gemma4_vision`, `gemma4_audio`,
//! `gemma4_unified_mm`) for Mobilint ARIES / MLA100 `.mxqpack` sidecar bundles.
//!
//! Supports `PackBackend::Device` (`/dev/aries0`), `PackBackend::Mock`, and standalone
//! host CPU reference `PackBackend::CpuSim`, with zero external image/audio crate dependencies.

#![deny(unsafe_code)]

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use aries_ioctl::{AriesDevice, CoreSelection, LockCoreMode, MockDevice};
use aries_rt::AriesRuntime;
use serde::Deserialize;

use crate::pack_llm::{
    BankAllocator, HostTable, PackBackend, PackLlmOptions, ShardedProj, SharedIoArena,
    checked_arena_bytes, extract_pack_compiler_info, fast_tanh_f32, fwht_blocks_inplace,
    gelu_pytorch_tanh, load_sharded_proj, pack_batched_arena_requirements,
    parse_hadamard_max_block, read_host_f32, read_host_f32_opt, read_host_table,
    rms_norm_add_into, rms_norm_heads_inplace, rms_norm_into, run_sharded_proj,
    run_sharded_proj_batched, v_norm_heads_inplace, with_cpu_sim_device_order,
};
use crate::host_simd;
use crate::{ExtRuntimeError, MxqPackArchive, Result};

// ============================================================================
// Pure-Rust PPM / BMP Image Loader & Gemma 4 Patch Preprocessing
// ============================================================================

/// Loaded RGB image (`width x height x 3`, `u8` row-major).
#[derive(Debug, Clone)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

/// Load a P6/P3 PPM or uncompressed 24/32-bit BMP image from disk.
pub fn load_rgb_image(path: &Path) -> Result<RgbImage> {
    let raw = std::fs::read(path)
        .map_err(|e| ExtRuntimeError::Validation(format!("reading {}: {e}", path.display())))?;
    if raw.len() >= 2 && &raw[..2] == b"BM" {
        parse_bmp(&raw)
    } else if raw.len() >= 2 && (raw.starts_with(b"P6") || raw.starts_with(b"P3")) {
        parse_ppm(&raw)
    } else {
        Err(ExtRuntimeError::Validation(format!(
            "{}: unsupported image format (expected PPM P6/P3 or uncompressed 24/32-bit BMP)",
            path.display()
        )))
    }
}

fn parse_ppm(raw: &[u8]) -> Result<RgbImage> {
    fn next_tok<'a>(raw: &'a [u8], i: &mut usize) -> Option<&'a [u8]> {
        while *i < raw.len() {
            if raw[*i] == b'#' {
                while *i < raw.len() && raw[*i] != b'\n' {
                    *i += 1;
                }
            } else if raw[*i].is_ascii_whitespace() {
                *i += 1;
            } else {
                break;
            }
        }
        let s = *i;
        while *i < raw.len() && !raw[*i].is_ascii_whitespace() && raw[*i] != b'#' {
            *i += 1;
        }
        if *i > s { Some(&raw[s..*i]) } else { None }
    }

    let is_p6 = raw.starts_with(b"P6");
    let mut i = 2usize;
    let w: usize = std::str::from_utf8(
        next_tok(raw, &mut i)
            .ok_or_else(|| ExtRuntimeError::Validation("PPM missing width".into()))?,
    )
    .ok()
    .and_then(|s| s.parse().ok())
    .ok_or_else(|| ExtRuntimeError::Validation("PPM bad width".into()))?;
    let h: usize = std::str::from_utf8(
        next_tok(raw, &mut i)
            .ok_or_else(|| ExtRuntimeError::Validation("PPM missing height".into()))?,
    )
    .ok()
    .and_then(|s| s.parse().ok())
    .ok_or_else(|| ExtRuntimeError::Validation("PPM bad height".into()))?;
    let maxv: usize = std::str::from_utf8(
        next_tok(raw, &mut i)
            .ok_or_else(|| ExtRuntimeError::Validation("PPM missing maxval".into()))?,
    )
    .ok()
    .and_then(|s| s.parse().ok())
    .ok_or_else(|| ExtRuntimeError::Validation("PPM bad maxval".into()))?;
    if w == 0 || h == 0 || maxv == 0 || maxv > 255 {
        return Err(ExtRuntimeError::Validation("PPM invalid header".into()));
    }
    let need = w
        .checked_mul(h)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| ExtRuntimeError::Validation("PPM image dimensions overflow".into()))?;
    let data = if is_p6 {
        if i < raw.len() && raw[i].is_ascii_whitespace() {
            i += 1;
        }
        let end = i
            .checked_add(need)
            .ok_or_else(|| ExtRuntimeError::Validation("PPM P6 payload size overflow".into()))?;
        if raw.len() < end {
            return Err(ExtRuntimeError::Validation("PPM P6 truncated".into()));
        }
        raw[i..end].to_vec()
    } else {
        // Each ASCII channel value needs at least 1 digit + 1 separator byte (except the final
        // token), bounding the maximum representable token count before any allocation.
        let rem = raw.len().saturating_sub(i);
        let max_tokens = rem.saturating_add(1) / 2;
        if need > max_tokens {
            return Err(ExtRuntimeError::Validation("PPM P3 short".into()));
        }
        let mut out = Vec::with_capacity(need);
        while out.len() < need {
            let t = next_tok(raw, &mut i)
                .ok_or_else(|| ExtRuntimeError::Validation("PPM P3 short".into()))?;
            let v: u8 = std::str::from_utf8(t)
                .ok()
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| ExtRuntimeError::Validation("PPM P3 bad value".into()))?;
            out.push(v);
        }
        out
    };
    Ok(RgbImage {
        width: w,
        height: h,
        data,
    })
}

fn parse_bmp(raw: &[u8]) -> Result<RgbImage> {
    if raw.len() < 54 || &raw[..2] != b"BM" {
        return Err(ExtRuntimeError::Validation("BMP too small".into()));
    }
    let off = usize::try_from(u32::from_le_bytes([raw[10], raw[11], raw[12], raw[13]]))
        .map_err(|_| ExtRuntimeError::Validation("BMP pixel offset overflow".into()))?;
    let w = i32::from_le_bytes([raw[18], raw[19], raw[20], raw[21]]);
    let h_signed = i32::from_le_bytes([raw[22], raw[23], raw[24], raw[25]]);
    let bpp = u16::from_le_bytes([raw[28], raw[29]]);
    let comp = u32::from_le_bytes([raw[30], raw[31], raw[32], raw[33]]);
    if w <= 0 || h_signed == 0 || comp != 0 || (bpp != 24 && bpp != 32) {
        return Err(ExtRuntimeError::Validation(format!(
            "unsupported BMP w={w} h={h_signed} bpp={bpp} comp={comp}"
        )));
    }
    let width =
        usize::try_from(w).map_err(|_| ExtRuntimeError::Validation("BMP width overflow".into()))?;
    let height = usize::try_from(h_signed.unsigned_abs())
        .map_err(|_| ExtRuntimeError::Validation("BMP height overflow".into()))?;
    let top_down = h_signed < 0;
    let px_bytes = (bpp / 8) as usize;
    let row_bytes = width
        .checked_mul(px_bytes)
        .ok_or_else(|| ExtRuntimeError::Validation("BMP row byte width overflow".into()))?;
    let stride = row_bytes
        .checked_add(3)
        .map(|v| v & !3)
        .ok_or_else(|| ExtRuntimeError::Validation("BMP row stride overflow".into()))?;
    let pixel_bytes = stride
        .checked_mul(height)
        .ok_or_else(|| ExtRuntimeError::Validation("BMP pixel buffer size overflow".into()))?;
    let end = off
        .checked_add(pixel_bytes)
        .ok_or_else(|| ExtRuntimeError::Validation("BMP pixel data offset overflow".into()))?;
    if raw.len() < end {
        return Err(ExtRuntimeError::Validation(
            "BMP pixel data truncated".into(),
        ));
    }
    let rgb_len = width
        .checked_mul(height)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| ExtRuntimeError::Validation("BMP RGB output size overflow".into()))?;
    let mut data = vec![0u8; rgb_len];
    for row in 0..height {
        let src_row = if top_down { row } else { height - 1 - row };
        let s0 = off + src_row * stride;
        let d0 = row * width * 3;
        for x in 0..width {
            let p = s0 + x * px_bytes;
            data[d0 + x * 3] = raw[p + 2];
            data[d0 + x * 3 + 1] = raw[p + 1];
            data[d0 + x * 3 + 2] = raw[p];
        }
    }
    Ok(RgbImage {
        width,
        height,
        data,
    })
}

/// Exact aspect-ratio preserving resize target matching `image_processing_pil_gemma4.py`.
pub fn gemma4_target_image_size(
    height: usize,
    width: usize,
    patch_size: usize,
    max_soft_tokens: usize,
    pooling_kernel_size: usize,
) -> (usize, usize) {
    if patch_size == 0 || pooling_kernel_size == 0 || max_soft_tokens == 0 {
        return (0, 0);
    }
    let h = height.max(1);
    let w = width.max(1);
    let pool_sq = pooling_kernel_size.saturating_mul(pooling_kernel_size);
    let max_patches = max_soft_tokens.saturating_mul(pool_sq);
    let side_mult = pooling_kernel_size.saturating_mul(patch_size);
    let total_px = (h as f64) * (w as f64);
    let target_px = (max_patches as f64) * (patch_size as f64) * (patch_size as f64);
    let factor = (target_px / total_px).sqrt();
    let mut th =
        (((factor * h as f64) / side_mult as f64).floor() as usize).saturating_mul(side_mult);
    let mut tw =
        (((factor * w as f64) / side_mult as f64).floor() as usize).saturating_mul(side_mult);
    let max_side = (max_patches / pool_sq).saturating_mul(side_mult);
    if th == 0 && tw == 0 {
        th = side_mult;
        tw = side_mult;
    } else if th == 0 {
        th = side_mult;
        tw = (((w as f64 / h as f64).floor() as usize).saturating_mul(side_mult))
            .clamp(side_mult, max_side);
    } else if tw == 0 {
        tw = side_mult;
        th = (((h as f64 / w as f64).floor() as usize).saturating_mul(side_mult))
            .clamp(side_mult, max_side);
    }
    (th, tw)
}

fn resize_bilinear_f32(img: &RgbImage, th: usize, tw: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; th * tw * 3];
    let sy = (img.height as f32) / (th as f32);
    let sx = (img.width as f32) / (tw as f32);
    let max_y = (img.height - 1) as f32;
    let max_x = (img.width - 1) as f32;
    for y in 0..th {
        let fy = ((y as f32 + 0.5) * sy - 0.5).clamp(0.0, max_y);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(img.height - 1);
        let wy = fy - y0 as f32;
        for x in 0..tw {
            let fx = ((x as f32 + 0.5) * sx - 0.5).clamp(0.0, max_x);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(img.width - 1);
            let wx = fx - x0 as f32;
            let p00 = (y0 * img.width + x0) * 3;
            let p01 = (y0 * img.width + x1) * 3;
            let p10 = (y1 * img.width + x0) * 3;
            let p11 = (y1 * img.width + x1) * 3;
            let dst = (y * tw + x) * 3;
            for c in 0..3 {
                let v00 = f32::from(img.data[p00 + c]);
                let v01 = f32::from(img.data[p01 + c]);
                let v10 = f32::from(img.data[p10 + c]);
                let v11 = f32::from(img.data[p11 + c]);
                let top = v00 * (1.0 - wx) + v01 * wx;
                let bot = v10 * (1.0 - wx) + v11 * wx;
                out[dst + c] = (top * (1.0 - wy) + bot * wy) / 255.0;
            }
        }
    }
    out
}

/// Patchify `[th, tw, 3]` into `(patches [ph*pw, patch_size^2*3], positions [(x, y)])`.
pub fn patchify_image(
    img: &RgbImage,
    patch_size: usize,
    max_soft_tokens: usize,
    pooling_kernel_size: usize,
) -> (Vec<Vec<f32>>, Vec<(i32, i32)>) {
    let (th, tw) = gemma4_target_image_size(
        img.height,
        img.width,
        patch_size,
        max_soft_tokens,
        pooling_kernel_size,
    );
    let rgb = resize_bilinear_f32(img, th, tw);
    let ph = th / patch_size;
    let pw = tw / patch_size;
    let pdim = patch_size * patch_size * 3;
    let mut patches = Vec::with_capacity(ph * pw);
    let mut pos = Vec::with_capacity(ph * pw);
    for gy in 0..ph {
        for gx in 0..pw {
            let mut p = Vec::with_capacity(pdim);
            for dy in 0..patch_size {
                let row_off = (gy * patch_size + dy) * tw;
                for dx in 0..patch_size {
                    let off = (row_off + gx * patch_size + dx) * 3;
                    p.push(rgb[off]);
                    p.push(rgb[off + 1]);
                    p.push(rgb[off + 2]);
                }
            }
            patches.push(p);
            pos.push((gx as i32, gy as i32));
        }
    }
    (patches, pos)
}

/// Merge `k x k` blocks of `patch_size x patch_size` patches into contiguous
/// `(k * patch_size) x (k * patch_size) x 3` spatial patches matching
/// `image_processing_gemma4_unified.py::patches_merge` (`(k_y, p_y, k_x, p_x, c)`).
pub fn merge_patches_kxk(
    patches: &[Vec<f32>],
    positions: &[(i32, i32)],
    k: usize,
) -> (Vec<Vec<f32>>, Vec<(i32, i32)>) {
    let max_x = positions.iter().map(|&(x, _)| x).max().unwrap_or(0) as usize + 1;
    let max_y = positions.iter().map(|&(_, y)| y).max().unwrap_or(0) as usize + 1;
    let gw = max_x / k;
    let gh = max_y / k;
    let pdim = patches.first().map_or(0, Vec::len);
    let ps = ((pdim / 3) as f64).sqrt().round() as usize;
    let mp = k * ps;
    let mut merged = vec![vec![0.0f32; k * k * pdim]; gw * gh];
    let mut mpos = Vec::with_capacity(gw * gh);
    for my in 0..gh {
        for mx in 0..gw {
            mpos.push((mx as i32, my as i32));
        }
    }
    for (p, &(x, y)) in patches.iter().zip(positions.iter()) {
        if x < 0 || y < 0 {
            continue;
        }
        let ux = x as usize;
        let uy = y as usize;
        let mx = ux / k;
        let my = uy / k;
        let lx = ux % k;
        let ly = uy % k;
        let dst_idx = my * gw + mx;
        let dst = &mut merged[dst_idx];
        for py in 0..ps {
            let src_row = py * ps * 3;
            let dst_row = ((ly * ps + py) * mp + lx * ps) * 3;
            dst[dst_row..dst_row + ps * 3].copy_from_slice(&p[src_row..src_row + ps * 3]);
        }
    }
    (merged, mpos)
}

// ============================================================================
// Pure-Rust 16 kHz PCM16 WAV Loader & Gemma 4 USM 128-bin Log-Mel Frontend
// ============================================================================

/// Load a 16-bit PCM WAV file into mono `f32` samples in `[-1.0, 1.0]` resampled to 16 kHz.
pub fn load_wav_16k_mono(path: &Path) -> Result<Vec<f32>> {
    let raw = std::fs::read(path)
        .map_err(|e| ExtRuntimeError::Validation(format!("reading {}: {e}", path.display())))?;
    parse_wav_16k_mono(&raw)
        .map_err(|e| ExtRuntimeError::Validation(format!("{}: {e}", path.display())))
}

/// Parse 16-bit PCM RIFF WAVE bytes into mono `f32` samples in `[-1.0, 1.0]` resampled to 16 kHz.
pub fn parse_wav_16k_mono(raw: &[u8]) -> Result<Vec<f32>> {
    // Cap resampled output at 64M samples (~66 min at 16 kHz, 256 MiB) to guard against
    // pathological tiny sample_rate headers.
    const MAX_RESAMPLED_SAMPLES: usize = 64 * 1024 * 1024;

    if raw.len() < 44 || &raw[0..4] != b"RIFF" || &raw[8..12] != b"WAVE" {
        return Err(ExtRuntimeError::Validation(
            "not a valid RIFF WAVE file".into(),
        ));
    }
    let mut pos = 12usize;
    let mut sample_rate = 16_000u32;
    let mut channels = 1u16;
    let mut bits_per_sample = 16u16;
    let mut pcm: Option<&[u8]> = None;

    while let Some(hdr_end) = pos.checked_add(8) {
        if hdr_end > raw.len() {
            break;
        }
        let id = &raw[pos..pos + 4];
        let sz = usize::try_from(u32::from_le_bytes([
            raw[pos + 4],
            raw[pos + 5],
            raw[pos + 6],
            raw[pos + 7],
        ]))
        .map_err(|_| ExtRuntimeError::Validation("WAV chunk size overflow".into()))?;
        pos = hdr_end;
        let chunk_end = pos
            .checked_add(sz)
            .ok_or_else(|| ExtRuntimeError::Validation("WAV chunk end overflow".into()))?;
        if chunk_end > raw.len() {
            break;
        }
        if id == b"fmt " && sz >= 16 {
            let fmt_tag = u16::from_le_bytes([raw[pos], raw[pos + 1]]);
            if fmt_tag != 1 {
                return Err(ExtRuntimeError::Validation(format!(
                    "unsupported WAV audio format tag {fmt_tag} (expected PCM=1)"
                )));
            }
            channels = u16::from_le_bytes([raw[pos + 2], raw[pos + 3]]);
            sample_rate =
                u32::from_le_bytes([raw[pos + 4], raw[pos + 5], raw[pos + 6], raw[pos + 7]]);
            bits_per_sample = u16::from_le_bytes([raw[pos + 14], raw[pos + 15]]);
        } else if id == b"data" {
            pcm = Some(&raw[pos..chunk_end]);
        }
        pos = match chunk_end.checked_add(sz & 1) {
            Some(next) => next,
            None => break,
        };
    }

    let data = pcm.ok_or_else(|| ExtRuntimeError::Validation("WAV missing data chunk".into()))?;
    if bits_per_sample != 16 || channels == 0 || sample_rate == 0 {
        return Err(ExtRuntimeError::Validation(format!(
            "unsupported WAV bits={bits_per_sample} ch={channels} sample_rate={sample_rate}"
        )));
    }
    let ch = channels as usize;
    let frame_bytes = ch
        .checked_mul(2)
        .ok_or_else(|| ExtRuntimeError::Validation("WAV frame stride overflow".into()))?;
    let n_frames = data.len() / frame_bytes;
    let mut mono = Vec::with_capacity(n_frames);
    for f in 0..n_frames {
        let mut sum = 0.0f32;
        for c in 0..ch {
            let off = (f * ch + c) * 2;
            let s = i16::from_le_bytes([data[off], data[off + 1]]);
            sum += f32::from(s) / 32768.0;
        }
        mono.push(sum / (ch as f32));
    }

    if sample_rate == 16_000 || mono.len() < 2 {
        return Ok(mono);
    }
    let scaled = (mono.len() as f64) * 16_000.0 / f64::from(sample_rate);
    if !scaled.is_finite() || scaled < 0.0 || scaled > (MAX_RESAMPLED_SAMPLES as f64) {
        return Err(ExtRuntimeError::Validation(format!(
            "WAV resample output length out of bounds (frames={}, sample_rate={sample_rate})",
            mono.len()
        )));
    }
    let out_len = scaled.round() as usize;
    let mut resampled = Vec::with_capacity(out_len);
    let ratio = f64::from(sample_rate) / 16_000.0;
    for i in 0..out_len {
        let src = (i as f64) * ratio;
        let i0 = (src.floor() as usize).min(mono.len() - 1);
        let i1 = (i0 + 1).min(mono.len() - 1);
        let frac = (src - i0 as f64) as f32;
        resampled.push(mono[i0] * (1.0 - frac) + mono[i1] * frac);
    }
    Ok(resampled)
}

/// Radix-2 Cooley-Tukey FFT in place (`n` must be power of two).
fn fft_radix2_inplace(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let ang = -2.0 * std::f64::consts::PI / (len as f64);
        let wlen_r = ang.cos();
        let wlen_i = ang.sin();
        let half = len >> 1;
        for i in (0..n).step_by(len) {
            let mut wr = 1.0f64;
            let mut wi = 0.0f64;
            for k in 0..half {
                let u_r = re[i + k];
                let u_i = im[i + k];
                let v_r = re[i + k + half] * wr - im[i + k + half] * wi;
                let v_i = re[i + k + half] * wi + im[i + k + half] * wr;
                re[i + k] = u_r + v_r;
                im[i + k] = u_i + v_i;
                re[i + k + half] = u_r - v_r;
                im[i + k + half] = u_i - v_i;
                let nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
        }
        len <<= 1;
    }
}

/// Exact Gemma 4 USM 128-bin HTK log-mel spectrogram matching `feature_extraction_gemma4.py`.
pub fn extract_gemma4_log_mel_128(waveform: &[f32]) -> (Vec<f32>, usize, Vec<bool>) {
    let sr = 16_000.0f64;
    let frame_len = 320usize;
    let hop_len = 160usize;
    let fft_len = 512usize;
    let n_bins = fft_len / 2 + 1; // 257
    let n_mels = 128usize;
    let mel_floor = 1e-3f64;

    // Periodic Hann window matching `window_function(320)`
    let win: Vec<f64> = (0..frame_len)
        .map(|n| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * (n as f64) / (frame_len as f64)).cos())
        .collect();

    // HTK mel filterbank (`norm=None`, `min_freq=0.0`, `max_freq=8000.0`)
    let hz_to_mel = |f: f64| 2595.0 * (1.0 + f / 700.0).log10();
    let mel_to_hz = |m: f64| 700.0 * (10.0f64.powf(m / 2595.0) - 1.0);
    let m_min = hz_to_mel(0.0);
    let m_max = hz_to_mel(8000.0);
    let mel_pts: Vec<f64> = (0..n_mels + 2)
        .map(|i| mel_to_hz(m_min + (m_max - m_min) * (i as f64) / ((n_mels + 1) as f64)))
        .collect();
    let bin_freqs: Vec<f64> = (0..n_bins)
        .map(|b| (b as f64) * (sr / 2.0) / ((n_bins - 1) as f64))
        .collect();
    let mut filters = vec![0.0f64; n_mels * n_bins];
    for m in 0..n_mels {
        let f_lo = mel_pts[m];
        let f_mid = mel_pts[m + 1];
        let f_hi = mel_pts[m + 2];
        for (b, &bf) in bin_freqs.iter().enumerate() {
            let up = if f_mid > f_lo {
                (bf - f_lo) / (f_mid - f_lo)
            } else {
                0.0
            };
            let dn = if f_hi > f_mid {
                (f_hi - bf) / (f_hi - f_mid)
            } else {
                0.0
            };
            filters[m * n_bins + b] = up.min(dn).max(0.0);
        }
    }

    // Pad waveform to multiple of 128 samples, then prepend frame_len / 2 = 160 zeros
    // for semicausal STFT centering (`feature_extraction_gemma4.py::_extract_spectrogram`).
    let pad_left = frame_len / 2;
    let real_len = waveform.len();
    let padded_speech_len = real_len.max(1).div_ceil(128) * 128;
    let mut padded = vec![0.0f32; pad_left + padded_speech_len];
    padded[pad_left..pad_left + real_len].copy_from_slice(waveform);
    let mut attn = vec![false; pad_left + padded_speech_len];
    attn[pad_left..pad_left + real_len].fill(true);
    if padded.len() < frame_len + 1 {
        padded.resize(frame_len + 1, 0.0);
        attn.resize(frame_len + 1, false);
    }
    let frame_unfold = frame_len + 1;
    let n_frames = (padded.len() - frame_unfold) / hop_len + 1;
    let mut mel_flat = vec![0.0f32; n_frames * n_mels];
    let mut mask = vec![false; n_frames];
    let mut re = vec![0.0f64; fft_len];
    let mut im = vec![0.0f64; fft_len];
    let mut mag = vec![0.0f64; n_bins];

    for t in 0..n_frames {
        let start = t * hop_len;
        let end_idx = start + frame_unfold - 1;
        let valid = attn.get(end_idx).copied().unwrap_or(false);
        mask[t] = valid;
        if !valid {
            continue;
        }
        re.fill(0.0);
        im.fill(0.0);
        for n in 0..frame_len {
            re[n] = f64::from(padded[start + n]) * win[n];
        }
        fft_radix2_inplace(&mut re, &mut im);
        for b in 0..n_bins {
            mag[b] = (re[b] * re[b] + im[b] * im[b]).sqrt();
        }
        let dst = &mut mel_flat[t * n_mels..(t + 1) * n_mels];
        for m in 0..n_mels {
            let f_row = &filters[m * n_bins..(m + 1) * n_bins];
            let mut acc = 0.0f64;
            for b in 0..n_bins {
                acc += mag[b] * f_row[b];
            }
            dst[m] = (acc + mel_floor).ln() as f32;
        }
    }
    (mel_flat, n_frames, mask)
}

/// Chunk 16 kHz waveform into 640-sample frames for 12B unified audio embedder.
pub fn extract_gemma4_unified_audio_frames(
    waveform: &[f32],
    samples_per_tok: usize,
) -> Vec<Vec<f32>> {
    if samples_per_tok == 0 {
        return Vec::new();
    }
    let n_tok = waveform.len().div_ceil(samples_per_tok).max(1);
    let mut frames = Vec::with_capacity(n_tok);
    for t in 0..n_tok {
        let mut fr = vec![0.0f32; samples_per_tok];
        let s0 = t * samples_per_tok;
        let take = waveform.len().saturating_sub(s0).min(samples_per_tok);
        if take > 0 {
            fr[..take].copy_from_slice(&waveform[s0..s0 + take]);
        }
        frames.push(fr);
    }
    frames
}

// ============================================================================
// Gemma 4 Multimodal Sidecar Configs & Runtime Encoder
// ============================================================================

#[derive(Debug, Clone, Deserialize)]
struct VisionMmConfig {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    patch_size: usize,
    pooling_kernel_size: usize,
    position_embedding_size: usize,
    default_output_length: usize,
    rms_norm_eps: f32,
    rope_theta: f64,
    #[serde(default)]
    standardize: bool,
    text_hidden_size: usize,
}

#[derive(Debug, Clone, Deserialize)]
struct AudioMmConfig {
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    head_dim: usize,
    conv_kernel_size: usize,
    subsampling_conv_channels: [usize; 2],
    output_proj_dims: usize,
    text_hidden_size: usize,
    attention_chunk_size: usize,
    attention_context_left: usize,
    attention_context_right: usize,
    attention_logit_cap: f32,
    attention_invalid_logits_value: f32,
    residual_weight: f32,
    gradient_clipping: f32,
    rms_norm_eps: f32,
}

#[derive(Debug, Clone, Deserialize)]
struct UnifiedMmConfig {
    patch_size: usize,
    pooling_kernel_size: usize,
    model_patch_size: usize,
    mm_embed_dim: usize,
    mm_posemb_size: usize,
    num_soft_tokens: usize,
    audio_samples_per_token: usize,
    text_hidden_size: usize,
    rms_norm_eps: f32,
    layer_norm_eps: f32,
}

struct VisionLayerRt {
    in_ln: Vec<f32>,
    post_attn_ln: Vec<f32>,
    pre_ff_ln: Vec<f32>,
    post_ff_ln: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    clips: [f32; 28],
    q_proj: ShardedProj,
    k_proj: ShardedProj,
    v_proj: ShardedProj,
    o_proj: ShardedProj,
    gate_proj: ShardedProj,
    up_proj: ShardedProj,
    down_proj: ShardedProj,
}

struct VisionEncoderRt {
    cfg: VisionMmConfig,
    patch_input_proj: ShardedProj,
    pos_embed: HostTable,
    layers: Vec<VisionLayerRt>,
    std_bias: Option<Vec<f32>>,
    std_scale: Option<Vec<f32>>,
    embed_proj: ShardedProj,
}

struct AudioLayerRt {
    f1_pre: Vec<f32>,
    f1_post: Vec<f32>,
    pre_attn: Vec<f32>,
    post_attn: Vec<f32>,
    rel_k: Vec<Vec<f32>>,
    pds: Vec<f32>,
    lc_pre: Vec<f32>,
    lc_cn: Vec<f32>,
    lc_dw: Vec<f32>,
    f2_pre: Vec<f32>,
    f2_post: Vec<f32>,
    norm_out: Vec<f32>,
    clips: [f32; 40],
    f1_1: ShardedProj,
    f1_2: ShardedProj,
    q_proj: ShardedProj,
    k_proj: ShardedProj,
    v_proj: ShardedProj,
    attn_post: ShardedProj,
    lc_start: ShardedProj,
    lc_end: ShardedProj,
    f2_1: ShardedProj,
    f2_2: ShardedProj,
}

struct AudioEncoderRt {
    cfg: AudioMmConfig,
    c0_w: Vec<f32>,
    n0_w: Vec<f32>,
    c1_w: Vec<f32>,
    n1_w: Vec<f32>,
    sub_input_proj: ShardedProj,
    layers: Vec<AudioLayerRt>,
    output_proj: ShardedProj,
    output_proj_bias: Vec<f32>,
    embed_proj: ShardedProj,
}

struct UnifiedEncoderRt {
    cfg: UnifiedMmConfig,
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    patch_dense: ShardedProj,
    patch_dense_b: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    pos_embed: HostTable,
    pos_norm_w: Vec<f32>,
    pos_norm_b: Vec<f32>,
    embed_vision_proj: ShardedProj,
    embed_audio_proj: Option<ShardedProj>,
}

enum MmModelRt {
    Vision(Box<VisionEncoderRt>),
    Audio(Box<AudioEncoderRt>),
    Unified(Box<UnifiedEncoderRt>),
}

/// Unified Gemma 4 multimodal sidecar encoder (`Device`, `Mock`, or `CpuSim`).
///
/// Automatically unlocks MLA100 cores and releases device DDR when dropped so it can run
/// cleanly before loading a large text decoder bundle (e.g. 12B W8A8).
pub struct Gemma4MmEncoder {
    opts: PackLlmOptions,
    dev: Option<Arc<dyn AriesDevice>>,
    io: Option<SharedIoArena>,
    hadamard_blk: usize,
    model: MmModelRt,
    ddr_allocated_bytes: u64,
    load_ms: f64,
    pack_compiler: String,
}

impl Drop for Gemma4MmEncoder {
    fn drop(&mut self) {
        if let Some(dev) = &self.dev
            && self
                .io
                .as_mut()
                .is_none_or(|io| io.confirm_idle(dev.as_ref(), self.opts.timeout_ms))
        {
            let _ = dev.unlock_cores(CoreSelection::all());
        }
    }
}

#[inline]
fn clamp_slice(x: &[f32], lo: f32, hi: f32, dst: &mut [f32]) {
    if lo.is_infinite() && hi.is_infinite() {
        dst.copy_from_slice(x);
    } else {
        for (d, &v) in dst.iter_mut().zip(x.iter()) {
            *d = v.clamp(lo, hi);
        }
    }
}

#[inline]
fn clamp_inplace(x: &mut [f32], lo: f32, hi: f32) {
    if !lo.is_infinite() || !hi.is_infinite() {
        for v in x.iter_mut() {
            *v = v.clamp(lo, hi);
        }
    }
}

#[inline]
fn rms_norm_no_scale_into(x: &[f32], eps: f32, dst: &mut [f32]) {
    let ms = x.iter().map(|&v| v * v).sum::<f32>() / (x.len().max(1) as f32);
    let inv = 1.0 / (ms + eps).sqrt();
    for (d, &v) in dst.iter_mut().zip(x.iter()) {
        *d = v * inv;
    }
}

#[inline]
fn layer_norm_into(x: &[f32], w: &[f32], b: Option<&[f32]>, eps: f32, dst: &mut [f32]) {
    let len = x
        .len()
        .min(w.len())
        .min(dst.len())
        .min(b.map_or(usize::MAX, <[f32]>::len));
    if len == 0 {
        return;
    }
    let n = len as f32;
    let mean = x[..len].iter().sum::<f32>() / n;
    let var = x[..len]
        .iter()
        .map(|&v| (v - mean) * (v - mean))
        .sum::<f32>()
        / n;
    let inv = 1.0 / (var + eps).sqrt();
    match b {
        Some(bias) => {
            for i in 0..len {
                dst[i] = (x[i] - mean) * inv * w[i] + bias[i];
            }
        }
        None => {
            for i in 0..len {
                dst[i] = (x[i] - mean) * inv * w[i];
            }
        }
    }
}

fn vision_2d_rope_inplace(x: &mut [f32], head_dim: usize, px: i32, py: i32, rope_theta: f64) {
    let spatial_dim = head_dim / 2;
    let rot_pairs = spatial_dim / 2;
    let n_heads = x.len() / head_dim;
    let pos_x = px.max(0) as f64;
    let pos_y = py.max(0) as f64;
    for d in 0..rot_pairs {
        let freq = 1.0 / rope_theta.powf((2 * d) as f64 / (spatial_dim as f64));
        let ax = pos_x * freq;
        let ay = pos_y * freq;
        let (sx, cx) = (ax.sin() as f32, ax.cos() as f32);
        let (sy, cy) = (ay.sin() as f32, ay.cos() as f32);
        for h in 0..n_heads {
            let base = h * head_dim;
            let a0 = x[base + d];
            let b0 = x[base + rot_pairs + d];
            x[base + d] = a0 * cx - b0 * sx;
            x[base + rot_pairs + d] = b0 * cx + a0 * sx;

            let a1 = x[base + spatial_dim + d];
            let b1 = x[base + spatial_dim + rot_pairs + d];
            x[base + spatial_dim + d] = a1 * cy - b1 * sy;
            x[base + spatial_dim + rot_pairs + d] = b1 * cy + a1 * sy;
        }
    }
}

/// Shared by the encoder and the one-row vision probe.
pub(crate) fn mm_arena_requirements(reader: &MxqPackArchive) -> Result<(usize, usize)> {
    let a16_scale = if reader.has_required_feature(crate::archive::FEATURE_A16_S8S8_V1) {
        2
    } else {
        1
    };
    let base_arena = checked_arena_bytes(16_384, a16_scale, "Gemma 4 multimodal arena")?;
    pack_batched_arena_requirements(reader, base_arena, base_arena)
}

impl Gemma4MmEncoder {
    /// Load any Gemma 4 multimodal sidecar bundle (`gemma4_vision`, `gemma4_audio`, or `gemma4_unified_mm`).
    pub fn load(pack_path: &Path, opts: PackLlmOptions) -> Result<Self> {
        let t0 = Instant::now();
        let reader = MxqPackArchive::open(pack_path)?;
        crate::pack_llm::check_pack_relocs(&reader, &opts.backend)?;
        let raw_cfg = reader.read_entry("gemma4_mm_config.json")?;
        let cfg_val: serde_json::Value = serde_json::from_slice(&raw_cfg)
            .map_err(|e| ExtRuntimeError::Validation(format!("gemma4_mm_config.json: {e}")))?;
        let kind = cfg_val
            .get("mm_kind")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ExtRuntimeError::Validation("missing mm_kind".into()))?;
        let hadamard_blk = parse_hadamard_max_block(&reader)?;

        let dev: Option<Arc<dyn AriesDevice>> = match &opts.backend {
            PackBackend::Device(path) => {
                let rt = AriesRuntime::open_device(path)?;
                let d = rt.device().clone();
                d.lock_cores(CoreSelection::all(), LockCoreMode::All)?;
                Some(d)
            }
            PackBackend::Mock => {
                let d: Arc<dyn AriesDevice> = Arc::new(MockDevice::new());
                #[cfg(test)]
                let d = crate::pack_llm::TEST_MOCK_DEVICE
                    .with(|m| m.borrow().clone())
                    .unwrap_or(d);
                d.lock_cores(CoreSelection::all(), LockCoreMode::All)?;
                Some(d)
            }
            PackBackend::CpuSim => None,
        };

        let mut alloc = BankAllocator::new(opts.num_banks);
        let io = if let Some(ref d) = dev {
            let (max_in, max_out) = mm_arena_requirements(&reader)?;
            Some(SharedIoArena::new(
                d,
                &mut alloc,
                max_in,
                max_out,
                opts.use_mmap_imem,
                opts.shared_io,
            )?)
        } else {
            None
        };
        let model = match kind {
            "gemma4_vision" => {
                let cfg: VisionMmConfig = serde_json::from_value(cfg_val)
                    .map_err(|e| ExtRuntimeError::Validation(format!("VisionMmConfig: {e}")))?;
                let patch_input_proj = load_sharded_proj(
                    &reader,
                    "vision_patch_input_proj",
                    &opts.backend,
                    dev.as_ref(),
                    &mut alloc,
                    io.as_ref(),
                    opts.shared_io,
                )?;
                let pos_embed = read_host_table(
                    &reader,
                    "vision_pos_embed",
                    "vision_pos_embed_scales",
                    cfg.hidden_size,
                    2 * cfg.position_embedding_size,
                )?;
                let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
                for l in 0..cfg.num_hidden_layers {
                    let cl_v = read_host_f32(&reader, &format!("vis_l{l:02}_clips"))?;
                    if cl_v.len() < 28 {
                        return Err(ExtRuntimeError::Validation(format!(
                            "vis_l{l:02}_clips has {} values (expected >= 28)",
                            cl_v.len()
                        )));
                    }
                    let mut clips = [0.0f32; 28];
                    clips.copy_from_slice(&cl_v[..28]);
                    layers.push(VisionLayerRt {
                        in_ln: read_host_f32(&reader, &format!("vis_l{l:02}_in_ln"))?,
                        post_attn_ln: read_host_f32(&reader, &format!("vis_l{l:02}_post_attn_ln"))?,
                        pre_ff_ln: read_host_f32(&reader, &format!("vis_l{l:02}_pre_ff_ln"))?,
                        post_ff_ln: read_host_f32(&reader, &format!("vis_l{l:02}_post_ff_ln"))?,
                        q_norm: read_host_f32(&reader, &format!("vis_l{l:02}_q_norm"))?,
                        k_norm: read_host_f32(&reader, &format!("vis_l{l:02}_k_norm"))?,
                        clips,
                        q_proj: load_sharded_proj(
                            &reader,
                            &format!("vis_l{l:02}_q_proj"),
                            &opts.backend,
                            dev.as_ref(),
                            &mut alloc,
                            io.as_ref(),
                            opts.shared_io,
                        )?,
                        k_proj: load_sharded_proj(
                            &reader,
                            &format!("vis_l{l:02}_k_proj"),
                            &opts.backend,
                            dev.as_ref(),
                            &mut alloc,
                            io.as_ref(),
                            opts.shared_io,
                        )?,
                        v_proj: load_sharded_proj(
                            &reader,
                            &format!("vis_l{l:02}_v_proj"),
                            &opts.backend,
                            dev.as_ref(),
                            &mut alloc,
                            io.as_ref(),
                            opts.shared_io,
                        )?,
                        o_proj: load_sharded_proj(
                            &reader,
                            &format!("vis_l{l:02}_o_proj"),
                            &opts.backend,
                            dev.as_ref(),
                            &mut alloc,
                            io.as_ref(),
                            opts.shared_io,
                        )?,
                        gate_proj: load_sharded_proj(
                            &reader,
                            &format!("vis_l{l:02}_gate_proj"),
                            &opts.backend,
                            dev.as_ref(),
                            &mut alloc,
                            io.as_ref(),
                            opts.shared_io,
                        )?,
                        up_proj: load_sharded_proj(
                            &reader,
                            &format!("vis_l{l:02}_up_proj"),
                            &opts.backend,
                            dev.as_ref(),
                            &mut alloc,
                            io.as_ref(),
                            opts.shared_io,
                        )?,
                        down_proj: load_sharded_proj(
                            &reader,
                            &format!("vis_l{l:02}_down_proj"),
                            &opts.backend,
                            dev.as_ref(),
                            &mut alloc,
                            io.as_ref(),
                            opts.shared_io,
                        )?,
                    });
                }
                let std_bias = read_host_f32_opt(&reader, "vision_std_bias")?;
                let std_scale = read_host_f32_opt(&reader, "vision_std_scale")?;
                let embed_proj = load_sharded_proj(
                    &reader,
                    "vision_embed_proj",
                    &opts.backend,
                    dev.as_ref(),
                    &mut alloc,
                    io.as_ref(),
                    opts.shared_io,
                )?;
                MmModelRt::Vision(Box::new(VisionEncoderRt {
                    cfg,
                    patch_input_proj,
                    pos_embed,
                    layers,
                    std_bias,
                    std_scale,
                    embed_proj,
                }))
            }
            "gemma4_audio" => {
                let cfg: AudioMmConfig = serde_json::from_value(cfg_val)
                    .map_err(|e| ExtRuntimeError::Validation(format!("AudioMmConfig: {e}")))?;
                let c0_w = read_host_f32(&reader, "aud_sub_c0_w")?;
                let n0_w = read_host_f32(&reader, "aud_sub_n0_w")?;
                let c1_w = read_host_f32(&reader, "aud_sub_c1_w")?;
                let n1_w = read_host_f32(&reader, "aud_sub_n1_w")?;
                let sub_input_proj = load_sharded_proj(
                    &reader,
                    "aud_sub_input_proj",
                    &opts.backend,
                    dev.as_ref(),
                    &mut alloc,
                    io.as_ref(),
                    opts.shared_io,
                )?;
                if cfg.hidden_size == 0 {
                    return Err(ExtRuntimeError::Validation(
                        "AudioMmConfig hidden_size must be > 0".into(),
                    ));
                }
                let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
                for l in 0..cfg.num_hidden_layers {
                    let cl_v = read_host_f32(&reader, &format!("aud_l{l:02}_clips"))?;
                    if cl_v.len() < 40 {
                        return Err(ExtRuntimeError::Validation(format!(
                            "aud_l{l:02}_clips has {} values (expected >= 40)",
                            cl_v.len()
                        )));
                    }
                    let mut clips = [0.0f32; 40];
                    clips.copy_from_slice(&cl_v[..40]);
                    let rk_flat = read_host_f32(&reader, &format!("aud_l{l:02}_rel_k"))?;
                    let rel_k: Vec<Vec<f32>> = rk_flat
                        .chunks_exact(cfg.hidden_size)
                        .map(|c| c.to_vec())
                        .collect();
                    layers.push(AudioLayerRt {
                        f1_pre: read_host_f32(&reader, &format!("aud_l{l:02}_f1_pre"))?,
                        f1_post: read_host_f32(&reader, &format!("aud_l{l:02}_f1_post"))?,
                        pre_attn: read_host_f32(&reader, &format!("aud_l{l:02}_pre_attn"))?,
                        post_attn: read_host_f32(&reader, &format!("aud_l{l:02}_post_attn"))?,
                        rel_k,
                        pds: read_host_f32(&reader, &format!("aud_l{l:02}_pds"))?,
                        lc_pre: read_host_f32(&reader, &format!("aud_l{l:02}_lc_pre"))?,
                        lc_cn: read_host_f32(&reader, &format!("aud_l{l:02}_lc_cn"))?,
                        lc_dw: read_host_f32(&reader, &format!("aud_l{l:02}_lc_dw"))?,
                        f2_pre: read_host_f32(&reader, &format!("aud_l{l:02}_f2_pre"))?,
                        f2_post: read_host_f32(&reader, &format!("aud_l{l:02}_f2_post"))?,
                        norm_out: read_host_f32(&reader, &format!("aud_l{l:02}_norm_out"))?,
                        clips,
                        f1_1: load_sharded_proj(
                            &reader,
                            &format!("aud_l{l:02}_f1_1"),
                            &opts.backend,
                            dev.as_ref(),
                            &mut alloc,
                            io.as_ref(),
                            opts.shared_io,
                        )?,
                        f1_2: load_sharded_proj(
                            &reader,
                            &format!("aud_l{l:02}_f1_2"),
                            &opts.backend,
                            dev.as_ref(),
                            &mut alloc,
                            io.as_ref(),
                            opts.shared_io,
                        )?,
                        q_proj: load_sharded_proj(
                            &reader,
                            &format!("aud_l{l:02}_q_proj"),
                            &opts.backend,
                            dev.as_ref(),
                            &mut alloc,
                            io.as_ref(),
                            opts.shared_io,
                        )?,
                        k_proj: load_sharded_proj(
                            &reader,
                            &format!("aud_l{l:02}_k_proj"),
                            &opts.backend,
                            dev.as_ref(),
                            &mut alloc,
                            io.as_ref(),
                            opts.shared_io,
                        )?,
                        v_proj: load_sharded_proj(
                            &reader,
                            &format!("aud_l{l:02}_v_proj"),
                            &opts.backend,
                            dev.as_ref(),
                            &mut alloc,
                            io.as_ref(),
                            opts.shared_io,
                        )?,
                        attn_post: load_sharded_proj(
                            &reader,
                            &format!("aud_l{l:02}_attn_post"),
                            &opts.backend,
                            dev.as_ref(),
                            &mut alloc,
                            io.as_ref(),
                            opts.shared_io,
                        )?,
                        lc_start: load_sharded_proj(
                            &reader,
                            &format!("aud_l{l:02}_lc_start"),
                            &opts.backend,
                            dev.as_ref(),
                            &mut alloc,
                            io.as_ref(),
                            opts.shared_io,
                        )?,
                        lc_end: load_sharded_proj(
                            &reader,
                            &format!("aud_l{l:02}_lc_end"),
                            &opts.backend,
                            dev.as_ref(),
                            &mut alloc,
                            io.as_ref(),
                            opts.shared_io,
                        )?,
                        f2_1: load_sharded_proj(
                            &reader,
                            &format!("aud_l{l:02}_f2_1"),
                            &opts.backend,
                            dev.as_ref(),
                            &mut alloc,
                            io.as_ref(),
                            opts.shared_io,
                        )?,
                        f2_2: load_sharded_proj(
                            &reader,
                            &format!("aud_l{l:02}_f2_2"),
                            &opts.backend,
                            dev.as_ref(),
                            &mut alloc,
                            io.as_ref(),
                            opts.shared_io,
                        )?,
                    });
                }
                let output_proj = load_sharded_proj(
                    &reader,
                    "aud_output_proj",
                    &opts.backend,
                    dev.as_ref(),
                    &mut alloc,
                    io.as_ref(),
                    opts.shared_io,
                )?;
                let output_proj_bias = read_host_f32(&reader, "aud_output_proj_bias")?;
                let embed_proj = load_sharded_proj(
                    &reader,
                    "aud_embed_proj",
                    &opts.backend,
                    dev.as_ref(),
                    &mut alloc,
                    io.as_ref(),
                    opts.shared_io,
                )?;
                MmModelRt::Audio(Box::new(AudioEncoderRt {
                    cfg,
                    c0_w,
                    n0_w,
                    c1_w,
                    n1_w,
                    sub_input_proj,
                    layers,
                    output_proj,
                    output_proj_bias,
                    embed_proj,
                }))
            }
            "gemma4_unified_mm" => {
                let cfg: UnifiedMmConfig = serde_json::from_value(cfg_val)
                    .map_err(|e| ExtRuntimeError::Validation(format!("UnifiedMmConfig: {e}")))?;
                let ln1_w = read_host_f32(&reader, "uni_patch_ln1_w")?;
                let ln1_b = read_host_f32(&reader, "uni_patch_ln1_b")?;
                let patch_dense = load_sharded_proj(
                    &reader,
                    "uni_patch_dense",
                    &opts.backend,
                    dev.as_ref(),
                    &mut alloc,
                    io.as_ref(),
                    opts.shared_io,
                )?;
                let patch_dense_b = read_host_f32(&reader, "uni_patch_dense_b")?;
                let ln2_w = read_host_f32(&reader, "uni_patch_ln2_w")?;
                let ln2_b = read_host_f32(&reader, "uni_patch_ln2_b")?;
                let pos_embed = read_host_table(
                    &reader,
                    "uni_pos_embed",
                    "uni_pos_embed_scales",
                    cfg.mm_embed_dim,
                    cfg.mm_posemb_size * 2,
                )?;
                let pos_norm_w = read_host_f32(&reader, "uni_pos_norm_w")?;
                let pos_norm_b = read_host_f32(&reader, "uni_pos_norm_b")?;
                let embed_vision_proj = load_sharded_proj(
                    &reader,
                    "uni_embed_vision_proj",
                    &opts.backend,
                    dev.as_ref(),
                    &mut alloc,
                    io.as_ref(),
                    opts.shared_io,
                )?;
                let embed_audio_proj = if reader
                    .manifest()
                    .find_entry("uni_embed_audio_proj.mxq")
                    .is_some()
                    || reader
                        .manifest()
                        .find_entry("uni_embed_audio_proj_s0.mxq")
                        .is_some()
                {
                    Some(load_sharded_proj(
                        &reader,
                        "uni_embed_audio_proj",
                        &opts.backend,
                        dev.as_ref(),
                        &mut alloc,
                        io.as_ref(),
                        opts.shared_io,
                    )?)
                } else {
                    None
                };
                MmModelRt::Unified(Box::new(UnifiedEncoderRt {
                    cfg,
                    ln1_w,
                    ln1_b,
                    patch_dense,
                    patch_dense_b,
                    ln2_w,
                    ln2_b,
                    pos_embed,
                    pos_norm_w,
                    pos_norm_b,
                    embed_vision_proj,
                    embed_audio_proj,
                }))
            }
            other => {
                return Err(ExtRuntimeError::Validation(format!(
                    "unsupported gemma4 mm_kind {other:?}"
                )));
            }
        };

        let first_hdr = match &model {
            MmModelRt::Vision(v) => v.embed_proj.first_header(),
            MmModelRt::Audio(a) => a.sub_input_proj.first_header(),
            MmModelRt::Unified(u) => u.embed_vision_proj.first_header(),
        };
        let pack_compiler = extract_pack_compiler_info(&reader, first_hdr);

        Ok(Self {
            opts,
            dev,
            io,
            hadamard_blk,
            model,
            ddr_allocated_bytes: alloc.total_allocated,
            load_ms: t0.elapsed().as_secs_f64() * 1000.0,
            pack_compiler,
        })
    }

    pub fn pack_compiler(&self) -> &str {
        &self.pack_compiler
    }

    pub fn load_ms(&self) -> f64 {
        self.load_ms
    }

    pub fn ddr_allocated_bytes(&self) -> u64 {
        self.ddr_allocated_bytes
    }

    /// Encode a PPM/BMP image file into Gemma 4 soft-token embeddings `[N_soft, H_text]`.
    pub fn encode_image_file(
        &mut self,
        path: &Path,
        max_soft_tokens: Option<usize>,
    ) -> Result<(Vec<Vec<f32>>, f64)> {
        let img = load_rgb_image(path)?;
        let t0 = Instant::now();
        let mut npu_ns = 0u64;
        let mut exec = MmExec {
            backend: &self.opts.backend,
            dev: self.dev.as_ref(),
            io: self.io.as_mut(),
            timeout_ms: self.opts.timeout_ms,
            hblk: self.hadamard_blk,
        };
        let out = match &self.model {
            MmModelRt::Vision(v) => {
                let cap = max_soft_tokens.unwrap_or(v.cfg.default_output_length);
                let (patches, pos) =
                    patchify_image(&img, v.cfg.patch_size, cap, v.cfg.pooling_kernel_size);
                Self::run_vision_encoder(&mut exec, v, &patches, &pos, &mut npu_ns)?
            }
            MmModelRt::Unified(u) => {
                let cap = max_soft_tokens.unwrap_or(u.cfg.num_soft_tokens);
                let (patches, pos) =
                    patchify_image(&img, u.cfg.patch_size, cap, u.cfg.pooling_kernel_size);
                let (merged, mpos) = merge_patches_kxk(&patches, &pos, u.cfg.pooling_kernel_size);
                Self::run_unified_vision(&mut exec, u, &merged, &mpos, &mut npu_ns)?
            }
            MmModelRt::Audio(_) => {
                return Err(ExtRuntimeError::Validation(
                    "cannot encode image with an audio-only .mxqpack sidecar".into(),
                ));
            }
        };
        Ok((out, t0.elapsed().as_secs_f64() * 1000.0))
    }

    /// Encode a 16-bit PCM WAV file into Gemma 4 audio soft-token embeddings `[N_audio, H_text]`.
    pub fn encode_audio_file(&mut self, path: &Path) -> Result<(Vec<Vec<f32>>, f64)> {
        let wav = load_wav_16k_mono(path)?;
        let t0 = Instant::now();
        let mut npu_ns = 0u64;
        let mut exec = MmExec {
            backend: &self.opts.backend,
            dev: self.dev.as_ref(),
            io: self.io.as_mut(),
            timeout_ms: self.opts.timeout_ms,
            hblk: self.hadamard_blk,
        };
        let out = match &self.model {
            MmModelRt::Audio(a) => {
                let (mel, t_frames, mask) = extract_gemma4_log_mel_128(&wav);
                Self::run_audio_encoder(&mut exec, a, &mel, t_frames, &mask, &mut npu_ns)?
            }
            MmModelRt::Unified(u) => {
                let frames =
                    extract_gemma4_unified_audio_frames(&wav, u.cfg.audio_samples_per_token);
                Self::run_unified_audio(&mut exec, u, &frames, &mut npu_ns)?
            }
            MmModelRt::Vision(_) => {
                return Err(ExtRuntimeError::Validation(
                    "cannot encode audio with a vision-only .mxqpack sidecar".into(),
                ));
            }
        };
        Ok((out, t0.elapsed().as_secs_f64() * 1000.0))
    }

    fn run_vision_encoder(
        exec: &mut MmExec<'_>,
        v: &VisionEncoderRt,
        patches: &[Vec<f32>],
        positions: &[(i32, i32)],
        npu_ns: &mut u64,
    ) -> Result<Vec<Vec<f32>>> {
        let n_patch = patches.len();
        let h = v.cfg.hidden_size;
        let inter = v.cfg.intermediate_size;
        let hd = v.cfg.head_dim;
        let n_heads = v.cfg.num_attention_heads;
        let n_kv = v.cfg.num_key_value_heads;
        let q_dim = n_heads * hd;
        let kv_dim = n_kv * hd;
        let eps = v.cfg.rms_norm_eps;

        let scaled_px: Vec<Vec<f32>> = patches
            .iter()
            .map(|r| r.iter().map(|&val| 2.0 * (val - 0.5)).collect())
            .collect();
        let mut hidden = exec.run_batch(&v.patch_input_proj, &scaled_px, h, npu_ns)?;
        let mut pe_x = vec![0.0f32; h];
        let mut pe_y = vec![0.0f32; h];
        for (i, &(px, py)) in positions.iter().enumerate() {
            if px >= 0 && py >= 0 {
                v.pos_embed.decode_row_scaled(px as usize, 1.0, &mut pe_x);
                v.pos_embed.decode_row_scaled(
                    v.cfg.position_embedding_size + (py as usize),
                    1.0,
                    &mut pe_y,
                );
                for d in 0..h {
                    hidden[i][d] += pe_x[d] + pe_y[d];
                }
            }
        }

        let mut xn = vec![vec![0.0f32; h]; n_patch];
        let mut cl_buf = vec![vec![0.0f32; h]; n_patch];
        let mut cl_o = vec![vec![0.0f32; q_dim]; n_patch];
        let mut cl_d = vec![vec![0.0f32; inter]; n_patch];

        for lay in &v.layers {
            for i in 0..n_patch {
                rms_norm_into(&hidden[i], &lay.in_ln, eps, &mut xn[i]);
            }
            let c = &lay.clips;
            for i in 0..n_patch {
                clamp_slice(&xn[i], c[0], c[1], &mut cl_buf[i]);
            }
            let mut qs = exec.run_batch(&lay.q_proj, &cl_buf, q_dim, npu_ns)?;
            for q in &mut qs {
                clamp_inplace(q, c[2], c[3]);
            }
            for i in 0..n_patch {
                clamp_slice(&xn[i], c[4], c[5], &mut cl_buf[i]);
            }
            let mut ks = exec.run_batch(&lay.k_proj, &cl_buf, kv_dim, npu_ns)?;
            for k in &mut ks {
                clamp_inplace(k, c[6], c[7]);
            }
            for i in 0..n_patch {
                clamp_slice(&xn[i], c[8], c[9], &mut cl_buf[i]);
            }
            let mut vs = exec.run_batch(&lay.v_proj, &cl_buf, kv_dim, npu_ns)?;
            for vv in &mut vs {
                clamp_inplace(vv, c[10], c[11]);
            }

            for i in 0..n_patch {
                rms_norm_heads_inplace(&mut qs[i], &lay.q_norm, eps);
                rms_norm_heads_inplace(&mut ks[i], &lay.k_norm, eps);
                v_norm_heads_inplace(&mut vs[i], hd, eps);
                let (px, py) = positions[i];
                vision_2d_rope_inplace(&mut qs[i], hd, px, py, v.cfg.rope_theta);
                vision_2d_rope_inplace(&mut ks[i], hd, px, py, v.cfg.rope_theta);
            }

            let gqa = (n_heads / n_kv.max(1)).max(1);
            let mut k_by_kv = vec![vec![0.0f32; n_patch * hd]; n_kv];
            let mut v_by_kv = vec![vec![0.0f32; n_patch * hd]; n_kv];
            for j in 0..n_patch {
                for kvh in 0..n_kv {
                    k_by_kv[kvh][j * hd..(j + 1) * hd]
                        .copy_from_slice(&ks[j][kvh * hd..(kvh + 1) * hd]);
                    v_by_kv[kvh][j * hd..(j + 1) * hd]
                        .copy_from_slice(&vs[j][kvh * hd..(kvh + 1) * hd]);
                }
            }
            let mut attn_by_h = vec![0.0f32; n_heads * n_patch * hd];
            let head_lens = vec![n_patch * hd; n_heads];
            host_simd::parallel_for_chunks_mut(
                &mut attn_by_h,
                &head_lens,
                host_simd::attn_thread_cap(),
                |head, out_h| {
                    let kvh = head / gqa;
                    let k_mat = &k_by_kv[kvh];
                    let v_mat = &v_by_kv[kvh];
                    let mut scores = vec![0.0f32; n_patch];
                    for i in 0..n_patch {
                        let qh = &qs[i][head * hd..(head + 1) * hd];
                        let mut max_s = f32::NEG_INFINITY;
                        let mut j = 0usize;
                        while j + 4 <= n_patch {
                            let d4 = host_simd::dot4_f32(
                                qh,
                                &k_mat[j * hd..(j + 1) * hd],
                                &k_mat[(j + 1) * hd..(j + 2) * hd],
                                &k_mat[(j + 2) * hd..(j + 3) * hd],
                                &k_mat[(j + 3) * hd..(j + 4) * hd],
                            );
                            for t in 0..4 {
                                scores[j + t] = d4[t];
                                if d4[t] > max_s {
                                    max_s = d4[t];
                                }
                            }
                            j += 4;
                        }
                        while j < n_patch {
                            let d = host_simd::dot_f32(qh, &k_mat[j * hd..(j + 1) * hd]);
                            scores[j] = d;
                            if d > max_s {
                                max_s = d;
                            }
                            j += 1;
                        }
                        let sum = host_simd::softmax_exp_sum_inplace(&mut scores, max_s);
                        let inv = (1.0f64 / sum.max(1e-30)) as f32;
                        host_simd::scale_inplace(&mut scores, inv);
                        host_simd::axpy_pv_into(
                            &scores,
                            v_mat,
                            hd,
                            &mut out_h[i * hd..(i + 1) * hd],
                        );
                    }
                },
            );
            let (lo, hi) = (c[12], c[13]);
            for i in 0..n_patch {
                for head in 0..n_heads {
                    let src = &attn_by_h[(head * n_patch + i) * hd..(head * n_patch + i + 1) * hd];
                    let dst = &mut cl_o[i][head * hd..(head + 1) * hd];
                    for d in 0..hd {
                        dst[d] = src[d].clamp(lo, hi);
                    }
                }
            }
            let mut os = exec.run_batch(&lay.o_proj, &cl_o, h, npu_ns)?;
            for (hv, ov) in hidden.iter_mut().zip(os.iter_mut()) {
                clamp_inplace(ov, c[14], c[15]);
                rms_norm_add_into(ov, &lay.post_attn_ln, eps, hv);
            }

            for i in 0..n_patch {
                rms_norm_into(&hidden[i], &lay.pre_ff_ln, eps, &mut xn[i]);
            }
            for i in 0..n_patch {
                clamp_slice(&xn[i], c[16], c[17], &mut cl_buf[i]);
            }
            let mut gs = exec.run_batch(&lay.gate_proj, &cl_buf, inter, npu_ns)?;
            for i in 0..n_patch {
                clamp_slice(&xn[i], c[20], c[21], &mut cl_buf[i]);
            }
            let mut us = exec.run_batch(&lay.up_proj, &cl_buf, inter, npu_ns)?;
            for i in 0..n_patch {
                clamp_inplace(&mut gs[i], c[18], c[19]);
                clamp_inplace(&mut us[i], c[22], c[23]);
                for j in 0..inter {
                    cl_d[i][j] = (gelu_pytorch_tanh(gs[i][j]) * us[i][j]).clamp(c[24], c[25]);
                }
            }
            let mut ds = exec.run_batch(&lay.down_proj, &cl_d, h, npu_ns)?;
            for (hv, dv) in hidden.iter_mut().zip(ds.iter_mut()) {
                clamp_inplace(dv, c[26], c[27]);
                rms_norm_add_into(dv, &lay.post_ff_ln, eps, hv);
            }
        }

        // Spatial 3x3 pooling + sqrt(H) + optional standardize + RMSNorm(no scale) + embed_vision
        let k = v.cfg.pooling_kernel_size;
        let k2 = (k * k) as f32;
        let max_x = positions.iter().map(|&(x, _)| x).max().unwrap_or(0) as usize + 1;
        let max_y = positions.iter().map(|&(_, y)| y).max().unwrap_or(0) as usize + 1;
        let gw = (max_x / k).max(1);
        let gh = (max_y / k).max(1);
        let mut pooled = vec![vec![0.0f32; h]; gw * gh];
        for (i, &(px, py)) in positions.iter().enumerate() {
            if px < 0 || py < 0 {
                continue;
            }
            let idx = (px as usize / k) + gw * (py as usize / k);
            if idx < pooled.len() {
                for d in 0..h {
                    pooled[idx][d] += hidden[i][d] / k2;
                }
            }
        }
        let scale = (h as f32).sqrt();
        let mut normed = vec![vec![0.0f32; h]; pooled.len()];
        for (p, n) in pooled.iter_mut().zip(normed.iter_mut()) {
            for val in p.iter_mut() {
                *val *= scale;
            }
            if v.cfg.standardize
                && let (Some(sb), Some(ss)) = (&v.std_bias, &v.std_scale)
            {
                for d in 0..h {
                    p[d] = (p[d] - sb[d]) * ss[d];
                }
            }
            rms_norm_no_scale_into(p, eps, n);
        }
        exec.run_batch(&v.embed_proj, &normed, v.cfg.text_hidden_size, npu_ns)
    }

    fn run_audio_encoder(
        exec: &mut MmExec<'_>,
        a: &AudioEncoderRt,
        mel_flat: &[f32],
        t_frames: usize,
        mask: &[bool],
        npu_ns: &mut u64,
    ) -> Result<Vec<Vec<f32>>> {
        let h = a.cfg.hidden_size;
        let eps = a.cfg.rms_norm_eps;
        let gclip = a.cfg.gradient_clipping;
        let res_w = a.cfg.residual_weight;

        let sub_conv = |x: &[f32],
                        c_in: usize,
                        t_in: usize,
                        f_in: usize,
                        m: &[bool],
                        cw: &[f32],
                        c_out: usize,
                        nw: &[f32]|
         -> (Vec<f32>, usize, usize, Vec<bool>) {
            let mut xm = x.to_vec();
            for c in 0..c_in {
                for (t, &valid) in m.iter().enumerate().take(t_in) {
                    if !valid {
                        let off = (c * t_in + t) * f_in;
                        xm[off..off + f_in].fill(0.0);
                    }
                }
            }
            let t_out = (t_in + 2 - 3) / 2 + 1;
            let f_out = (f_in + 2 - 3) / 2 + 1;
            let mut y = vec![0.0f32; c_out * t_out * f_out];
            for co in 0..c_out {
                for to in 0..t_out {
                    let ti0 = (to * 2) as isize - 1;
                    for fo in 0..f_out {
                        let fi0 = (fo * 2) as isize - 1;
                        let mut acc = 0.0f32;
                        for ci in 0..c_in {
                            let wb = (co * c_in + ci) * 9;
                            let xc = ci * t_in * f_in;
                            for kt in 0..3isize {
                                let ti = ti0 + kt;
                                if ti < 0 || ti >= t_in as isize {
                                    continue;
                                }
                                let xt = xc + (ti as usize) * f_in;
                                for kf in 0..3isize {
                                    let fi = fi0 + kf;
                                    if fi < 0 || fi >= f_in as isize {
                                        continue;
                                    }
                                    acc += xm[xt + fi as usize]
                                        * cw[wb + (kt as usize) * 3 + (kf as usize)];
                                }
                            }
                        }
                        y[(co * t_out + to) * f_out + fo] = acc;
                    }
                }
            }
            let mut out = vec![0.0f32; c_out * t_out * f_out];
            let mut tmp = vec![0.0f32; c_out];
            let mut nrm = vec![0.0f32; c_out];
            for to in 0..t_out {
                for fo in 0..f_out {
                    for co in 0..c_out {
                        tmp[co] = y[(co * t_out + to) * f_out + fo];
                    }
                    layer_norm_into(&tmp, nw, None, eps, &mut nrm);
                    for co in 0..c_out {
                        out[(co * t_out + to) * f_out + fo] = nrm[co].max(0.0);
                    }
                }
            }
            let om: Vec<bool> = m.iter().step_by(2).take(t_out).copied().collect();
            (out, t_out, f_out, om)
        };

        let (x1, t1, f1, m1) = sub_conv(
            mel_flat,
            1,
            t_frames,
            128,
            mask,
            &a.c0_w,
            a.cfg.subsampling_conv_channels[0],
            &a.n0_w,
        );
        let (x2, t2, f2, m2) = sub_conv(
            &x1,
            a.cfg.subsampling_conv_channels[0],
            t1,
            f1,
            &m1,
            &a.c1_w,
            a.cfg.subsampling_conv_channels[1],
            &a.n1_w,
        );
        let c2 = a.cfg.subsampling_conv_channels[1];
        let mut sub_flat = vec![vec![0.0f32; f2 * c2]; t2];
        for t in 0..t2 {
            for f in 0..f2 {
                for c in 0..c2 {
                    sub_flat[t][f * c2 + c] = x2[(c * t2 + t) * f2 + f];
                }
            }
        }
        let mut hidden = exec.run_batch(&a.sub_input_proj, &sub_flat, h, npu_ns)?;

        let silu = |v: f32| v / (1.0 + crate::portable_math::portable_exp_f32(-v));
        let softplus = |v: f32| {
            if v > 20.0 {
                v
            } else {
                crate::portable_math::portable_ln_f32(
                    1.0 + crate::portable_math::portable_exp_f32(v),
                )
            }
        };
        let q_scale = audio_query_scale(a.cfg.head_dim);
        let k_scale = crate::portable_math::portable_ln_f32(1.0f32 + std::f32::consts::E)
            / std::f32::consts::LN_2;

        let mut xn = vec![vec![0.0f32; h]; t2];
        let mut cl_h = vec![vec![0.0f32; h]; t2];
        let mut cl_4h = vec![vec![0.0f32; 4 * h]; t2];

        for lay in &a.layers {
            let c = &lay.clips;
            // FFW1
            for i in 0..t2 {
                clamp_slice(&hidden[i], -gclip, gclip, &mut cl_h[i]);
                rms_norm_into(&cl_h[i], &lay.f1_pre, eps, &mut xn[i]);
                clamp_slice(&xn[i], c[0], c[1], &mut cl_h[i]);
            }
            let mut f1h = exec.run_batch(&lay.f1_1, &cl_h, 4 * h, npu_ns)?;
            for i in 0..t2 {
                for j in 0..4 * h {
                    cl_4h[i][j] = silu(f1h[i][j].clamp(c[2], c[3])).clamp(c[4], c[5]);
                }
            }
            let mut f1o = exec.run_batch(&lay.f1_2, &cl_4h, h, npu_ns)?;
            let mut tmp_o = vec![0.0f32; h];
            for (hv, ov) in hidden.iter_mut().zip(f1o.iter_mut()) {
                clamp_inplace(ov, c[6].max(-gclip), c[7].min(gclip));
                rms_norm_into(ov, &lay.f1_post, eps, &mut tmp_o);
                for (a_v, &b_v) in hv.iter_mut().zip(tmp_o.iter()) {
                    *a_v += b_v * res_w;
                }
            }

            // Self-Attention
            for i in 0..t2 {
                clamp_slice(&hidden[i], -gclip, gclip, &mut cl_h[i]);
                rms_norm_into(&cl_h[i], &lay.pre_attn, eps, &mut xn[i]);
                clamp_slice(&xn[i], c[8], c[9], &mut cl_h[i]);
            }
            let mut qs = exec.run_batch(&lay.q_proj, &cl_h, h, npu_ns)?;
            for i in 0..t2 {
                clamp_slice(&xn[i], c[12], c[13], &mut cl_h[i]);
            }
            let mut ks = exec.run_batch(&lay.k_proj, &cl_h, h, npu_ns)?;
            for i in 0..t2 {
                clamp_slice(&xn[i], c[16], c[17], &mut cl_h[i]);
            }
            let mut vs = exec.run_batch(&lay.v_proj, &cl_h, h, npu_ns)?;
            let pds: Vec<f32> = lay.pds.iter().map(|&v| q_scale * softplus(v)).collect();
            let hd = a.cfg.head_dim;
            let n_heads = a.cfg.num_attention_heads;
            for t in 0..t2 {
                clamp_inplace(&mut qs[t], c[10], c[11]);
                clamp_inplace(&mut ks[t], c[14], c[15]);
                clamp_inplace(&mut vs[t], c[18], c[19]);
                for head in 0..n_heads {
                    let b = head * hd;
                    for d in 0..hd {
                        qs[t][b + d] *= pds[d];
                        ks[t][b + d] *= k_scale;
                    }
                }
            }
            let chunk_sz = a.cfg.attention_chunk_size;
            let max_past = a.cfg.attention_context_left.saturating_sub(1);
            let max_fut = a.cfg.attention_context_right;
            let ctx_sz = chunk_sz + max_past + max_fut;
            let pos_len = lay.rel_k.len();
            let num_blocks = t2.div_ceil(chunk_sz);
            let mut ctx_by_h = vec![0.0f32; n_heads * t2 * hd];
            let head_lens = vec![t2 * hd; n_heads];
            let logit_cap = a.cfg.attention_logit_cap;
            let invalid_val = a.cfg.attention_invalid_logits_value;
            host_simd::parallel_for_chunks_mut(
                &mut ctx_by_h,
                &head_lens,
                host_simd::attn_thread_cap(),
                |head, out_h| {
                    let base = head * hd;
                    let mut bd_pad = vec![0.0f32; chunk_sz * (ctx_sz + 1)];
                    let mut scores = vec![0.0f32; ctx_sz];
                    for blk in 0..num_blocks {
                        let b0 = blk * chunk_sz;
                        bd_pad.fill(0.0);
                        for i in 0..chunk_sz {
                            let tq = b0 + i;
                            if tq < t2 {
                                let qh = &qs[tq][base..base + hd];
                                for p in 0..pos_len {
                                    bd_pad[i * (ctx_sz + 1) + p] =
                                        host_simd::dot_f32(qh, &lay.rel_k[p][base..base + hd]);
                                }
                            }
                        }
                        for i in 0..chunk_sz {
                            let tq = b0 + i;
                            if tq >= t2 {
                                continue;
                            }
                            let qh = &qs[tq][base..base + hd];
                            let mut max_s = f32::NEG_INFINITY;
                            for ci in 0..ctx_sz {
                                let tk = (b0 as isize) - (max_past as isize) + (ci as isize);
                                let ac = if tk >= 0 && (tk as usize) < t2 {
                                    host_simd::dot_f32(qh, &ks[tk as usize][base..base + hd])
                                } else {
                                    0.0
                                };
                                let bd = bd_pad[i * ctx_sz + ci];
                                let mut w = logit_cap * fast_tanh_f32((ac + bd) / logit_cap);
                                let rel = (tq as isize) - tk;
                                let left_ok = rel >= 0 && rel < (max_past as isize);
                                let right_ok = rel < 0 && (-rel) < (max_fut as isize);
                                let ok = tk >= 0
                                    && (tk as usize) < t2
                                    && m2[tk as usize]
                                    && (left_ok || right_ok);
                                if !ok {
                                    w = invalid_val;
                                }
                                scores[ci] = w;
                                if w > max_s {
                                    max_s = w;
                                }
                            }
                            let sum = host_simd::softmax_exp_sum_inplace(&mut scores, max_s);
                            let inv = (1.0f64 / sum.max(1e-30)) as f32;
                            let dst = &mut out_h[tq * hd..(tq + 1) * hd];
                            for (ci, &sc) in scores.iter().enumerate() {
                                let tk = (b0 as isize) - (max_past as isize) + (ci as isize);
                                if tk >= 0 && (tk as usize) < t2 {
                                    let w = sc * inv;
                                    let vh = &vs[tk as usize][base..base + hd];
                                    for d in 0..hd {
                                        dst[d] += w * vh[d];
                                    }
                                }
                            }
                        }
                    }
                },
            );
            let (lo, hi) = (c[20], c[21]);
            for i in 0..t2 {
                for head in 0..n_heads {
                    let src = &ctx_by_h[(head * t2 + i) * hd..(head * t2 + i + 1) * hd];
                    let dst = &mut cl_h[i][head * hd..(head + 1) * hd];
                    for d in 0..hd {
                        dst[d] = src[d].clamp(lo, hi);
                    }
                }
            }
            let mut ao = exec.run_batch(&lay.attn_post, &cl_h, h, npu_ns)?;
            for (hv, ov) in hidden.iter_mut().zip(ao.iter_mut()) {
                clamp_inplace(ov, c[22].max(-gclip), c[23].min(gclip));
                rms_norm_add_into(ov, &lay.post_attn, eps, hv);
            }

            // LightConv1d
            for i in 0..t2 {
                rms_norm_into(&hidden[i], &lay.lc_pre, eps, &mut xn[i]);
                clamp_slice(&xn[i], c[24], c[25], &mut cl_h[i]);
            }
            let mut lcs = exec.run_batch(&lay.lc_start, &cl_h, 2 * h, npu_ns)?;
            let mut lcg = vec![vec![0.0f32; h]; t2];
            for i in 0..t2 {
                clamp_inplace(&mut lcs[i], c[26], c[27]);
                for d in 0..h {
                    lcg[i][d] =
                        lcs[i][d] / (1.0 + crate::portable_math::portable_exp_f32(-lcs[i][h + d]));
                }
            }
            let k_sz = a.cfg.conv_kernel_size;
            let lpad = k_sz.saturating_sub(1);
            for t in 0..t2 {
                for ch in 0..h {
                    let mut acc = 0.0f32;
                    let wc = &lay.lc_dw[ch * k_sz..(ch + 1) * k_sz];
                    for (ki, &wk) in wc.iter().enumerate() {
                        let st = (t as isize) - (lpad as isize) + (ki as isize);
                        if st >= 0 && (st as usize) < t2 {
                            acc += lcg[st as usize][ch] * wk;
                        }
                    }
                    xn[t][ch] = acc.clamp(-gclip, gclip);
                }
                rms_norm_into(&xn[t], &lay.lc_cn, eps, &mut cl_h[t]);
                for val in &mut cl_h[t] {
                    *val = silu(*val).clamp(c[28], c[29]);
                }
            }
            let mut lco = exec.run_batch(&lay.lc_end, &cl_h, h, npu_ns)?;
            for (hv, ov) in hidden.iter_mut().zip(lco.iter_mut()) {
                clamp_inplace(ov, c[30], c[31]);
                for (a_v, &b_v) in hv.iter_mut().zip(ov.iter()) {
                    *a_v += b_v;
                }
            }

            // FFW2
            for i in 0..t2 {
                clamp_slice(&hidden[i], -gclip, gclip, &mut cl_h[i]);
                rms_norm_into(&cl_h[i], &lay.f2_pre, eps, &mut xn[i]);
                clamp_slice(&xn[i], c[32], c[33], &mut cl_h[i]);
            }
            f1h = exec.run_batch(&lay.f2_1, &cl_h, 4 * h, npu_ns)?;
            for i in 0..t2 {
                for j in 0..4 * h {
                    cl_4h[i][j] = silu(f1h[i][j].clamp(c[34], c[35])).clamp(c[36], c[37]);
                }
            }
            f1o = exec.run_batch(&lay.f2_2, &cl_4h, h, npu_ns)?;
            for (hv, ov) in hidden.iter_mut().zip(f1o.iter_mut()) {
                clamp_inplace(ov, c[38].max(-gclip), c[39].min(gclip));
                rms_norm_into(ov, &lay.f2_post, eps, &mut tmp_o);
                for (a_v, &b_v) in hv.iter_mut().zip(tmp_o.iter()) {
                    *a_v += b_v * res_w;
                }
            }

            // norm_out
            for hv in &mut hidden {
                clamp_slice(hv, -gclip, gclip, &mut tmp_o);
                rms_norm_into(&tmp_o, &lay.norm_out, eps, hv);
            }
        }

        // output_proj + bias -> RMSNorm(no scale) -> embed_audio -> keep valid mask rows
        let mut ap = exec.run_batch(&a.output_proj, &hidden, a.cfg.output_proj_dims, npu_ns)?;
        let mut valid_norm = Vec::new();
        for (i, row) in ap.iter_mut().enumerate() {
            if !m2.get(i).copied().unwrap_or(false) {
                continue;
            }
            for (av, &bv) in row.iter_mut().zip(a.output_proj_bias.iter()) {
                *av += bv;
            }
            let mut n = vec![0.0f32; a.cfg.output_proj_dims];
            rms_norm_no_scale_into(row, eps, &mut n);
            valid_norm.push(n);
        }
        exec.run_batch(&a.embed_proj, &valid_norm, a.cfg.text_hidden_size, npu_ns)
    }

    fn run_unified_vision(
        exec: &mut MmExec<'_>,
        u: &UnifiedEncoderRt,
        merged: &[Vec<f32>],
        positions: &[(i32, i32)],
        npu_ns: &mut u64,
    ) -> Result<Vec<Vec<f32>>> {
        let p_dim = u.cfg.model_patch_size * u.cfg.model_patch_size * 3;
        let d_mm = u.cfg.mm_embed_dim;
        let mut x1 = vec![vec![0.0f32; p_dim]; merged.len()];
        for (src, dst) in merged.iter().zip(x1.iter_mut()) {
            layer_norm_into(src, &u.ln1_w, Some(&u.ln1_b), u.cfg.layer_norm_eps, dst);
        }
        let mut x2 = exec.run_batch(&u.patch_dense, &x1, d_mm, npu_ns)?;
        let mut x3 = vec![vec![0.0f32; d_mm]; merged.len()];
        let mut pe_x = vec![0.0f32; d_mm];
        let mut pe_y = vec![0.0f32; d_mm];
        let mut tmp = vec![0.0f32; d_mm];
        for (i, row) in x2.iter_mut().enumerate() {
            for (a, &b) in row.iter_mut().zip(u.patch_dense_b.iter()) {
                *a += b;
            }
            layer_norm_into(
                row,
                &u.ln2_w,
                Some(&u.ln2_b),
                u.cfg.layer_norm_eps,
                &mut tmp,
            );
            let (px, py) = positions[i];
            if px >= 0 {
                u.pos_embed
                    .decode_row_scaled((px as usize) * 2, 1.0, &mut pe_x);
                for d in 0..d_mm {
                    tmp[d] += pe_x[d];
                }
            }
            if py >= 0 {
                u.pos_embed
                    .decode_row_scaled((py as usize) * 2 + 1, 1.0, &mut pe_y);
                for d in 0..d_mm {
                    tmp[d] += pe_y[d];
                }
            }
            layer_norm_into(
                &tmp,
                &u.pos_norm_w,
                Some(&u.pos_norm_b),
                u.cfg.layer_norm_eps,
                row,
            );
            rms_norm_no_scale_into(row, u.cfg.rms_norm_eps, &mut x3[i]);
        }
        exec.run_batch(&u.embed_vision_proj, &x3, u.cfg.text_hidden_size, npu_ns)
    }

    fn run_unified_audio(
        exec: &mut MmExec<'_>,
        u: &UnifiedEncoderRt,
        frames: &[Vec<f32>],
        npu_ns: &mut u64,
    ) -> Result<Vec<Vec<f32>>> {
        let proj = u.embed_audio_proj.as_ref().ok_or_else(|| {
            ExtRuntimeError::Validation("unified mm bundle missing uni_embed_audio_proj".into())
        })?;
        let mut normed = vec![vec![0.0f32; u.cfg.audio_samples_per_token]; frames.len()];
        for (src, dst) in frames.iter().zip(normed.iter_mut()) {
            rms_norm_no_scale_into(src, u.cfg.rms_norm_eps, dst);
        }
        exec.run_batch(proj, &normed, u.cfg.text_hidden_size, npu_ns)
    }
}

struct MmExec<'a> {
    backend: &'a PackBackend,
    dev: Option<&'a Arc<dyn AriesDevice>>,
    io: Option<&'a mut SharedIoArena>,
    timeout_ms: u32,
    hblk: usize,
}

impl MmExec<'_> {
    fn run_batch(
        &mut self,
        proj: &ShardedProj,
        xs: &[Vec<f32>],
        out_dim: usize,
        npu_ns: &mut u64,
    ) -> Result<Vec<Vec<f32>>> {
        #[cfg(test)]
        for src in xs {
            crate::pack_llm::tests::note_m1_row(src);
        }
        if xs.is_empty() {
            return Ok(Vec::new());
        }
        if xs.len() > 1 && !matches!(self.backend, PackBackend::CpuSim) {
            let in_dim = xs[0].len();
            let mut x_flat = vec![0.0f32; xs.len() * in_dim];
            for (i, src) in xs.iter().enumerate() {
                let row = &mut x_flat[i * in_dim..(i + 1) * in_dim];
                row.copy_from_slice(src);
                if self.hblk > 1 {
                    fwht_blocks_inplace(row, self.hblk);
                }
            }
            let mut y_flat = vec![0.0f32; xs.len() * out_dim];
            run_sharded_proj_batched::<false>(
                proj,
                xs.len(),
                &x_flat,
                self.backend,
                self.dev,
                self.io.as_deref_mut(),
                self.timeout_ms,
                &mut y_flat,
                npu_ns,
            )?;
            let mut out = Vec::with_capacity(xs.len());
            for i in 0..xs.len() {
                out.push(y_flat[i * out_dim..(i + 1) * out_dim].to_vec());
            }
            return Ok(out);
        }
        let mut out = vec![vec![0.0f32; out_dim]; xs.len()];
        let mut tmp_in = vec![0.0f32; xs[0].len()];
        // Match the live device O8 dequantization multiply order (`q * (scale * inv_ratio)`)
        // on CpuSim so multimodal sidecars stay 0-ULP bit-identical across CpuSim and silicon.
        let mut run_rows = |io: &mut Option<&mut SharedIoArena>| -> Result<()> {
            for (src, dst) in xs.iter().zip(out.iter_mut()) {
                let inp = if self.hblk > 1 {
                    tmp_in.copy_from_slice(src);
                    fwht_blocks_inplace(&mut tmp_in, self.hblk);
                    &tmp_in[..]
                } else {
                    &src[..]
                };
                run_sharded_proj::<false>(
                    proj,
                    inp,
                    self.backend,
                    self.dev,
                    io.as_deref_mut(),
                    self.timeout_ms,
                    dst,
                    npu_ns,
                )?;
            }
            Ok(())
        };
        if matches!(self.backend, PackBackend::CpuSim) {
            with_cpu_sim_device_order(|| run_rows(&mut self.io))?;
        } else {
            run_rows(&mut self.io)?;
        }
        Ok(out)
    }
}

/// Deterministic Gemma 4 audio attention query scale `head_dim^(-0.5) / ln(2)` using only
/// IEEE-754 mandatory correctly-rounded binary64 `sqrt` and division (no platform `powf`).
#[inline]
pub(crate) fn audio_query_scale(head_dim: usize) -> f32 {
    ((1.0f64 / (head_dim as f64).sqrt()) / std::f64::consts::LN_2) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemma4_image_resize_patchify_merge_and_mel_sanity() {
        let (th, tw) = gemma4_target_image_size(480, 640, 16, 280, 3);
        assert_eq!(th % 48, 0);
        assert_eq!(tw % 48, 0);
        assert!((th / 48) * (tw / 48) <= 280);

        let img = RgbImage {
            width: 96,
            height: 96,
            data: (0..96 * 96 * 3).map(|i| (i % 251) as u8).collect(),
        };
        let (patches, pos) = patchify_image(&img, 16, 70, 3);
        assert_eq!(patches.len(), pos.len());
        assert_eq!(patches[0].len(), 768);
        let (merged, mpos) = merge_patches_kxk(&patches, &pos, 3);
        assert_eq!(merged.len() * 9, patches.len());
        assert_eq!(merged[0].len(), 6912);
        assert_eq!(mpos.len(), merged.len());
        // Verify merged 48x48 patch matches direct 48x48 spatial patchification bit-for-bit
        let (direct48, dpos) = patchify_image(&img, 48, 70, 1);
        assert_eq!(mpos, dpos);
        assert_eq!(merged, direct48);

        let wav = vec![0.1f32; 16_000];
        let (mel, t_frames, mask) = extract_gemma4_log_mel_128(&wav);
        assert!(t_frames >= 98);
        assert_eq!(mel.len(), t_frames * 128);
        assert_eq!(mask.len(), t_frames);
        assert!(mel.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn parse_ppm_rejects_overflow_and_truncated_payloads() {
        // w * h * 3 overflow (u64::MAX / usize::MAX scale)
        assert!(parse_ppm(b"P6 18446744073709551615 2 255\n").is_err());
        assert!(parse_ppm(b"P6 4294967296 4294967296 255\n").is_err());
        assert!(parse_ppm(b"P3 4294967296 4294967296 255\n").is_err());
        // Huge valid-u64 P3 dimensions on tiny payload must fail cleanly without OOM
        assert!(parse_ppm(b"P3 1000000 1000000 255\n1 2 3\n").is_err());
        // Truncated P6 and zero dimensions
        assert!(parse_ppm(b"P6 4 4 255\n\x00\x01").is_err());
        assert!(parse_ppm(b"P6 0 4 255\n").is_err());

        // Valid P6 and P3 round-trip
        let p6 = parse_ppm(b"P6 1 2 255\n\x01\x02\x03\x04\x05\x06").expect("valid P6");
        assert_eq!((p6.width, p6.height), (1, 2));
        assert_eq!(p6.data, vec![1, 2, 3, 4, 5, 6]);
        let p3 = parse_ppm(b"P3 1 1 255\n10 20 30\n").expect("valid P3");
        assert_eq!(p3.data, vec![10, 20, 30]);
    }

    #[test]
    fn parse_bmp_rejects_overflow_and_truncated_payloads() {
        fn make_bmp_hdr(off: u32, w: i32, h: i32, bpp: u16, comp: u32) -> Vec<u8> {
            let mut b = vec![0u8; 54];
            b[0..2].copy_from_slice(b"BM");
            b[10..14].copy_from_slice(&off.to_le_bytes());
            b[18..22].copy_from_slice(&w.to_le_bytes());
            b[22..26].copy_from_slice(&h.to_le_bytes());
            b[28..30].copy_from_slice(&bpp.to_le_bytes());
            b[30..34].copy_from_slice(&comp.to_le_bytes());
            b
        }

        // stride * height and width * height * 3 overflow / truncation
        assert!(parse_bmp(&make_bmp_hdr(54, i32::MAX, i32::MAX, 32, 0)).is_err());
        assert!(parse_bmp(&make_bmp_hdr(54, i32::MAX, i32::MIN, 24, 0)).is_err());
        assert!(parse_bmp(&make_bmp_hdr(u32::MAX, 4, 4, 24, 0)).is_err());
        assert!(parse_bmp(&make_bmp_hdr(54, 1024, 1024, 24, 0)).is_err());
        assert!(parse_bmp(&make_bmp_hdr(54, 0, 4, 24, 0)).is_err());

        // Valid 2x1 24-bit top-down BMP (2*3=6B -> stride 8B)
        let mut ok = make_bmp_hdr(54, 2, -1, 24, 0);
        ok.extend_from_slice(&[3, 2, 1, 6, 5, 4, 0, 0]); // BGR -> RGB
        let img = parse_bmp(&ok).expect("valid BMP");
        assert_eq!((img.width, img.height), (2, 1));
        assert_eq!(img.data, vec![1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn parse_wav_rejects_zero_sample_rate_overflow_and_huge_resample() {
        fn make_wav(
            ch: u16,
            sr: u32,
            bps: u16,
            data_sz_override: Option<u32>,
            pcm: &[u8],
        ) -> Vec<u8> {
            let mut w = Vec::new();
            w.extend_from_slice(b"RIFF");
            w.extend_from_slice(&0u32.to_le_bytes());
            w.extend_from_slice(b"WAVE");
            w.extend_from_slice(b"fmt ");
            w.extend_from_slice(&16u32.to_le_bytes());
            w.extend_from_slice(&1u16.to_le_bytes()); // PCM
            w.extend_from_slice(&ch.to_le_bytes());
            w.extend_from_slice(&sr.to_le_bytes());
            w.extend_from_slice(&0u32.to_le_bytes()); // byte_rate
            w.extend_from_slice(&0u16.to_le_bytes()); // block_align
            w.extend_from_slice(&bps.to_le_bytes());
            w.extend_from_slice(b"data");
            let dsz = data_sz_override.unwrap_or(pcm.len() as u32);
            w.extend_from_slice(&dsz.to_le_bytes());
            w.extend_from_slice(pcm);
            w
        }

        let pcm = [0u8; 16]; // 8 mono samples
        assert!(parse_wav_16k_mono(&make_wav(1, 0, 16, None, &pcm)).is_err());
        assert!(parse_wav_16k_mono(&make_wav(0, 16_000, 16, None, &pcm)).is_err());
        assert!(parse_wav_16k_mono(&make_wav(1, 16_000, 16, Some(u32::MAX), &pcm)).is_err());
        // Pathological sample_rate=1 Hz with 10_000 samples would demand 160M output samples -> reject
        let big_pcm = vec![0u8; 20_000];
        assert!(parse_wav_16k_mono(&make_wav(1, 1, 16, None, &big_pcm)).is_err());

        // Valid 8 kHz PCM16 resamples cleanly to ~2x length at 16 kHz
        let res = parse_wav_16k_mono(&make_wav(1, 8_000, 16, None, &pcm)).expect("valid 8 kHz WAV");
        assert_eq!(res.len(), 16);
    }

    #[test]
    fn audio_frames_and_target_size_handle_zero_params_safely() {
        assert!(extract_gemma4_unified_audio_frames(&[0.0; 16], 0).is_empty());
        assert_eq!(gemma4_target_image_size(100, 100, 0, 70, 3), (0, 0));
        assert_eq!(gemma4_target_image_size(100, 100, 16, 0, 3), (0, 0));
        assert_eq!(gemma4_target_image_size(100, 100, 16, 70, 0), (0, 0));
        let mut dst = [0.0f32; 4];
        layer_norm_into(
            &[1.0, 2.0, 3.0, 4.0],
            &[1.0; 4],
            Some(&[0.5, 0.5]),
            1e-5,
            &mut dst,
        );
        assert!(dst.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn audio_query_scale_deterministic_across_head_dims() {
        assert_eq!(audio_query_scale(627).to_bits(), 0x3d6b_fe6e);
        let mut fnv = 0xcbf2_9ce4_8422_2325u64;
        for hd in 1..=4096usize {
            let s = audio_query_scale(hd);
            assert!(s.is_finite() && s > 0.0);
            fnv = (fnv ^ u64::from(s.to_bits())).wrapping_mul(0x0000_0100_0000_01b3);
        }
        assert_eq!(fnv, 0xca18_05de_45c2_9776);
    }
}
