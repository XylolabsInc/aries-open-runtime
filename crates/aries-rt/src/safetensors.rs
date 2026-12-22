// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust safe `.safetensors` reader for Hugging Face embedding tables (F32 / F16 / BF16).

use crate::error::{Result, RuntimeError};
use crate::quant::unpack_f16_to_f32_into;
use memmap2::Mmap;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
#[cfg(not(unix))]
use std::io::{Seek, SeekFrom};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::Path;
#[cfg(not(unix))]
use std::sync::Mutex;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SafeDtype {
    F32,
    F16,
    Bf16,
}

impl SafeDtype {
    pub fn elem_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorMeta {
    pub dtype: SafeDtype,
    pub shape: Vec<usize>,
    pub data_start: u64,
    pub data_end: u64,
}

#[derive(Debug, Deserialize)]
struct RawEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

/// On-demand `.safetensors` reader backed by read-only `mmap` when available (zero-syscall
/// embedding lookup on the decode hot path, falling back to `pread` if `mmap` fails).
pub struct SafeTensorsReader {
    #[cfg(unix)]
    file: File,
    #[cfg(not(unix))]
    file: Mutex<File>,
    mmap: Option<Mmap>,
    data_base: u64,
    tensors: BTreeMap<String, TensorMeta>,
}

impl SafeTensorsReader {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let mut f = File::open(path.as_ref())?;
        let file_size = f.metadata()?.len();
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)?;
        let header_len = u64::from_le_bytes(len_buf);
        if header_len > 64 * 1024 * 1024 {
            return Err(RuntimeError::Safetensors(
                "header exceeds 64 MiB limit".into(),
            ));
        }
        let mut header_bytes = vec![0u8; header_len as usize];
        f.read_exact(&mut header_bytes)?;
        let raw_map: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&header_bytes)?;

        let mut tensors = BTreeMap::new();
        for (name, val) in raw_map {
            if name == "__metadata__" {
                continue;
            }
            let entry: RawEntry = serde_json::from_value(val).map_err(|e| {
                RuntimeError::Safetensors(format!("invalid tensor entry '{name}': {e}"))
            })?;
            let dtype = match entry.dtype.as_str() {
                "F32" => SafeDtype::F32,
                "F16" => SafeDtype::F16,
                "BF16" => SafeDtype::Bf16,
                _ => continue,
            };
            let [start, end] = entry.data_offsets;
            let bytes = entry
                .shape
                .iter()
                .try_fold(dtype.elem_size() as u64, |n, &dim| {
                    n.checked_mul(dim as u64)
                });
            if bytes.is_none()
                || end.checked_sub(start) != bytes
                || end
                    .checked_add(8 + header_len)
                    .is_none_or(|n| n > file_size)
            {
                return Err(RuntimeError::Safetensors(format!(
                    "invalid data extent for '{name}'"
                )));
            }
            tensors.insert(
                name,
                TensorMeta {
                    dtype,
                    shape: entry.shape,
                    data_start: start,
                    data_end: end,
                },
            );
        }

        // SAFETY: Read-only mapping of immutable model weights file.
        #[allow(unsafe_code)]
        let mmap = unsafe { Mmap::map(&f).ok() };

        Ok(Self {
            #[cfg(unix)]
            file: f,
            #[cfg(not(unix))]
            file: Mutex::new(f),
            mmap,
            data_base: 8 + header_len,
            tensors,
        })
    }

    /// The whole file as mapped, `None` where it could not be mapped.
    pub fn mapped(&self) -> Option<&[u8]> {
        self.mmap.as_deref()
    }

    pub fn tensor_names(&self) -> Vec<&str> {
        self.tensors.keys().map(String::as_str).collect()
    }

    pub fn tensor_meta(&self, name: &str) -> Option<&TensorMeta> {
        self.tensors.get(name)
    }

    /// Find the standard token embedding tensor name (`model.embed_tokens.weight` or `embed_tokens.weight`).
    pub fn find_embedding_tensor(&self) -> Option<&str> {
        for cand in [
            "model.embed_tokens.weight",
            "embed_tokens.weight",
            "transformer.wte.weight",
        ] {
            if self.tensors.contains_key(cand) {
                return Some(cand);
            }
        }
        self.tensors
            .keys()
            .find(|k| k.contains("embed_tokens"))
            .map(String::as_str)
    }

    /// Decode a batch of rows `[row_idx, :]` directly into `out` (reusing allocation, zero syscalls
    /// when `mmap`-backed).
    pub fn read_embedding_rows_into(
        &self,
        tensor_name: &str,
        token_ids: &[u32],
        out: &mut Vec<f32>,
    ) -> Result<()> {
        let meta = self.tensors.get(tensor_name).ok_or_else(|| {
            RuntimeError::Safetensors(format!("tensor '{tensor_name}' not found"))
        })?;
        if meta.shape.len() != 2 {
            return Err(RuntimeError::Safetensors(format!(
                "expected 2D embedding tensor, got shape {:?}",
                meta.shape
            )));
        }
        let vocab = meta.shape[0];
        let hidden = meta.shape[1];
        let row_bytes = hidden * meta.dtype.elem_size();
        let total = token_ids.len().saturating_mul(hidden);
        out.clear();
        out.resize(total, 0.0);

        if let Some(ref map) = self.mmap {
            for (slot, &tok) in token_ids.iter().enumerate() {
                let row = tok as usize;
                if row >= vocab {
                    return Err(RuntimeError::Safetensors(format!(
                        "token {tok} exceeds {vocab} embedding rows"
                    )));
                }
                let off = (self.data_base + meta.data_start) as usize + row * row_bytes;
                let end = off + row_bytes;
                if end > map.len() {
                    return Err(RuntimeError::Safetensors(
                        "embedding row exceeds mapped file".into(),
                    ));
                }
                let raw = &map[off..end];
                let dst = &mut out[slot * hidden..(slot + 1) * hidden];
                decode_raw_to_f32(meta.dtype, raw, dst);
            }
            return Ok(());
        }

        let mut raw_row = vec![0u8; row_bytes];
        for (slot, &tok) in token_ids.iter().enumerate() {
            let row = tok as usize;
            if row >= vocab {
                return Err(RuntimeError::Safetensors(format!(
                    "token {tok} exceeds {vocab} embedding rows"
                )));
            }
            let off = self.data_base + meta.data_start + (row as u64) * (row_bytes as u64);
            #[cfg(unix)]
            self.file.read_exact_at(&mut raw_row, off)?;
            #[cfg(not(unix))]
            {
                let mut file = self.file.lock().expect("safetensors file lock");
                file.seek(SeekFrom::Start(off))?;
                file.read_exact(&mut raw_row)?;
            }
            let dst = &mut out[slot * hidden..(slot + 1) * hidden];
            decode_raw_to_f32(meta.dtype, &raw_row, dst);
        }
        Ok(())
    }

    /// Read a batch of rows `[row_idx, :]` from a 2D `[vocab, hidden]` tensor as FP32.
    pub fn read_embedding_rows(&self, tensor_name: &str, token_ids: &[u32]) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        self.read_embedding_rows_into(tensor_name, token_ids, &mut out)?;
        Ok(out)
    }

    /// Read an entire tensor into FP32 (e.g. `model.visual.pos_embed.weight` `[2304, 1024]`).
    pub fn read_all_f32(&self, tensor_name: &str) -> Result<Vec<f32>> {
        let meta = self.tensors.get(tensor_name).ok_or_else(|| {
            RuntimeError::Safetensors(format!("tensor '{tensor_name}' not found"))
        })?;
        let byte_len = (meta.data_end - meta.data_start) as usize;
        let elem_count = byte_len / meta.dtype.elem_size();
        let mut out = vec![0.0f32; elem_count];
        let off = (self.data_base + meta.data_start) as usize;
        if let Some(ref map) = self.mmap
            && off + byte_len <= map.len()
        {
            decode_raw_to_f32(meta.dtype, &map[off..off + byte_len], &mut out);
            return Ok(out);
        }
        let mut raw = vec![0u8; byte_len];
        let off_u64 = self.data_base + meta.data_start;
        #[cfg(unix)]
        self.file.read_exact_at(&mut raw, off_u64)?;
        #[cfg(not(unix))]
        {
            let mut file = self.file.lock().expect("safetensors file lock");
            file.seek(SeekFrom::Start(off_u64))?;
            file.read_exact(&mut raw)?;
        }
        decode_raw_to_f32(meta.dtype, &raw, &mut out);
        Ok(out)
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "avx2")]
unsafe fn unpack_bf16_avx2(raw: &[u8], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = (raw.len() / 2).min(dst.len());
    let src_ptr = raw.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        unsafe {
            let v16 = _mm_loadu_si128(src_ptr.add(i * 2) as *const __m128i);
            let v32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(v16), 16);
            _mm256_storeu_ps(dst_ptr.add(i), _mm256_castsi256_ps(v32));
        }
        i += 8;
    }
    while i < n {
        let bits = u32::from(u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]])) << 16;
        dst[i] = f32::from_bits(bits);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "avx512f")]
unsafe fn unpack_bf16_avx512(raw: &[u8], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = (raw.len() / 2).min(dst.len());
    let src_ptr = raw.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        unsafe {
            let v16 = _mm256_loadu_si256(src_ptr.add(i * 2) as *const __m256i);
            let v32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(v16), 16);
            _mm512_storeu_ps(dst_ptr.add(i), _mm512_castsi512_ps(v32));
        }
        i += 16;
    }
    while i < n {
        let bits = u32::from(u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]])) << 16;
        dst[i] = f32::from_bits(bits);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
unsafe fn unpack_bf16_neon(raw: &[u8], dst: &mut [f32]) {
    use std::arch::aarch64::*;
    let n = (raw.len() / 2).min(dst.len());
    let src_ptr = raw.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let mut i = 0usize;
    // SAFETY: NEON is mandatory on aarch64; bounds checked by loop guards.
    unsafe {
        let zero = vdupq_n_u16(0);
        while i + 16 <= n {
            let a = vld1q_u16(src_ptr.add(i * 2) as *const u16);
            let b = vld1q_u16(src_ptr.add((i + 8) * 2) as *const u16);
            vst1q_f32(dst_ptr.add(i), vreinterpretq_f32_u16(vzip1q_u16(zero, a)));
            vst1q_f32(
                dst_ptr.add(i + 4),
                vreinterpretq_f32_u16(vzip2q_u16(zero, a)),
            );
            vst1q_f32(
                dst_ptr.add(i + 8),
                vreinterpretq_f32_u16(vzip1q_u16(zero, b)),
            );
            vst1q_f32(
                dst_ptr.add(i + 12),
                vreinterpretq_f32_u16(vzip2q_u16(zero, b)),
            );
            i += 16;
        }
        while i + 8 <= n {
            let v16 = vld1q_u16(src_ptr.add(i * 2) as *const u16);
            vst1q_f32(dst_ptr.add(i), vreinterpretq_f32_u16(vzip1q_u16(zero, v16)));
            vst1q_f32(
                dst_ptr.add(i + 4),
                vreinterpretq_f32_u16(vzip2q_u16(zero, v16)),
            );
            i += 8;
        }
    }
    while i < n {
        let bits = u32::from(u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]])) << 16;
        dst[i] = f32::from_bits(bits);
        i += 1;
    }
}

/// Unpack little-endian BF16 bytes into FP32 using AVX-512 / AVX2 / NEON / scalar.
pub fn unpack_bf16_to_f32_into(raw: &[u8], dst: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") {
        // SAFETY: Runtime feature check confirmed AVX-512F support.
        #[allow(unsafe_code)]
        unsafe {
            unpack_bf16_avx512(raw, dst);
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: Runtime feature check confirmed AVX2 support.
        #[allow(unsafe_code)]
        unsafe {
            unpack_bf16_avx2(raw, dst);
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64.
        #[allow(unsafe_code)]
        unsafe {
            unpack_bf16_neon(raw, dst);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    unpack_bf16_to_f32_scalar_into(raw, dst);
}

/// Scalar reference BF16 -> FP32 unpack (used by parity tests and benchmarks).
pub fn unpack_bf16_to_f32_scalar_into(raw: &[u8], dst: &mut [f32]) {
    for (o, &chunk) in dst.iter_mut().zip(raw.as_chunks::<2>().0.iter()) {
        *o = f32::from_bits(u32::from(u16::from_le_bytes(chunk)) << 16);
    }
}

fn decode_raw_to_f32(dtype: SafeDtype, raw: &[u8], dst: &mut [f32]) {
    match dtype {
        SafeDtype::F32 => {
            for (o, &chunk) in dst.iter_mut().zip(raw.as_chunks::<4>().0.iter()) {
                *o = f32::from_le_bytes(chunk);
            }
        }
        SafeDtype::Bf16 => {
            unpack_bf16_to_f32_into(raw, dst);
        }
        SafeDtype::F16 => {
            unpack_f16_to_f32_into(raw, dst);
        }
    }
}

pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut f = frac;
        let mut e = -14i32;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        let f32_exp = ((e + 127) as u32) << 23;
        let f32_frac = (f & 0x03FF) << 13;
        return f32::from_bits(sign | f32_exp | f32_frac);
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (frac << 13));
    }
    let f32_exp = (exp + 112) << 23;
    let f32_frac = frac << 13;
    f32::from_bits(sign | f32_exp | f32_frac)
}
