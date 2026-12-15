// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust safe `.safetensors` reader for Hugging Face embedding tables (F32 / F16 / BF16).

use crate::error::{Result, RuntimeError};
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

/// On-demand `.safetensors` reader that loads only the requested rows (avoiding full-file RAM spikes).
pub struct SafeTensorsReader {
    #[cfg(unix)]
    file: File,
    #[cfg(not(unix))]
    file: Mutex<File>,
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

        Ok(Self {
            #[cfg(unix)]
            file: f,
            #[cfg(not(unix))]
            file: Mutex::new(f),
            data_base: 8 + header_len,
            tensors,
        })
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

    /// Read a batch of rows `[row_idx, :]` from a 2D `[vocab, hidden]` tensor as FP32.
    pub fn read_embedding_rows(&self, tensor_name: &str, token_ids: &[u32]) -> Result<Vec<f32>> {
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

        let mut raw_row = vec![0u8; row_bytes];
        let mut out = Vec::with_capacity(token_ids.len() * hidden);

        for &tok in token_ids {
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

            match meta.dtype {
                SafeDtype::F32 => {
                    for &chunk in raw_row.as_chunks::<4>().0 {
                        out.push(f32::from_le_bytes(chunk));
                    }
                }
                SafeDtype::Bf16 => {
                    for &chunk in raw_row.as_chunks::<2>().0 {
                        let bits = u32::from(u16::from_le_bytes(chunk)) << 16;
                        out.push(f32::from_bits(bits));
                    }
                }
                SafeDtype::F16 => {
                    for &chunk in raw_row.as_chunks::<2>().0 {
                        out.push(f16_to_f32(u16::from_le_bytes(chunk)));
                    }
                }
            }
        }
        Ok(out)
    }

    /// Read an entire tensor into FP32 (e.g. `model.visual.pos_embed.weight` `[2304, 1024]`).
    pub fn read_all_f32(&self, tensor_name: &str) -> Result<Vec<f32>> {
        let meta = self.tensors.get(tensor_name).ok_or_else(|| {
            RuntimeError::Safetensors(format!("tensor '{tensor_name}' not found"))
        })?;
        let byte_len = (meta.data_end - meta.data_start) as usize;
        let mut raw = vec![0u8; byte_len];
        let off = self.data_base + meta.data_start;
        #[cfg(unix)]
        self.file.read_exact_at(&mut raw, off)?;
        #[cfg(not(unix))]
        {
            let mut file = self.file.lock().expect("safetensors file lock");
            file.seek(SeekFrom::Start(off))?;
            file.read_exact(&mut raw)?;
        }
        let mut out = Vec::with_capacity(byte_len / meta.dtype.elem_size());
        match meta.dtype {
            SafeDtype::F32 => {
                for &chunk in raw.as_chunks::<4>().0 {
                    out.push(f32::from_le_bytes(chunk));
                }
            }
            SafeDtype::Bf16 => {
                for &chunk in raw.as_chunks::<2>().0 {
                    out.push(f32::from_bits(u32::from(u16::from_le_bytes(chunk)) << 16));
                }
            }
            SafeDtype::F16 => {
                for &chunk in raw.as_chunks::<2>().0 {
                    out.push(f16_to_f32(u16::from_le_bytes(chunk)));
                }
            }
        }
        Ok(out)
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
