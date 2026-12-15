// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust MsgPack decoder for MXQ `@MMA` metadata archives.

use crate::error::{MxqError, Result};
use serde_json::{Map as JsonMap, Number as JsonNumber, Value as JsonValue};

#[derive(Debug, Clone, PartialEq)]
pub enum MsgPackValue {
    Null,
    Bool(bool),
    Int(i64),
    Uint(u64),
    Float(f64),
    Str(String),
    Bin(Vec<u8>),
    Array(Vec<MsgPackValue>),
    Map(Vec<(MsgPackValue, MsgPackValue)>),
}

impl MsgPackValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Uint(v) => Some(*v),
            Self::Int(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(v) => Some(*v),
            Self::Uint(v) => i64::try_from(*v).ok(),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[MsgPackValue]> {
        match self {
            Self::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    pub fn as_map(&self) -> Option<&[(MsgPackValue, MsgPackValue)]> {
        match self {
            Self::Map(m) => Some(m.as_slice()),
            _ => None,
        }
    }

    pub fn get(&self, key: &str) -> Option<&MsgPackValue> {
        let entries = self.as_map()?;
        for (k, v) in entries {
            if k.as_str() == Some(key) {
                return Some(v);
            }
        }
        None
    }

    pub fn to_json(&self) -> JsonValue {
        match self {
            Self::Null => JsonValue::Null,
            Self::Bool(b) => JsonValue::Bool(*b),
            Self::Int(i) => JsonValue::Number((*i).into()),
            Self::Uint(u) => JsonValue::Number((*u).into()),
            Self::Float(f) => JsonNumber::from_f64(*f)
                .map(JsonValue::Number)
                .unwrap_or(JsonValue::Null),
            Self::Str(s) => JsonValue::String(s.clone()),
            Self::Bin(b) => JsonValue::String(format!("<{} bytes>", b.len())),
            Self::Array(a) => JsonValue::Array(a.iter().map(Self::to_json).collect()),
            Self::Map(m) => {
                let mut out = JsonMap::with_capacity(m.len());
                for (k, v) in m {
                    let ks = match k {
                        Self::Str(s) => s.clone(),
                        Self::Int(i) => i.to_string(),
                        Self::Uint(u) => u.to_string(),
                        other => format!("{other:?}"),
                    };
                    out.insert(ks, v.to_json());
                }
                JsonValue::Object(out)
            }
        }
    }
}

pub fn decode(data: &[u8]) -> Result<(MsgPackValue, usize)> {
    let mut pos = 0usize;
    let val = decode_value(data, &mut pos, 0)?;
    Ok((val, pos))
}

fn read_bytes<'a>(data: &'a [u8], pos: &mut usize, n: usize) -> Result<&'a [u8]> {
    let end = pos.checked_add(n).ok_or_else(|| MxqError::MsgPack {
        offset: *pos,
        message: "offset overflow".into(),
    })?;
    if end > data.len() {
        return Err(MxqError::UnexpectedEof {
            offset: *pos,
            context: "MsgPack payload",
        });
    }
    let slice = &data[*pos..end];
    *pos = end;
    Ok(slice)
}

fn read_u8(data: &[u8], pos: &mut usize) -> Result<u8> {
    Ok(read_bytes(data, pos, 1)?[0])
}

fn read_be_u16(data: &[u8], pos: &mut usize) -> Result<u16> {
    let b = read_bytes(data, pos, 2)?;
    Ok(u16::from_be_bytes([b[0], b[1]]))
}

fn read_be_u32(data: &[u8], pos: &mut usize) -> Result<u32> {
    let b = read_bytes(data, pos, 4)?;
    Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}

fn read_be_u64(data: &[u8], pos: &mut usize) -> Result<u64> {
    let b = read_bytes(data, pos, 8)?;
    Ok(u64::from_be_bytes([
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
    ]))
}

fn decode_str(data: &[u8], pos: &mut usize, len: usize) -> Result<MsgPackValue> {
    let start = *pos;
    let slice = read_bytes(data, pos, len)?;
    let s = std::str::from_utf8(slice)
        .map_err(|_| MxqError::InvalidUtf8 { offset: start })?
        .to_owned();
    Ok(MsgPackValue::Str(s))
}

fn decode_array(data: &[u8], pos: &mut usize, len: usize, depth: usize) -> Result<MsgPackValue> {
    let mut out = Vec::with_capacity(len.min(1024));
    for _ in 0..len {
        out.push(decode_value(data, pos, depth + 1)?);
    }
    Ok(MsgPackValue::Array(out))
}

fn decode_map(data: &[u8], pos: &mut usize, len: usize, depth: usize) -> Result<MsgPackValue> {
    let mut out = Vec::with_capacity(len.min(1024));
    for _ in 0..len {
        let k = decode_value(data, pos, depth + 1)?;
        let v = decode_value(data, pos, depth + 1)?;
        out.push((k, v));
    }
    Ok(MsgPackValue::Map(out))
}

fn decode_value(data: &[u8], pos: &mut usize, depth: usize) -> Result<MsgPackValue> {
    if depth > 64 {
        return Err(MxqError::MsgPack {
            offset: *pos,
            message: "maximum nesting depth exceeded".into(),
        });
    }
    let tag_off = *pos;
    let tag = read_u8(data, pos)?;
    match tag {
        0x00..=0x7f => Ok(MsgPackValue::Uint(u64::from(tag))),
        0x80..=0x8f => decode_map(data, pos, usize::from(tag & 0x0f), depth),
        0x90..=0x9f => decode_array(data, pos, usize::from(tag & 0x0f), depth),
        0xa0..=0xbf => decode_str(data, pos, usize::from(tag & 0x1f)),
        0xc0 => Ok(MsgPackValue::Null),
        0xc2 => Ok(MsgPackValue::Bool(false)),
        0xc3 => Ok(MsgPackValue::Bool(true)),
        0xc4 => {
            let n = usize::from(read_u8(data, pos)?);
            Ok(MsgPackValue::Bin(read_bytes(data, pos, n)?.to_vec()))
        }
        0xc5 => {
            let n = usize::from(read_be_u16(data, pos)?);
            Ok(MsgPackValue::Bin(read_bytes(data, pos, n)?.to_vec()))
        }
        0xc6 => {
            let n = read_be_u32(data, pos)? as usize;
            Ok(MsgPackValue::Bin(read_bytes(data, pos, n)?.to_vec()))
        }
        0xca => {
            let bits = read_be_u32(data, pos)?;
            Ok(MsgPackValue::Float(f64::from(f32::from_bits(bits))))
        }
        0xcb => {
            let bits = read_be_u64(data, pos)?;
            Ok(MsgPackValue::Float(f64::from_bits(bits)))
        }
        0xcc => Ok(MsgPackValue::Uint(u64::from(read_u8(data, pos)?))),
        0xcd => Ok(MsgPackValue::Uint(u64::from(read_be_u16(data, pos)?))),
        0xce => Ok(MsgPackValue::Uint(u64::from(read_be_u32(data, pos)?))),
        0xcf => Ok(MsgPackValue::Uint(read_be_u64(data, pos)?)),
        0xd0 => Ok(MsgPackValue::Int(i64::from(read_u8(data, pos)? as i8))),
        0xd1 => Ok(MsgPackValue::Int(i64::from(read_be_u16(data, pos)? as i16))),
        0xd2 => Ok(MsgPackValue::Int(i64::from(read_be_u32(data, pos)? as i32))),
        0xd3 => Ok(MsgPackValue::Int(read_be_u64(data, pos)? as i64)),
        0xd4 => {
            let _ext_type = read_u8(data, pos)?;
            Ok(MsgPackValue::Bin(read_bytes(data, pos, 1)?.to_vec()))
        }
        0xd5 => {
            let _ext_type = read_u8(data, pos)?;
            Ok(MsgPackValue::Bin(read_bytes(data, pos, 2)?.to_vec()))
        }
        0xd6 => {
            let _ext_type = read_u8(data, pos)?;
            Ok(MsgPackValue::Bin(read_bytes(data, pos, 4)?.to_vec()))
        }
        0xd7 => {
            let _ext_type = read_u8(data, pos)?;
            Ok(MsgPackValue::Bin(read_bytes(data, pos, 8)?.to_vec()))
        }
        0xd8 => {
            let _ext_type = read_u8(data, pos)?;
            Ok(MsgPackValue::Bin(read_bytes(data, pos, 16)?.to_vec()))
        }
        0xd9 => {
            let n = usize::from(read_u8(data, pos)?);
            decode_str(data, pos, n)
        }
        0xda => {
            let n = usize::from(read_be_u16(data, pos)?);
            decode_str(data, pos, n)
        }
        0xdb => {
            let n = read_be_u32(data, pos)? as usize;
            decode_str(data, pos, n)
        }
        0xdc => {
            let n = usize::from(read_be_u16(data, pos)?);
            decode_array(data, pos, n, depth)
        }
        0xdd => {
            let n = read_be_u32(data, pos)? as usize;
            decode_array(data, pos, n, depth)
        }
        0xde => {
            let n = usize::from(read_be_u16(data, pos)?);
            decode_map(data, pos, n, depth)
        }
        0xdf => {
            let n = read_be_u32(data, pos)? as usize;
            decode_map(data, pos, n, depth)
        }
        0xe0..=0xff => Ok(MsgPackValue::Int(i64::from(tag as i8))),
        _ => Err(MxqError::MsgPack {
            offset: tag_off,
            message: format!("unsupported tag 0x{tag:02x}"),
        }),
    }
}
