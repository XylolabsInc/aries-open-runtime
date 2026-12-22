// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use thiserror::Error;

#[derive(Debug, Error)]
pub enum MxqError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("invalid MXQ magic: expected '.MXQ', got {0:02x?}")]
    InvalidMagic([u8; 4]),

    #[error("unsupported MXQ format version: {0} (supported: 7, 8)")]
    UnsupportedVersion(u16),

    #[error("invalid MXQ format: {0}")]
    InvalidFormat(String),

    #[error("unexpected EOF at offset 0x{offset:x} while reading {context}")]
    UnexpectedEof {
        offset: usize,
        context: &'static str,
    },

    #[error("expected tag '{expected}' at offset 0x{offset:x}, got {actual:02x?}")]
    ExpectedTag {
        expected: &'static str,
        offset: usize,
        actual: [u8; 4],
    },

    #[error("expected sentinel 0x78563412 at offset 0x{offset:x}, got {actual:02x?}")]
    ExpectedSentinel { offset: usize, actual: [u8; 4] },

    #[error("invalid UTF-8 string at offset 0x{offset:x}")]
    InvalidUtf8 { offset: usize },

    #[error("MsgPack decode error at offset 0x{offset:x}: {message}")]
    MsgPack { offset: usize, message: String },

    #[error(
        "checksum mismatch in {section} (expected 0x{expected:08x}, computed 0x{computed:08x})"
    )]
    ChecksumMismatch {
        section: String,
        expected: u32,
        computed: u32,
    },

    #[error("{0}")]
    Relocation(String),

    #[error("missing required bundle file: {0}")]
    MissingBundleFile(String),

    #[error("SHA-256 mismatch for {file}: expected {expected}, computed {computed}")]
    Sha256Mismatch {
        file: String,
        expected: String,
        computed: String,
    },
}

pub type Result<T> = std::result::Result<T, MxqError>;
