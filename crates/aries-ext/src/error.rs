// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Error types for `aries-ext`.

use aries_rt::DdrKeepSwitch;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ExtRuntimeError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("MXQ parser error: {0}")]
    Mxq(#[from] aries_mxq::MxqError),

    #[error("device ioctl error: {0}")]
    Ioctl(#[from] aries_ioctl::IoctlError),

    #[error("runtime error: {0}")]
    Runtime(#[from] aries_rt::RuntimeError),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("invalid MXQP magic: {0:?}")]
    InvalidMagic([u8; 4]),

    #[error("unsupported MXQP version {0} (supported: 1..=2)")]
    UnsupportedVersion(u16),

    #[error(
        "this pack needs aries-open-runtime {needed} or newer, and this is {running}; install a newer release"
    )]
    RuntimeTooOld { needed: String, running: String },

    #[error("truncated MXQP archive: need {needed} bytes at offset {offset}, total is {total}")]
    Truncated {
        offset: u64,
        needed: u64,
        total: u64,
    },

    #[error("MXQP total_size mismatch: header says {header}, actual is {actual}")]
    TotalSizeMismatch { header: u64, actual: u64 },

    #[error("CRC-32 mismatch in {context}: expected 0x{expected:08x}, computed 0x{computed:08x}")]
    Crc32Mismatch {
        context: String,
        expected: u32,
        computed: u32,
    },

    #[error("SHA-256 mismatch in {context}: expected {expected}, computed {computed}")]
    Sha256Mismatch {
        context: String,
        expected: String,
        computed: String,
    },

    #[error("unaligned payload offset 0x{offset:x} in {context} (must be 4 KiB aligned)")]
    UnalignedOffset { context: String, offset: u64 },

    #[error("chunk size {bytes} exceeds maximum {max} bytes")]
    InvalidChunkSize { bytes: u64, max: u64 },

    #[error("unknown compression code {0}")]
    UnknownCompression(u16),

    #[error("unknown TOC entry kind code {0}")]
    UnknownEntryKind(u16),

    #[error("decompression error ({codec}): {message}")]
    Decompression {
        codec: &'static str,
        message: String,
    },

    #[error("entry not found in .mxqpack: {0}")]
    EntryNotFound(String),

    #[error("expert not found in ExpertTable: layer={layer}, expert={expert}")]
    ExpertNotFound { layer: u32, expert: u32 },

    #[error("missing dynamic parameter binding '{0}'")]
    MissingDynParam(String),

    #[error("invalid hybrid graph or operator config: {0}")]
    InvalidGraph(String),

    #[error("invalid multi-card mesh configuration: {0}")]
    InvalidMesh(String),

    #[error("validation error: {0}")]
    Validation(String),
}

pub type Result<T> = std::result::Result<T, ExtRuntimeError>;

/// Keep allocations that staged DMA may still touch. Hold a panic for callers that must abort
/// the arena before resuming it.
pub(crate) fn catch_staged_dma<T>(
    keep: &DdrKeepSwitch,
    f: impl FnOnce() -> Result<T>,
) -> std::thread::Result<Result<T>> {
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    let uncertain = match &outcome {
        Ok(Err(ExtRuntimeError::Ioctl(e))) => e.dma_uncertain(),
        Err(_) => true,
        _ => false,
    };
    if uncertain {
        keep.keep_dma_buffers();
    }
    outcome
}

pub(crate) fn guard_staged_dma<T>(
    keep: &DdrKeepSwitch,
    f: impl FnOnce() -> Result<T>,
) -> Result<T> {
    catch_staged_dma(keep, f).unwrap_or_else(|panic| std::panic::resume_unwind(panic))
}
