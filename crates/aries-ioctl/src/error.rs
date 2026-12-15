// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use thiserror::Error;

#[derive(Debug, Error)]
pub enum IoctlError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("device ioctl '{op}' failed with errno {errno}: {message}")]
    Sys {
        op: &'static str,
        errno: i32,
        message: String,
    },

    #[error("device not supported on this platform (use MockDevice on non-Linux hosts)")]
    UnsupportedPlatform,

    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    #[error("NPU DDR out of memory (requested {requested} bytes)")]
    OutOfMemory { requested: u64 },

    #[error("address 0x{addr:x} is not allocated")]
    NotAllocated { addr: u64 },

    #[error("core {core} is not owned by this handle")]
    CoreNotOwned { core: usize },

    #[error("core lock unavailable or timed out")]
    CoreBusy,

    #[error("operation timed out after {timeout_ms} ms")]
    Timeout { timeout_ms: u64 },

    #[error("DMA buffer 0x{ptr:x} is not registered")]
    DmaNotRegistered { ptr: u64 },

    #[error(
        "DMA resource limit: requested transfer {requested} bytes; staging attempt {staging} bytes; {limits}; {cause}"
    )]
    DmaResource {
        requested: usize,
        staging: usize,
        limits: String,
        cause: String,
    },

    #[error("DMA failed: {transfer}; registration release also failed: {release}")]
    DmaCleanup { transfer: String, release: String },

    #[error("device is offline or removed")]
    DeviceRemoved,
}

pub type Result<T> = std::result::Result<T, IoctlError>;
