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

    #[error("{context}: {source}")]
    Context {
        context: String,
        #[source]
        source: Box<IoctlError>,
    },
}

impl IoctlError {
    pub fn with_context(self, context: String) -> Self {
        Self::Context {
            context,
            source: Box::new(self),
        }
    }

    /// Staging and argument checks can fail before a DMA job is submitted.
    pub fn is_dma_setup_error(&self) -> bool {
        match self {
            Self::Context { source, .. } => source.is_dma_setup_error(),
            Self::DmaResource { .. } | Self::InvalidArgument(_) => true,
            _ => false,
        }
    }

    /// A failed stop returns EIO or ENODEV. A timeout alone means the stop succeeded.
    /// Any DMA_FREE failure leaves reuse unconfirmed, even after a successful transfer.
    pub fn dma_uncertain(&self) -> bool {
        match self {
            Self::Context { source, .. } => source.dma_uncertain(),
            Self::DeviceRemoved
            | Self::DmaCleanup { .. }
            | Self::Sys {
                errno: libc::EIO | libc::ENODEV,
                ..
            }
            | Self::Sys {
                op: "ARIES_IOC_DMA_FREE" | "DMA_FREE",
                ..
            } => true,
            _ => false,
        }
    }
}

pub type Result<T> = std::result::Result<T, IoctlError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_keeps_the_dma_classification_of_its_source() {
        let wrap = |e: IoctlError| e.with_context("inner".into()).with_context("outer".into());
        let setup = || IoctlError::InvalidArgument("length".into());
        assert!(setup().with_context("load".into()).is_dma_setup_error());
        assert!(wrap(setup()).is_dma_setup_error());
        assert!(!wrap(setup()).dma_uncertain());

        let stuck = wrap(IoctlError::DeviceRemoved);
        assert!(!stuck.is_dma_setup_error());
        assert!(stuck.dma_uncertain());
        assert!(!wrap(IoctlError::Timeout { timeout_ms: 1 }).dma_uncertain());
    }
}
