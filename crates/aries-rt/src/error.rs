// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use thiserror::Error;

#[derive(Debug, Error)]
pub enum RuntimeError {
    #[error("MXQ error: {0}")]
    Mxq(#[from] aries_mxq::MxqError),

    #[error("device ioctl error: {0}")]
    Ioctl(#[from] aries_ioctl::IoctlError),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("mode '{0}' is not supported by this MXQ archive")]
    UnsupportedMode(aries_mxq::CoreMode),

    #[error("input size mismatch: expected {expected} elements, got {actual}")]
    InputSizeMismatch { expected: usize, actual: usize },

    #[error("model has no compiled subgraph bundles")]
    EmptyModel,

    #[error("safetensors error: {0}")]
    Safetensors(String),

    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    #[error("async worker pool disconnected")]
    WorkerDisconnected,

    #[error("invalid configuration: {0}")]
    InvalidConfig(String),
}

pub type Result<T> = std::result::Result<T, RuntimeError>;
