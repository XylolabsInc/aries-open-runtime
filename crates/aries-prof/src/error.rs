// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Error types for `aries-prof`.

use thiserror::Error;

#[derive(Debug, Error)]
pub enum ProfError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("invalid trace file: {0}")]
    InvalidTrace(String),
}

pub type Result<T> = std::result::Result<T, ProfError>;
