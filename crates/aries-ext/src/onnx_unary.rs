// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Elementwise functions of `host_unary` ops, computed in FP64 with `libm` and rounded once to
//! FP32.
//!
//! `aries-open-compiler` runs the same functions from `mxcc-ir/src/unary.rs`, so both give the
//! same bits.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Unary {
    /// `x * Phi(x)`: ONNX `Gelu` with `approximate = "none"`, the default.
    GeluErf,
    /// Round toward zero, as a cast to an integer type and integer division do.
    Trunc,
    /// 1 for every value but 0, as a cast to BOOL does.
    NonZero,
    /// Keep the low `bits` of an integer, as a cast to a narrower integer type does.
    Wrap { bits: u8, signed: bool },
}

impl Unary {
    pub fn apply(self, x: f32) -> f32 {
        let v = f64::from(x);
        (match self {
            // `erfc` keeps the digits that `1 + erf` loses for negative inputs.
            Self::GeluErf => 0.5 * v * libm::erfc(-v * std::f64::consts::FRAC_1_SQRT_2),
            // Integers have no negative zero.
            Self::Trunc => v.trunc() + 0.0,
            Self::Wrap { bits, signed } => {
                let range = 2f64.powi(i32::from(bits));
                let low = if signed { -range / 2.0 } else { 0.0 };
                v - range * ((v - low) / range).floor()
            }
            Self::NonZero => f64::from(u8::from(v != 0.0)),
        }) as f32
    }
}
