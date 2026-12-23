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
    Wrap {
        bits: u8,
        signed: bool,
    },
    // The functions below need plan version 3.
    Exp,
    Log,
    Erf,
    Sin,
    Cos,
    Tan,
    Abs,
    Reciprocal,
    /// `ln(1 + exp(x))`.
    Softplus,
    /// `x * tanh(softplus(x))`.
    Mish,
    /// `x * clamp(x / 6 + 0.5, 0, 1)`.
    HardSwish,
    /// `clamp(alpha * x + beta, 0, 1)`.
    HardSigmoid {
        alpha: f32,
        beta: f32,
    },
    /// `x` where it is not negative, else `alpha * x`.
    LeakyRelu {
        alpha: f32,
    },
    /// `max(0, x) + min(0, alpha * (exp(x / alpha) - 1))`.
    Celu {
        alpha: f32,
    },
    /// `x * sigmoid(alpha * x)`.
    QuickGelu {
        alpha: f32,
    },
}

fn softplus(v: f64) -> f64 {
    v.max(0.0) + libm::log1p(libm::exp(-v.abs()))
}

impl Unary {
    /// First version of the ONNX pack plan that has this function.
    pub fn plan_version(self) -> u32 {
        match self {
            Self::GeluErf | Self::Trunc | Self::NonZero | Self::Wrap { .. } => 2,
            _ => 3,
        }
    }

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
            Self::Exp => libm::exp(v),
            Self::Log => libm::log(v),
            Self::Erf => libm::erf(v),
            Self::Sin => libm::sin(v),
            Self::Cos => libm::cos(v),
            Self::Tan => libm::tan(v),
            Self::Abs => v.abs(),
            Self::Reciprocal => 1.0 / v,
            Self::Softplus => softplus(v),
            Self::Mish => v * libm::tanh(softplus(v)),
            Self::HardSwish => v * (v / 6.0 + 0.5).clamp(0.0, 1.0),
            Self::HardSigmoid { alpha, beta } => {
                (f64::from(alpha) * v + f64::from(beta)).clamp(0.0, 1.0)
            }
            Self::LeakyRelu { alpha } if v < 0.0 => f64::from(alpha) * v,
            Self::LeakyRelu { .. } => v,
            Self::Celu { .. } if v.is_nan() => v,
            Self::Celu { alpha } => {
                let a = f64::from(alpha);
                v.max(0.0) + (a * libm::expm1(v / a)).min(0.0)
            }
            Self::QuickGelu { alpha } => v / (1.0 + libm::exp(-f64::from(alpha) * v)),
        }) as f32
    }
}
