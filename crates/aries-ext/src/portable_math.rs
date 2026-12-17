// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Portable IEEE-754 single-precision transcendentals (`expf`, `tanhf`).
//!
//! Standard `f32::exp` and `f32::tanh` delegate to the platform C `libm`, which differs by 1 ULP
//! between `glibc` (Linux x86-64) and Apple `libSystem` (macOS arm64) on ~0.6–1.0% of inputs and
//! between `glibc` 2.39 and 2.43 on `tanhf`. Because A16 (`PL_HL_S8S8`) activations amplify a
//! 1-ULP boundary flip in `silu`/`sigmoid`/softcap into a quantization step across deep layers,
//! both live MLA100 host ops and `PackBackend::CpuSim` use these deterministic bit-identical
//! implementations so Linux x86-64 and macOS arm64 produce identical logits at 0 ULP.

#![forbid(unsafe_code)]

/// `64 / ln(2)` in binary64.
const INV_LN2_64: f64 = f64::from_bits(0x4057_1547_652b_82fe);
/// High 26 mantissa bits of `ln(2) / 64` (exact multiplication with `|k| <= 9600`).
const LN2_64_HI: f64 = f64::from_bits(0x3f86_2e42_fc00_0000);
/// Residual low bits `ln(2) / 64 - LN2_64_HI` (accurate to >75 bits combined).
const LN2_64_LO: f64 = f64::from_bits(0x3dd7_d1cf_79ab_c9e4);

/// Exact binary64 encodings of `2^(j / 64)` for `j in 0..64`.
const EXP2_TAB: [u64; 64] = [
    0x3ff0_0000_0000_0000,
    0x3ff0_2c9a_3e77_8061,
    0x3ff0_59b0_d315_8574,
    0x3ff0_8745_1875_9bc8,
    0x3ff0_b558_6cf9_890f,
    0x3ff0_e3ec_32d3_d1a2,
    0x3ff1_1301_d012_5b51,
    0x3ff1_429a_aea9_2de0,
    0x3ff1_72b8_3c7d_517b,
    0x3ff1_a35b_eb6f_cb75,
    0x3ff1_d487_3168_b9aa,
    0x3ff2_063b_8862_8cd6,
    0x3ff2_387a_6e75_6238,
    0x3ff2_6b45_65e2_7cdd,
    0x3ff2_9e9d_f51f_dee1,
    0x3ff2_d285_a6e4_030b,
    0x3ff3_06fe_0a31_b715,
    0x3ff3_3c08_b264_16ff,
    0x3ff3_71a7_373a_a9cb,
    0x3ff3_a7db_34e5_9ff7,
    0x3ff3_dea6_4c12_3422,
    0x3ff4_160a_21f7_2e2a,
    0x3ff4_4e08_6061_892d,
    0x3ff4_86a2_b5c1_3cd0,
    0x3ff4_bfda_d536_2a27,
    0x3ff4_f9b2_769d_2ca7,
    0x3ff5_342b_569d_4f82,
    0x3ff5_6f47_36b5_27da,
    0x3ff5_ab07_dd48_5429,
    0x3ff5_e76f_15ad_2148,
    0x3ff6_247e_b03a_5585,
    0x3ff6_6238_8255_2225,
    0x3ff6_a09e_667f_3bcd,
    0x3ff6_dfb2_3c65_1a2f,
    0x3ff7_1f75_e8ec_5f74,
    0x3ff7_5feb_5642_67c9,
    0x3ff7_a114_73eb_0187,
    0x3ff7_e2f3_36cf_4e62,
    0x3ff8_2589_994c_ce13,
    0x3ff8_68d9_9b44_92ed,
    0x3ff8_ace5_422a_a0db,
    0x3ff8_f1ae_9915_7736,
    0x3ff9_3737_b0cd_c5e5,
    0x3ff9_7d82_9fde_4e50,
    0x3ff9_c491_82a3_f090,
    0x3ffa_0c66_7b5d_e565,
    0x3ffa_5503_b23e_255d,
    0x3ffa_9e6b_5579_fdbf,
    0x3ffa_e89f_995a_d3ad,
    0x3ffb_33a2_b84f_15fb,
    0x3ffb_7f76_f2fb_5e47,
    0x3ffb_cc1e_904b_c1d2,
    0x3ffc_199b_dd85_529c,
    0x3ffc_67f1_2e57_d14b,
    0x3ffc_b720_dcef_9069,
    0x3ffd_072d_4a07_897c,
    0x3ffd_5818_dcfb_a487,
    0x3ffd_a9e6_03db_3285,
    0x3ffd_fc97_337b_9b5f,
    0x3ffe_502e_e78b_3ff6,
    0x3ffe_a4af_a2a4_90da,
    0x3ffe_fa1b_ee61_5a27,
    0x3fff_5076_5b6e_4540,
    0x3fff_a7c1_819e_90d8,
];

/// Binary64 `exp(x)` core valid for `-104.0 <= x <= 88.73`, accurate to ~1 binary64 ULP
/// (more than 28 extra bits beyond binary32) using only IEEE-754 `+`, `-`, `*`, and bit shifts.
#[inline]
fn exp_f64_core(x: f64) -> f64 {
    let kf = (x * INV_LN2_64).round_ties_even();
    let k = kf as i32;
    let r = (x - kf * LN2_64_HI) - kf * LN2_64_LO;
    let poly = 1.0
        + r * (1.0
            + r * (0.5
                + r * ((1.0 / 6.0)
                    + r * ((1.0 / 24.0) + r * ((1.0 / 120.0) + r * (1.0 / 720.0))))));
    let exp2 = k >> 6;
    let idx = (k & 63) as usize;
    let scale = f64::from_bits(((exp2 + 1023) as u64) << 52);
    (f64::from_bits(EXP2_TAB[idx]) * poly) * scale
}

/// Deterministic, cross-platform `expf(x)` returning identical binary32 bits on every IEEE-754
/// target (Linux x86-64, macOS arm64, etc.) without calling platform `libm`.
#[inline]
pub(crate) fn portable_exp_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x >= 88.722_84_f32 {
        return f32::INFINITY;
    }
    if x <= -103.972_084_f32 {
        return 0.0;
    }
    exp_f64_core(f64::from(x)) as f32
}

/// Deterministic, cross-platform `tanhf(x)` returning identical binary32 bits on every IEEE-754
/// target without calling platform `libm`.
#[inline]
pub(crate) fn portable_tanh_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    let ax = f64::from(x).abs();
    if ax >= 10.0 {
        return if x.is_sign_negative() { -1.0 } else { 1.0 };
    }
    if ax < 1e-4 {
        let xd = f64::from(x);
        let x2 = xd * xd;
        return (xd * (1.0 - x2 * ((1.0 / 3.0) - x2 * (2.0 / 15.0)))) as f32;
    }
    let e2 = exp_f64_core(-2.0 * ax);
    let y = (1.0 - e2) / (1.0 + e2);
    let out = if x.is_sign_negative() { -y } else { y };
    out as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portable_exp_f32_edge_cases_and_monotonicity() {
        assert!(portable_exp_f32(f32::NAN).is_nan());
        assert_eq!(portable_exp_f32(f32::INFINITY), f32::INFINITY);
        assert_eq!(portable_exp_f32(f32::NEG_INFINITY), 0.0);
        assert_eq!(portable_exp_f32(0.0).to_bits(), 1.0f32.to_bits());
        assert_eq!(portable_exp_f32(-0.0).to_bits(), 1.0f32.to_bits());
        // Largest finite expf input: 88.72283 (0x42b17217) -> finite; 88.72284 (0x42b17218) -> +inf.
        assert!(portable_exp_f32(f32::from_bits(0x42b1_7217)).is_finite());
        assert_eq!(portable_exp_f32(f32::from_bits(0x42b1_7218)), f32::INFINITY);
        // Underflow boundary into subnormals and zero.
        assert_eq!(portable_exp_f32(-104.0), 0.0);
        assert!(portable_exp_f32(-103.0) > 0.0);

        // Pin exact golden IEEE-754 binary32 bits across negative/positive/boundary inputs.
        let golden: &[(f32, u32)] = &[
            (-20.0, 0x310d_a433),
            (-1.0, 0x3ebc_5ab2),
            (-0.5, 0x3f1b_4598),
            (0.5, 0x3fd3_094c),
            (1.0, 0x402d_f854),
            (10.0, 0x46ac_14ee),
            (88.722_83, 0x7f7f_ff84),
        ];
        for &(x, expected_bits) in golden {
            let got = portable_exp_f32(x);
            assert_eq!(
                got.to_bits(),
                expected_bits,
                "exp({x}) got {:#010x} ({got}), expected {expected_bits:#010x}",
                got.to_bits()
            );
        }

        // Verify accuracy against f64::exp across 10,000 values in [-50, 50] (0 ULP vs f64).
        let mut prev = 0.0f32;
        for i in 0..10_000 {
            let x = (i as f32 - 5_000.0) * 0.01;
            let got = portable_exp_f32(x);
            let ref_f32 = f64::from(x).exp() as f32;
            assert_eq!(
                got.to_bits(),
                ref_f32.to_bits(),
                "mismatch at x={x}: got={:#010x} ref={:#010x}",
                got.to_bits(),
                ref_f32.to_bits()
            );
            assert!(got >= prev, "non-monotonic at x={x}: {got} < {prev}");
            prev = got;
        }
    }

    #[test]
    fn portable_tanh_f32_edge_cases_and_odd_symmetry() {
        assert!(portable_tanh_f32(f32::NAN).is_nan());
        assert_eq!(portable_tanh_f32(f32::INFINITY), 1.0);
        assert_eq!(portable_tanh_f32(f32::NEG_INFINITY), -1.0);
        assert_eq!(portable_tanh_f32(0.0).to_bits(), 0.0f32.to_bits());
        assert_eq!(portable_tanh_f32(-0.0).to_bits(), (-0.0f32).to_bits());
        assert_eq!(portable_tanh_f32(10.0), 1.0);
        assert_eq!(portable_tanh_f32(-10.0), -1.0);

        for i in 1..10_000 {
            let x = (i as f32) * 0.0012;
            let pos = portable_tanh_f32(x);
            let neg = portable_tanh_f32(-x);
            assert_eq!(pos.to_bits(), (-neg).to_bits(), "asymmetry at x={x}");
            let ref_f32 = f64::from(x).tanh() as f32;
            assert_eq!(
                pos.to_bits(),
                ref_f32.to_bits(),
                "tanh({x}) got={:#010x} ref={:#010x}",
                pos.to_bits(),
                ref_f32.to_bits()
            );
        }
    }
}
