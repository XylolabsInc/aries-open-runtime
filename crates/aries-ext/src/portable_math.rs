// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Portable IEEE-754 transcendentals (`expf`, `exp`, `lnf`, `tanhf`, `powf`).
//!
//! Standard `f32::exp`, `f64::exp`, `f32::ln`, and `f32::tanh` delegate to the platform C `libm`,
//! which differs by 1 ULP between `glibc` (Linux x86-64) and Apple `libSystem` (macOS arm64) on
//! ~0.6–1.0% of binary32 inputs, between `glibc` 2.39 and 2.43 on `tanhf`, and on binary64
//! `exp` in attention softmax normalizers. Because A16 (`PL_HL_S8S8`) activations and recurrent
//! Gated DeltaNet (`softplus`) states amplify a 1-ULP boundary flip into a quantization step
//! across deep layers or long prompts, both live MLA100 host ops and `PackBackend::CpuSim` use
//! these deterministic IEEE-754 binary64 implementations (`portable_exp_f32`, `portable_exp_f64`,
//! `portable_ln_f32`, `portable_tanh_f32`) with fixed summation order so tested Linux x86-64 and
//! macOS arm64 configurations (Llama 3, Qwen2.5/3/3.5, and Gemma 4 packs) produce identical
//! logits at 0 ULP. `portable_exp_f32` and `portable_ln_f32` are correctly rounded to nearest-even
//! binary32 across all finite inputs; `portable_exp_f64` stays within 1 binary64 ULP across the
//! full finite binary64 domain without FMA contraction; `portable_tanh_f32` is deterministic across
//! hosts and stays within 1 ULP of exact `tanh(x)` (differing by 1 ULP on 22 inputs near zero).
//! `pack-onnx` uses these functions and `portable_pow_f32` for the same reason.

#![forbid(unsafe_code)]

/// `64 / ln(2)` in binary64.
pub(crate) const INV_LN2_64: f64 = f64::from_bits(0x4057_1547_652b_82fe);
/// High 26 mantissa bits of `ln(2) / 64` (exact multiplication with `|k| <= 9600`).
pub(crate) const LN2_64_HI: f64 = f64::from_bits(0x3f86_2e42_fc00_0000);
/// Residual low bits `ln(2) / 64 - LN2_64_HI` (accurate to >75 bits combined).
pub(crate) const LN2_64_LO: f64 = f64::from_bits(0x3dd7_d1cf_79ab_c9e4);

/// Exact binary64 encodings of `2^(j / 64)` for `j in 0..64`.
pub(crate) const EXP2_TAB: [u64; 64] = [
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

/// Residual low bits `2^(j / 64) - EXP2_TAB[j]` in binary64 (>105-bit combined table accuracy).
pub(crate) const EXP2_TAB_LO: [u64; 64] = [
    0x0000_0000_0000_0000,
    0xbc71_9083_535b_085d,
    0x3c8d_73e2_a475_b465,
    0x3c61_86be_4bb2_84ff,
    0x3c98_a62e_4adc_610b,
    0x3c40_3a17_27c5_7b53,
    0xbc96_c510_3944_9b3a,
    0xbc93_2fbf_9af1_369e,
    0xbc81_9041_b9d7_8a76,
    0x3c8e_5b4c_7b49_68e4,
    0x3c9e_016e_00a2_643c,
    0x3c8d_c775_814a_8495,
    0x3c99_b07e_b6c7_0573,
    0x3c82_bd33_9940_e9d9,
    0x3c86_12e8_afad_1255,
    0x3c90_0247_54db_41d5,
    0x3c86_f46a_d231_82e4,
    0x3c93_2721_8436_59a6,
    0xbc96_3aea_bf42_eae2,
    0xbc75_e436_d661_f5e3,
    0x3c8a_da09_11f0_9ebc,
    0xbc5e_f369_1c30_9278,
    0x3c48_9b7a_04ef_80d0,
    0x3c73_c1a3_b690_62f0,
    0x3c7d_4397_afec_42e2,
    0xbc94_b309_d259_57e3,
    0xbc80_7abe_1db1_3cad,
    0x3c99_bb2c_011d_93ad,
    0x3c96_324c_0546_47ad,
    0x3c9b_a6f9_3080_e65e,
    0xbc93_83c1_7e40_b497,
    0xbc9b_b609_8759_1c34,
    0xbc9b_dd34_13b2_6456,
    0xbc6b_be3a_683c_88ab,
    0xbc81_6e47_8688_7a99,
    0xbc90_2459_5731_6dd3,
    0xbc84_1577_ee04_992f,
    0x3c70_5d02_ba15_797e,
    0xbc9d_4c1d_d415_32d8,
    0xbc9f_c6f8_9bd4_f6ba,
    0x3c96_e9f1_5686_4b27,
    0x3c85_cc13_a2e3_976c,
    0xbc67_5fc7_81b5_7ebc,
    0xbc9d_185b_7c1b_85d1,
    0x3c7c_7c46_b071_f2be,
    0xbc93_5949_5d1c_d533,
    0xbc9d_2f6e_db8d_41e1,
    0x3c90_fac9_0ef7_fd31,
    0x3c97_a1cd_345d_cc81,
    0xbc62_805e_3084_d708,
    0xbc75_584f_7e54_ac3b,
    0x3c82_3dd0_7a2d_9e84,
    0x3c81_1065_8950_48dd,
    0x3c92_884d_ff48_3cad,
    0x3c75_03cb_d1e9_49db,
    0xbc9c_bc37_4379_7a9c,
    0x3c82_ed02_d75b_3707,
    0x3c9c_2300_696d_b532,
    0xbc91_a5cd_4f18_4b5c,
    0x3c83_9e89_80a9_cc8f,
    0xbc9e_9c23_179c_2893,
    0x3c9d_c7f4_86a4_b6b0,
    0x3c99_d3e1_2dd8_a18b,
    0x3c87_4853_f3a5_931e,
];

/// IEEE-754 binary64 round-to-nearest-even bias (`1.5 * 2^52 = 0x4338_0000_0000_0000`).
/// For any bounded finite `|z| <= 2^50`, adding this bias lands inside `[2^52, 2^53)` where ULP
/// spacing is `1.0`, and subtracting it back is exact without calling platform `libm` (`rint`).
pub(crate) const ROUND_TIES_EVEN_BIAS_F64: f64 = f64::from_bits(0x4338_0000_0000_0000);

/// Largest binary64 input whose `exp(x)` rounds to a finite binary64 value (`0x7fefffffffffff2a`).
const EXP_F64_MAX_FINITE: f64 = f64::from_bits(0x4086_2e42_fefa_39ef);

/// Exact binary32 range bounds for `portable_exp_f32` (`EXP_F32_LO < x < EXP_F32_HI` stays finite
/// and nonzero in `exp_f64_core` without subnormal/overflow scaling).
pub(crate) const EXP_F32_LO: f32 = -103.972_084_f32;
pub(crate) const EXP_F32_HI: f32 = 88.722_84_f32;
pub(crate) const EXP_F32_LO_F64: f64 = EXP_F32_LO as f64;
pub(crate) const EXP_F32_HI_F64: f64 = EXP_F32_HI as f64;

/// Exact binary64 range bounds for `portable_exp_f64` softmax normal fast path
/// (`EXP_F64_NORMAL_LO <= x <= EXP_F64_NORMAL_HI` guarantees `-1022 <= (k >> 6) <= 0`).
pub(crate) const EXP_F64_NORMAL_LO: f64 = -708.0;
pub(crate) const EXP_F64_NORMAL_HI: f64 = 0.0;

#[inline(always)]
fn splat_f64(v: f64) -> f64 {
    v
}
#[inline(always)]
fn add_f64(a: f64, b: f64) -> f64 {
    a + b
}
#[inline(always)]
fn sub_f64(a: f64, b: f64) -> f64 {
    a - b
}
#[inline(always)]
fn mul_f64(a: f64, b: f64) -> f64 {
    a * b
}

#[inline(always)]
pub(crate) fn exp2_scale_from_k(k: i32) -> f64 {
    let exp2 = k >> 6;
    f64::from_bits(((exp2 + 1023) as u64) << 52)
}

#[inline(always)]
fn lookup_scale_f32_scalar(kf: f64) -> (f64, f64) {
    let k = kf as i32;
    let idx = (k & 63) as usize;
    (f64::from_bits(EXP2_TAB[idx]), exp2_scale_from_k(k))
}

#[inline(always)]
fn lookup_k_f64_scalar(kf: f64) -> (f64, f64, i32) {
    let k = kf as i32;
    let idx = (k & 63) as usize;
    (
        f64::from_bits(EXP2_TAB[idx]),
        f64::from_bits(EXP2_TAB_LO[idx]),
        k,
    )
}

#[inline(always)]
fn lookup_scale_f64_scalar(kf: f64) -> (f64, f64, f64) {
    let (th, tl, k) = lookup_k_f64_scalar(kf);
    (th, tl, exp2_scale_from_k(k))
}

/// Single canonical `exp(x)` binary64 core for `portable_exp_f32` (`EXP_F32_LO < x < EXP_F32_HI`),
/// shared verbatim between scalar `portable_exp_f32` and all vector backends (`AVX-512`, `AVX2`,
/// `NEON`) so reduction, polynomial, table lookup, and scaling stay 0-ULP identical.
macro_rules! exp_f32_core_eval {
    ($x:expr, $splat:ident, $add:ident, $sub:ident, $mul:ident, $lookup_scale:ident) => {{
        let __x = $x;
        let __bias = $splat($crate::portable_math::ROUND_TIES_EVEN_BIAS_F64);
        let __kf = $sub(
            $add($mul(__x, $splat($crate::portable_math::INV_LN2_64)), __bias),
            __bias,
        );
        let (__th, __sc) = $lookup_scale(__kf);
        let __r = $sub(
            $sub(__x, $mul(__kf, $splat($crate::portable_math::LN2_64_HI))),
            $mul(__kf, $splat($crate::portable_math::LN2_64_LO)),
        );
        let __c1 = $splat(1.0);
        let mut __poly = $add($splat(1.0 / 120.0), $mul(__r, $splat(1.0 / 720.0)));
        __poly = $add($splat(1.0 / 24.0), $mul(__r, __poly));
        __poly = $add($splat(1.0 / 6.0), $mul(__r, __poly));
        __poly = $add($splat(0.5), $mul(__r, __poly));
        __poly = $add(__c1, $mul(__r, __poly));
        __poly = $add(__c1, $mul(__r, __poly));
        $mul($mul(__th, __poly), __sc)
    }};
}
pub(crate) use exp_f32_core_eval;

/// Single canonical `exp(x)` binary64 range-reduction, degree-7 Horner polynomial, and
/// `th + (tl + th * p(r))` base reconstruction, shared verbatim across scalar `portable_exp_f64`
/// and all vector backends (`AVX-512`, `AVX2`, `NEON`) with backend-specific table lookups.
macro_rules! exp_f64_base_eval {
    ($x:expr, $splat:ident, $add:ident, $sub:ident, $mul:ident, $lookup:ident) => {{
        let __x = $x;
        let __bias = $splat($crate::portable_math::ROUND_TIES_EVEN_BIAS_F64);
        let __kf = $sub(
            $add($mul(__x, $splat($crate::portable_math::INV_LN2_64)), __bias),
            __bias,
        );
        let (__th, __tl, __aux) = $lookup(__kf);
        let __r = $sub(
            $sub(__x, $mul(__kf, $splat($crate::portable_math::LN2_64_HI))),
            $mul(__kf, $splat($crate::portable_math::LN2_64_LO)),
        );
        let mut __p = $add($splat(1.0 / 720.0), $mul(__r, $splat(1.0 / 5040.0)));
        __p = $add($splat(1.0 / 120.0), $mul(__r, __p));
        __p = $add($splat(1.0 / 24.0), $mul(__r, __p));
        __p = $add($splat(1.0 / 6.0), $mul(__r, __p));
        __p = $add($splat(0.5), $mul(__r, __p));
        __p = $add($splat(1.0), $mul(__r, __p));
        let __p = $mul(__r, __p);
        let __base = $add(__th, $add(__tl, $mul(__th, __p)));
        (__base, __aux)
    }};
}
pub(crate) use exp_f64_base_eval;

/// Single canonical normal-range `exp(x)` binary64 evaluation (`EXP_F64_NORMAL_LO <= x <=
/// EXP_F64_NORMAL_HI`), shared verbatim across scalar `portable_exp_f64` and all vector backends
/// (`AVX-512`, `AVX2`, `NEON`). Exceptional or out-of-range lanes fall back to `portable_exp_f64`.
macro_rules! exp_f64_normal_eval {
    ($x:expr, $splat:ident, $add:ident, $sub:ident, $mul:ident, $lookup_scale:ident) => {{
        let (__base, __sc) =
            $crate::portable_math::exp_f64_base_eval!($x, $splat, $add, $sub, $mul, $lookup_scale);
        $mul(__base, __sc)
    }};
}
pub(crate) use exp_f64_normal_eval;

#[cfg(test)]
#[inline]
fn round_ties_even_bounded_f64(z: f64) -> f64 {
    (z + ROUND_TIES_EVEN_BIAS_F64) - ROUND_TIES_EVEN_BIAS_F64
}

/// Binary64 `exp(x)` core valid for `-104.0 <= x <= 88.73`, accurate to ~1 binary64 ULP
/// (more than 28 extra bits beyond binary32) using only IEEE-754 `+`, `-`, `*`, and bit shifts.
#[inline]
fn exp_f64_core(x: f64) -> f64 {
    exp_f32_core_eval!(
        x,
        splat_f64,
        add_f64,
        sub_f64,
        mul_f64,
        lookup_scale_f32_scalar
    )
}

/// Deterministic, cross-platform `expf(x)` returning identical binary32 bits on every IEEE-754
/// target (Linux x86-64, macOS arm64, etc.) without calling platform `libm`.
#[inline]
pub(crate) fn portable_exp_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x >= EXP_F32_HI {
        return f32::INFINITY;
    }
    if x <= EXP_F32_LO {
        return 0.0;
    }
    exp_f64_core(f64::from(x)) as f32
}

/// Deterministic, cross-platform binary64 `exp(x)` returning identical binary64 bits on every
/// IEEE-754 target without calling platform `libm` or FMA contraction. Used in shared host
/// attention softmax normalizers (`FlatKvCache::attend_into`, vision/audio attention).
#[inline]
pub(crate) fn portable_exp_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return 1.0;
    }
    if x > EXP_F64_MAX_FINITE {
        return f64::INFINITY;
    }
    if x <= -745.133_219_101_941_2_f64 {
        return 0.0;
    }
    if (EXP_F64_NORMAL_LO..=EXP_F64_NORMAL_HI).contains(&x) {
        return exp_f64_normal_eval!(
            x,
            splat_f64,
            add_f64,
            sub_f64,
            mul_f64,
            lookup_scale_f64_scalar
        );
    }
    let (base, k) =
        exp_f64_base_eval!(x, splat_f64, add_f64, sub_f64, mul_f64, lookup_k_f64_scalar);
    let exp2 = k >> 6;
    if exp2 < -1022 {
        // Subnormal output: split power-of-two scale so `base * s2` stays normal (0 rounding)
        // and `* s1` performs a single subnormal rounding.
        let s1 = f64::from_bits(((-512 + 1023) as u64) << 52);
        let s2 = f64::from_bits(((exp2 + 512 + 1023) as u64) << 52);
        (base * s2) * s1
    } else if exp2 > 1023 {
        let s1 = f64::from_bits(((512 + 1023) as u64) << 52);
        let s2 = f64::from_bits(((exp2 - 512 + 1023) as u64) << 52);
        (base * s2) * s1
    } else {
        base * exp2_scale_from_k(k)
    }
}

/// High 26 mantissa bits of `ln(2)` in binary64 (exact multiplication with `|exp| <= 149`).
const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fc00_0000);
/// Residual low bits `ln(2) - LN2_HI` (accurate to >78 bits combined).
const LN2_LO: f64 = f64::from_bits(0x3e37_d1cf_79ab_c9e4);
/// Third-order residual `ln(2) - LN2_HI - LN2_LO` for >128-bit double-double midpoint tie-breaks.
const LN2_LO2: f64 = f64::from_bits(0xbad3_19ff_0342_5430);

/// Exact binary64 encodings of `ln(1 + u / 64)` for `u in 0..64`.
const LN_TAB: [u64; 64] = [
    0x0000_0000_0000_0000,
    0x3f8f_c0a8_b0fc_03e4,
    0x3f9f_829b_0e78_3300,
    0x3fa7_7458_f632_dcfc,
    0x3faf_0a30_c011_62a6,
    0x3fb3_41d7_961b_d1d1,
    0x3fb6_f0d2_8ae5_6b4c,
    0x3fba_926d_3a4a_d563,
    0x3fbe_2707_6e2a_f2e6,
    0x3fc0_d77e_7cd0_8e59,
    0x3fc2_9552_f81f_f523,
    0x3fc4_4d2b_6ccb_7d1e,
    0x3fc5_ff30_70a7_93d4,
    0x3fc7_ab89_0210_d909,
    0x3fc9_525a_9cf4_56b4,
    0x3fca_f3c9_4e80_bff3,
    0x3fcc_8ff7_c79a_9a22,
    0x3fce_2707_6e2a_f2e6,
    0x3fcf_b918_6d5e_3e2b,
    0x3fd0_a324_e273_90e3,
    0x3fd1_675c_abab_a60e,
    0x3fd2_2941_fbcf_7966,
    0x3fd2_e8e2_bae1_1d31,
    0x3fd3_a64c_5569_45ea,
    0x3fd4_618b_c21c_5ec2,
    0x3fd5_1aad_872d_f82d,
    0x3fd5_d1bd_bf58_09ca,
    0x3fd6_86c8_1e9b_14af,
    0x3fd7_39d7_f6bb_d007,
    0x3fd7_eaf8_3b82_afc3,
    0x3fd8_9a33_86c1_425b,
    0x3fd9_4794_1c21_16fb,
    0x3fd9_f323_ecbf_984c,
    0x3fda_9cec_9a9a_084a,
    0x3fdb_44f7_7bcc_8f63,
    0x3fdb_eb4d_9da7_1b7c,
    0x3fdc_8ff7_c79a_9a22,
    0x3fdd_32fe_7e00_ebd5,
    0x3fdd_d46a_04c1_c4a1,
    0x3fde_7442_61d6_8788,
    0x3fdf_128f_5faf_06ed,
    0x3fdf_af58_8f78_f31f,
    0x3fe0_2552_a5a5_d0ff,
    0x3fe0_723e_5c1c_df40,
    0x3fe0_be72_e425_2a83,
    0x3fe1_09f3_9e2d_4c97,
    0x3fe1_54c3_d2f4_d5ea,
    0x3fe1_9ee6_b467_c96f,
    0x3fe1_e85f_5e70_40d0,
    0x3fe2_3130_d7be_bf43,
    0x3fe2_795e_1289_b11b,
    0x3fe2_c0e9_ed44_8e8c,
    0x3fe3_07d7_334f_10be,
    0x3fe3_4e28_9d9c_e1d3,
    0x3fe3_93e0_d356_2a1a,
    0x3fe3_d902_6a71_56fb,
    0x3fe4_1d8f_e846_72ae,
    0x3fe4_618b_c21c_5ec2,
    0x3fe4_a4f8_5db0_3ebb,
    0x3fe4_e7d8_11b7_5bb1,
    0x3fe5_2a2d_265b_c5ab,
    0x3fe5_6bf9_d5b3_f399,
    0x3fe5_ad40_4c35_9f2d,
    0x3fe5_ee02_a924_1675,
];

/// Binary64 low-order residuals `ln(1 + u / 64) - LN_TAB[u]` (106-bit total precision) used only
/// on the cold exact-midpoint tie-breaking path.
const LN_TAB_LO: [u64; 64] = [
    0x0000_0000_0000_0000,
    0xbc18_3092_c596_42a1,
    0x3c33_3e3f_04f1_ef23,
    0x3c41_8d3c_a87b_9296,
    0x3c48_5f32_5c5b_bacd,
    0xbc5b_599f_227b_ecbb,
    0xbc59_06d9_9184_b992,
    0x3c59_42f4_8aa7_0ea9,
    0xbc36_1578_001e_0162,
    0x3c69_a5dc_5e90_30ac,
    0x3c63_0177_1c40_7dbf,
    0x3c69_f4f6_543e_1f88,
    0xbc5b_c60e_fafc_6f6e,
    0x3c4b_e36b_2d6a_0608,
    0x3c6d_904c_1d4e_2e26,
    0xbc53_98cf_f364_1985,
    0xbc64_f689_f843_4012,
    0xbc46_1578_001e_0162,
    0xbc6c_aaae_64f2_1acb,
    0x3c77_dcfd_e806_1c03,
    0x3c2c_e63e_ab88_3717,
    0xbc77_6f5e_b096_28af,
    0xbc78_f4cd_b95e_bdf9,
    0xbc6c_6865_1945_f97c,
    0x3c7f_42de_cdec_cf1d,
    0x3c43_927a_c19f_55e3,
    0x3c74_2363_83dc_7fe1,
    0xbc6d_dea0_f7f5_8e3d,
    0xbc78_c76c_eb01_4b04,
    0x3c79_2ce9_79ed_2950,
    0xbc72_9639_dfbb_f0fb,
    0xbc71_6cc8_bae0_bbe4,
    0xbc4a_92e5_1321_7f5c,
    0xbc7c_adec_02b4_36af,
    0xbc7c_d044_9545_9c78,
    0xbc40_f3c5_90a8_87ca,
    0xbc74_f689_f843_4012,
    0x3c78_77b2_32fa_fa37,
    0xbc70_4676_56d8_b892,
    0xbc5c_825c_90c3_44b9,
    0xbc73_28df_13bb_38c3,
    0xbc63_2826_0d8a_bca0,
    0xbc7c_b1cb_5140_8c00,
    0x3c83_95e5_8e24_45bb,
    0xbc82_59da_1133_0801,
    0xbc30_e09b_27a4_373a,
    0xbc85_9c33_171a_6876,
    0xbc79_d1a1_1443_f10c,
    0x3c7e_f62c_d2f9_f1e3,
    0xbc8f_4872_5e37_4d6e,
    0xbc64_87c0_c246_978e,
    0xbc81_a158_f391_7586,
    0x3c6f_b590_a1f5_66da,
    0x3c66_eb92_d885_ce4f,
    0xbc85_8eef_67f2_483a,
    0xbc86_fef6_70bd_4b62,
    0x3c89_192f_30bd_1806,
    0x3c8f_42de_cdec_cf1d,
    0x3c31_3dfa_3d37_61b6,
    0xbc88_d3d9_ea6e_9ea9,
    0xbc61_8837_50ea_4d0a,
    0x3c80_4718_85cd_8ff3,
    0xbc43_5955_683f_7196,
    0x3c8c_3582_57f4_9082,
];

#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    (s, e)
}

#[inline]
fn quick_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let e = b - (s - a);
    (s, e)
}

/// Pure IEEE-754 Dekker split product (no FMA dependency, identical on every target).
#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    const SPLIT: f64 = 134_217_729.0; // 2^27 + 1
    let p = a * b;
    let ta = SPLIT * a;
    let a_hi = ta - (ta - a);
    let a_lo = a - a_hi;
    let tb = SPLIT * b;
    let b_hi = tb - (tb - b);
    let b_lo = b - b_hi;
    let e = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
    (p, e)
}

#[inline]
fn dd_add(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let (s, e) = two_sum(a.0, b.0);
    quick_two_sum(s, e + a.1 + b.1)
}

#[inline]
fn dd_mul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let (p, e) = two_prod(a.0, b.0);
    quick_two_sum(p, e + a.0 * b.1 + a.1 * b.0)
}

/// Exact double-double (~100-bit) tie-breaker invoked only when the fast `f64` sum lands within
/// 1 binary64 ULP of an exact binary32 halfway point, preventing double-rounding errors.
#[cold]
#[inline(never)]
fn portable_ln_f32_exact_tie(exp_f: f64, u: usize, m_adj: f64, c: f64) -> f32 {
    let dm = m_adj - c;
    let r_hi = dm / c;
    let (rc_hi, rc_lo) = two_prod(r_hi, c);
    let r_lo = ((dm - rc_hi) - rc_lo) / c;
    let r = quick_two_sum(r_hi, r_lo);

    // Evaluate ln(1 + r) = sum_{k=1..12} (-1)^(k-1) * r^k / k in double-double.
    // |r| <= 1/128 = 2^-7, so |r^13 / 13| < 2^-94.
    let mut sum = r;
    let mut r_pow = r;
    for k in 2..=12i32 {
        r_pow = dd_mul(r_pow, r);
        let kf = f64::from(k);
        let q_hi = r_pow.0 / kf;
        let (qk_hi, qk_lo) = two_prod(q_hi, kf);
        let q_lo = ((r_pow.0 - qk_hi) - qk_lo + r_pow.1) / kf;
        let term = if k % 2 == 0 {
            (-q_hi, -q_lo)
        } else {
            (q_hi, q_lo)
        };
        sum = dd_add(sum, term);
    }

    let tab = (f64::from_bits(LN_TAB[u]), f64::from_bits(LN_TAB_LO[u]));
    let exp_hi = (exp_f * LN2_HI, 0.0);
    let exp_lo = dd_add(two_prod(exp_f, LN2_LO), (exp_f * LN2_LO2, 0.0));
    let total = dd_add(dd_add(exp_hi, tab), dd_add(exp_lo, sum));
    let (mut s_hi, s_lo) = quick_two_sum(total.0, total.1);

    // If `s_hi` is an exact binary32 halfway point (bit 28 set, bits 0..28 clear), nudge by 1
    // binary64 ULP in the sign of `s_lo` so `s_hi as f32` rounds without double-rounding.
    const F32_HALF_BIT: u64 = 1u64 << 28;
    const F32_LOW29_MASK: u64 = (1u64 << 29) - 1;
    if (s_hi.to_bits() & F32_LOW29_MASK) == F32_HALF_BIT && s_lo != 0.0 {
        let up = (s_lo > 0.0) == (s_hi > 0.0);
        let bits = s_hi.to_bits();
        s_hi = f64::from_bits(if up { bits + 1 } else { bits - 1 });
    }
    s_hi as f32
}

/// Deterministic, cross-platform `logf(x)` returning correctly rounded binary32 bits on every
/// IEEE-754 target (Linux x86-64, macOS arm64, etc.) without calling platform `libm`.
#[inline]
pub(crate) fn portable_ln_f32(x: f32) -> f32 {
    if x.is_nan() || x < 0.0 {
        return f32::NAN;
    }
    if x == 0.0 {
        return f32::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f32::INFINITY;
    }
    if x == 1.0 {
        return 0.0;
    }
    let xd = f64::from(x);
    let bits = xd.to_bits();
    let mut exp = (((bits >> 52) & 0x7ff) as i32) - 1023;
    let frac = bits & 0x000f_ffff_ffff_ffff;
    let m = f64::from_bits(0x3ff0_0000_0000_0000 | frac);
    let u_raw = ((frac + (1u64 << 45)) >> 46) as usize;
    let (u, m_adj) = if u_raw == 64 {
        exp += 1;
        (0usize, m * 0.5)
    } else {
        (u_raw, m)
    };
    let c = 1.0 + (u as f64) * (1.0 / 64.0);
    let r = (m_adj - c) / c;
    // |r| <= 1/128 = 2^-7, so |r^9 / 9| <= 2^-66 (< 0.0002 binary64 ULP).
    let poly = r
        * (1.0
            + r * (-0.5
                + r * ((1.0 / 3.0)
                    + r * (-0.25
                        + r * (0.2 + r * ((-1.0 / 6.0) + r * ((1.0 / 7.0) - r * 0.125)))))));
    let exp_f = f64::from(exp);
    let hi = exp_f * LN2_HI;
    let lo = f64::from_bits(LN_TAB[u]) + (exp_f * LN2_LO + poly);
    let s = hi + lo;
    const F32_LOW29_MASK: u64 = (1u64 << 29) - 1;
    const F32_NEAR_HALF_LO: u64 = (1u64 << 28) - 1;
    if (s.to_bits() & F32_LOW29_MASK).wrapping_sub(F32_NEAR_HALF_LO) <= 2 {
        return portable_ln_f32_exact_tie(exp_f, u, m_adj, c);
    }
    s as f32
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

/// Deterministic, cross-platform `powf(x, y)`, computed in binary64 by the `libm` crate and rounded
/// once.
#[inline]
pub(crate) fn portable_pow_f32(x: f32, y: f32) -> f32 {
    if y == 2.0 {
        // The same bits, much faster.
        return x * x;
    }
    libm::pow(f64::from(x), f64::from(y)) as f32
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
    fn portable_exp_f64_edge_cases_subnormals_and_witness() {
        assert!(portable_exp_f64(f64::NAN).is_nan());
        assert_eq!(portable_exp_f64(0.0).to_bits(), 1.0f64.to_bits());
        assert_eq!(portable_exp_f64(-0.0).to_bits(), 1.0f64.to_bits());
        assert_eq!(portable_exp_f64(f64::INFINITY), f64::INFINITY);
        assert_eq!(portable_exp_f64(f64::NEG_INFINITY), 0.0);
        assert_eq!(portable_exp_f64(-1.0e9), 0.0);
        assert_eq!(portable_exp_f64(710.0), f64::INFINITY);
        assert_eq!(portable_exp_f64(-746.0), 0.0);

        // Subnormal and exact overflow boundary transition.
        let sub = portable_exp_f64(-740.0);
        assert!(sub > 0.0 && sub.is_subnormal());
        assert_eq!(
            portable_exp_f64(f64::from_bits(0x4086_2e42_fefa_39ef)).to_bits(),
            0x7fef_ffff_ffff_ff2a,
            "largest finite binary64 exp input must round to 0x7fefffffffffff2a"
        );
        assert_eq!(
            portable_exp_f64(f64::from_bits(0x4086_2e42_fefa_39f0)),
            f64::INFINITY,
            "adjacent binary64 overflow input must return +inf"
        );
        // Verify call-free round-to-nearest-even ties across positive and negative half-integers.
        for &(x, exp) in &[
            (-70_000.5, -70_000.0),
            (-2.5, -2.0),
            (-1.5, -2.0),
            (-0.5, 0.0),
            (0.5, 0.0),
            (1.5, 2.0),
            (2.5, 2.0),
            (70_000.5, 70_000.0),
        ] {
            assert_eq!(round_ties_even_bounded_f64(x), exp);
        }

        // Pin exact 80-digit binary64 bits (0 ULP) on the 4-key attention witness where Apple
        // libSystem and Linux glibc diverge by 1 ULP (`0xb7ba8000`).
        let witness: &[(u32, u64)] = &[
            (0xb7ba_8000, 0x3fef_ffd1_6021_f780),
            (0xc178_9751, 0x3e87_ffdc_b5ae_8085),
            (0xc1f4_cb90, 0x3d2c_ed9c_fe73_299a),
            (0x0000_0000, 0x3ff0_0000_0000_0000),
        ];
        for &(in_f32_bits, expected_f64_bits) in witness {
            let x = f64::from(f32::from_bits(in_f32_bits));
            let got = portable_exp_f64(x);
            let macro_got = exp_f64_normal_eval!(
                x,
                splat_f64,
                add_f64,
                sub_f64,
                mul_f64,
                lookup_scale_f64_scalar
            );
            assert_eq!(got.to_bits(), macro_got.to_bits());
            assert_eq!(
                got.to_bits(),
                expected_f64_bits,
                "portable_exp_f64(f32 0x{in_f32_bits:08x}) got {:#018x}, expected {expected_f64_bits:#018x}",
                got.to_bits()
            );
        }
        // Boundary points of the normal softmax range must stay 0-ULP identical to the shared macro.
        for x in [EXP_F64_NORMAL_LO, -512.0, -100.0, -1.0, -1e-12, -0.0, 0.0] {
            let via_fn = portable_exp_f64(x);
            let via_macro = exp_f64_normal_eval!(
                x,
                splat_f64,
                add_f64,
                sub_f64,
                mul_f64,
                lookup_scale_f64_scalar
            );
            assert_eq!(
                via_fn.to_bits(),
                via_macro.to_bits(),
                "scalar portable_exp_f64({x}) diverged from exp_f64_normal_eval!"
            );
        }

        // Monotonicity and <= 1 ULP agreement across softmax range [-100, 0].
        let mut prev = 0.0f64;
        for i in 0..=10_000 {
            let x = -100.0 + (i as f64) * 0.01;
            let got = portable_exp_f64(x);
            let libm = x.exp();
            let ulp_diff = got.to_bits().abs_diff(libm.to_bits());
            assert!(
                ulp_diff <= 1,
                "portable_exp_f64({x}) differs by {ulp_diff} ULP (got={:#018x} libm={:#018x})",
                got.to_bits(),
                libm.to_bits()
            );
            assert!(got >= prev, "non-monotonic at x={x}: {got} < {prev}");
            prev = got;
        }
    }

    #[test]
    fn portable_ln_f32_edge_cases_hard_rounding_and_monotonicity() {
        assert!(portable_ln_f32(f32::NAN).is_nan());
        assert!(portable_ln_f32(-1.0).is_nan());
        assert!(portable_ln_f32(f32::NEG_INFINITY).is_nan());
        assert_eq!(portable_ln_f32(0.0), f32::NEG_INFINITY);
        assert_eq!(portable_ln_f32(-0.0), f32::NEG_INFINITY);
        assert_eq!(portable_ln_f32(f32::INFINITY), f32::INFINITY);
        assert_eq!(portable_ln_f32(1.0).to_bits(), 0.0f32.to_bits());

        // Pin exact MPFR nearest-even binary32 bits, including subnormals, bounds, and all 5
        // binary64-to-binary32 double-rounding halfway witnesses across all positive finite f32s.
        let golden: &[(u32, u32)] = &[
            (0x0000_0001, 0xc2ce_8ed0), // min subnormal 2^-149
            (0x0080_0000, 0xc2ae_ac50), // min normal 2^-126
            (0x3c41_3d3a, 0xc08e_158f), // double-rounding witness #1
            (0x3f7f_ffff, 0xb380_0000), // 1 - 2^-24
            (0x3f80_0001, 0x33ff_ffff), // 1 + 2^-23
            (0x4000_0000, 0x3f31_7218), // ln(2)
            (0x4117_8feb, 0x400f_e5e7), // double-rounding witness #2
            (0x4665_a9a6, 0x4119_8725), // hard-to-round halfway point
            (0x4c5d_65a5, 0x418f_034b), // double-rounding witness #3
            (0x65d8_90d3, 0x4254_d1f9), // double-rounding witness #4
            (0x6f31_a8ec, 0x4284_5a89), // double-rounding witness #5
            (0x7f7f_ffff, 0x42b1_7218), // f32::MAX
        ];
        for &(in_bits, expected_bits) in golden {
            let x = f32::from_bits(in_bits);
            let got = portable_ln_f32(x);
            assert_eq!(
                got.to_bits(),
                expected_bits,
                "ln(0x{in_bits:08x}={x}) got {:#010x} ({got}), expected {expected_bits:#010x}",
                got.to_bits()
            );
        }

        // Verify accuracy against f64::ln across 10,000 log-spaced values spanning subnormals..MAX.
        let mut prev = f32::NEG_INFINITY;
        for i in 1..10_000 {
            let x = (i as f32) * 0.005;
            let got = portable_ln_f32(x);
            let ref_f32 = f64::from(x).ln() as f32;
            assert_eq!(
                got.to_bits(),
                ref_f32.to_bits(),
                "ln({x}) got={:#010x} ref={:#010x}",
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

    #[test]
    fn portable_pow_f32_edge_cases_and_squares() {
        let (inf, nan) = (f32::INFINITY, f32::NAN);
        for (x, y, want) in [
            (0.0, 0.0, 1.0),
            (nan, 0.0, 1.0),
            (1.0, nan, 1.0),
            (-0.0, 2.0, 0.0),
            (-0.0, 3.0, -0.0),
            (-0.0, -1.0, -inf),
            (-0.0, 0.5, 0.0),
            (-inf, 0.5, inf),
            (-2.0, 3.0, -8.0),
            (-1.0, inf, 1.0),
            (0.5, -inf, inf),
            (1e30, 2.0, inf),
            (1e-30, 2.0, 0.0),
        ] {
            let got = portable_pow_f32(x, y);
            assert_eq!(got.to_bits(), f32::to_bits(want), "pow({x}, {y}) = {got}");
        }
        assert!(portable_pow_f32(-2.0, 0.5).is_nan());
        assert!(portable_pow_f32(nan, 2.0).is_nan());
        // Every 9973rd binary32 value, subnormal results included.
        for x in (0..=u32::MAX).step_by(9973).map(f32::from_bits) {
            let want = libm::pow(f64::from(x), 2.0) as f32;
            let got = portable_pow_f32(x, 2.0);
            assert!(got.to_bits() == want.to_bits() || x.is_nan(), "{x}^2");
        }
    }
}
