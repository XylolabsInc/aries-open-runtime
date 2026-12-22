// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Host math of SmolVLA: image patches, norms, activations, rotary tables, time embedding, noise.

use std::f64::consts::TAU;

#[cfg(target_arch = "x86_64")]
use crate::host_simd::{SimdLevel, simd_level};
use crate::host_simd::{host_thread_cap, parallel_for_chunks_mut};

/// Whether the AVX-512 or AVX2 body of a kernel may run here. Both need FMA, which
/// [`simd_level`] does not check.
#[cfg(target_arch = "x86_64")]
pub(super) fn wide() -> Option<SimdLevel> {
    static FMA: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let level = simd_level();
    (level != SimdLevel::Scalar && *FMA.get_or_init(|| std::arch::is_x86_feature_detected!("fma")))
        .then_some(level)
}

/// Compile a function body once per vector width and choose at run time. The body and what it
/// calls must be `inline(always)` to be compiled for the wider instructions.
macro_rules! simd_dispatch {
    ($(#[$doc:meta])* $vis:vis fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $body:block) => {
        $(#[$doc])*
        #[allow(clippy::too_many_arguments)]
        $vis fn $name($($arg: $ty),*) {
            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            fn body($($arg: $ty),*) $body
            #[cfg(target_arch = "x86_64")]
            #[allow(unsafe_code)]
            {
                #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx2,fma")]
                #[allow(clippy::too_many_arguments)]
                fn avx512($($arg: $ty),*) { body($($arg),*) }
                #[target_feature(enable = "avx2,fma")]
                #[allow(clippy::too_many_arguments)]
                fn avx2($($arg: $ty),*) { body($($arg),*) }
                match $crate::smolvla::math::wide() {
                    // SAFETY: `wide` found every feature the function enables.
                    Some($crate::host_simd::SimdLevel::Avx512) => {
                        return unsafe { avx512($($arg),*) };
                    }
                    // SAFETY: as above.
                    Some(_) => return unsafe { avx2($($arg),*) },
                    None => {}
                }
            }
            body($($arg),*)
        }
    };
}
pub(super) use simd_dispatch;

/// Run `f(first item, items)` over `x` in parallel pieces of whole `item`s.
pub(super) fn par_items<T: Send>(
    x: &mut [T],
    item: usize,
    least: usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    let items = x.len() / item;
    let threads = host_thread_cap();
    let per = items.div_ceil(4 * threads).max(least);
    let lens: Vec<usize> = (0..items)
        .step_by(per)
        .map(|i| per.min(items - i) * item)
        .collect();
    parallel_for_chunks_mut(x, &lens, threads, |i, piece| f(i * per, piece));
}

/// Normal pairs from the high 53 bits of two MT19937-64 outputs, by Box-Muller.
pub fn seeded_noise(seed: u64, count: usize) -> Vec<f32> {
    let mut rng = Mt19937_64::new(seed);
    let inv = 1.0 / (1u64 << 53) as f64;
    let mut out = Vec::with_capacity(count + 1);
    while out.len() < count {
        let u = ((rng.next_u64() >> 11) + 1) as f64 * inv;
        let v = (rng.next_u64() >> 11) as f64 * inv;
        let radius = (-2.0 * u.ln()).sqrt();
        let (sin, cos) = (TAU * v).sin_cos();
        out.extend([(radius * cos) as f32, (radius * sin) as f32]);
    }
    out.truncate(count);
    out
}

/// The 64-bit Mersenne Twister of Nishimura and Matsumoto (2004).
struct Mt19937_64 {
    state: [u64; 312],
    at: usize,
}

impl Mt19937_64 {
    fn new(seed: u64) -> Self {
        let mut state = [seed; 312];
        for i in 1..312 {
            state[i] = 6_364_136_223_846_793_005u64
                .wrapping_mul(state[i - 1] ^ (state[i - 1] >> 62))
                .wrapping_add(i as u64);
        }
        Self { state, at: 312 }
    }

    fn next_u64(&mut self) -> u64 {
        if self.at == 312 {
            for i in 0..312 {
                let x = (self.state[i] & 0xFFFF_FFFF_8000_0000)
                    | (self.state[(i + 1) % 312] & 0x7FFF_FFFF);
                let odd = if x & 1 == 1 { 0xB502_6F5A_A966_19E9 } else { 0 };
                self.state[i] = self.state[(i + 156) % 312] ^ (x >> 1) ^ odd;
            }
            self.at = 0;
        }
        let mut x = self.state[self.at];
        self.at += 1;
        x ^= (x >> 29) & 0x5555_5555_5555_5555;
        x ^= (x << 17) & 0x71D6_7FFF_EDA6_0000;
        x ^= (x << 37) & 0xFFF7_EEE0_0000_0000;
        x ^ (x >> 43)
    }
}

/// Sine and cosine features of the flow time, sines first.
pub(super) fn time_embedding(time: f32, width: usize) -> Vec<f32> {
    const PERIODS: (f64, f64) = (4e-3, 4.0);
    let half = width / 2;
    let mut result = vec![0.0; width];
    let (lo, hi) = result.split_at_mut(half);
    for (i, (s, c)) in lo.iter_mut().zip(hi).enumerate() {
        let fraction = i as f64 / (half - 1) as f64;
        let period = PERIODS.0 * (PERIODS.1 / PERIODS.0).powf(fraction);
        let (sin, cos) = (f64::from(time) * (TAU / period)).sin_cos();
        (*s, *c) = (sin as f32, cos as f32);
    }
    result
}

fn bilinear_axis(output: usize, from: usize, to: usize) -> (usize, usize, f32) {
    let scale = from as f32 / to as f32;
    let index = (scale * (output as f32 + 0.5) - 0.5).max(0.0);
    let first = (index as usize).min(from - 1);
    (first, (first + 1).min(from - 1), index - first as f32)
}

/// Resize an RGB image (`height x width x 3`) into the lower right of a `side x side` square,
/// keeping its shape and padding with black, scale to -1..1, and cut it into rows of
/// `3 x patch x patch` values, channel first.
pub(super) fn patches(
    (from_height, from_width, pixels): (usize, usize, &[u8]),
    side: usize,
    patch: usize,
) -> Vec<f32> {
    let ratio = from_height.max(from_width) as f64 / side as f64;
    let height = ((from_height as f64 / ratio) as usize).clamp(1, side);
    let width = ((from_width as f64 / ratio) as usize).clamp(1, side);
    let (top, left) = (side - height, side - width);
    let grid = side / patch;
    let row = 3 * patch * patch;
    let ys: Vec<_> = (0..height)
        .map(|r| bilinear_axis(r, from_height, height))
        .collect();
    let xs: Vec<_> = (0..width)
        .map(|r| bilinear_axis(r, from_width, width))
        .collect();
    let mut result = vec![-1.0f32; grid * grid * row];
    let pixel =
        |y: usize, x: usize, c: usize| f32::from(pixels[(y * from_width + x) * 3 + c]) / 255.0;
    par_items(&mut result, row, 1, |first, rows| {
        for (i, out) in rows.chunks_exact_mut(row).enumerate() {
            let (y, x) = ((first + i) / grid * patch, (first + i) % grid * patch);
            for dy in 0..patch {
                let Some(&(y0, y1, ly)) = (y + dy).checked_sub(top).and_then(|r| ys.get(r)) else {
                    continue;
                };
                for dx in 0..patch {
                    let Some(&(x0, x1, lx)) = (x + dx).checked_sub(left).and_then(|r| xs.get(r))
                    else {
                        continue;
                    };
                    for c in 0..3 {
                        let a = pixel(y0, x0, c) * (1.0 - lx) + pixel(y0, x1, c) * lx;
                        let b = pixel(y1, x0, c) * (1.0 - lx) + pixel(y1, x1, c) * lx;
                        out[(c * patch + dy) * patch + dx] = (a * (1.0 - ly) + b * ly) * 2.0 - 1.0;
                    }
                }
            }
        }
    });
    result
}

/// Join each `factor x factor` block of image tokens into one wide row.
pub(super) fn shuffle(x: &[f32], grid: usize, width: usize, factor: usize) -> Vec<f32> {
    let mut y = Vec::with_capacity(x.len());
    for block_y in (0..grid).step_by(factor) {
        for block_x in (0..grid).step_by(factor) {
            for dy in 0..factor {
                let at = ((block_y + dy) * grid + block_x) * width;
                y.extend_from_slice(&x[at..at + factor * width]);
            }
        }
    }
    y
}

simd_dispatch! {
    /// LayerNorm of every row of `x`, in place.
    fn layer_norm_rows(x: &mut [f32], weight: &[f32], bias: &[f32], eps: f32) {
        for row in x.chunks_exact_mut(weight.len()) {
            let n = row.len() as f64;
            let mean = (row.iter().map(|&v| f64::from(v)).sum::<f64>() / n) as f32;
            let squares: f64 = row.iter().map(|&v| f64::from(v - mean) * f64::from(v - mean)).sum();
            let gain = ((squares / n + f64::from(eps)).sqrt().recip()) as f32;
            for ((v, w), b) in row.iter_mut().zip(weight).zip(bias) {
                *v = ((*v - mean) * gain) * w + b;
            }
        }
    }
}

simd_dispatch! {
    /// RMSNorm of every row of `x`, in place.
    fn rms_norm_rows(x: &mut [f32], weight: &[f32], eps: f32) {
        for row in x.chunks_exact_mut(weight.len()) {
            let squares: f64 = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let gain = (squares / row.len() as f64 + f64::from(eps)).sqrt().recip() as f32;
            for (v, w) in row.iter_mut().zip(weight) {
                *v = (*v * gain) * w;
            }
        }
    }
}

pub(super) fn layer_norm(x: &mut [f32], weight: &[f32], bias: &[f32], eps: f32) {
    par_items(x, weight.len(), 8, |_, rows| {
        layer_norm_rows(rows, weight, bias, eps)
    });
}

pub(super) fn rms_norm(x: &mut [f32], weight: &[f32], eps: f32) {
    par_items(x, weight.len(), 8, |_, rows| {
        rms_norm_rows(rows, weight, eps)
    });
}

simd_dispatch! {
    /// Clear `finite` if a value of `x` is infinite or NaN.
    pub(super) fn check_finite(x: &[f32], finite: &mut bool) {
        let mut bad = 0u32;
        for v in x {
            bad |= u32::from(v.to_bits() & 0x7F80_0000 == 0x7F80_0000);
        }
        *finite &= bad == 0;
    }
}

/// `e^x` for results that are normal numbers (Cephes `expf`). NaN stays NaN.
#[inline(always)]
pub(super) fn exp_normal(x: f32) -> f32 {
    let n = (x * std::f32::consts::LOG2_E).round_ties_even();
    let r = (-n).mul_add(0.693_359_4, x);
    let r = (-n).mul_add(-2.121_944_4e-4, r);
    let mut y = 1.987_569_1e-4_f32;
    for c in [
        1.398_199_9e-3,
        8.333_452e-3,
        4.166_579_6e-2,
        1.666_666_5e-1,
        0.5,
    ] {
        y = y.mul_add(r, c);
    }
    // Adding 1.5 * 2^23 leaves the integer n in the low mantissa bits: 2^n without a conversion.
    let bits = (n + 12_582_912.0).to_bits().wrapping_sub(0x4B40_0000 - 127) << 23;
    y.mul_add(r * r, r + 1.0) * f32::from_bits(bits)
}

simd_dispatch! {
    /// GELU with the tanh approximation, in place: `x (1 + tanh t) / 2` with
    /// `t = sqrt(2 / pi) (x + 0.044715 x^3)`, written as `x / (1 + e^(-2t))`, which keeps its
    /// precision for negative x.
    fn gelu_values(x: &mut [f32]) {
        for v in x {
            let t = 0.797_884_6 * ((0.044_715 * *v) * *v).mul_add(*v, *v);
            *v /= 1.0 + exp_normal((-2.0 * t).clamp(-87.0, 87.0));
        }
    }
}

pub(super) fn gelu(x: &mut [f32]) {
    par_items(x, 1, 4096, |_, piece| gelu_values(piece));
}

/// `x / (1 + e^-x)`
#[inline(always)]
pub(super) fn silu(x: f32) -> f32 {
    // Past 87 the result is x or 0 to within f32, and `exp_normal` stays in its range.
    x / (1.0 + exp_normal((-x).clamp(-87.0, 87.0)))
}

simd_dispatch! {
    /// Each row of `gate_up` holds a gate and an up projection: write `silu(gate) * up`.
    fn gated_rows(gate_up: &[f32], out: &mut [f32], width: usize) {
        for (row, out) in gate_up.chunks_exact(2 * width).zip(out.chunks_exact_mut(width)) {
            let (gate, up) = row.split_at(width);
            for ((y, &g), &u) in out.iter_mut().zip(gate).zip(up) {
                *y = silu(g) * u;
            }
        }
    }
}

pub(super) fn gated(gate_up: &[f32], width: usize) -> Vec<f32> {
    let mut out = vec![0.0; gate_up.len() / 2];
    par_items(&mut out, width, 4, |first, rows| {
        let from = &gate_up[2 * width * first..][..2 * rows.len()];
        gated_rows(from, rows, width);
    });
    out
}

/// Cosine and sine of `position / 10000^(2i / 64)` for one position.
#[derive(Clone, Copy)]
pub(super) struct Rope {
    cos: [f32; 32],
    sin: [f32; 32],
}

pub(super) fn rope_table(positions: usize) -> Vec<Rope> {
    let inverse: [f32; 32] = std::array::from_fn(|i| 1.0 / 10_000f32.powf(2.0 * i as f32 / 64.0));
    (0..positions)
        .map(|p| Rope {
            cos: inverse.map(|f| (p as f32 * f).cos()),
            sin: inverse.map(|f| (p as f32 * f).sin()),
        })
        .collect()
}

impl Rope {
    /// Rotate the two halves of every 64-wide head in `heads`.
    pub(super) fn apply(&self, heads: &mut [f32]) {
        for head in heads.as_chunks_mut::<64>().0 {
            let (lo, hi) = head.split_at_mut(32);
            for ((a, b), (&c, &s)) in lo.iter_mut().zip(hi).zip(self.cos.iter().zip(&self.sin)) {
                (*a, *b) = (*a * c - *b * s, *b * c + *a * s);
            }
        }
    }
}

simd_dispatch! {
    fn add_values(x: &mut [f32], y: &[f32]) {
        for (x, &y) in x.iter_mut().zip(y) {
            *x += y;
        }
    }
}

pub(super) fn add(x: &mut [f32], y: &[f32]) {
    par_items(x, 1, 16 * 1024, |first, piece| {
        add_values(piece, &y[first..][..piece.len()])
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host_simd::{supported_simd_levels, with_simd_level};

    #[test]
    fn mersenne_twister_and_noise() {
        // First outputs of std::mt19937_64 with its default seed, and the 10,000th.
        let mut rng = Mt19937_64::new(5489);
        assert_eq!(rng.next_u64(), 14_514_284_786_278_117_030);
        assert_eq!(rng.next_u64(), 4_620_546_740_167_642_908);
        let last = (2..10_000).map(|_| rng.next_u64()).last().unwrap();
        assert_eq!(last, 9_981_545_732_273_789_042);
        let x = seeded_noise(1, 100_001);
        let mean = x.iter().sum::<f32>() / x.len() as f32;
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / x.len() as f32;
        assert!(x.len() == 100_001 && mean.abs() < 0.02 && (var - 1.0).abs() < 0.02);
    }

    #[test]
    fn activations_and_norms_agree_with_f64_at_every_simd_level() {
        let x: Vec<f32> = (0..4097).map(|i| (i as f32 - 2048.0) / 128.0).collect();
        let near = |got: f32, want: f64, what: &str| {
            assert!(
                (f64::from(got) - want).abs() <= 2e-6 * want.abs().max(1e-3),
                "{what}: {got} against {want}"
            );
        };
        for level in supported_simd_levels() {
            with_simd_level(level, || {
                let mut y = x.clone();
                gelu(&mut y);
                for (&x, &y) in x.iter().zip(&y) {
                    let x = f64::from(x);
                    let t = (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044_715 * x * x * x);
                    // 1 + tanh(t) = 2 / (1 + e^(-2t)), without the cancellation
                    near(y, x / (1.0 + (-2.0 * t).exp()), "gelu");
                }
                let joined: Vec<f32> = x[..4096].iter().chain(&[3.0; 4096]).copied().collect();
                for (&x, y) in x.iter().zip(gated(&joined, 4096)) {
                    let x = f64::from(x);
                    near(y, 3.0 * x / (1.0 + (-x).exp()), "silu");
                }
                let w: Vec<f32> = (0..64).map(|i| 1.0 + i as f32 / 64.0).collect();
                let mut rms = x[..4096].to_vec();
                let mut layer = rms.clone();
                rms_norm(&mut rms, &w, 1e-5);
                layer_norm(&mut layer, &w, &w, 1e-6);
                for (r, row) in x[..4096].as_chunks::<64>().0.iter().enumerate() {
                    let row: Vec<f64> = row.iter().map(|&v| v.into()).collect();
                    let mean = row.iter().sum::<f64>() / 64.0;
                    let var = row.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / 64.0;
                    let sq = row.iter().map(|v| v * v).sum::<f64>() / 64.0;
                    for (i, &v) in row.iter().enumerate() {
                        let w = f64::from(w[i]);
                        near(rms[r * 64 + i], v / (sq + 1e-5).sqrt() * w, "rms");
                        let want = (v - mean) / (var + 1e-6).sqrt() * w + w;
                        let got = f64::from(layer[r * 64 + i]);
                        assert!(
                            (got - want).abs() < 1e-5,
                            "layer norm: {got} against {want}"
                        );
                    }
                }
            });
        }
    }

    #[test]
    fn norms_do_not_hide_an_overflow() {
        let (w, b) = (vec![1.5f32; 768], vec![0.25f32; 768]);
        for level in supported_simd_levels() {
            with_simd_level(level, || {
                for big in [1e19, 3e19, 1e25, 1e37, f32::MAX, f32::INFINITY, f32::NAN] {
                    for all in [false, true] {
                        let mut x = seeded_noise(5, 768);
                        x[100] = big;
                        if all {
                            (0..768).for_each(|i| x[i] = if i % 3 == 0 { -big } else { big });
                        }
                        let v: Vec<f64> = x.iter().map(|&v| v.into()).collect();
                        let mean = v.iter().sum::<f64>() / 768.0;
                        let var = v.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / 768.0;
                        let square = v.iter().map(|v| v * v).sum::<f64>() / 768.0;
                        let (mut layer, mut rms) = (x.clone(), x);
                        layer_norm(&mut layer, &w, &b, 1e-6);
                        rms_norm(&mut rms, &w, 1e-5);
                        for (y, (center, spread, bias)) in
                            [(layer, (mean, var, 0.25)), (rms, (0.0, square, 0.0))]
                        {
                            // Right against f64, or the next check stops the run.
                            let right = y.iter().zip(&v).all(|(&y, v)| {
                                let want = (v - center) / spread.sqrt() * 1.5 + bias;
                                (f64::from(y) - want).abs() < 1e-4
                            });
                            let mut finite = true;
                            check_finite(&y, &mut finite);
                            assert!(right || !finite, "{level:?} {big} {all}");
                        }
                    }
                }
            });
        }
    }

    #[test]
    fn a_bad_value_is_found_anywhere_in_a_long_array() {
        for level in supported_simd_levels() {
            with_simd_level(level, || {
                for len in [1, 65_535, 65_537, 1024 * 3072] {
                    let mut x = vec![f32::MAX; len];
                    let ok = |x: &[f32]| {
                        let mut finite = true;
                        check_finite(x, &mut finite);
                        finite
                    };
                    assert!(ok(&x));
                    for at in [0, len / 2, 65_535, 65_536, len - 1] {
                        for bad in [f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                            if at < len {
                                x[at] = bad;
                                assert!(!ok(&x), "{level:?} {len} {at} {bad}");
                                x[at] = f32::MAX;
                            }
                        }
                    }
                }
            });
        }
    }

    #[test]
    fn a_wide_image_is_padded_above_and_scaled() {
        // 2 x 4 white pixels in an 8 x 8 square: rows 4 to 7 are white, the rest is black.
        let x = patches((2, 4, &[255; 24]), 8, 4);
        assert!(x[..96].iter().all(|&v| v == -1.0) && x[96..].iter().all(|&v| v == 1.0));
    }
}
