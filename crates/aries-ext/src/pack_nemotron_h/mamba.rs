// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use crate::host_simd::{self, SimdLevel, mamba::SsmHead};
use crate::portable_math::{portable_exp_f32, portable_ln_f32};

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + portable_exp_f32(-x))
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        portable_exp_f32(x)
    } else {
        portable_ln_f32(1.0 + portable_exp_f32(x))
    }
}

pub(super) struct SsmInput<'a> {
    pub x: &'a [f32],
    pub b: &'a [f32],
    pub c: &'a [f32],
    pub dt_raw: &'a [f32],
    pub dt_bias: &'a [f32],
    pub a_neg: &'a [f32],
    pub d: &'a [f32],
    pub dt_min: f32,
    pub dt_max: Option<f32>,
}

/// The SIMD level fixes the layout of a runner's initially zero SSM state for its lifetime.
#[derive(Clone, Copy)]
pub(super) struct MambaHost {
    pub level: SimdLevel,
    pub threads: usize,
}

impl MambaHost {
    pub(super) fn detect() -> Self {
        if std::env::var_os("ARIES_NEMOTRON_SCALAR").is_some_and(|v| v == "1") {
            return Self::scalar();
        }
        Self {
            level: host_simd::simd_level(),
            threads: host_simd::host_thread_cap(),
        }
    }

    pub(super) const fn scalar() -> Self {
        Self {
            level: SimdLevel::Scalar,
            threads: 1,
        }
    }

    pub(super) fn ssm(self, input: &SsmInput<'_>, state: &mut [f32], y: &mut [f32]) {
        let heads = input.dt_raw.len();
        let width = y.len() / heads;
        let state_size = state.len() / y.len();
        let state_per_head = width * state_size;
        let groups = input.b.len() / state_size;
        let heads_per_group = heads / groups;
        let threads = if state.len() >= 32_768 {
            self.threads
        } else {
            1
        };
        for_rows_mut(state, y, heads, threads, |first_head, state, y| {
            for (local, (state, y)) in state
                .chunks_exact_mut(state_per_head)
                .zip(y.chunks_exact_mut(width))
                .enumerate()
            {
                let head = first_head + local;
                let group = head / heads_per_group;
                let group_range = group * state_size..(group + 1) * state_size;
                let mut dt = softplus_f32(input.dt_raw[head] + input.dt_bias[head]);
                if dt < input.dt_min {
                    dt = input.dt_min;
                }
                if let Some(hi) = input.dt_max
                    && dt > hi
                {
                    dt = hi;
                }
                let scan = SsmHead {
                    b: &input.b[group_range.clone()],
                    c: &input.c[group_range],
                    dt,
                    decay: portable_exp_f32(input.a_neg[head] * dt),
                    skip: input.d[head],
                };
                scan.step(
                    self.level,
                    state,
                    &input.x[head * width..(head + 1) * width],
                    y,
                );
            }
        });
    }

    pub(super) fn conv(
        self,
        kernel: usize,
        w: &[f32],
        bias: Option<&[f32]>,
        x: &[f32],
        state: &mut [f32],
        out: &mut [f32],
    ) {
        if kernel == 4 && self.level != SimdLevel::Scalar {
            let w = w.as_chunks::<4>().0;
            let state = state.as_chunks_mut::<3>().0;
            for (i, (((s, w), &x), y)) in state
                .iter_mut()
                .zip(w)
                .zip(x)
                .zip(out.iter_mut())
                .enumerate()
            {
                let b = bias.map_or(0.0, |b| b[i]);
                *y = b + s[0] * w[0] + s[1] * w[1] + s[2] * w[2] + x * w[3];
                *s = [s[1], s[2], x];
            }
            host_simd::silu_inplace(out);
            return;
        }
        let history = kernel - 1;
        for (i, (&x, y)) in x.iter().zip(out).enumerate() {
            let mut acc = bias.map_or(0.0, |b| b[i]);
            let w = &w[i * kernel..(i + 1) * kernel];
            let state = &mut state[i * history..(i + 1) * history];
            for (&s, &w) in state.iter().zip(&w[..history]) {
                acc += s * w;
            }
            acc += x * w[history];
            if history > 1 {
                state.copy_within(1..history, 0);
            }
            if history > 0 {
                state[history - 1] = x;
            }
            *y = silu_f32(acc);
        }
    }

    pub(super) fn gate_norm<'a>(
        self,
        z: &[f32],
        y: &'a mut [f32],
        scratch: &'a mut [f32],
        norm_w: &[f32],
        groups: usize,
        eps: f32,
    ) -> &'a mut [f32] {
        let (gated, out) = if self.level == SimdLevel::Scalar {
            for (y, &z) in y.iter_mut().zip(z) {
                *y *= silu_f32(z);
            }
            (y, scratch)
        } else {
            host_simd::silu_mul_into(z, y, scratch);
            (scratch, y)
        };
        let width = gated.len() / groups;
        for ((v, w), dst) in gated
            .chunks_exact(width)
            .zip(norm_w.chunks_exact(width))
            .zip(out.chunks_exact_mut(width))
        {
            host_simd::rms_norm_into(v, w, eps, dst);
        }
        out
    }
}

/// Split paired buffers by whole heads.
fn for_rows_mut(
    state: &mut [f32],
    out: &mut [f32],
    rows: usize,
    threads: usize,
    work: impl Fn(usize, &mut [f32], &mut [f32]) + Sync,
) {
    let tasks = threads.min(rows).min(32);
    if tasks <= 1 {
        work(0, state, out);
        return;
    }
    let per_task = rows / tasks;
    let extra = rows % tasks;
    let row_counts: [usize; 32] = std::array::from_fn(|i| per_task + usize::from(i < extra));
    let state_width = state.len() / rows;
    let out_width = out.len() / rows;
    let state_lens = row_counts.map(|count| count * state_width);
    let out_lens = row_counts.map(|count| count * out_width);
    host_simd::parallel_for_chunks_mut2(
        state,
        &state_lens[..tasks],
        out,
        &out_lens[..tasks],
        tasks,
        |i, state, out| work(i * per_task + i.min(extra), state, out),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host_simd::{supported_simd_levels, with_simd_level};

    #[test]
    fn conv_and_gate_norm_match_scalar_bits() {
        let bits = |xs: &[f32]| xs.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let sample = |i: usize| ((i * 23 % 253) as f32 - 126.0) / 64.0;
        let channels = 6144;
        let weights: Vec<_> = (0..4 * channels).map(sample).collect();
        let bias: Vec<_> = (0..channels).map(|i| sample(i + 7)).collect();
        let mut x: Vec<_> = (0..channels).map(|i| sample(i + 13)).collect();
        x[..6].copy_from_slice(&[-0.0, 0.0, -108.0, 105.0, f32::MIN_POSITIVE, -1e-42]);
        let z = &x[..4096];
        let norm_w = &weights[..z.len()];
        let y: Vec<_> = (0..z.len()).map(|i| sample(i + 17)).collect();
        let mut expected_state = vec![0.0; 3 * channels];
        let mut expected_conv = vec![0.0; channels];
        let (first, expected_norm) = with_simd_level(SimdLevel::Scalar, || {
            MambaHost::scalar().conv(
                4,
                &weights,
                Some(&bias),
                &x,
                &mut expected_state,
                &mut expected_conv,
            );
            let first = (bits(&expected_state), bits(&expected_conv));
            MambaHost::scalar().conv(
                4,
                &weights,
                None,
                &bias,
                &mut expected_state,
                &mut expected_conv,
            );
            let mut values = y.clone();
            let mut scratch = vec![0.0; z.len()];
            let norm = MambaHost::scalar().gate_norm(z, &mut values, &mut scratch, norm_w, 8, 1e-5);
            (first, bits(norm))
        });
        for level in supported_simd_levels() {
            with_simd_level(level, || {
                let host = MambaHost { level, threads: 1 };
                let mut state = vec![0.0; 3 * channels];
                let mut out = vec![0.0; channels];
                host.conv(4, &weights, Some(&bias), &x, &mut state, &mut out);
                assert_eq!((bits(&state), bits(&out)), first);
                host.conv(4, &weights, None, &bias, &mut state, &mut out);
                assert_eq!(bits(&state), bits(&expected_state));
                assert_eq!(bits(&out), bits(&expected_conv));
                let mut values = y.clone();
                let mut scratch = vec![0.0; z.len()];
                let norm = host.gate_norm(z, &mut values, &mut scratch, norm_w, 8, 1e-5);
                assert_eq!(bits(norm), expected_norm);
            });
        }
    }
}
