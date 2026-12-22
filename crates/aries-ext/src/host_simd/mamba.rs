// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use super::SimdLevel;

// More positions than one vector per tile gives the CPU independent accumulators to schedule.
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
const TILE: usize = 16;
#[cfg(target_arch = "x86_64")]
const AVX512_TILE: usize = 32;

#[derive(Clone, Copy)]
pub(crate) struct SsmHead<'a> {
    pub b: &'a [f32],
    pub c: &'a [f32],
    pub dt: f32,
    pub decay: f32,
    pub skip: f32,
}

impl SsmHead<'_> {
    pub(crate) fn step(self, level: SimdLevel, state: &mut [f32], x: &[f32], y: &mut [f32]) {
        match level {
            SimdLevel::Scalar => self.scalar(state, x, y),
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            SimdLevel::Neon => self.tiled::<TILE>(state, x, y),
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Avx2 => {
                assert!(std::arch::is_x86_feature_detected!("avx2"));
                // SAFETY: The runtime check above established AVX2 support.
                unsafe { self.avx2(state, x, y) }
            }
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Avx512 => {
                assert!(super::has_avx512_support());
                // SAFETY: The runtime check above established AVX-512F support.
                unsafe { self.avx512(state, x, y) }
            }
        }
    }

    fn scalar(self, state: &mut [f32], x: &[f32], y: &mut [f32]) {
        for ((row, &xp), y) in state.chunks_exact_mut(self.b.len()).zip(x).zip(y) {
            let dt_x = self.dt * xp;
            let mut sum = 0.0;
            for ((s, &b), &c) in row.iter_mut().zip(self.b).zip(self.c) {
                let next = self.decay * *s + dt_x * b;
                *s = next;
                sum += next * c;
            }
            *y = sum + self.skip * xp;
        }
    }

    #[cfg(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    #[inline(always)]
    fn tiled<const LANES: usize>(self, mut state: &mut [f32], x: &[f32], y: &mut [f32]) {
        let (x_tiles, x_tail) = x.as_chunks::<LANES>();
        let (y_tiles, y_tail) = y.as_chunks_mut::<LANES>();
        // Full tiles are state-major so the compiler can vectorize over positions. Each lane
        // still visits the state indices in order and uses separate multiplies and adds.
        for (x, y) in x_tiles.iter().zip(y_tiles) {
            let (tile, rest) = state.split_at_mut(self.b.len() * LANES);
            state = rest;
            let dt_x = x.map(|xp| self.dt * xp);
            let mut sum = [0.0; LANES];
            for ((s, &b), &c) in tile
                .as_chunks_mut::<LANES>()
                .0
                .iter_mut()
                .zip(self.b)
                .zip(self.c)
            {
                for p in 0..LANES {
                    let next = self.decay * s[p] + dt_x[p] * b;
                    s[p] = next;
                    sum[p] += next * c;
                }
            }
            for p in 0..LANES {
                y[p] = sum[p] + self.skip * x[p];
            }
        }
        self.scalar(state, x_tail, y_tail);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn avx2(self, state: &mut [f32], x: &[f32], y: &mut [f32]) {
        self.tiled::<TILE>(state, x, y);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    fn avx512(self, state: &mut [f32], x: &[f32], y: &mut [f32]) {
        if x.len() >= AVX512_TILE {
            self.tiled::<AVX512_TILE>(state, x, y);
        } else {
            self.tiled::<TILE>(state, x, y);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host_simd::supported_simd_levels;

    fn tiled_state(state: &[f32], width: usize, size: usize, lanes: usize) -> Vec<u32> {
        let mut tiled = Vec::with_capacity(state.len());
        for tile in state.chunks(lanes * size).take(width / lanes) {
            for s in 0..size {
                tiled.extend((0..lanes).map(|p| tile[p * size + s].to_bits()));
            }
        }
        tiled.extend(
            state[width / lanes * lanes * size..]
                .iter()
                .map(|s| s.to_bits()),
        );
        tiled
    }

    #[test]
    fn ssm_lanes_match_ordered_scalar_reduction_and_recurrent_state() {
        let sample = |i: usize| ((i * 37 % 211) as f32 - 105.0) / 128.0;
        for level in supported_simd_levels() {
            for (width, size) in [(1, 1), (3, 7), (16, 128), (17, 13), (64, 128), (65, 127)] {
                let lanes = match level {
                    SimdLevel::Scalar => 1,
                    #[cfg(target_arch = "x86_64")]
                    SimdLevel::Avx512 if width >= AVX512_TILE => AVX512_TILE,
                    #[cfg(any(
                        target_arch = "x86_64",
                        all(target_arch = "aarch64", target_feature = "neon")
                    ))]
                    _ => TILE,
                };
                let mut scalar_state: Vec<_> = (0..width * size).map(sample).collect();
                let mut simd_state: Vec<_> = tiled_state(&scalar_state, width, size, lanes)
                    .into_iter()
                    .map(f32::from_bits)
                    .collect();
                let b: Vec<_> = (0..size).map(|i| sample(i + 13)).collect();
                let c: Vec<_> = (0..size).map(|i| sample(i + 73)).collect();
                let mut scalar = vec![0.0f32; width];
                let mut simd = vec![0.0f32; width];
                for step in 0..8 {
                    let x: Vec<_> = (0..width).map(|i| sample(i + step * 11)).collect();
                    let scan = SsmHead {
                        b: &b,
                        c: &c,
                        dt: sample(step + 4),
                        decay: 0.81,
                        skip: -0.3,
                    };
                    scan.step(SimdLevel::Scalar, &mut scalar_state, &x, &mut scalar);
                    scan.step(level, &mut simd_state, &x, &mut simd);
                    assert_eq!(
                        scalar.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        simd.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "{level:?} at {width} x {size}, step {step}"
                    );
                    assert_eq!(
                        tiled_state(&scalar_state, width, size, lanes),
                        simd_state.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                    );
                }
            }
        }
    }
}
