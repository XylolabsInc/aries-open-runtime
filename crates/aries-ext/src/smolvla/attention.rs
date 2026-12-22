// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Attention on the host. Every head of SmolVLA is 64 wide. Keys are packed 16 rows to a tile and
//! values by head, so scores and sums run along vector registers.

use super::math::{Rope, exp_normal, par_items, simd_dispatch};

pub(super) const DIM: usize = 64;
const QUERIES: usize = 4;
const QUERY_BLOCK: usize = 16;
const KEY_BLOCK: usize = 64;
const KEY_LANES: usize = 16;
const CHANNELS: usize = 16;
type KeyTile = [f32; KEY_LANES];

/// Heads of the queries, and of the keys and values they share.
#[derive(Clone, Copy)]
pub(super) struct Heads {
    pub q: usize,
    pub kv: usize,
}

impl Heads {
    pub(super) fn query(self) -> usize {
        self.q * DIM
    }

    pub(super) fn key_value(self) -> usize {
        self.kv * DIM
    }
}

/// Which keys a query row sees.
#[derive(Clone, Copy)]
pub(super) enum Mask {
    Full,
    /// Every row but the last sees all keys except the last one.
    StateLast,
    Causal,
}

impl Mask {
    #[inline(always)]
    fn visible(self, row: usize, rows: usize) -> usize {
        match self {
            Self::Full => rows,
            Self::StateLast => rows - usize::from(row + 1 < rows),
            Self::Causal => row + 1,
        }
    }
}

/// Packed keys and values.
pub(super) struct Kv {
    keys: Vec<KeyTile>,
    values: Vec<f32>,
    pub(super) rows: usize,
}

impl Kv {
    /// `keys` and `values` start at the first row's key and value; rows are `stride` apart.
    pub(super) fn new(
        keys: &[f32],
        values: &[f32],
        rows: usize,
        stride: usize,
        heads: Heads,
    ) -> Self {
        let tiles = rows.div_ceil(KEY_LANES) * DIM;
        let mut packed = vec![[0.0; KEY_LANES]; heads.kv * tiles];
        par_items(&mut packed, tiles, 1, |first, part| {
            for (h, head) in part.chunks_exact_mut(tiles).enumerate() {
                for r in 0..rows {
                    let key = &keys[r * stride + (first + h) * DIM..][..DIM];
                    let tile = &mut head[r / KEY_LANES * DIM..][..DIM];
                    for (channel, &k) in tile.iter_mut().zip(key) {
                        channel[r % KEY_LANES] = k;
                    }
                }
            }
        });
        let mut ordered = vec![0.0; heads.kv * rows * DIM];
        par_items(&mut ordered, rows * DIM, 1, |first, part| {
            for (h, head) in part.chunks_exact_mut(rows * DIM).enumerate() {
                for (r, out) in head.as_chunks_mut::<DIM>().0.iter_mut().enumerate() {
                    out.copy_from_slice(&values[r * stride + (first + h) * DIM..][..DIM]);
                }
            }
        });
        Self {
            keys: packed,
            values: ordered,
            rows,
        }
    }

    #[inline(always)]
    fn head(&self, group: usize) -> (&[KeyTile], &[[f32; DIM]]) {
        let tiles = self.rows.div_ceil(KEY_LANES) * DIM;
        let values = self.values[group * self.rows * DIM..][..self.rows * DIM].as_chunks();
        (&self.keys[group * tiles..][..tiles], values.0)
    }
}

/// Self-attention over projection rows that hold query, key and value. Queries and keys are
/// rotated in place when `rope` is given. Returns the mixed values and the packed keys.
pub(super) fn attend_qkv(
    qkv: &mut [f32],
    heads: Heads,
    rope: Option<&[Rope]>,
    prefix: Option<&Kv>,
    mask: Mask,
) -> (Vec<f32>, Kv) {
    let value = heads.query() + heads.key_value();
    let stride = value + heads.key_value();
    if let Some(rope) = rope {
        for (row, rope) in qkv.chunks_exact_mut(stride).zip(rope) {
            rope.apply(&mut row[..value]);
        }
    }
    let rows = qkv.len() / stride;
    let kv = Kv::new(&qkv[heads.query()..], &qkv[value..], rows, stride, heads);
    (attend(qkv, stride, heads, prefix, &kv, mask), kv)
}

/// `softmax(q k / 8) v` for query rows `stride` apart. `prefix` comes before `kv` and is always
/// visible; `mask` applies to `kv`.
pub(super) fn attend(
    q: &[f32],
    stride: usize,
    heads: Heads,
    prefix: Option<&Kv>,
    kv: &Kv,
    mask: Mask,
) -> Vec<f32> {
    let rows = q.len() / stride;
    let blocks = rows.div_ceil(QUERY_BLOCK);
    let mut tiled = vec![[0.0; DIM]; heads.q * blocks * QUERY_BLOCK];
    par_items(&mut tiled, QUERY_BLOCK, 1, |first, part| {
        let mut scores = Vec::new();
        for (i, output) in part.as_chunks_mut::<QUERY_BLOCK>().0.iter_mut().enumerate() {
            let (head, block) = ((first + i) / blocks, (first + i) % blocks);
            attend_block(
                q,
                stride,
                heads,
                prefix,
                kv,
                mask,
                rows,
                head,
                block,
                &mut scores,
                output,
            );
        }
    });
    let mut result = vec![0.0; rows * heads.query()];
    par_items(&mut result, heads.query(), 16, |first, part| {
        for (i, row) in part.chunks_exact_mut(heads.query()).enumerate() {
            for (h, out) in row.as_chunks_mut::<DIM>().0.iter_mut().enumerate() {
                *out = tiled[h * blocks * QUERY_BLOCK + first + i];
            }
        }
    });
    result
}

simd_dispatch! {
    /// One head for up to 16 query rows.
    fn attend_block(
        q: &[f32],
        q_stride: usize,
        heads: Heads,
        prefix: Option<&Kv>,
        kv: &Kv,
        mask: Mask,
        rows: usize,
        head: usize,
        block: usize,
        scores: &mut Vec<f32>,
        output: &mut [[f32; DIM]],
    ) {
        let first = block * QUERY_BLOCK;
        let count = (rows - first).min(QUERY_BLOCK);
        let group = head / (heads.q / heads.kv);
        let before = prefix.map_or(0, |p| p.rows);
        // A cache line of padding keeps row starts apart at power-of-two lengths.
        let stride = (before + kv.rows).next_multiple_of(KEY_LANES) + KEY_LANES;
        scores.clear();
        scores.resize(QUERY_BLOCK * stride, 0.0);
        let queries: [&[f32; DIM]; QUERY_BLOCK] = std::array::from_fn(|r| {
            let at = (first + r.min(count - 1)) * q_stride + head * DIM;
            q[at..].first_chunk().expect("a query row")
        });
        let last = mask.visible(first + count - 1, kv.rows);
        if let Some(prefix) = prefix {
            score_span(prefix.head(group).0, &queries[..count], scores, stride, 0, before);
        }
        score_span(kv.head(group).0, &queries[..count], scores, stride, before, last);
        for (r, row) in scores.chunks_exact_mut(stride).take(count).enumerate() {
            let seen = before + mask.visible(first + r, kv.rows);
            softmax(&mut row[..seen]);
            row[seen..].fill(0.0); // masked keys add nothing below
        }
        if let Some(prefix) = prefix {
            value_span(prefix.head(group).1, &mut output[..count], scores, stride, 0, before);
        }
        value_span(kv.head(group).1, &mut output[..count], scores, stride, before, last);
    }
}

simd_dispatch! {
    /// Products of four queries with 16 keys. A function of its own: inlined into
    /// `attend_block`, the loops are unrolled before they can be vectorized.
    fn score_tile(
        queries: &[&[f32; DIM]; QUERIES],
        keys: &[KeyTile; DIM],
        sums: &mut [KeyTile; QUERIES],
    ) {
        for (i, key) in keys.iter().enumerate() {
            for (sum, q) in sums.iter_mut().zip(queries) {
                for (s, &k) in sum.iter_mut().zip(key) {
                    *s = q[i].mul_add(k, *s);
                }
            }
        }
    }
}

simd_dispatch! {
    /// Weighted sums of 16 channels of `values` for four queries.
    fn value_tile(
        values: &[[f32; DIM]],
        weights: &[&[f32]; QUERIES],
        channel: usize,
        sums: &mut [[f32; CHANNELS]; QUERIES],
    ) {
        let [a, b, c, d] = weights.map(|w| &w[..values.len()]);
        for (k, value) in values.iter().enumerate() {
            let v: &[f32; CHANNELS] = value[channel..].first_chunk().expect("16 channels");
            for (sum, w) in sums.iter_mut().zip([a[k], b[k], c[k], d[k]]) {
                for (s, &v) in sum.iter_mut().zip(v) {
                    *s = w.mul_add(v, *s);
                }
            }
        }
    }
}

#[inline(always)]
fn score_span(
    keys: &[KeyTile],
    queries: &[&[f32; DIM]],
    scores: &mut [f32],
    stride: usize,
    offset: usize,
    rows: usize,
) {
    const SCALE: f32 = 0.125; // 1 / sqrt(64)
    let tiles = rows.div_ceil(KEY_LANES);
    for from in (0..tiles).step_by(KEY_BLOCK / KEY_LANES) {
        for (qb, group) in queries.chunks(QUERIES).enumerate() {
            let query: [&[f32; DIM]; QUERIES] =
                std::array::from_fn(|r| group[r.min(group.len() - 1)]);
            for t in from..(from + KEY_BLOCK / KEY_LANES).min(tiles) {
                let tile = keys[t * DIM..].first_chunk().expect("a key tile");
                let mut sums = [[0.0f32; KEY_LANES]; QUERIES];
                score_tile(&query, tile, &mut sums);
                let start = t * KEY_LANES;
                let live = (rows - start).min(KEY_LANES);
                for (r, sum) in sums.iter().take(group.len()).enumerate() {
                    let at = (qb * QUERIES + r) * stride + offset + start;
                    for (out, s) in scores[at..][..live].iter_mut().zip(sum) {
                        *out = s * SCALE;
                    }
                }
            }
        }
    }
}

/// `x`, at least -87: e^-87 is the smallest normal result, and anything below adds nothing to a
/// sum. NaN for an infinite or NaN `x`, a score that overflowed, which `f32::max` would hide.
#[inline(always)]
fn bounded(x: f32) -> f32 {
    let x = if x == f32::NEG_INFINITY { f32::NAN } else { x };
    if x < -87.0 { -87.0 } else { x }
}

/// A score that is not finite makes the whole row NaN.
#[inline(always)]
fn softmax(scores: &mut [f32]) {
    let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f64;
    for part in scores.chunks_mut(64) {
        let mut lanes = [0.0f32; 16];
        let (blocks, tail) = part.as_chunks_mut::<16>();
        for block in blocks {
            for (s, lane) in block.iter_mut().zip(&mut lanes) {
                *s = exp_normal(bounded(*s - peak));
                *lane += *s;
            }
        }
        for s in tail {
            *s = exp_normal(bounded(*s - peak));
            sum += f64::from(*s);
        }
        sum += lanes.iter().map(|&v| f64::from(v)).sum::<f64>();
    }
    let gain = sum.recip() as f32;
    for s in scores {
        *s *= gain;
    }
}

#[inline(always)]
fn value_span(
    values: &[[f32; DIM]],
    out: &mut [[f32; DIM]],
    scores: &[f32],
    stride: usize,
    offset: usize,
    rows: usize,
) {
    for from in (0..rows).step_by(KEY_BLOCK) {
        let end = (from + KEY_BLOCK).min(rows);
        for (g, group) in out.chunks_mut(QUERIES).enumerate() {
            let weights: [&[f32]; QUERIES] = std::array::from_fn(|r| {
                let row = g * QUERIES + r.min(group.len() - 1);
                &scores[row * stride + offset + from..][..end - from]
            });
            for c in (0..DIM).step_by(CHANNELS) {
                let mut sums = [[0.0f32; CHANNELS]; QUERIES];
                value_tile(&values[from..end], &weights, c, &mut sums);
                for (out, sum) in group.iter_mut().zip(sums) {
                    for (o, s) in out[c..][..CHANNELS].iter_mut().zip(sum) {
                        *o += s;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host_simd::{supported_simd_levels, with_simd_level};
    use crate::smolvla::math::{rope_table, seeded_noise};

    /// The definition, in f64, for one self-attention with an optional prefix.
    fn reference(
        qkv: &[f32],
        heads: Heads,
        before: Option<(&[f32], usize)>,
        mask: Mask,
    ) -> Vec<f64> {
        let (value, stride) = (
            heads.query() + heads.key_value(),
            heads.query() + 2 * heads.key_value(),
        );
        let rows = qkv.len() / stride;
        let mut out = vec![0.0; rows * heads.query()];
        for r in 0..rows {
            for h in 0..heads.q {
                let g = h / (heads.q / heads.kv) * DIM;
                let q = &qkv[r * stride + h * DIM..][..DIM];
                let old = before.map_or(0, |(_, n)| n);
                let seen: Vec<&[f32]> = (0..old)
                    .map(|i| &before.unwrap().0[i * stride..][..stride])
                    .chain((0..mask.visible(r, rows)).map(|i| &qkv[i * stride..][..stride]))
                    .collect();
                let score = |row: &&[f32]| -> f64 {
                    let k = &row[heads.query() + g..][..DIM];
                    q.iter()
                        .zip(k)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum::<f64>()
                        / 8.0
                };
                let s: Vec<f64> = seen.iter().map(score).collect();
                let peak = s.iter().copied().fold(f64::MIN, f64::max);
                let e: Vec<f64> = s.iter().map(|v| (v - peak).exp()).collect();
                let sum: f64 = e.iter().sum();
                for (row, e) in seen.iter().zip(e) {
                    for c in 0..DIM {
                        out[r * heads.query() + h * DIM + c] +=
                            e / sum * f64::from(row[value + g + c]);
                    }
                }
            }
        }
        out
    }

    #[test]
    fn a_value_that_is_not_finite_is_not_lost() {
        let heads = Heads { q: 1, kv: 1 };
        for level in supported_simd_levels() {
            with_simd_level(level, || {
                for bad in [f32::NAN, f32::INFINITY, 1e30] {
                    // In a query, a key and a value of row 3; 1e30 overflows in the product, to
                    // minus infinity with a key of the other sign.
                    for (at, key) in [(5, bad), (5, -bad), (128 + 5, 1.0)] {
                        let mut x = seeded_noise(3, 40 * 192);
                        x[3 * 192 + at] = bad;
                        x[3 * 192 + 64 + 5] = key;
                        let (y, _) = attend_qkv(&mut x, heads, None, None, Mask::Full);
                        let lost = y.iter().all(|v| v.is_finite() && v.abs() < 1e20);
                        assert!(!lost, "{level:?} {bad} at {at}");
                    }
                }
            });
        }
    }

    #[test]
    fn attention_agrees_with_its_definition_at_every_simd_level() {
        let heads = Heads { q: 6, kv: 2 };
        let stride = heads.query() + 2 * heads.key_value();
        for level in supported_simd_levels() {
            with_simd_level(level, || {
                for (rows, old, mask) in [
                    (1, 0, Mask::Full),
                    (37, 0, Mask::StateLast),
                    (70, 0, Mask::Full),
                    (50, 141, Mask::Causal),
                ] {
                    let mut x = seeded_noise(rows as u64, rows * stride);
                    let mut past = seeded_noise(7, old * stride);
                    let rope = rope_table(old + rows);
                    let before = (old > 0)
                        .then(|| attend_qkv(&mut past, heads, Some(&rope), None, Mask::Full).1);
                    let (got, _) =
                        attend_qkv(&mut x, heads, Some(&rope[old..]), before.as_ref(), mask);
                    let want = reference(&x, heads, (old > 0).then_some((&past[..], old)), mask);
                    for (i, (&g, w)) in got.iter().zip(want).enumerate() {
                        assert!(
                            (f64::from(g) - w).abs() < 2e-6,
                            "{level:?} {rows} {i}: {g} {w}"
                        );
                    }
                }
            });
        }
    }
}
