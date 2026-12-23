// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! FP32 kernels of the ONNX host ops of plan version 3.
//!
//! `aries-open-compiler` (`mxcc-ir`) and `aries-open-runtime` (`aries-ext`) hold the same text of
//! this file, so the compiler checks a model with the arithmetic that the runtime runs. Sums are
//! kept in FP64 and rounded once.

use serde::{Deserialize, Serialize};

/// Elementwise functions of two inputs. Comparisons give 1 or 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Binary {
    Max,
    Min,
    /// `a` where it is not negative, else `a * b`.
    PRelu,
    Equal,
    Less,
    LessOrEqual,
    Greater,
    GreaterOrEqual,
}

impl Binary {
    pub fn apply(self, a: f32, b: f32) -> f32 {
        let truth = |v: bool| f32::from(u8::from(v));
        match self {
            Self::Max | Self::Min if a.is_nan() || b.is_nan() => f32::NAN,
            Self::Max => a.max(b),
            Self::Min => a.min(b),
            Self::PRelu if a < 0.0 => a * b,
            Self::PRelu => a,
            Self::Equal => truth(a == b),
            Self::Less => truth(a < b),
            Self::LessOrEqual => truth(a <= b),
            Self::Greater => truth(a > b),
            Self::GreaterOrEqual => truth(a >= b),
        }
    }
}

/// Largest number of output elements of a kernel that takes its output size from the plan.
const MAX_ELEMENTS: usize = 1 << 30;

fn product(dims: &[usize]) -> Option<usize> {
    dims.iter().try_fold(1usize, |a, &b| a.checked_mul(b))
}

/// Refuse sizes of 0. The compiler never writes them, and next to one the other sizes can be
/// anything, so that a loop over them would not end.
fn not_empty(sizes: &[usize]) -> Result<(), String> {
    if sizes.contains(&0) {
        return Err("empty tensors are unsupported".into());
    }
    Ok(())
}

/// Zeros for a tensor of `dims`, or an error where the size is a mistake in the plan.
fn zeros(dims: &[usize]) -> Result<Vec<f32>, String> {
    let too_large = || format!("output {dims:?} is too large");
    let len = product(dims).filter(|&n| n <= MAX_ELEMENTS);
    let len = len.ok_or_else(too_large)?;
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| too_large())?;
    v.resize(len, 0.0);
    Ok(v)
}

/// Normalize each group of channels of `[N, C, ...]`, then scale and shift per channel.
pub fn group_norm(
    x: &[f32],
    shape: &[usize],
    groups: usize,
    scale: &[f32],
    bias: &[f32],
    eps: f32,
) -> Result<Vec<f32>, String> {
    let &[_, c, ref rest @ ..] = shape else {
        return Err("group norm needs a batch and a channel axis".into());
    };
    let inner: usize = rest.iter().product();
    if groups == 0
        || !c.is_multiple_of(groups)
        || scale.len() != c
        || bias.len() != c
        || x.len() != shape.iter().product::<usize>()
    {
        return Err("group norm shapes do not match".into());
    }
    let len = c / groups * inner;
    let mut out = Vec::with_capacity(x.len());
    if len == 0 {
        return Ok(out);
    }
    for (g, part) in x.chunks_exact(len).enumerate() {
        let mean = part.iter().map(|&v| f64::from(v)).sum::<f64>() / len as f64;
        let var = part
            .iter()
            .map(|&v| (f64::from(v) - mean).powi(2))
            .sum::<f64>()
            / len as f64;
        let inv = 1.0 / (var + f64::from(eps)).sqrt();
        let first = g % groups * (c / groups);
        for (k, row) in part.chunks_exact(inner).enumerate() {
            let (s, b) = (f64::from(scale[first + k]), f64::from(bias[first + k]));
            out.extend(
                row.iter()
                    .map(|&v| ((f64::from(v) - mean) * inv * s + b) as f32),
            );
        }
    }
    Ok(out)
}

/// 2-D transposed convolution. `pads` crops the top and left; the output size crops the rest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConvTranspose {
    pub oc: usize,
    pub kernel: [usize; 2],
    pub strides: [usize; 2],
    pub pads: [usize; 2],
    pub dilations: [usize; 2],
    pub groups: usize,
}

impl ConvTranspose {
    /// `weight` is `[IC, OC / groups, KH, KW]`, as in ONNX.
    pub fn run(
        &self,
        x: &[f32],
        shape: &[usize],
        weight: &[f32],
        bias: Option<&[f32]>,
        out: [usize; 2],
        threads: usize,
    ) -> Result<Vec<f32>, String> {
        let &[n, ic, ih, iw] = shape else {
            return Err("transposed convolution needs a rank-4 input".into());
        };
        not_empty(shape)?;
        not_empty(&self.kernel)?;
        let ([kh, kw], g) = (self.kernel, self.groups);
        if g == 0
            || !ic.is_multiple_of(g)
            || !self.oc.is_multiple_of(g)
            || product(shape) != Some(x.len())
            || product(&[ic, self.oc / g, kh, kw]) != Some(weight.len())
            || bias.is_some_and(|b| b.len() != self.oc)
        {
            return Err("transposed convolution shapes do not match".into());
        }
        // Bound the output by what the input can reach, before anything is allocated.
        for d in 0..2 {
            let (stride, dilation) = (self.strides[d], self.dilations[d]);
            let reach = (shape[2 + d].saturating_sub(1).checked_mul(stride))
                .zip(self.kernel[d].saturating_sub(1).checked_mul(dilation))
                .and_then(|(a, b)| a.checked_add(b)?.checked_add(1 + stride.max(dilation)));
            let needed = out[d].checked_add(self.pads[d]);
            if !needed.zip(reach).is_some_and(|(n, r)| n <= r) {
                return Err("transposed convolution output size does not match".into());
            }
        }
        let (ic_g, oc_g) = (ic / g, self.oc / g);
        let mut y = zeros(&[n, self.oc, out[0], out[1]])?;
        let hw = out[0] * out[1];
        if y.is_empty() {
            return Ok(y);
        }
        let plane = |p: usize, dst: &mut [f32]| {
            let (b, o) = (p / self.oc, p % self.oc);
            let mut acc = vec![bias.map_or(0.0, |v| f64::from(v[o])); hw];
            let first = o / oc_g * ic_g;
            for i in first..first + ic_g {
                let src = &x[(b * ic + i) * ih * iw..][..ih * iw];
                let w = &weight[(i * oc_g + o % oc_g) * kh * kw..][..kh * kw];
                for (at, &v) in src.iter().enumerate() {
                    let (iy, ix) = (at / iw, at % iw);
                    for (kat, &wv) in w.iter().enumerate() {
                        let oy = iy * self.strides[0] + kat / kw * self.dilations[0];
                        let ox = ix * self.strides[1] + kat % kw * self.dilations[1];
                        let (Some(oy), Some(ox)) =
                            (oy.checked_sub(self.pads[0]), ox.checked_sub(self.pads[1]))
                        else {
                            continue;
                        };
                        if oy < out[0] && ox < out[1] {
                            acc[oy * out[1] + ox] += f64::from(v) * f64::from(wv);
                        }
                    }
                }
            }
            for (d, a) in dst.iter_mut().zip(acc) {
                *d = a as f32;
            }
        };
        let per_thread = (n * self.oc).div_ceil(threads.max(1));
        std::thread::scope(|s| {
            let plane = &plane;
            let mut chunks = y.chunks_mut(per_thread * hw).enumerate();
            let first = chunks.next();
            for (t, chunk) in chunks {
                s.spawn(move || {
                    for (k, dst) in chunk.chunks_exact_mut(hw).enumerate() {
                        plane(t * per_thread + k, dst);
                    }
                });
            }
            for (k, dst) in first
                .into_iter()
                .flat_map(|(_, c)| c.chunks_exact_mut(hw).enumerate())
            {
                plane(k, dst);
            }
        });
        Ok(y)
    }
}

/// Replace `axis` by weighted sums of `taps` source positions each. `index` and `weight` hold the
/// positions and factors of all outputs, `taps` at a time.
pub fn resample(
    x: &[f32],
    shape: &[usize],
    axis: usize,
    taps: usize,
    index: &[f32],
    weight: &[f32],
) -> Result<Vec<f32>, String> {
    let dim = *shape.get(axis).ok_or("resample axis out of range")?;
    not_empty(shape)?;
    if taps == 0
        || index.len() != weight.len()
        || !index.len().is_multiple_of(taps)
        || index.iter().any(|&i| !(i >= 0.0 && i < dim as f32))
        || product(shape) != Some(x.len())
    {
        return Err("invalid resample table".into());
    }
    let inner: usize = shape[axis + 1..].iter().product();
    let len = (x.len() / dim)
        .checked_mul(index.len() / taps)
        .filter(|&n| n <= MAX_ELEMENTS);
    let len = len.ok_or("resample output is too large")?;
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| "resample output is too large")?;
    let mut acc = vec![0.0f64; inner];
    for block in x.chunks_exact((dim * inner).max(1)) {
        for (at, w) in index.chunks_exact(taps).zip(weight.chunks_exact(taps)) {
            acc.fill(0.0);
            for (&i, &w) in at.iter().zip(w) {
                let row = &block[i as usize * inner..][..inner];
                for (a, &v) in acc.iter_mut().zip(row) {
                    *a += f64::from(w) * f64::from(v);
                }
            }
            out.extend(acc.iter().map(|&a| a as f32));
        }
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Cell {
    Rnn,
    Gru,
    Lstm,
}

impl Cell {
    pub fn gates(self) -> usize {
        match self {
            Self::Rnn => 1,
            Self::Gru => 3,
            Self::Lstm => 4,
        }
    }

    /// State tensors per step: the hidden state, and the cell state of an LSTM.
    pub fn states(self) -> usize {
        if self == Self::Lstm { 2 } else { 1 }
    }

    pub fn activations(self) -> usize {
        match self {
            Self::Rnn => 1,
            Self::Gru => 2,
            Self::Lstm => 3,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Activation {
    Tanh,
    Sigmoid,
    Relu,
    /// `clamp(0.2 x + 0.5, 0, 1)`, the ONNX defaults.
    HardSigmoid,
}

impl Activation {
    fn apply(self, v: f64) -> f64 {
        match self {
            Self::Tanh => libm::tanh(v),
            Self::Sigmoid => 1.0 / (1.0 + libm::exp(-v)),
            Self::Relu => v.max(0.0),
            Self::HardSigmoid => (0.2 * v + 0.5).clamp(0.0, 1.0),
        }
    }
}

/// ONNX `RNN`, `GRU` and `LSTM` over `[seq, batch, input]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Recurrent {
    pub cell: Cell,
    pub hidden: usize,
    /// One entry per direction, true for a pass from the last step to the first.
    pub reverse: Vec<bool>,
    /// [`Cell::activations`] entries per direction.
    pub activations: Vec<Activation>,
    /// Bound on the magnitude of every activation input.
    pub clip: Option<f32>,
    pub linear_before_reset: bool,
    pub input_forget: bool,
}

/// Tensors in the ONNX layout. `initial_h` and `initial_c` are `[directions, batch, hidden]`.
#[derive(Debug, Clone, Copy)]
pub struct RecurrentTensors<'a> {
    pub w: &'a [f32],
    pub r: &'a [f32],
    pub b: Option<&'a [f32]>,
    pub peephole: Option<&'a [f32]>,
    pub initial_h: Option<&'a [f32]>,
    pub initial_c: Option<&'a [f32]>,
}

impl Recurrent {
    /// All states of all steps as `[states, seq, directions, batch, hidden]`.
    pub fn run(
        &self,
        x: &[f32],
        shape: &[usize],
        t: &RecurrentTensors<'_>,
    ) -> Result<Vec<f32>, String> {
        let &[seq, batch, input] = shape else {
            return Err("recurrent ops need a rank-3 input".into());
        };
        not_empty(shape)?;
        let (h, g, dirs) = (self.hidden, self.cell.gates(), self.reverse.len());
        not_empty(&[h])?;
        // The sizes come from the plan, so their products can overflow.
        let fits = |v: &[f32], dims: &[usize]| product(dims) == Some(v.len());
        let sized = |v: Option<&[f32]>, dims: &[usize]| v.is_none_or(|v| fits(v, dims));
        if !fits(x, shape)
            || !fits(t.w, &[dirs, g, h, input])
            || !fits(t.r, &[dirs, g, h, h])
            || !sized(t.b, &[dirs, 2 * g, h])
            || !sized(t.peephole, &[dirs, 3, h])
            || !sized(t.initial_h, &[dirs, batch, h])
            || !sized(t.initial_c, &[dirs, batch, h])
            || self.activations.len() != dirs * self.cell.activations()
            || self.clip.is_some_and(|c| c.is_nan() || c <= 0.0)
        {
            return Err("recurrent op shapes do not match".into());
        }
        let mut out = zeros(&[self.cell.states(), seq, dirs, batch, h])?;
        let state = dirs * batch * h;
        for d in 0..dirs {
            let start = |v: Option<&[f32]>, b: usize| -> Vec<f64> {
                let at = (d * batch + b) * h;
                v.map_or_else(
                    || vec![0.0; h],
                    |v| v[at..at + h].iter().map(|&v| f64::from(v)).collect(),
                )
            };
            for b in 0..batch {
                let (mut hs, mut cs) = (start(t.initial_h, b), start(t.initial_c, b));
                for step in 0..seq {
                    let s = if self.reverse[d] {
                        seq - 1 - step
                    } else {
                        step
                    };
                    let xt = &x[(s * batch + b) * input..][..input];
                    self.step(d, xt, t, &mut hs, &mut cs);
                    let at = ((s * dirs + d) * batch + b) * h;
                    for (k, v) in [&hs, &cs][..self.cell.states()].iter().enumerate() {
                        for (o, &v) in out[k * seq * state + at..][..h].iter_mut().zip(*v) {
                            *o = v as f32;
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    fn step(
        &self,
        d: usize,
        x: &[f32],
        t: &RecurrentTensors<'_>,
        hs: &mut Vec<f64>,
        cs: &mut [f64],
    ) {
        let (h, g, input) = (self.hidden, self.cell.gates(), x.len());
        let bias = |gate: usize, j: usize| {
            t.b.map_or(0.0, |b| f64::from(b[(d * 2 * g + gate) * h + j]))
        };
        let from_x = |gate: usize, j: usize| {
            let row = &t.w[((d * g + gate) * h + j) * input..][..input];
            let sum: f64 = row
                .iter()
                .zip(x)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            sum + bias(gate, j)
        };
        let from_h = |gate: usize, j: usize, state: &[f64]| {
            let row = &t.r[((d * g + gate) * h + j) * h..][..h];
            let sum: f64 = row.iter().zip(state).map(|(&a, &b)| f64::from(a) * b).sum();
            sum + bias(g + gate, j)
        };
        let n = self.cell.activations();
        let act = |k: usize, v: f64| {
            let v = self
                .clip
                .map_or(v, |c| v.clamp(-f64::from(c), f64::from(c)));
            self.activations[d * n + k].apply(v)
        };
        let gate = |k: usize, gate: usize, hs: &[f64]| -> Vec<f64> {
            (0..h)
                .map(|j| act(k, from_x(gate, j) + from_h(gate, j, hs)))
                .collect()
        };
        match self.cell {
            Cell::Rnn => *hs = gate(0, 0, hs),
            Cell::Gru => {
                let (z, r) = (gate(0, 0, hs), gate(0, 1, hs));
                let reset: Vec<f64> = hs.iter().zip(&r).map(|(a, b)| a * b).collect();
                *hs = (0..h)
                    .map(|j| {
                        let recurrent = if self.linear_before_reset {
                            r[j] * from_h(2, j, hs)
                        } else {
                            from_h(2, j, &reset)
                        };
                        let new = act(1, from_x(2, j) + recurrent);
                        (1.0 - z[j]) * new + z[j] * hs[j]
                    })
                    .collect();
            }
            Cell::Lstm => {
                // ONNX orders the gates input, output, forget, cell, and the peepholes i, o, f.
                let peep = |k: usize, j: usize, c: f64| {
                    t.peephole
                        .map_or(0.0, |p| f64::from(p[(d * 3 + k) * h + j]) * c)
                };
                let sums = |k: usize, j: usize| from_x(k, j) + from_h(k, j, hs);
                let next: Vec<f64> = (0..h)
                    .map(|j| {
                        let i = act(0, sums(0, j) + peep(0, j, cs[j]));
                        let f = if self.input_forget {
                            1.0 - i
                        } else {
                            act(0, sums(2, j) + peep(2, j, cs[j]))
                        };
                        f * cs[j] + i * act(1, sums(3, j))
                    })
                    .collect();
                let out: Vec<f64> = (0..h)
                    .map(|j| act(0, sums(1, j) + peep(1, j, next[j])))
                    .collect();
                cs.copy_from_slice(&next);
                *hs = out
                    .iter()
                    .zip(&next)
                    .map(|(o, &c)| o * self.activations[d * n + 2].apply(c))
                    .collect();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sizes from a damaged plan give an error, not an overflow or a huge allocation.
    #[test]
    fn sizes_from_a_damaged_plan_are_refused() {
        let lstm = |hidden| Recurrent {
            cell: Cell::Lstm,
            hidden,
            reverse: vec![false],
            activations: vec![Activation::Sigmoid, Activation::Tanh, Activation::Tanh],
            clip: None,
            linear_before_reset: false,
            input_forget: false,
        };
        let empty = RecurrentTensors {
            w: &[],
            r: &[],
            b: None,
            peephole: None,
            initial_h: None,
            initial_c: None,
        };
        for bits in [32, 61, 62, 63] {
            let run = lstm(1 << bits).run(&[0.0; 6], &[2, 1, 3], &empty);
            assert!(run.is_err(), "hidden 2^{bits}");
        }

        let conv = |stride: usize, dilation: usize| ConvTranspose {
            oc: 1,
            kernel: [2, 2],
            strides: [stride, stride],
            pads: [0, 0],
            dilations: [dilation, dilation],
            groups: 1,
        };
        let run = |c: ConvTranspose, out| c.run(&[1.0; 4], &[1, 1, 2, 2], &[1.0; 4], None, out, 2);
        assert_eq!(run(conv(2, 1), [4, 4]).unwrap(), [1.0; 16]);
        assert!(run(conv(1 << 20, 1), [1 << 20, 1 << 20]).is_err());
        assert!(run(conv(1, 1 << 40), [1 << 40, 1]).is_err());
        assert!(run(conv(usize::MAX, 1), [1 << 40, 1]).is_err());
        assert!(run(conv(1, 1), [1 << 32, 1 << 32]).is_err());

        // Next to an empty axis every other size is consistent, however large.
        let huge = 1 << 40;
        let none = ConvTranspose {
            oc: 4,
            kernel: [0, 0],
            groups: 2,
            ..conv(1, 1)
        };
        let run = none.run(&[], &[1, huge, 0, 0], &[], None, [2, 2], 2);
        assert!(run.is_err());
        for shape in [[huge, 1, 0], [1, huge, 0]] {
            assert!(lstm(0).run(&[], &shape, &empty).is_err());
        }
        assert!(resample(&[], &[0, 3, 5, huge], 2, 1, &[0.0], &[1.0]).is_err());

        // Products that wrap to the length of the input, and an output far larger than the input.
        for shape in [[4, 1, 5, 1 << 62], [1 << 32, 1, 5, 1 << 32]] {
            assert!(resample(&[], &shape, 2, 1, &[0.0], &[1.0]).is_err());
        }
        let shape = [(1 << 62) + 1, 2, 4];
        assert!(resample(&[0.0; 8], &shape, 1, 1, &[1.0], &[1.0]).is_err());
        let (x, table) = (vec![0.0; 1 << 20], vec![0.0; 1 << 18]);
        assert!(resample(&x, &[1 << 20, 1], 1, 1, &table, &table).is_err());
    }
}
