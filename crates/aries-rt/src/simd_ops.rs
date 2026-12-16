// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! High-throughput host-side SIMD neural-network kernels for Mobilint ARIES hybrid / LLM / VLM /
//! ASR execution, with runtime AVX-512F / AVX2+FMA (x86-64), NEON (aarch64), and exact scalar
//! reference paths:
//!
//! - `dot_f32`, `axpy_f32`, `weighted_blend4_into`
//! - `rms_norm_into`, `rms_norm_add_into`, `layer_norm_into`
//! - `RopeCosSinTable`, `rope_inplace`, `rope_2d_inplace`, `mrope_inplace`
//! - `swiglu_into`, `geglu_into`, `softmax_inplace`
//! - `gqa_attention_decode_into` (zero-allocation grouped-query attention decode)
//! - `gdn_recurrent_step_into` (Gated DeltaNet linear-attention recurrent update)
//! - `fwht_blocks_inplace` (Fast Walsh-Hadamard Transform across power-of-2 blocks)

/// Exact scalar reference implementations used as fallbacks, parity tests, and benchmark baselines.
pub mod scalar {
    use std::f32::consts::PI;

    #[inline]
    pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let mut s = 0.0f32;
        for i in 0..n {
            s += a[i] * b[i];
        }
        s
    }

    #[inline]
    pub fn axpy_f32(dst: &mut [f32], x: &[f32], alpha: f32) {
        let n = dst.len().min(x.len());
        for i in 0..n {
            dst[i] += alpha * x[i];
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn weighted_blend4_into(
        dst: &mut [f32],
        p00: &[f32],
        p01: &[f32],
        p10: &[f32],
        p11: &[f32],
        w00: f32,
        w01: f32,
        w10: f32,
        w11: f32,
    ) {
        let n = dst
            .len()
            .min(p00.len())
            .min(p01.len())
            .min(p10.len())
            .min(p11.len());
        for i in 0..n {
            dst[i] = p00[i] * w00 + p01[i] * w01 + p10[i] * w10 + p11[i] * w11;
        }
    }

    pub fn rms_norm_into(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
        let n = x.len().min(weight.len()).min(out.len());
        if n == 0 {
            return;
        }
        let mut sq = 0.0f64;
        for &v in &x[..n] {
            let vf = f64::from(v);
            sq += vf * vf;
        }
        let inv = (1.0 / (sq / (n as f64) + f64::from(eps)).sqrt()) as f32;
        for i in 0..n {
            out[i] = x[i] * inv * weight[i];
        }
    }

    pub fn rms_norm_add_into(
        x: &[f32],
        residual: &mut [f32],
        weight: &[f32],
        eps: f32,
        out: &mut [f32],
    ) {
        let n = x.len().min(residual.len()).min(weight.len()).min(out.len());
        if n == 0 {
            return;
        }
        let mut sq = 0.0f64;
        for i in 0..n {
            let v = residual[i] + x[i];
            residual[i] = v;
            let vf = f64::from(v);
            sq += vf * vf;
        }
        let inv = (1.0 / (sq / (n as f64) + f64::from(eps)).sqrt()) as f32;
        for i in 0..n {
            out[i] = residual[i] * inv * weight[i];
        }
    }

    pub fn layer_norm_into(
        x: &[f32],
        weight: &[f32],
        bias: Option<&[f32]>,
        eps: f32,
        out: &mut [f32],
    ) {
        let mut n = x.len().min(weight.len()).min(out.len());
        if let Some(b) = bias {
            n = n.min(b.len());
        }
        if n == 0 {
            return;
        }
        let mut sum = 0.0f64;
        for &v in &x[..n] {
            sum += f64::from(v);
        }
        let mean_f64 = sum / (n as f64);
        let mut var = 0.0f64;
        for &v in &x[..n] {
            let d = f64::from(v) - mean_f64;
            var += d * d;
        }
        let mean = mean_f64 as f32;
        let inv = (1.0 / (var / (n as f64) + f64::from(eps)).sqrt()) as f32;
        if let Some(b) = bias {
            for i in 0..n {
                out[i] = (x[i] - mean) * inv * weight[i] + b[i];
            }
        } else {
            for i in 0..n {
                out[i] = (x[i] - mean) * inv * weight[i];
            }
        }
    }

    pub fn rope_apply_head_inplace(head: &mut [f32], cos: &[f32], sin: &[f32]) {
        let half = (head.len() / 2).min(cos.len()).min(sin.len());
        for i in 0..half {
            let x1 = head[i];
            let x2 = head[i + half];
            let c = cos[i];
            let s = sin[i];
            head[i] = x1 * c - x2 * s;
            head[i + half] = x2 * c + x1 * s;
        }
    }

    pub fn swiglu_into(gate: &[f32], up: &[f32], out: &mut [f32]) {
        let n = gate.len().min(up.len()).min(out.len());
        for i in 0..n {
            let g = gate[i];
            let sig = 1.0 / (1.0 + (-g).exp());
            out[i] = g * sig * up[i];
        }
    }

    pub fn geglu_into(gate: &[f32], up: &[f32], out: &mut [f32]) {
        let n = gate.len().min(up.len()).min(out.len());
        let c = (2.0f32 / PI).sqrt();
        for i in 0..n {
            let g = gate[i];
            let inner = c * (g + 0.044_715 * g * g * g);
            let gelu = 0.5 * g * (1.0 + inner.tanh());
            out[i] = gelu * up[i];
        }
    }

    pub fn softmax_inplace(x: &mut [f32]) {
        if x.is_empty() {
            return;
        }
        let max_v = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for v in x.iter_mut() {
            let e = (*v - max_v).exp();
            *v = e;
            sum += e;
        }
        if sum > 0.0 {
            let inv = 1.0 / sum;
            for v in x.iter_mut() {
                *v *= inv;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_attention_decode_into(
        q: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        num_q_heads: usize,
        num_kv_heads: usize,
        kv_stride: usize,
        seq_len: usize,
        head_dim: usize,
        scale: f32,
        softcap: Option<f32>,
        out: &mut [f32],
        scores_scratch: &mut Vec<f32>,
    ) {
        if num_q_heads == 0
            || num_kv_heads == 0
            || seq_len == 0
            || head_dim == 0
            || seq_len > kv_stride
        {
            return;
        }
        let Some(q_need) = num_q_heads.checked_mul(head_dim) else {
            return;
        };
        let Some(kv_need) = num_kv_heads
            .checked_mul(kv_stride)
            .and_then(|v| v.checked_mul(head_dim))
        else {
            return;
        };
        if q.len() < q_need
            || out.len() < q_need
            || k_cache.len() < kv_need
            || v_cache.len() < kv_need
        {
            return;
        }
        let group = (num_q_heads / num_kv_heads).max(1);
        scores_scratch.resize(seq_len, 0.0);
        for qh in 0..num_q_heads {
            let kvh = (qh / group).min(num_kv_heads - 1);
            let q_slice = &q[qh * head_dim..(qh + 1) * head_dim];
            let kv_head_base = kvh * kv_stride * head_dim;
            for (t, score) in scores_scratch.iter_mut().enumerate().take(seq_len) {
                let k_off = kv_head_base + t * head_dim;
                let mut s = dot_f32(q_slice, &k_cache[k_off..k_off + head_dim]) * scale;
                if let Some(cap) = softcap {
                    s = cap * (s / cap).tanh();
                }
                *score = s;
            }
            softmax_inplace(&mut scores_scratch[..seq_len]);
            let o_slice = &mut out[qh * head_dim..(qh + 1) * head_dim];
            o_slice.fill(0.0);
            for (t, &w) in scores_scratch.iter().enumerate().take(seq_len) {
                let v_off = kv_head_base + t * head_dim;
                axpy_f32(o_slice, &v_cache[v_off..v_off + head_dim], w);
            }
        }
    }

    /// Scalar reference Gated DeltaNet recurrent step for one head (`state` is `[head_dim, head_dim]`,
    /// row-major `[v_idx, k_idx]` so `proj[j] = dot(state[j, :], k)`).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_recurrent_step_into(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        state: &mut [f32],
        alpha: f32,
        beta: f32,
        head_dim: usize,
        eps: f32,
        out: &mut [f32],
    ) {
        let Some(state_need) = head_dim.checked_mul(head_dim) else {
            return;
        };
        if head_dim == 0
            || q.len() < head_dim
            || k.len() < head_dim
            || v.len() < head_dim
            || out.len() < head_dim
            || state.len() < state_need
        {
            return;
        }
        let q_hd = &q[..head_dim];
        let k_hd = &k[..head_dim];
        let q_inv = 1.0 / (dot_f32(q_hd, q_hd) + eps).sqrt();
        let k_inv = 1.0 / (dot_f32(k_hd, k_hd) + eps).sqrt();
        let mut qn = [0.0f32; 256];
        let mut kn = [0.0f32; 256];
        let mut q_vec;
        let mut k_vec;
        let (q_norm, k_norm): (&[f32], &[f32]) = if head_dim <= 256 {
            for i in 0..head_dim {
                qn[i] = q[i] * q_inv;
                kn[i] = k[i] * k_inv;
            }
            (&qn[..head_dim], &kn[..head_dim])
        } else {
            q_vec = vec![0.0f32; head_dim];
            k_vec = vec![0.0f32; head_dim];
            for i in 0..head_dim {
                q_vec[i] = q[i] * q_inv;
                k_vec[i] = k[i] * k_inv;
            }
            (&q_vec, &k_vec)
        };

        for j in 0..head_dim {
            let row = &mut state[j * head_dim..(j + 1) * head_dim];
            for s in row.iter_mut() {
                *s *= alpha;
            }
            let proj = dot_f32(row, k_norm);
            let delta = beta * (v[j] - proj);
            axpy_f32(row, k_norm, delta);
            out[j] = dot_f32(row, q_norm);
        }
    }

    pub fn fwht_blocks_inplace(x: &mut [f32], block_size: usize) {
        if block_size < 2 || !block_size.is_power_of_two() || x.len() < block_size {
            return;
        }
        let inv_sqrt = 1.0 / (block_size as f32).sqrt();
        for blk in x.chunks_exact_mut(block_size) {
            let mut h = 1usize;
            while h < block_size {
                let step = h * 2;
                let mut i = 0usize;
                while i < block_size {
                    for j in i..i + h {
                        let a = blk[j];
                        let b = blk[j + h];
                        blk[j] = a + b;
                        blk[j + h] = a - b;
                    }
                    i += step;
                }
                h = step;
            }
            for v in blk.iter_mut() {
                *v *= inv_sqrt;
            }
        }
    }
}

// ============================================================================
// Architecture-Specific SIMD Kernels: aarch64 NEON
// ============================================================================

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
mod neon {
    use std::arch::aarch64::*;
    use std::f32::consts::PI;

    /// Fast vectorized `exp(x)` on NEON via range reduction `x = n * ln(2) + r` (`|r| <= ln(2)/2`)
    /// and a degree-5 Cephes minimax polynomial (< 2e-7 relative error across `[-87.3, 88.3]`).
    /// Underflows cleanly to `0.0` for `x < -87.33655` and falls back to exact IEEE scalar on any
    /// `NaN` or overflow (`x > 88.37626`) lane.
    #[inline(always)]
    unsafe fn vexpq_f32(x: float32x4_t) -> float32x4_t {
        // SAFETY: NEON is mandatory on aarch64.
        unsafe {
            let max_hi = vdupq_n_f32(88.376_26);
            let min_lo = vdupq_n_f32(-87.336_55);
            // `vcgeq_f32(max_hi, x)` is false for NaN and for `x > max_hi` (+Inf/overflow).
            let ok = vcgeq_f32(max_hi, x);
            if vmaxvq_u32(vmvnq_u32(ok)) != 0 {
                let mut lanes = [0.0f32; 4];
                vst1q_f32(lanes.as_mut_ptr(), x);
                for v in &mut lanes {
                    *v = v.exp();
                }
                return vld1q_f32(lanes.as_ptr());
            }
            let underflow = vcltq_f32(x, min_lo);
            let xc = vmaxq_f32(x, min_lo);
            let log2e = vdupq_n_f32(std::f32::consts::LOG2_E);
            let ln2_hi = vdupq_n_f32(0.693_359_4);
            let ln2_lo = vdupq_n_f32(-2.121_944_4e-4);

            let n_f = vrndnq_f32(vmulq_f32(xc, log2e));
            let r = vfmsq_f32(vfmsq_f32(xc, n_f, ln2_hi), n_f, ln2_lo);

            // Horner evaluation of exp(r) - 1 - r: c5*r^5 + c4*r^4 + c3*r^3 + c2*r^2 + r + 1
            let mut p = vdupq_n_f32(1.987_569_1e-4);
            p = vfmaq_f32(vdupq_n_f32(1.398_199_9e-3), p, r);
            p = vfmaq_f32(vdupq_n_f32(8.333_452e-3), p, r);
            p = vfmaq_f32(vdupq_n_f32(4.166_579_6e-2), p, r);
            p = vfmaq_f32(vdupq_n_f32(1.666_666_6e-1), p, r);
            p = vfmaq_f32(vdupq_n_f32(0.5), p, r);
            let r2 = vmulq_f32(r, r);
            let poly = vfmaq_f32(vaddq_f32(r, vdupq_n_f32(1.0)), p, r2);

            let ni = vcvtq_s32_f32(n_f);
            let pow2n = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(ni, vdupq_n_s32(127))));
            let res = vmulq_f32(poly, pow2n);
            vbslq_f32(underflow, vdupq_n_f32(0.0), res)
        }
    }

    /// Vectorized `tanh(x)` using an odd degree-9 Taylor polynomial for `|x| <= 0.5` (avoiding
    /// cancellation near zero) and `(exp(2x) - 1) / (exp(2x) + 1)` for `|x| > 0.5`, with exact
    /// scalar fallback on any `NaN` lane (`< 1e-6` max error across all finite inputs).
    #[inline(always)]
    unsafe fn vtanhq_f32(x: float32x4_t) -> float32x4_t {
        // SAFETY: NEON is mandatory on aarch64.
        unsafe {
            if vmaxvq_u32(vmvnq_u32(vceqq_f32(x, x))) != 0 {
                let mut lanes = [0.0f32; 4];
                vst1q_f32(lanes.as_mut_ptr(), x);
                for v in &mut lanes {
                    *v = v.tanh();
                }
                return vld1q_f32(lanes.as_ptr());
            }
            let ax = vabsq_f32(x);
            let is_small = vcleq_f32(ax, vdupq_n_f32(0.35));
            let x2 = vmulq_f32(x, x);
            let mut poly = vdupq_n_f32(-1382.0 / 155_925.0);
            poly = vfmaq_f32(vdupq_n_f32(62.0 / 2835.0), poly, x2);
            poly = vfmaq_f32(vdupq_n_f32(-17.0 / 315.0), poly, x2);
            poly = vfmaq_f32(vdupq_n_f32(2.0 / 15.0), poly, x2);
            poly = vfmaq_f32(vdupq_n_f32(-1.0 / 3.0), poly, x2);
            let small_res = vfmaq_f32(x, vmulq_f32(x, x2), poly);

            let xc = vmaxq_f32(vminq_f32(x, vdupq_n_f32(9.0)), vdupq_n_f32(-9.0));
            let e2 = vexpq_f32(vmulq_f32(xc, vdupq_n_f32(2.0)));
            let one = vdupq_n_f32(1.0);
            let large_res = vdivq_f32(vsubq_f32(e2, one), vaddq_f32(e2, one));
            vbslq_f32(is_small, small_res, large_res)
        }
    }

    #[inline(always)]
    unsafe fn sum_sq_f64(x: &[f32]) -> f64 {
        let n = x.len();
        let px = x.as_ptr();
        // SAFETY: NEON is mandatory on aarch64; loads bounded by `n`.
        unsafe {
            let mut s0 = vdupq_n_f64(0.0);
            let mut s1 = vdupq_n_f64(0.0);
            let mut i = 0usize;
            while i + 4 <= n {
                let v = vld1q_f32(px.add(i));
                let lo = vcvt_f64_f32(vget_low_f32(v));
                let hi = vcvt_high_f64_f32(v);
                s0 = vfmaq_f64(s0, lo, lo);
                s1 = vfmaq_f64(s1, hi, hi);
                i += 4;
            }
            let mut sq = vaddvq_f64(vaddq_f64(s0, s1));
            while i < n {
                let vf = f64::from(*px.add(i));
                sq += vf * vf;
                i += 1;
            }
            sq
        }
    }

    pub unsafe fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        // SAFETY: NEON is mandatory on aarch64; all loads bounded by `n`.
        unsafe {
            let mut s0 = vdupq_n_f32(0.0);
            let mut s1 = vdupq_n_f32(0.0);
            let mut s2 = vdupq_n_f32(0.0);
            let mut s3 = vdupq_n_f32(0.0);
            let mut i = 0usize;
            while i + 16 <= n {
                s0 = vfmaq_f32(s0, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
                s1 = vfmaq_f32(s1, vld1q_f32(pa.add(i + 4)), vld1q_f32(pb.add(i + 4)));
                s2 = vfmaq_f32(s2, vld1q_f32(pa.add(i + 8)), vld1q_f32(pb.add(i + 8)));
                s3 = vfmaq_f32(s3, vld1q_f32(pa.add(i + 12)), vld1q_f32(pb.add(i + 12)));
                i += 16;
            }
            let mut s = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
            while i + 4 <= n {
                s = vfmaq_f32(s, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
                i += 4;
            }
            let mut acc = vaddvq_f32(s);
            while i < n {
                acc += *pa.add(i) * *pb.add(i);
                i += 1;
            }
            acc
        }
    }

    pub unsafe fn axpy_f32(dst: &mut [f32], x: &[f32], alpha: f32) {
        let n = dst.len().min(x.len());
        let pd = dst.as_mut_ptr();
        let px = x.as_ptr();
        // SAFETY: NEON is mandatory on aarch64; all accesses bounded by `n`.
        unsafe {
            let va = vdupq_n_f32(alpha);
            let mut i = 0usize;
            while i + 16 <= n {
                let d0 = vfmaq_f32(vld1q_f32(pd.add(i)), vld1q_f32(px.add(i)), va);
                let d1 = vfmaq_f32(vld1q_f32(pd.add(i + 4)), vld1q_f32(px.add(i + 4)), va);
                let d2 = vfmaq_f32(vld1q_f32(pd.add(i + 8)), vld1q_f32(px.add(i + 8)), va);
                let d3 = vfmaq_f32(vld1q_f32(pd.add(i + 12)), vld1q_f32(px.add(i + 12)), va);
                vst1q_f32(pd.add(i), d0);
                vst1q_f32(pd.add(i + 4), d1);
                vst1q_f32(pd.add(i + 8), d2);
                vst1q_f32(pd.add(i + 12), d3);
                i += 16;
            }
            while i + 4 <= n {
                let d0 = vfmaq_f32(vld1q_f32(pd.add(i)), vld1q_f32(px.add(i)), va);
                vst1q_f32(pd.add(i), d0);
                i += 4;
            }
            while i < n {
                *pd.add(i) += alpha * *px.add(i);
                i += 1;
            }
        }
    }

    pub unsafe fn scale_inplace(dst: &mut [f32], factor: f32) {
        let n = dst.len();
        let pd = dst.as_mut_ptr();
        // SAFETY: NEON is mandatory on aarch64; all accesses bounded by `n`.
        unsafe {
            let vf = vdupq_n_f32(factor);
            let mut i = 0usize;
            while i + 16 <= n {
                vst1q_f32(pd.add(i), vmulq_f32(vld1q_f32(pd.add(i)), vf));
                vst1q_f32(pd.add(i + 4), vmulq_f32(vld1q_f32(pd.add(i + 4)), vf));
                vst1q_f32(pd.add(i + 8), vmulq_f32(vld1q_f32(pd.add(i + 8)), vf));
                vst1q_f32(pd.add(i + 12), vmulq_f32(vld1q_f32(pd.add(i + 12)), vf));
                i += 16;
            }
            while i + 4 <= n {
                vst1q_f32(pd.add(i), vmulq_f32(vld1q_f32(pd.add(i)), vf));
                i += 4;
            }
            while i < n {
                *pd.add(i) *= factor;
                i += 1;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn weighted_blend4_into(
        dst: &mut [f32],
        p00: &[f32],
        p01: &[f32],
        p10: &[f32],
        p11: &[f32],
        w00: f32,
        w01: f32,
        w10: f32,
        w11: f32,
    ) {
        let n = dst
            .len()
            .min(p00.len())
            .min(p01.len())
            .min(p10.len())
            .min(p11.len());
        let pd = dst.as_mut_ptr();
        let a = p00.as_ptr();
        let b = p01.as_ptr();
        let c = p10.as_ptr();
        let d = p11.as_ptr();
        // SAFETY: NEON is mandatory on aarch64; accesses bounded by `n`.
        unsafe {
            let vw00 = vdupq_n_f32(w00);
            let vw01 = vdupq_n_f32(w01);
            let vw10 = vdupq_n_f32(w10);
            let vw11 = vdupq_n_f32(w11);
            let mut i = 0usize;
            while i + 8 <= n {
                // Separate mul+add matches scalar IEEE-754 rounding bit-identically (no FMA drift).
                let r0 = vaddq_f32(
                    vaddq_f32(
                        vaddq_f32(
                            vmulq_f32(vld1q_f32(a.add(i)), vw00),
                            vmulq_f32(vld1q_f32(b.add(i)), vw01),
                        ),
                        vmulq_f32(vld1q_f32(c.add(i)), vw10),
                    ),
                    vmulq_f32(vld1q_f32(d.add(i)), vw11),
                );
                let r1 = vaddq_f32(
                    vaddq_f32(
                        vaddq_f32(
                            vmulq_f32(vld1q_f32(a.add(i + 4)), vw00),
                            vmulq_f32(vld1q_f32(b.add(i + 4)), vw01),
                        ),
                        vmulq_f32(vld1q_f32(c.add(i + 4)), vw10),
                    ),
                    vmulq_f32(vld1q_f32(d.add(i + 4)), vw11),
                );
                vst1q_f32(pd.add(i), r0);
                vst1q_f32(pd.add(i + 4), r1);
                i += 8;
            }
            while i < n {
                *pd.add(i) = *a.add(i) * w00 + *b.add(i) * w01 + *c.add(i) * w10 + *d.add(i) * w11;
                i += 1;
            }
        }
    }

    pub unsafe fn rms_norm_into(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
        let n = x.len().min(weight.len()).min(out.len());
        if n == 0 {
            return;
        }
        // SAFETY: NEON is mandatory on aarch64; accesses bounded by `n`.
        unsafe {
            let sq = sum_sq_f64(&x[..n]);
            let inv = (1.0 / (sq / (n as f64) + f64::from(eps)).sqrt()) as f32;
            let vinv = vdupq_n_f32(inv);
            let px = x.as_ptr();
            let pw = weight.as_ptr();
            let po = out.as_mut_ptr();
            let mut i = 0usize;
            while i + 16 <= n {
                let y0 = vmulq_f32(vmulq_f32(vld1q_f32(px.add(i)), vinv), vld1q_f32(pw.add(i)));
                let y1 = vmulq_f32(
                    vmulq_f32(vld1q_f32(px.add(i + 4)), vinv),
                    vld1q_f32(pw.add(i + 4)),
                );
                let y2 = vmulq_f32(
                    vmulq_f32(vld1q_f32(px.add(i + 8)), vinv),
                    vld1q_f32(pw.add(i + 8)),
                );
                let y3 = vmulq_f32(
                    vmulq_f32(vld1q_f32(px.add(i + 12)), vinv),
                    vld1q_f32(pw.add(i + 12)),
                );
                vst1q_f32(po.add(i), y0);
                vst1q_f32(po.add(i + 4), y1);
                vst1q_f32(po.add(i + 8), y2);
                vst1q_f32(po.add(i + 12), y3);
                i += 16;
            }
            while i + 4 <= n {
                let y = vmulq_f32(vmulq_f32(vld1q_f32(px.add(i)), vinv), vld1q_f32(pw.add(i)));
                vst1q_f32(po.add(i), y);
                i += 4;
            }
            while i < n {
                *po.add(i) = *px.add(i) * inv * *pw.add(i);
                i += 1;
            }
        }
    }

    pub unsafe fn rms_norm_add_into(
        x: &[f32],
        residual: &mut [f32],
        weight: &[f32],
        eps: f32,
        out: &mut [f32],
    ) {
        let n = x.len().min(residual.len()).min(weight.len()).min(out.len());
        if n == 0 {
            return;
        }
        let px = x.as_ptr();
        let pr = residual.as_mut_ptr();
        let pw = weight.as_ptr();
        let po = out.as_mut_ptr();
        // SAFETY: NEON is mandatory on aarch64; accesses bounded by `n`.
        unsafe {
            let mut s0 = vdupq_n_f64(0.0);
            let mut s1 = vdupq_n_f64(0.0);
            let mut i = 0usize;
            while i + 8 <= n {
                let v0 = vaddq_f32(vld1q_f32(pr.add(i)), vld1q_f32(px.add(i)));
                let v1 = vaddq_f32(vld1q_f32(pr.add(i + 4)), vld1q_f32(px.add(i + 4)));
                vst1q_f32(pr.add(i), v0);
                vst1q_f32(pr.add(i + 4), v1);
                let lo0 = vcvt_f64_f32(vget_low_f32(v0));
                let hi0 = vcvt_high_f64_f32(v0);
                let lo1 = vcvt_f64_f32(vget_low_f32(v1));
                let hi1 = vcvt_high_f64_f32(v1);
                s0 = vfmaq_f64(vfmaq_f64(s0, lo0, lo0), hi0, hi0);
                s1 = vfmaq_f64(vfmaq_f64(s1, lo1, lo1), hi1, hi1);
                i += 8;
            }
            let mut sq = vaddvq_f64(vaddq_f64(s0, s1));
            while i < n {
                let v = *pr.add(i) + *px.add(i);
                *pr.add(i) = v;
                let vf = f64::from(v);
                sq += vf * vf;
                i += 1;
            }
            let inv = (1.0 / (sq / (n as f64) + f64::from(eps)).sqrt()) as f32;
            let vinv = vdupq_n_f32(inv);
            let mut j = 0usize;
            while j + 8 <= n {
                vst1q_f32(
                    po.add(j),
                    vmulq_f32(vmulq_f32(vld1q_f32(pr.add(j)), vinv), vld1q_f32(pw.add(j))),
                );
                vst1q_f32(
                    po.add(j + 4),
                    vmulq_f32(
                        vmulq_f32(vld1q_f32(pr.add(j + 4)), vinv),
                        vld1q_f32(pw.add(j + 4)),
                    ),
                );
                j += 8;
            }
            while j < n {
                *po.add(j) = *pr.add(j) * inv * *pw.add(j);
                j += 1;
            }
        }
    }

    pub unsafe fn layer_norm_into(
        x: &[f32],
        weight: &[f32],
        bias: Option<&[f32]>,
        eps: f32,
        out: &mut [f32],
    ) {
        let mut n = x.len().min(weight.len()).min(out.len());
        if let Some(b) = bias {
            n = n.min(b.len());
        }
        if n == 0 {
            return;
        }
        let px = x.as_ptr();
        let pw = weight.as_ptr();
        let po = out.as_mut_ptr();
        // SAFETY: NEON is mandatory on aarch64; all accesses (including optional `bias`) bounded by `n`.
        unsafe {
            let mut sum0 = vdupq_n_f64(0.0);
            let mut sum1 = vdupq_n_f64(0.0);
            let mut i = 0usize;
            while i + 8 <= n {
                let a = vld1q_f32(px.add(i));
                let b = vld1q_f32(px.add(i + 4));
                sum0 = vaddq_f64(
                    sum0,
                    vaddq_f64(vcvt_f64_f32(vget_low_f32(a)), vcvt_high_f64_f32(a)),
                );
                sum1 = vaddq_f64(
                    sum1,
                    vaddq_f64(vcvt_f64_f32(vget_low_f32(b)), vcvt_high_f64_f32(b)),
                );
                i += 8;
            }
            let mut sum = vaddvq_f64(vaddq_f64(sum0, sum1));
            while i < n {
                sum += f64::from(*px.add(i));
                i += 1;
            }
            let mean_f64 = sum / (n as f64);
            let vmean_f64 = vdupq_n_f64(mean_f64);

            let mut v0 = vdupq_n_f64(0.0);
            let mut v1 = vdupq_n_f64(0.0);
            let mut j = 0usize;
            while j + 8 <= n {
                let a = vld1q_f32(px.add(j));
                let b = vld1q_f32(px.add(j + 4));
                let da0 = vsubq_f64(vcvt_f64_f32(vget_low_f32(a)), vmean_f64);
                let da1 = vsubq_f64(vcvt_high_f64_f32(a), vmean_f64);
                let db0 = vsubq_f64(vcvt_f64_f32(vget_low_f32(b)), vmean_f64);
                let db1 = vsubq_f64(vcvt_high_f64_f32(b), vmean_f64);
                v0 = vfmaq_f64(vfmaq_f64(v0, da0, da0), da1, da1);
                v1 = vfmaq_f64(vfmaq_f64(v1, db0, db0), db1, db1);
                j += 8;
            }
            let mut var = vaddvq_f64(vaddq_f64(v0, v1));
            while j < n {
                let d = f64::from(*px.add(j)) - mean_f64;
                var += d * d;
                j += 1;
            }
            let mean = mean_f64 as f32;
            let vmean = vdupq_n_f32(mean);
            let inv = (1.0 / (var / (n as f64) + f64::from(eps)).sqrt()) as f32;
            let vinv = vdupq_n_f32(inv);

            let mut k = 0usize;
            if let Some(b) = bias {
                let pb = b.as_ptr();
                while k + 8 <= n {
                    let y0 = vaddq_f32(
                        vmulq_f32(
                            vmulq_f32(vsubq_f32(vld1q_f32(px.add(k)), vmean), vinv),
                            vld1q_f32(pw.add(k)),
                        ),
                        vld1q_f32(pb.add(k)),
                    );
                    let y1 = vaddq_f32(
                        vmulq_f32(
                            vmulq_f32(vsubq_f32(vld1q_f32(px.add(k + 4)), vmean), vinv),
                            vld1q_f32(pw.add(k + 4)),
                        ),
                        vld1q_f32(pb.add(k + 4)),
                    );
                    vst1q_f32(po.add(k), y0);
                    vst1q_f32(po.add(k + 4), y1);
                    k += 8;
                }
                while k < n {
                    *po.add(k) = (*px.add(k) - mean) * inv * *pw.add(k) + *pb.add(k);
                    k += 1;
                }
            } else {
                while k + 8 <= n {
                    let y0 = vmulq_f32(
                        vmulq_f32(vsubq_f32(vld1q_f32(px.add(k)), vmean), vinv),
                        vld1q_f32(pw.add(k)),
                    );
                    let y1 = vmulq_f32(
                        vmulq_f32(vsubq_f32(vld1q_f32(px.add(k + 4)), vmean), vinv),
                        vld1q_f32(pw.add(k + 4)),
                    );
                    vst1q_f32(po.add(k), y0);
                    vst1q_f32(po.add(k + 4), y1);
                    k += 8;
                }
                while k < n {
                    *po.add(k) = (*px.add(k) - mean) * inv * *pw.add(k);
                    k += 1;
                }
            }
        }
    }

    #[inline]
    pub unsafe fn rope_apply_head_inplace(head: &mut [f32], cos: &[f32], sin: &[f32]) {
        let half = (head.len() / 2).min(cos.len()).min(sin.len());
        let ptr = head.as_mut_ptr();
        let pc = cos.as_ptr();
        let ps = sin.as_ptr();
        // SAFETY: NEON is mandatory on aarch64; accesses bounded by `half`.
        unsafe {
            let mut i = 0usize;
            while i + 16 <= half {
                let a0 = vld1q_f32(ptr.add(i));
                let a1 = vld1q_f32(ptr.add(i + 4));
                let a2 = vld1q_f32(ptr.add(i + 8));
                let a3 = vld1q_f32(ptr.add(i + 12));
                let b0 = vld1q_f32(ptr.add(i + half));
                let b1 = vld1q_f32(ptr.add(i + half + 4));
                let b2 = vld1q_f32(ptr.add(i + half + 8));
                let b3 = vld1q_f32(ptr.add(i + half + 12));
                let c0 = vld1q_f32(pc.add(i));
                let c1 = vld1q_f32(pc.add(i + 4));
                let c2 = vld1q_f32(pc.add(i + 8));
                let c3 = vld1q_f32(pc.add(i + 12));
                let s0 = vld1q_f32(ps.add(i));
                let s1 = vld1q_f32(ps.add(i + 4));
                let s2 = vld1q_f32(ps.add(i + 8));
                let s3 = vld1q_f32(ps.add(i + 12));
                vst1q_f32(ptr.add(i), vsubq_f32(vmulq_f32(a0, c0), vmulq_f32(b0, s0)));
                vst1q_f32(
                    ptr.add(i + 4),
                    vsubq_f32(vmulq_f32(a1, c1), vmulq_f32(b1, s1)),
                );
                vst1q_f32(
                    ptr.add(i + 8),
                    vsubq_f32(vmulq_f32(a2, c2), vmulq_f32(b2, s2)),
                );
                vst1q_f32(
                    ptr.add(i + 12),
                    vsubq_f32(vmulq_f32(a3, c3), vmulq_f32(b3, s3)),
                );
                vst1q_f32(
                    ptr.add(i + half),
                    vaddq_f32(vmulq_f32(b0, c0), vmulq_f32(a0, s0)),
                );
                vst1q_f32(
                    ptr.add(i + half + 4),
                    vaddq_f32(vmulq_f32(b1, c1), vmulq_f32(a1, s1)),
                );
                vst1q_f32(
                    ptr.add(i + half + 8),
                    vaddq_f32(vmulq_f32(b2, c2), vmulq_f32(a2, s2)),
                );
                vst1q_f32(
                    ptr.add(i + half + 12),
                    vaddq_f32(vmulq_f32(b3, c3), vmulq_f32(a3, s3)),
                );
                i += 16;
            }
            while i + 4 <= half {
                let x1 = vld1q_f32(ptr.add(i));
                let x2 = vld1q_f32(ptr.add(i + half));
                let c = vld1q_f32(pc.add(i));
                let s = vld1q_f32(ps.add(i));
                let r1 = vsubq_f32(vmulq_f32(x1, c), vmulq_f32(x2, s));
                let r2 = vaddq_f32(vmulq_f32(x2, c), vmulq_f32(x1, s));
                vst1q_f32(ptr.add(i), r1);
                vst1q_f32(ptr.add(i + half), r2);
                i += 4;
            }
            while i < half {
                let x1 = *ptr.add(i);
                let x2 = *ptr.add(i + half);
                let c = *pc.add(i);
                let s = *ps.add(i);
                *ptr.add(i) = x1 * c - x2 * s;
                *ptr.add(i + half) = x2 * c + x1 * s;
                i += 1;
            }
        }
    }

    pub unsafe fn swiglu_into(gate: &[f32], up: &[f32], out: &mut [f32]) {
        let n = gate.len().min(up.len()).min(out.len());
        let pg = gate.as_ptr();
        let pu = up.as_ptr();
        let po = out.as_mut_ptr();
        // SAFETY: NEON is mandatory on aarch64; accesses bounded by `n`.
        unsafe {
            let one = vdupq_n_f32(1.0);
            let mut i = 0usize;
            while i + 8 <= n {
                let g0 = vld1q_f32(pg.add(i));
                let g1 = vld1q_f32(pg.add(i + 4));
                let u0 = vld1q_f32(pu.add(i));
                let u1 = vld1q_f32(pu.add(i + 4));
                let sig0 = vdivq_f32(g0, vaddq_f32(one, vexpq_f32(vnegq_f32(g0))));
                let sig1 = vdivq_f32(g1, vaddq_f32(one, vexpq_f32(vnegq_f32(g1))));
                vst1q_f32(po.add(i), vmulq_f32(sig0, u0));
                vst1q_f32(po.add(i + 4), vmulq_f32(sig1, u1));
                i += 8;
            }
            while i + 4 <= n {
                let g0 = vld1q_f32(pg.add(i));
                let u0 = vld1q_f32(pu.add(i));
                let sig0 = vdivq_f32(g0, vaddq_f32(one, vexpq_f32(vnegq_f32(g0))));
                vst1q_f32(po.add(i), vmulq_f32(sig0, u0));
                i += 4;
            }
            while i < n {
                let g = *pg.add(i);
                *po.add(i) = (g / (1.0 + (-g).exp())) * *pu.add(i);
                i += 1;
            }
        }
    }

    pub unsafe fn geglu_into(gate: &[f32], up: &[f32], out: &mut [f32]) {
        let n = gate.len().min(up.len()).min(out.len());
        let pg = gate.as_ptr();
        let pu = up.as_ptr();
        let po = out.as_mut_ptr();
        let c = (2.0f32 / PI).sqrt();
        // SAFETY: NEON is mandatory on aarch64; accesses bounded by `n`.
        unsafe {
            let vc = vdupq_n_f32(c);
            let vk = vdupq_n_f32(0.044_715);
            let vhalf = vdupq_n_f32(0.5);
            let vone = vdupq_n_f32(1.0);
            let mut i = 0usize;
            while i + 4 <= n {
                let g = vld1q_f32(pg.add(i));
                let u = vld1q_f32(pu.add(i));
                let g2 = vmulq_f32(g, g);
                let g3 = vmulq_f32(g2, g);
                let inner = vmulq_f32(vc, vfmaq_f32(g, vk, g3));
                let gelu = vmulq_f32(vmulq_f32(vhalf, g), vaddq_f32(vone, vtanhq_f32(inner)));
                vst1q_f32(po.add(i), vmulq_f32(gelu, u));
                i += 4;
            }
            while i < n {
                let g = *pg.add(i);
                let inner = c * (g + 0.044_715 * g * g * g);
                let gelu = 0.5 * g * (1.0 + inner.tanh());
                *po.add(i) = gelu * *pu.add(i);
                i += 1;
            }
        }
    }

    pub unsafe fn softmax_inplace(x: &mut [f32]) {
        let n = x.len();
        if n == 0 {
            return;
        }
        let ptr = x.as_mut_ptr();
        // SAFETY: NEON is mandatory on aarch64; accesses bounded by `n`.
        unsafe {
            let mut vm = vdupq_n_f32(f32::NEG_INFINITY);
            let mut vord = vdupq_n_u32(u32::MAX);
            let mut i = 0usize;
            while i + 4 <= n {
                let v = vld1q_f32(ptr.add(i));
                vord = vandq_u32(vord, vceqq_f32(v, v));
                vm = vmaxq_f32(vm, v);
                i += 4;
            }
            let mut has_nan = vmaxvq_u32(vmvnq_u32(vord)) != 0;
            let mut max_v = vmaxvq_f32(vm);
            while i < n {
                let v = *ptr.add(i);
                if v.is_nan() {
                    has_nan = true;
                }
                max_v = max_v.max(v);
                i += 1;
            }
            if has_nan || !max_v.is_finite() {
                super::scalar::softmax_inplace(x);
                return;
            }

            let vmax = vdupq_n_f32(max_v);
            let mut vsum = vdupq_n_f32(0.0);
            let mut j = 0usize;
            while j + 4 <= n {
                let e = vexpq_f32(vsubq_f32(vld1q_f32(ptr.add(j)), vmax));
                vst1q_f32(ptr.add(j), e);
                vsum = vaddq_f32(vsum, e);
                j += 4;
            }
            let mut sum = vaddvq_f32(vsum);
            while j < n {
                let e = (*ptr.add(j) - max_v).exp();
                *ptr.add(j) = e;
                sum += e;
                j += 1;
            }
            if sum > 0.0 {
                scale_inplace(x, 1.0 / sum);
            }
        }
    }

    pub unsafe fn fwht_blocks_inplace(x: &mut [f32], block_size: usize) {
        if block_size < 2 || !block_size.is_power_of_two() || x.len() < block_size {
            return;
        }
        let inv_sqrt = 1.0 / (block_size as f32).sqrt();
        // SAFETY: NEON is mandatory on aarch64; `block_size` is power of 2.
        unsafe {
            let vinv = vdupq_n_f32(inv_sqrt);
            for blk in x.chunks_exact_mut(block_size) {
                let ptr = blk.as_mut_ptr();
                if block_size >= 16 {
                    // Fused stages h = 1 & h = 2 via 4-way deinterleaved NEON butterfly
                    // (16 floats per iter in a single memory pass).
                    let mut i = 0usize;
                    while i < block_size {
                        let quad = vld4q_f32(ptr.add(i));
                        let t0 = vaddq_f32(quad.0, quad.1);
                        let t1 = vsubq_f32(quad.0, quad.1);
                        let t2 = vaddq_f32(quad.2, quad.3);
                        let t3 = vsubq_f32(quad.2, quad.3);
                        let out4 = float32x4x4_t(
                            vaddq_f32(t0, t2),
                            vaddq_f32(t1, t3),
                            vsubq_f32(t0, t2),
                            vsubq_f32(t1, t3),
                        );
                        vst4q_f32(ptr.add(i), out4);
                        i += 16;
                    }
                    // Stages h = 4 .. block_size/4
                    let mut h = 4usize;
                    while h * 2 < block_size {
                        let step = h * 2;
                        let mut base = 0usize;
                        while base < block_size {
                            let mut j = 0usize;
                            while j + 8 <= h {
                                let a0 = vld1q_f32(ptr.add(base + j));
                                let a1 = vld1q_f32(ptr.add(base + j + 4));
                                let b0 = vld1q_f32(ptr.add(base + h + j));
                                let b1 = vld1q_f32(ptr.add(base + h + j + 4));
                                vst1q_f32(ptr.add(base + j), vaddq_f32(a0, b0));
                                vst1q_f32(ptr.add(base + j + 4), vaddq_f32(a1, b1));
                                vst1q_f32(ptr.add(base + h + j), vsubq_f32(a0, b0));
                                vst1q_f32(ptr.add(base + h + j + 4), vsubq_f32(a1, b1));
                                j += 8;
                            }
                            while j + 4 <= h {
                                let va = vld1q_f32(ptr.add(base + j));
                                let vb = vld1q_f32(ptr.add(base + h + j));
                                vst1q_f32(ptr.add(base + j), vaddq_f32(va, vb));
                                vst1q_f32(ptr.add(base + h + j), vsubq_f32(va, vb));
                                j += 4;
                            }
                            base += step;
                        }
                        h = step;
                    }
                    // Final stage h = block_size / 2 fused with 1/sqrt(B) scaling!
                    let half = block_size / 2;
                    let mut j = 0usize;
                    while j + 8 <= half {
                        let a0 = vld1q_f32(ptr.add(j));
                        let a1 = vld1q_f32(ptr.add(j + 4));
                        let b0 = vld1q_f32(ptr.add(half + j));
                        let b1 = vld1q_f32(ptr.add(half + j + 4));
                        vst1q_f32(ptr.add(j), vmulq_f32(vaddq_f32(a0, b0), vinv));
                        vst1q_f32(ptr.add(j + 4), vmulq_f32(vaddq_f32(a1, b1), vinv));
                        vst1q_f32(ptr.add(half + j), vmulq_f32(vsubq_f32(a0, b0), vinv));
                        vst1q_f32(ptr.add(half + j + 4), vmulq_f32(vsubq_f32(a1, b1), vinv));
                        j += 8;
                    }
                    while j + 4 <= half {
                        let va = vld1q_f32(ptr.add(j));
                        let vb = vld1q_f32(ptr.add(half + j));
                        vst1q_f32(ptr.add(j), vmulq_f32(vaddq_f32(va, vb), vinv));
                        vst1q_f32(ptr.add(half + j), vmulq_f32(vsubq_f32(va, vb), vinv));
                        j += 4;
                    }
                } else {
                    // Small blocks (2, 4, 8): scalar butterfly + scale.
                    let mut h = 1usize;
                    while h < block_size {
                        let step = h * 2;
                        let mut base = 0usize;
                        while base < block_size {
                            for j in 0..h {
                                let a = *ptr.add(base + j);
                                let b = *ptr.add(base + h + j);
                                *ptr.add(base + j) = a + b;
                                *ptr.add(base + h + j) = a - b;
                            }
                            base += step;
                        }
                        h = step;
                    }
                    scale_inplace(blk, inv_sqrt);
                }
            }
        }
    }
}

// ============================================================================
// Architecture-Specific SIMD Kernels: x86_64 AVX2+FMA & AVX-512F
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod avx2 {
    use std::arch::x86_64::*;
    use std::f32::consts::PI;

    #[inline(always)]
    unsafe fn hsum256_ps(v: __m256) -> f32 {
        unsafe {
            let hi = _mm256_extractf128_ps::<1>(v);
            let lo = _mm256_castps256_ps128(v);
            let s = _mm_add_ps(lo, hi);
            let shuf = _mm_movehdup_ps(s);
            let s2 = _mm_add_ps(s, shuf);
            let shuf2 = _mm_movehl_ps(shuf, s2);
            _mm_cvtss_f32(_mm_add_ss(s2, shuf2))
        }
    }

    #[inline(always)]
    unsafe fn hsum256_pd(v: __m256d) -> f64 {
        unsafe {
            let hi = _mm256_extractf128_pd::<1>(v);
            let lo = _mm256_castpd256_pd128(v);
            let s = _mm_add_pd(lo, hi);
            let hi64 = _mm_unpackhi_pd(s, s);
            _mm_cvtsd_f64(_mm_add_sd(s, hi64))
        }
    }

    #[inline(always)]
    unsafe fn vexp256_ps(x: __m256) -> __m256 {
        unsafe {
            let max_hi = _mm256_set1_ps(88.376_26);
            let min_lo = _mm256_set1_ps(-87.336_55);
            let ok = _mm256_cmp_ps::<_CMP_LE_OQ>(x, max_hi);
            if _mm256_movemask_ps(ok) != 0xFF {
                let mut lanes = [0.0f32; 8];
                _mm256_storeu_ps(lanes.as_mut_ptr(), x);
                for v in &mut lanes {
                    *v = v.exp();
                }
                return _mm256_loadu_ps(lanes.as_ptr());
            }
            let under = _mm256_cmp_ps::<_CMP_LT_OQ>(x, min_lo);
            let xc = _mm256_max_ps(x, min_lo);
            let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
            let ln2_hi = _mm256_set1_ps(0.693_359_4);
            let ln2_lo = _mm256_set1_ps(-2.121_944_4e-4);

            let n_f = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                _mm256_mul_ps(xc, log2e),
            );
            let r = _mm256_fnmadd_ps(n_f, ln2_lo, _mm256_fnmadd_ps(n_f, ln2_hi, xc));

            let mut p = _mm256_set1_ps(1.987_569_1e-4);
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.398_199_9e-3));
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.333_452e-3));
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.166_579_6e-2));
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.666_666_6e-1));
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5));
            let r2 = _mm256_mul_ps(r, r);
            let poly = _mm256_fmadd_ps(p, r2, _mm256_add_ps(r, _mm256_set1_ps(1.0)));

            let ni = _mm256_cvtps_epi32(n_f);
            let pow2n = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(
                ni,
                _mm256_set1_epi32(127),
            )));
            let res = _mm256_mul_ps(poly, pow2n);
            _mm256_andnot_ps(under, res)
        }
    }

    #[inline(always)]
    unsafe fn vtanh256_ps(x: __m256) -> __m256 {
        unsafe {
            let ord = _mm256_cmp_ps::<_CMP_EQ_OQ>(x, x);
            if _mm256_movemask_ps(ord) != 0xFF {
                let mut lanes = [0.0f32; 8];
                _mm256_storeu_ps(lanes.as_mut_ptr(), x);
                for v in &mut lanes {
                    *v = v.tanh();
                }
                return _mm256_loadu_ps(lanes.as_ptr());
            }
            let abs_mask = _mm256_set1_ps(f32::from_bits(0x7FFF_FFFF));
            let ax = _mm256_and_ps(x, abs_mask);
            let is_small = _mm256_cmp_ps::<_CMP_LE_OQ>(ax, _mm256_set1_ps(0.35));
            let x2 = _mm256_mul_ps(x, x);
            let mut poly = _mm256_set1_ps(-1382.0 / 155_925.0);
            poly = _mm256_fmadd_ps(poly, x2, _mm256_set1_ps(62.0 / 2835.0));
            poly = _mm256_fmadd_ps(poly, x2, _mm256_set1_ps(-17.0 / 315.0));
            poly = _mm256_fmadd_ps(poly, x2, _mm256_set1_ps(2.0 / 15.0));
            poly = _mm256_fmadd_ps(poly, x2, _mm256_set1_ps(-1.0 / 3.0));
            let small_res = _mm256_fmadd_ps(_mm256_mul_ps(x, x2), poly, x);

            let xc = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(9.0)), _mm256_set1_ps(-9.0));
            let e2 = vexp256_ps(_mm256_mul_ps(xc, _mm256_set1_ps(2.0)));
            let one = _mm256_set1_ps(1.0);
            let large_res = _mm256_div_ps(_mm256_sub_ps(e2, one), _mm256_add_ps(e2, one));
            _mm256_blendv_ps(large_res, small_res, is_small)
        }
    }

    #[inline(always)]
    unsafe fn sum_sq_f64(x: &[f32]) -> f64 {
        let n = x.len();
        let px = x.as_ptr();
        unsafe {
            let mut s0 = _mm256_setzero_pd();
            let mut s1 = _mm256_setzero_pd();
            let mut i = 0usize;
            while i + 8 <= n {
                let v = _mm256_loadu_ps(px.add(i));
                let lo = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
                let hi = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v));
                s0 = _mm256_fmadd_pd(lo, lo, s0);
                s1 = _mm256_fmadd_pd(hi, hi, s1);
                i += 8;
            }
            let mut sq = hsum256_pd(_mm256_add_pd(s0, s1));
            while i < n {
                let vf = f64::from(*px.add(i));
                sq += vf * vf;
                i += 1;
            }
            sq
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        unsafe {
            let mut s0 = _mm256_setzero_ps();
            let mut s1 = _mm256_setzero_ps();
            let mut s2 = _mm256_setzero_ps();
            let mut s3 = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 32 <= n {
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), s0);
                s1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 8)),
                    _mm256_loadu_ps(pb.add(i + 8)),
                    s1,
                );
                s2 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 16)),
                    _mm256_loadu_ps(pb.add(i + 16)),
                    s2,
                );
                s3 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 24)),
                    _mm256_loadu_ps(pb.add(i + 24)),
                    s3,
                );
                i += 32;
            }
            let mut s = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
            while i + 8 <= n {
                s = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), s);
                i += 8;
            }
            let mut acc = hsum256_ps(s);
            while i < n {
                acc += *pa.add(i) * *pb.add(i);
                i += 1;
            }
            acc
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn axpy_f32(dst: &mut [f32], x: &[f32], alpha: f32) {
        let n = dst.len().min(x.len());
        let pd = dst.as_mut_ptr();
        let px = x.as_ptr();
        unsafe {
            let va = _mm256_set1_ps(alpha);
            let mut i = 0usize;
            while i + 16 <= n {
                let d0 =
                    _mm256_fmadd_ps(_mm256_loadu_ps(px.add(i)), va, _mm256_loadu_ps(pd.add(i)));
                let d1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(px.add(i + 8)),
                    va,
                    _mm256_loadu_ps(pd.add(i + 8)),
                );
                _mm256_storeu_ps(pd.add(i), d0);
                _mm256_storeu_ps(pd.add(i + 8), d1);
                i += 16;
            }
            while i + 8 <= n {
                let d0 =
                    _mm256_fmadd_ps(_mm256_loadu_ps(px.add(i)), va, _mm256_loadu_ps(pd.add(i)));
                _mm256_storeu_ps(pd.add(i), d0);
                i += 8;
            }
            while i < n {
                *pd.add(i) += alpha * *px.add(i);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn scale_inplace(dst: &mut [f32], factor: f32) {
        let n = dst.len();
        let pd = dst.as_mut_ptr();
        unsafe {
            let vf = _mm256_set1_ps(factor);
            let mut i = 0usize;
            while i + 8 <= n {
                _mm256_storeu_ps(pd.add(i), _mm256_mul_ps(_mm256_loadu_ps(pd.add(i)), vf));
                i += 8;
            }
            while i < n {
                *pd.add(i) *= factor;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn weighted_blend4_into(
        dst: &mut [f32],
        p00: &[f32],
        p01: &[f32],
        p10: &[f32],
        p11: &[f32],
        w00: f32,
        w01: f32,
        w10: f32,
        w11: f32,
    ) {
        let n = dst
            .len()
            .min(p00.len())
            .min(p01.len())
            .min(p10.len())
            .min(p11.len());
        let pd = dst.as_mut_ptr();
        let a = p00.as_ptr();
        let b = p01.as_ptr();
        let c = p10.as_ptr();
        let d = p11.as_ptr();
        unsafe {
            let vw00 = _mm256_set1_ps(w00);
            let vw01 = _mm256_set1_ps(w01);
            let vw10 = _mm256_set1_ps(w10);
            let vw11 = _mm256_set1_ps(w11);
            let mut i = 0usize;
            while i + 8 <= n {
                // Separate mul+add matches scalar IEEE-754 rounding bit-identically (no FMA drift).
                let r = _mm256_add_ps(
                    _mm256_add_ps(
                        _mm256_add_ps(
                            _mm256_mul_ps(_mm256_loadu_ps(a.add(i)), vw00),
                            _mm256_mul_ps(_mm256_loadu_ps(b.add(i)), vw01),
                        ),
                        _mm256_mul_ps(_mm256_loadu_ps(c.add(i)), vw10),
                    ),
                    _mm256_mul_ps(_mm256_loadu_ps(d.add(i)), vw11),
                );
                _mm256_storeu_ps(pd.add(i), r);
                i += 8;
            }
            while i < n {
                *pd.add(i) = *a.add(i) * w00 + *b.add(i) * w01 + *c.add(i) * w10 + *d.add(i) * w11;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn rms_norm_into(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
        let n = x.len().min(weight.len()).min(out.len());
        if n == 0 {
            return;
        }
        unsafe {
            let sq = sum_sq_f64(&x[..n]);
            let inv = (1.0 / (sq / (n as f64) + f64::from(eps)).sqrt()) as f32;
            let vinv = _mm256_set1_ps(inv);
            let px = x.as_ptr();
            let pw = weight.as_ptr();
            let po = out.as_mut_ptr();
            let mut i = 0usize;
            while i + 8 <= n {
                let y = _mm256_mul_ps(
                    _mm256_mul_ps(_mm256_loadu_ps(px.add(i)), vinv),
                    _mm256_loadu_ps(pw.add(i)),
                );
                _mm256_storeu_ps(po.add(i), y);
                i += 8;
            }
            while i < n {
                *po.add(i) = *px.add(i) * inv * *pw.add(i);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn rms_norm_add_into(
        x: &[f32],
        residual: &mut [f32],
        weight: &[f32],
        eps: f32,
        out: &mut [f32],
    ) {
        let n = x.len().min(residual.len()).min(weight.len()).min(out.len());
        if n == 0 {
            return;
        }
        let px = x.as_ptr();
        let pr = residual.as_mut_ptr();
        let pw = weight.as_ptr();
        let po = out.as_mut_ptr();
        unsafe {
            let mut s0 = _mm256_setzero_pd();
            let mut s1 = _mm256_setzero_pd();
            let mut i = 0usize;
            while i + 8 <= n {
                let v = _mm256_add_ps(_mm256_loadu_ps(pr.add(i)), _mm256_loadu_ps(px.add(i)));
                _mm256_storeu_ps(pr.add(i), v);
                let lo = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
                let hi = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v));
                s0 = _mm256_fmadd_pd(lo, lo, s0);
                s1 = _mm256_fmadd_pd(hi, hi, s1);
                i += 8;
            }
            let mut sq = hsum256_pd(_mm256_add_pd(s0, s1));
            while i < n {
                let v = *pr.add(i) + *px.add(i);
                *pr.add(i) = v;
                let vf = f64::from(v);
                sq += vf * vf;
                i += 1;
            }
            let inv = (1.0 / (sq / (n as f64) + f64::from(eps)).sqrt()) as f32;
            let vinv = _mm256_set1_ps(inv);
            let mut j = 0usize;
            while j + 8 <= n {
                let y = _mm256_mul_ps(
                    _mm256_mul_ps(_mm256_loadu_ps(pr.add(j)), vinv),
                    _mm256_loadu_ps(pw.add(j)),
                );
                _mm256_storeu_ps(po.add(j), y);
                j += 8;
            }
            while j < n {
                *po.add(j) = *pr.add(j) * inv * *pw.add(j);
                j += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn layer_norm_into(
        x: &[f32],
        weight: &[f32],
        bias: Option<&[f32]>,
        eps: f32,
        out: &mut [f32],
    ) {
        let mut n = x.len().min(weight.len()).min(out.len());
        if let Some(b) = bias {
            n = n.min(b.len());
        }
        if n == 0 {
            return;
        }
        let px = x.as_ptr();
        let pw = weight.as_ptr();
        let po = out.as_mut_ptr();
        // SAFETY: AVX2+FMA enabled by target_feature; all accesses (including optional `bias`)
        // are bounded by `n`.
        unsafe {
            let mut vsum0 = _mm256_setzero_pd();
            let mut vsum1 = _mm256_setzero_pd();
            let mut i = 0usize;
            while i + 8 <= n {
                let v = _mm256_loadu_ps(px.add(i));
                vsum0 = _mm256_add_pd(vsum0, _mm256_cvtps_pd(_mm256_castps256_ps128(v)));
                vsum1 = _mm256_add_pd(vsum1, _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v)));
                i += 8;
            }
            let mut sum = hsum256_pd(_mm256_add_pd(vsum0, vsum1));
            while i < n {
                sum += f64::from(*px.add(i));
                i += 1;
            }
            let mean_f64 = sum / (n as f64);
            let vmean_f64 = _mm256_set1_pd(mean_f64);

            let mut vvar0 = _mm256_setzero_pd();
            let mut vvar1 = _mm256_setzero_pd();
            let mut j = 0usize;
            while j + 8 <= n {
                let v = _mm256_loadu_ps(px.add(j));
                let d0 = _mm256_sub_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(v)), vmean_f64);
                let d1 = _mm256_sub_pd(_mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v)), vmean_f64);
                vvar0 = _mm256_fmadd_pd(d0, d0, vvar0);
                vvar1 = _mm256_fmadd_pd(d1, d1, vvar1);
                j += 8;
            }
            let mut var = hsum256_pd(_mm256_add_pd(vvar0, vvar1));
            while j < n {
                let d = f64::from(*px.add(j)) - mean_f64;
                var += d * d;
                j += 1;
            }
            let mean = mean_f64 as f32;
            let vmean = _mm256_set1_ps(mean);
            let inv = (1.0 / (var / (n as f64) + f64::from(eps)).sqrt()) as f32;
            let vinv = _mm256_set1_ps(inv);
            let mut k = 0usize;
            if let Some(b) = bias {
                let pb = b.as_ptr();
                while k + 8 <= n {
                    let y = _mm256_add_ps(
                        _mm256_mul_ps(
                            _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(px.add(k)), vmean), vinv),
                            _mm256_loadu_ps(pw.add(k)),
                        ),
                        _mm256_loadu_ps(pb.add(k)),
                    );
                    _mm256_storeu_ps(po.add(k), y);
                    k += 8;
                }
                while k < n {
                    *po.add(k) = (*px.add(k) - mean) * inv * *pw.add(k) + *pb.add(k);
                    k += 1;
                }
            } else {
                while k + 8 <= n {
                    let y = _mm256_mul_ps(
                        _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(px.add(k)), vmean), vinv),
                        _mm256_loadu_ps(pw.add(k)),
                    );
                    _mm256_storeu_ps(po.add(k), y);
                    k += 8;
                }
                while k < n {
                    *po.add(k) = (*px.add(k) - mean) * inv * *pw.add(k);
                    k += 1;
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn rope_apply_head_inplace(head: &mut [f32], cos: &[f32], sin: &[f32]) {
        let half = (head.len() / 2).min(cos.len()).min(sin.len());
        let ptr = head.as_mut_ptr();
        let pc = cos.as_ptr();
        let ps = sin.as_ptr();
        unsafe {
            let mut i = 0usize;
            while i + 8 <= half {
                let x1 = _mm256_loadu_ps(ptr.add(i));
                let x2 = _mm256_loadu_ps(ptr.add(i + half));
                let c = _mm256_loadu_ps(pc.add(i));
                let s = _mm256_loadu_ps(ps.add(i));
                let r1 = _mm256_sub_ps(_mm256_mul_ps(x1, c), _mm256_mul_ps(x2, s));
                let r2 = _mm256_add_ps(_mm256_mul_ps(x2, c), _mm256_mul_ps(x1, s));
                _mm256_storeu_ps(ptr.add(i), r1);
                _mm256_storeu_ps(ptr.add(i + half), r2);
                i += 8;
            }
            while i < half {
                let x1 = *ptr.add(i);
                let x2 = *ptr.add(i + half);
                let c = *pc.add(i);
                let s = *ps.add(i);
                *ptr.add(i) = x1 * c - x2 * s;
                *ptr.add(i + half) = x2 * c + x1 * s;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn swiglu_into(gate: &[f32], up: &[f32], out: &mut [f32]) {
        let n = gate.len().min(up.len()).min(out.len());
        let pg = gate.as_ptr();
        let pu = up.as_ptr();
        let po = out.as_mut_ptr();
        unsafe {
            let one = _mm256_set1_ps(1.0);
            let neg0 = _mm256_set1_ps(-0.0);
            let mut i = 0usize;
            while i + 8 <= n {
                let g = _mm256_loadu_ps(pg.add(i));
                let u = _mm256_loadu_ps(pu.add(i));
                let ng = _mm256_xor_ps(g, neg0);
                let silu = _mm256_div_ps(g, _mm256_add_ps(one, vexp256_ps(ng)));
                _mm256_storeu_ps(po.add(i), _mm256_mul_ps(silu, u));
                i += 8;
            }
            while i < n {
                let g = *pg.add(i);
                *po.add(i) = (g / (1.0 + (-g).exp())) * *pu.add(i);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn geglu_into(gate: &[f32], up: &[f32], out: &mut [f32]) {
        let n = gate.len().min(up.len()).min(out.len());
        let pg = gate.as_ptr();
        let pu = up.as_ptr();
        let po = out.as_mut_ptr();
        let c = (2.0f32 / PI).sqrt();
        unsafe {
            let vc = _mm256_set1_ps(c);
            let vk = _mm256_set1_ps(0.044_715);
            let vhalf = _mm256_set1_ps(0.5);
            let vone = _mm256_set1_ps(1.0);
            let mut i = 0usize;
            while i + 8 <= n {
                let g = _mm256_loadu_ps(pg.add(i));
                let u = _mm256_loadu_ps(pu.add(i));
                let g3 = _mm256_mul_ps(_mm256_mul_ps(g, g), g);
                let inner = _mm256_mul_ps(vc, _mm256_fmadd_ps(vk, g3, g));
                let gelu = _mm256_mul_ps(
                    _mm256_mul_ps(vhalf, g),
                    _mm256_add_ps(vone, vtanh256_ps(inner)),
                );
                _mm256_storeu_ps(po.add(i), _mm256_mul_ps(gelu, u));
                i += 8;
            }
            while i < n {
                let g = *pg.add(i);
                let inner = c * (g + 0.044_715 * g * g * g);
                *po.add(i) = 0.5 * g * (1.0 + inner.tanh()) * *pu.add(i);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn softmax_inplace(x: &mut [f32]) {
        let n = x.len();
        if n == 0 {
            return;
        }
        let ptr = x.as_mut_ptr();
        unsafe {
            let mut vm = _mm256_set1_ps(f32::NEG_INFINITY);
            let mut vord = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
            let mut i = 0usize;
            while i + 8 <= n {
                let v = _mm256_loadu_ps(ptr.add(i));
                vord = _mm256_and_ps(vord, _mm256_cmp_ps::<_CMP_ORD_Q>(v, v));
                vm = _mm256_max_ps(vm, v);
                i += 8;
            }
            let mut has_nan = _mm256_movemask_ps(vord) != 0xFF;
            let mut buf = [0.0f32; 8];
            _mm256_storeu_ps(buf.as_mut_ptr(), vm);
            let mut max_v = buf.into_iter().fold(f32::NEG_INFINITY, f32::max);
            while i < n {
                let v = *ptr.add(i);
                if v.is_nan() {
                    has_nan = true;
                }
                max_v = max_v.max(v);
                i += 1;
            }
            if has_nan || !max_v.is_finite() {
                super::scalar::softmax_inplace(x);
                return;
            }
            let vmax = _mm256_set1_ps(max_v);
            let mut vsum = _mm256_setzero_ps();
            let mut j = 0usize;
            while j + 8 <= n {
                let e = vexp256_ps(_mm256_sub_ps(_mm256_loadu_ps(ptr.add(j)), vmax));
                _mm256_storeu_ps(ptr.add(j), e);
                vsum = _mm256_add_ps(vsum, e);
                j += 8;
            }
            let mut sum = hsum256_ps(vsum);
            while j < n {
                let e = (*ptr.add(j) - max_v).exp();
                *ptr.add(j) = e;
                sum += e;
                j += 1;
            }
            if sum > 0.0 {
                scale_inplace(x, 1.0 / sum);
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn fwht_blocks_inplace(x: &mut [f32], block_size: usize) {
        if block_size < 2 || !block_size.is_power_of_two() || x.len() < block_size {
            return;
        }
        let inv_sqrt = 1.0 / (block_size as f32).sqrt();
        unsafe {
            for blk in x.chunks_exact_mut(block_size) {
                let ptr = blk.as_mut_ptr();
                let mut h = 1usize;
                while h < block_size && h < 8 {
                    let step = h * 2;
                    let mut base = 0usize;
                    while base < block_size {
                        for j in 0..h {
                            let a = *ptr.add(base + j);
                            let b = *ptr.add(base + h + j);
                            *ptr.add(base + j) = a + b;
                            *ptr.add(base + h + j) = a - b;
                        }
                        base += step;
                    }
                    h = step;
                }
                while h < block_size {
                    let step = h * 2;
                    let mut base = 0usize;
                    while base < block_size {
                        let mut j = 0usize;
                        while j + 8 <= h {
                            let va = _mm256_loadu_ps(ptr.add(base + j));
                            let vb = _mm256_loadu_ps(ptr.add(base + h + j));
                            _mm256_storeu_ps(ptr.add(base + j), _mm256_add_ps(va, vb));
                            _mm256_storeu_ps(ptr.add(base + h + j), _mm256_sub_ps(va, vb));
                            j += 8;
                        }
                        base += step;
                    }
                    h = step;
                }
                scale_inplace(blk, inv_sqrt);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod avx512 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx512f")]
    pub unsafe fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        unsafe {
            let mut s0 = _mm512_setzero_ps();
            let mut s1 = _mm512_setzero_ps();
            let mut i = 0usize;
            while i + 32 <= n {
                s0 = _mm512_fmadd_ps(_mm512_loadu_ps(pa.add(i)), _mm512_loadu_ps(pb.add(i)), s0);
                s1 = _mm512_fmadd_ps(
                    _mm512_loadu_ps(pa.add(i + 16)),
                    _mm512_loadu_ps(pb.add(i + 16)),
                    s1,
                );
                i += 32;
            }
            let mut s = _mm512_add_ps(s0, s1);
            while i + 16 <= n {
                s = _mm512_fmadd_ps(_mm512_loadu_ps(pa.add(i)), _mm512_loadu_ps(pb.add(i)), s);
                i += 16;
            }
            let mut acc = _mm512_reduce_add_ps(s);
            while i < n {
                acc += *pa.add(i) * *pb.add(i);
                i += 1;
            }
            acc
        }
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn axpy_f32(dst: &mut [f32], x: &[f32], alpha: f32) {
        let n = dst.len().min(x.len());
        let pd = dst.as_mut_ptr();
        let px = x.as_ptr();
        unsafe {
            let va = _mm512_set1_ps(alpha);
            let mut i = 0usize;
            while i + 16 <= n {
                let d = _mm512_fmadd_ps(_mm512_loadu_ps(px.add(i)), va, _mm512_loadu_ps(pd.add(i)));
                _mm512_storeu_ps(pd.add(i), d);
                i += 16;
            }
            while i < n {
                *pd.add(i) += alpha * *px.add(i);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn scale_inplace(dst: &mut [f32], factor: f32) {
        let n = dst.len();
        let pd = dst.as_mut_ptr();
        unsafe {
            let vf = _mm512_set1_ps(factor);
            let mut i = 0usize;
            while i + 16 <= n {
                _mm512_storeu_ps(pd.add(i), _mm512_mul_ps(_mm512_loadu_ps(pd.add(i)), vf));
                i += 16;
            }
            while i < n {
                *pd.add(i) *= factor;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn rms_norm_into(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
        let n = x.len().min(weight.len()).min(out.len());
        if n == 0 {
            return;
        }
        unsafe {
            let px = x.as_ptr();
            let mut s0 = _mm512_setzero_pd();
            let mut s1 = _mm512_setzero_pd();
            let mut k = 0usize;
            while k + 16 <= n {
                let v = _mm512_loadu_ps(px.add(k));
                let lo = _mm512_cvtps_pd(_mm512_castps512_ps256(v));
                let hi = _mm512_cvtps_pd(_mm512_extractf32x8_ps::<1>(v));
                s0 = _mm512_fmadd_pd(lo, lo, s0);
                s1 = _mm512_fmadd_pd(hi, hi, s1);
                k += 16;
            }
            let mut sq = _mm512_reduce_add_pd(_mm512_add_pd(s0, s1));
            while k < n {
                let vf = f64::from(*px.add(k));
                sq += vf * vf;
                k += 1;
            }
            let inv = (1.0 / (sq / (n as f64) + f64::from(eps)).sqrt()) as f32;
            let vinv = _mm512_set1_ps(inv);
            let pw = weight.as_ptr();
            let po = out.as_mut_ptr();
            let mut i = 0usize;
            while i + 16 <= n {
                let y = _mm512_mul_ps(
                    _mm512_mul_ps(_mm512_loadu_ps(px.add(i)), vinv),
                    _mm512_loadu_ps(pw.add(i)),
                );
                _mm512_storeu_ps(po.add(i), y);
                i += 16;
            }
            while i < n {
                *po.add(i) = *px.add(i) * inv * *pw.add(i);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn fwht_blocks_inplace(x: &mut [f32], block_size: usize) {
        if block_size < 2 || !block_size.is_power_of_two() || x.len() < block_size {
            return;
        }
        let inv_sqrt = 1.0 / (block_size as f32).sqrt();
        unsafe {
            for blk in x.chunks_exact_mut(block_size) {
                let ptr = blk.as_mut_ptr();
                let mut h = 1usize;
                while h < block_size && h < 16 {
                    let step = h * 2;
                    let mut base = 0usize;
                    while base < block_size {
                        for j in 0..h {
                            let a = *ptr.add(base + j);
                            let b = *ptr.add(base + h + j);
                            *ptr.add(base + j) = a + b;
                            *ptr.add(base + h + j) = a - b;
                        }
                        base += step;
                    }
                    h = step;
                }
                while h < block_size {
                    let step = h * 2;
                    let mut base = 0usize;
                    while base < block_size {
                        let mut j = 0usize;
                        while j + 16 <= h {
                            let va = _mm512_loadu_ps(ptr.add(base + j));
                            let vb = _mm512_loadu_ps(ptr.add(base + h + j));
                            _mm512_storeu_ps(ptr.add(base + j), _mm512_add_ps(va, vb));
                            _mm512_storeu_ps(ptr.add(base + h + j), _mm512_sub_ps(va, vb));
                            j += 16;
                        }
                        base += step;
                    }
                    h = step;
                }
                scale_inplace(blk, inv_sqrt);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2_fma() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx512f() -> bool {
    std::arch::is_x86_feature_detected!("avx512f")
}

// ============================================================================
// Public Dispatched API
// ============================================================================

/// SIMD-accelerated FP32 inner product `sum_i a[i] * b[i]`.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512f() {
            #[allow(unsafe_code)]
            return unsafe { avx512::dot_f32(a, b) };
        }
        if has_avx2_fma() {
            #[allow(unsafe_code)]
            return unsafe { avx2::dot_f32(a, b) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        #[allow(unsafe_code)]
        return unsafe { neon::dot_f32(a, b) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    scalar::dot_f32(a, b)
}

/// SIMD-accelerated `dst[i] += alpha * x[i]`.
#[inline]
pub fn axpy_f32(dst: &mut [f32], x: &[f32], alpha: f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512f() {
            #[allow(unsafe_code)]
            unsafe {
                avx512::axpy_f32(dst, x, alpha);
            }
            return;
        }
        if has_avx2_fma() {
            #[allow(unsafe_code)]
            unsafe {
                avx2::axpy_f32(dst, x, alpha);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        #[allow(unsafe_code)]
        unsafe {
            neon::axpy_f32(dst, x, alpha);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    scalar::axpy_f32(dst, x, alpha);
}

/// SIMD-accelerated in-place scalar multiply `dst[i] *= factor`.
#[inline]
pub fn scale_inplace(dst: &mut [f32], factor: f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512f() {
            #[allow(unsafe_code)]
            unsafe {
                avx512::scale_inplace(dst, factor);
            }
            return;
        }
        if has_avx2_fma() {
            #[allow(unsafe_code)]
            unsafe {
                avx2::scale_inplace(dst, factor);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        #[allow(unsafe_code)]
        unsafe {
            neon::scale_inplace(dst, factor);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for v in dst.iter_mut() {
        *v *= factor;
    }
}

/// SIMD-accelerated 4-corner bilinear blend `dst[i] = w00*p00[i] + w01*p01[i] + w10*p10[i] + w11*p11[i]`.
#[allow(clippy::too_many_arguments)]
pub fn weighted_blend4_into(
    dst: &mut [f32],
    p00: &[f32],
    p01: &[f32],
    p10: &[f32],
    p11: &[f32],
    w00: f32,
    w01: f32,
    w10: f32,
    w11: f32,
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        #[allow(unsafe_code)]
        unsafe {
            avx2::weighted_blend4_into(dst, p00, p01, p10, p11, w00, w01, w10, w11);
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        #[allow(unsafe_code)]
        unsafe {
            neon::weighted_blend4_into(dst, p00, p01, p10, p11, w00, w01, w10, w11);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    scalar::weighted_blend4_into(dst, p00, p01, p10, p11, w00, w01, w10, w11);
}

/// SIMD-accelerated RMSNorm: `out[i] = x[i] / sqrt(mean(x^2) + eps) * weight[i]`.
pub fn rms_norm_into(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512f() {
            #[allow(unsafe_code)]
            unsafe {
                avx512::rms_norm_into(x, weight, eps, out);
            }
            return;
        }
        if has_avx2_fma() {
            #[allow(unsafe_code)]
            unsafe {
                avx2::rms_norm_into(x, weight, eps, out);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        #[allow(unsafe_code)]
        unsafe {
            neon::rms_norm_into(x, weight, eps, out);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    scalar::rms_norm_into(x, weight, eps, out);
}

/// Fused residual add + RMSNorm: `residual += x; out = rms_norm(residual, weight, eps)`.
pub fn rms_norm_add_into(
    x: &[f32],
    residual: &mut [f32],
    weight: &[f32],
    eps: f32,
    out: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        #[allow(unsafe_code)]
        unsafe {
            avx2::rms_norm_add_into(x, residual, weight, eps, out);
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        #[allow(unsafe_code)]
        unsafe {
            neon::rms_norm_add_into(x, residual, weight, eps, out);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    scalar::rms_norm_add_into(x, residual, weight, eps, out);
}

/// SIMD-accelerated LayerNorm: `out[i] = (x[i] - mean) / sqrt(var + eps) * weight[i] + bias[i]`.
pub fn layer_norm_into(x: &[f32], weight: &[f32], bias: Option<&[f32]>, eps: f32, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        #[allow(unsafe_code)]
        unsafe {
            avx2::layer_norm_into(x, weight, bias, eps, out);
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        #[allow(unsafe_code)]
        unsafe {
            neon::layer_norm_into(x, weight, bias, eps, out);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    scalar::layer_norm_into(x, weight, bias, eps, out);
}

/// Precomputed RoPE `cos`/`sin` lookup table eliminating per-token `powf`/`sin`/`cos` overhead.
#[derive(Debug, Clone)]
pub struct RopeCosSinTable {
    head_dim: usize,
    half_dim: usize,
    max_seq_len: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl RopeCosSinTable {
    pub fn new(head_dim: usize, max_seq_len: usize, rope_theta: f64) -> Self {
        let half_dim = head_dim / 2;
        let inv_freq: Vec<f64> = (0..half_dim)
            .map(|i| 1.0 / rope_theta.powf((2 * i) as f64 / head_dim.max(1) as f64))
            .collect();
        let mut cos = vec![0.0f32; max_seq_len * half_dim];
        let mut sin = vec![0.0f32; max_seq_len * half_dim];
        for pos in 0..max_seq_len {
            let base = pos * half_dim;
            let p = pos as f64;
            for i in 0..half_dim {
                let ang = p * inv_freq[i];
                cos[base + i] = ang.cos() as f32;
                sin[base + i] = ang.sin() as f32;
            }
        }
        Self {
            head_dim,
            half_dim,
            max_seq_len,
            cos,
            sin,
        }
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    #[inline]
    pub fn cos_sin_at(&self, pos: usize) -> Option<(&[f32], &[f32])> {
        if pos >= self.max_seq_len {
            return None;
        }
        let off = pos * self.half_dim;
        Some((
            &self.cos[off..off + self.half_dim],
            &self.sin[off..off + self.half_dim],
        ))
    }
}

/// Apply precomputed `(cos, sin)` rotate-half RoPE to one head vector in place.
#[inline]
pub fn rope_apply_head_inplace(head: &mut [f32], cos: &[f32], sin: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        #[allow(unsafe_code)]
        unsafe {
            avx2::rope_apply_head_inplace(head, cos, sin);
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        #[allow(unsafe_code)]
        unsafe {
            neon::rope_apply_head_inplace(head, cos, sin);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    scalar::rope_apply_head_inplace(head, cos, sin);
}

/// Apply 1D RoPE across all `[num_heads, head_dim]` heads in `x` at `pos` using a cached table.
pub fn rope_inplace(x: &mut [f32], head_dim: usize, pos: usize, table: &RopeCosSinTable) {
    if head_dim < 2 || !head_dim.is_multiple_of(2) {
        return;
    }
    if let Some((cos, sin)) = table.cos_sin_at(pos) {
        for head in x.chunks_exact_mut(head_dim) {
            rope_apply_head_inplace(head, cos, sin);
        }
    }
}

/// Apply 2D Vision RoPE (first half of frequency pairs from `py`, second half from `px`) across
/// all heads in `x` (`[num_heads, head_dim]`).
pub fn rope_2d_inplace(x: &mut [f32], head_dim: usize, px: usize, py: usize, rope_theta: f64) {
    let half = head_dim / 2;
    let quarter = half / 2;
    if quarter == 0 || !head_dim.is_multiple_of(4) {
        return;
    }
    let mut cos = vec![0.0f32; half];
    let mut sin = vec![0.0f32; half];
    for i in 0..quarter {
        let inv = 1.0 / rope_theta.powf((2 * i) as f64 / half as f64);
        let ay = (py as f64) * inv;
        let ax = (px as f64) * inv;
        cos[i] = ay.cos() as f32;
        sin[i] = ay.sin() as f32;
        cos[quarter + i] = ax.cos() as f32;
        sin[quarter + i] = ax.sin() as f32;
    }
    for head in x.chunks_exact_mut(head_dim) {
        rope_apply_head_inplace(head, &cos, &sin);
    }
}

/// Apply 3D Multimodal M-RoPE (`pos_t`, `pos_h`, `pos_w`) across all heads in `x`.
/// Supports both contiguous section layout (Qwen2.5-VL `[16, 24, 24]`) and interleaved layout
/// (Qwen3-VL `[24, 20, 20]`).
#[allow(clippy::too_many_arguments)]
pub fn mrope_inplace(
    x: &mut [f32],
    head_dim: usize,
    pos_t: usize,
    pos_h: usize,
    pos_w: usize,
    mrope_section: &[usize],
    interleaved: bool,
    rope_theta: f64,
) {
    let half = head_dim / 2;
    if half == 0 || !head_dim.is_multiple_of(2) {
        return;
    }
    let coords = [pos_t as f64, pos_h as f64, pos_w as f64];
    let mut cos = vec![0.0f32; half];
    let mut sin = vec![0.0f32; half];

    let mut axis = vec![0usize; half];
    if mrope_section.len() >= 3 {
        if interleaved {
            for (dim_idx, offset) in [(1usize, 1usize), (2usize, 2usize)] {
                let limit = (mrope_section[dim_idx] * 3).min(half);
                let mut idx = offset;
                while idx < limit {
                    axis[idx] = dim_idx;
                    idx += 3;
                }
            }
        } else {
            let t_end = mrope_section[0].min(half);
            let h_end = (t_end + mrope_section[1]).min(half);
            for slot in &mut axis[t_end..h_end] {
                *slot = 1;
            }
            for slot in &mut axis[h_end..half] {
                *slot = 2;
            }
        }
    }

    for i in 0..half {
        let inv = 1.0 / rope_theta.powf((2 * i) as f64 / head_dim as f64);
        let ang = coords[axis[i]] * inv;
        cos[i] = ang.cos() as f32;
        sin[i] = ang.sin() as f32;
    }
    for head in x.chunks_exact_mut(head_dim) {
        rope_apply_head_inplace(head, &cos, &sin);
    }
}

/// SIMD-accelerated SwiGLU: `out[i] = silu(gate[i]) * up[i]`.
pub fn swiglu_into(gate: &[f32], up: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        #[allow(unsafe_code)]
        unsafe {
            avx2::swiglu_into(gate, up, out);
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        #[allow(unsafe_code)]
        unsafe {
            neon::swiglu_into(gate, up, out);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    scalar::swiglu_into(gate, up, out);
}

/// SIMD-accelerated GeGLU: `out[i] = gelu_tanh(gate[i]) * up[i]`.
pub fn geglu_into(gate: &[f32], up: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        #[allow(unsafe_code)]
        unsafe {
            avx2::geglu_into(gate, up, out);
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        #[allow(unsafe_code)]
        unsafe {
            neon::geglu_into(gate, up, out);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    scalar::geglu_into(gate, up, out);
}

/// SIMD-accelerated numerically-stable in-place softmax.
pub fn softmax_inplace(x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        #[allow(unsafe_code)]
        unsafe {
            avx2::softmax_inplace(x);
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        #[allow(unsafe_code)]
        unsafe {
            neon::softmax_inplace(x);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    scalar::softmax_inplace(x);
}

/// Zero-allocation SIMD Grouped-Query Attention (GQA) decode step over contiguous
/// `[num_kv_heads, kv_stride, head_dim]` KV cache tensors.
#[allow(clippy::too_many_arguments)]
pub fn gqa_attention_decode_into(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    num_q_heads: usize,
    num_kv_heads: usize,
    kv_stride: usize,
    seq_len: usize,
    head_dim: usize,
    scale: f32,
    softcap: Option<f32>,
    out: &mut [f32],
    scores_scratch: &mut Vec<f32>,
) {
    if num_q_heads == 0 || num_kv_heads == 0 || seq_len == 0 || head_dim == 0 || seq_len > kv_stride
    {
        return;
    }
    let Some(q_need) = num_q_heads.checked_mul(head_dim) else {
        return;
    };
    let Some(kv_need) = num_kv_heads
        .checked_mul(kv_stride)
        .and_then(|v| v.checked_mul(head_dim))
    else {
        return;
    };
    if q.len() < q_need || out.len() < q_need || k_cache.len() < kv_need || v_cache.len() < kv_need
    {
        return;
    }
    let group = (num_q_heads / num_kv_heads).max(1);
    scores_scratch.resize(seq_len, 0.0);

    for qh in 0..num_q_heads {
        let kvh = (qh / group).min(num_kv_heads - 1);
        let q_slice = &q[qh * head_dim..(qh + 1) * head_dim];
        let kv_head_base = kvh * kv_stride * head_dim;

        for (t, score) in scores_scratch.iter_mut().enumerate().take(seq_len) {
            let k_off = kv_head_base + t * head_dim;
            let mut s = dot_f32(q_slice, &k_cache[k_off..k_off + head_dim]) * scale;
            if let Some(cap) = softcap {
                s = cap * (s / cap).tanh();
            }
            *score = s;
        }
        softmax_inplace(&mut scores_scratch[..seq_len]);

        let o_slice = &mut out[qh * head_dim..(qh + 1) * head_dim];
        o_slice.fill(0.0);
        for (t, &w) in scores_scratch.iter().enumerate().take(seq_len) {
            let v_off = kv_head_base + t * head_dim;
            axpy_f32(o_slice, &v_cache[v_off..v_off + head_dim], w);
        }
    }
}

/// Zero-allocation SIMD Gated DeltaNet (GDN) linear-attention recurrent update for one head.
///
/// Updates `state` (`[head_dim, head_dim]` row-major `[v_idx, k_idx]`) in place:
/// `S <- alpha * S + outer(beta * (v - S * k_hat), k_hat)`, `out = S * q_hat`.
#[allow(clippy::too_many_arguments)]
pub fn gdn_recurrent_step_into(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    state: &mut [f32],
    alpha: f32,
    beta: f32,
    head_dim: usize,
    eps: f32,
    out: &mut [f32],
) {
    let Some(state_need) = head_dim.checked_mul(head_dim) else {
        return;
    };
    if head_dim == 0
        || q.len() < head_dim
        || k.len() < head_dim
        || v.len() < head_dim
        || out.len() < head_dim
        || state.len() < state_need
    {
        return;
    }
    let q_hd = &q[..head_dim];
    let k_hd = &k[..head_dim];
    let q_inv = 1.0 / (dot_f32(q_hd, q_hd) + eps).sqrt();
    let k_inv = 1.0 / (dot_f32(k_hd, k_hd) + eps).sqrt();
    let mut qn = [0.0f32; 256];
    let mut kn = [0.0f32; 256];
    let mut q_vec;
    let mut k_vec;
    let (q_norm, k_norm): (&[f32], &[f32]) = if head_dim <= 256 {
        qn[..head_dim].copy_from_slice(&q[..head_dim]);
        kn[..head_dim].copy_from_slice(&k[..head_dim]);
        scale_inplace(&mut qn[..head_dim], q_inv);
        scale_inplace(&mut kn[..head_dim], k_inv);
        (&qn[..head_dim], &kn[..head_dim])
    } else {
        q_vec = q[..head_dim].to_vec();
        k_vec = k[..head_dim].to_vec();
        scale_inplace(&mut q_vec, q_inv);
        scale_inplace(&mut k_vec, k_inv);
        (&q_vec, &k_vec)
    };

    for j in 0..head_dim {
        let row = &mut state[j * head_dim..(j + 1) * head_dim];
        scale_inplace(row, alpha);
        let proj = dot_f32(row, k_norm);
        let delta = beta * (v[j] - proj);
        axpy_f32(row, k_norm, delta);
        out[j] = dot_f32(row, q_norm);
    }
}

/// SIMD-accelerated orthogonal Fast Walsh-Hadamard Transform across contiguous power-of-2 blocks
/// (normalized by `1 / sqrt(block_size)` so applying twice recovers the original vector).
pub fn fwht_blocks_inplace(x: &mut [f32], block_size: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512f() {
            #[allow(unsafe_code)]
            unsafe {
                avx512::fwht_blocks_inplace(x, block_size);
            }
            return;
        }
        if has_avx2_fma() {
            #[allow(unsafe_code)]
            unsafe {
                avx2::fwht_blocks_inplace(x, block_size);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        #[allow(unsafe_code)]
        unsafe {
            neon::fwht_blocks_inplace(x, block_size);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    scalar::fwht_blocks_inplace(x, block_size);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_vec(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
                (u - 0.5) * 6.0
            })
            .collect()
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn simd_kernels_match_scalar_reference_across_aligned_and_odd_lengths() {
        for &n in &[7usize, 15, 16, 64, 128, 131, 1024, 2048] {
            let a = synth_vec(n, 101 + n as u64);
            let b = synth_vec(n, 202 + n as u64);
            let w: Vec<f32> = synth_vec(n, 303 + n as u64)
                .into_iter()
                .map(|v| v * 0.2 + 1.0)
                .collect();
            let bias = synth_vec(n, 404 + n as u64);

            // dot
            let d_ref = scalar::dot_f32(&a, &b);
            let d_fast = dot_f32(&a, &b);
            assert!(
                (d_ref - d_fast).abs() <= 1e-3 * d_ref.abs().max(1.0),
                "dot mismatch n={n}: ref={d_ref} fast={d_fast}"
            );

            // axpy
            let mut y_ref = a.clone();
            let mut y_fast = a.clone();
            scalar::axpy_f32(&mut y_ref, &b, 0.375);
            axpy_f32(&mut y_fast, &b, 0.375);
            assert!(max_abs_diff(&y_ref, &y_fast) < 1e-5, "axpy mismatch n={n}");

            // rms_norm
            let mut rn_ref = vec![0.0; n];
            let mut rn_fast = vec![0.0; n];
            scalar::rms_norm_into(&a, &w, 1e-6, &mut rn_ref);
            rms_norm_into(&a, &w, 1e-6, &mut rn_fast);
            assert!(max_abs_diff(&rn_ref, &rn_fast) < 1e-5, "rms_norm n={n}");

            // rms_norm_add
            let mut res_ref = b.clone();
            let mut res_fast = b.clone();
            scalar::rms_norm_add_into(&a, &mut res_ref, &w, 1e-6, &mut rn_ref);
            rms_norm_add_into(&a, &mut res_fast, &w, 1e-6, &mut rn_fast);
            assert!(max_abs_diff(&res_ref, &res_fast) < 1e-5);
            assert!(max_abs_diff(&rn_ref, &rn_fast) < 1e-5);

            // layer_norm (with & without bias)
            let mut ln_ref = vec![0.0; n];
            let mut ln_fast = vec![0.0; n];
            scalar::layer_norm_into(&a, &w, Some(&bias), 1e-5, &mut ln_ref);
            layer_norm_into(&a, &w, Some(&bias), 1e-5, &mut ln_fast);
            assert!(max_abs_diff(&ln_ref, &ln_fast) < 1e-5, "layer_norm n={n}");

            // swiglu & geglu
            let mut sw_ref = vec![0.0; n];
            let mut sw_fast = vec![0.0; n];
            scalar::swiglu_into(&a, &b, &mut sw_ref);
            swiglu_into(&a, &b, &mut sw_fast);
            assert!(max_abs_diff(&sw_ref, &sw_fast) < 1e-5, "swiglu n={n}");

            let mut ge_ref = vec![0.0; n];
            let mut ge_fast = vec![0.0; n];
            scalar::geglu_into(&a, &b, &mut ge_ref);
            geglu_into(&a, &b, &mut ge_fast);
            assert!(max_abs_diff(&ge_ref, &ge_fast) < 5e-5, "geglu n={n}");

            // softmax
            let mut sm_ref = a.clone();
            let mut sm_fast = a.clone();
            scalar::softmax_inplace(&mut sm_ref);
            softmax_inplace(&mut sm_fast);
            assert!(max_abs_diff(&sm_ref, &sm_fast) < 1e-5, "softmax n={n}");
        }
    }

    #[test]
    fn simd_rope_gqa_gdn_and_fwht_match_scalar_reference() {
        // 1. RoPE 1D
        let table = RopeCosSinTable::new(128, 64, 500_000.0);
        let mut x_ref = synth_vec(8 * 128, 701);
        let mut x_fast = x_ref.clone();
        let (cos, sin) = table.cos_sin_at(19).unwrap();
        for head in x_ref.as_chunks_mut::<128>().0 {
            scalar::rope_apply_head_inplace(head, cos, sin);
        }
        rope_inplace(&mut x_fast, 128, 19, &table);
        assert!(max_abs_diff(&x_ref, &x_fast) < 1e-5);

        // 2. GQA attention decode (8 Q heads, 2 KV heads, seq=37, head_dim=64)
        let (nq, nkv, stride, seq, hd) = (8, 2, 64, 37, 64);
        let q = synth_vec(nq * hd, 801);
        let kc = synth_vec(nkv * stride * hd, 802);
        let vc = synth_vec(nkv * stride * hd, 803);
        let mut o_ref = vec![0.0; nq * hd];
        let mut o_fast = vec![0.0; nq * hd];
        let mut sc_ref = Vec::new();
        let mut sc_fast = Vec::new();
        let scale = 1.0 / (hd as f32).sqrt();
        scalar::gqa_attention_decode_into(
            &q,
            &kc,
            &vc,
            nq,
            nkv,
            stride,
            seq,
            hd,
            scale,
            Some(50.0),
            &mut o_ref,
            &mut sc_ref,
        );
        gqa_attention_decode_into(
            &q,
            &kc,
            &vc,
            nq,
            nkv,
            stride,
            seq,
            hd,
            scale,
            Some(50.0),
            &mut o_fast,
            &mut sc_fast,
        );
        assert!(max_abs_diff(&o_ref, &o_fast) < 1e-4);

        // 3. Gated DeltaNet recurrent step (head_dim=64)
        let qg = synth_vec(64, 901);
        let kg = synth_vec(64, 902);
        let vg = synth_vec(64, 903);
        let mut st_ref = synth_vec(64 * 64, 904);
        let mut st_fast = st_ref.clone();
        let mut go_ref = vec![0.0; 64];
        let mut go_fast = vec![0.0; 64];
        scalar::gdn_recurrent_step_into(
            &qg,
            &kg,
            &vg,
            &mut st_ref,
            0.92,
            0.15,
            64,
            1e-6,
            &mut go_ref,
        );
        gdn_recurrent_step_into(
            &qg,
            &kg,
            &vg,
            &mut st_fast,
            0.92,
            0.15,
            64,
            1e-6,
            &mut go_fast,
        );
        assert!(max_abs_diff(&st_ref, &st_fast) < 1e-4);
        assert!(max_abs_diff(&go_ref, &go_fast) < 1e-4);

        // 4. FWHT orthogonality & parity across block sizes 16, 64, 128, 256
        for &blk in &[16usize, 64, 128, 256] {
            let orig = synth_vec(blk * 4, 1000 + blk as u64);
            let mut w_ref = orig.clone();
            let mut w_fast = orig.clone();
            scalar::fwht_blocks_inplace(&mut w_ref, blk);
            fwht_blocks_inplace(&mut w_fast, blk);
            assert!(max_abs_diff(&w_ref, &w_fast) < 1e-4);
            // Involution property: H(H(x)) == x
            fwht_blocks_inplace(&mut w_fast, blk);
            assert!(max_abs_diff(&orig, &w_fast) < 1e-4);
        }
    }

    #[test]
    fn layer_norm_short_bias_and_weight_no_oob_or_panic() {
        let x = synth_vec(32, 1201);
        let w = synth_vec(32, 1202);
        // Test short bias slices (`0, 1, 3, 7, 8, 11, 15, 17`) smaller than x/weight/out.
        for &bias_len in &[0usize, 1, 3, 7, 8, 11, 15, 17] {
            let bias = synth_vec(bias_len, 1300 + bias_len as u64);
            let mut out_ref = vec![-999.0f32; 32];
            let mut out_fast = vec![-999.0f32; 32];
            scalar::layer_norm_into(&x, &w, Some(&bias), 1e-5, &mut out_ref);
            layer_norm_into(&x, &w, Some(&bias), 1e-5, &mut out_fast);
            assert!(
                max_abs_diff(&out_ref[..bias_len], &out_fast[..bias_len]) <= 1e-6,
                "layer_norm short bias mismatch for bias_len={bias_len}"
            );
            // Elements beyond `n = min(x, weight, out, bias)` must remain untouched.
            assert!(
                out_fast[bias_len..].iter().all(|&v| v == -999.0),
                "layer_norm wrote past bias_len={bias_len}"
            );
        }
        // Also test short weight and short output slices.
        let full_bias = synth_vec(32, 1400);
        let mut out_ref = vec![-777.0f32; 32];
        let mut out_fast = vec![-777.0f32; 32];
        scalar::layer_norm_into(&x, &w[..9], Some(&full_bias), 1e-5, &mut out_ref);
        layer_norm_into(&x, &w[..9], Some(&full_bias), 1e-5, &mut out_fast);
        assert!(max_abs_diff(&out_ref[..9], &out_fast[..9]) <= 1e-6);
        assert!(out_fast[9..].iter().all(|&v| v == -777.0));
    }

    #[test]
    fn simd_host_math_tight_parity_and_edge_cases() {
        // 1. Tight <= 1e-6 parity across odd & aligned lengths (incl. large-offset layer_norm
        //    and small-argument geglu where naive exp(2x)-1 cancels).
        for &n in &[1usize, 3, 7, 8, 15, 17, 31, 65, 131] {
            let a = synth_vec(n, 2001 + n as u64);
            let b = synth_vec(n, 2101 + n as u64);
            let w: Vec<f32> = synth_vec(n, 2201 + n as u64)
                .into_iter()
                .map(|v| v * 0.2 + 1.0)
                .collect();
            let bias = synth_vec(n, 2301 + n as u64);

            // Bit-exact weighted_blend4_into (no FMA rounding drift vs scalar)
            let p00 = synth_vec(n, 2401 + n as u64);
            let p01 = synth_vec(n, 2402 + n as u64);
            let p10 = synth_vec(n, 2403 + n as u64);
            let p11 = synth_vec(n, 2404 + n as u64);
            let mut bl_ref = vec![0.0f32; n];
            let mut bl_fast = vec![0.0f32; n];
            scalar::weighted_blend4_into(&mut bl_ref, &p00, &p01, &p10, &p11, 0.3, 0.2, 0.35, 0.15);
            weighted_blend4_into(&mut bl_fast, &p00, &p01, &p10, &p11, 0.3, 0.2, 0.35, 0.15);
            for i in 0..n {
                assert_eq!(
                    bl_ref[i].to_bits(),
                    bl_fast[i].to_bits(),
                    "blend4 bit diff n={n} i={i}"
                );
            }

            // Large-offset layer_norm (f64 accumulation prevents catastrophic cancellation)
            let shifted: Vec<f32> = a.iter().map(|&v| 10_000.0 + v * 0.01).collect();
            let mut ln_ref = vec![0.0; n];
            let mut ln_fast = vec![0.0; n];
            scalar::layer_norm_into(&shifted, &w, Some(&bias), 1e-5, &mut ln_ref);
            layer_norm_into(&shifted, &w, Some(&bias), 1e-5, &mut ln_fast);
            assert!(
                max_abs_diff(&ln_ref, &ln_fast) <= 1e-6,
                "shifted layer_norm diff={} n={n}",
                max_abs_diff(&ln_ref, &ln_fast)
            );

            // Small-magnitude and general geglu (<= 1e-6)
            let small_g: Vec<f32> = a.iter().map(|&v| v * 1e-4).collect();
            let mut ge_ref = vec![0.0; n];
            let mut ge_fast = vec![0.0; n];
            scalar::geglu_into(&small_g, &b, &mut ge_ref);
            geglu_into(&small_g, &b, &mut ge_fast);
            assert!(
                max_abs_diff(&ge_ref, &ge_fast) <= 1e-6,
                "small geglu diff={} n={n}",
                max_abs_diff(&ge_ref, &ge_fast)
            );
            scalar::geglu_into(&a, &b, &mut ge_ref);
            geglu_into(&a, &b, &mut ge_fast);
            for i in 0..n {
                let tol = 1e-6 * ge_ref[i].abs().max(1.0);
                assert!(
                    (ge_ref[i] - ge_fast[i]).abs() <= tol,
                    "geglu diff={} tol={tol} n={n} i={i}",
                    (ge_ref[i] - ge_fast[i]).abs()
                );
            }

            // swiglu & softmax (<= 1e-6)
            let mut sw_ref = vec![0.0; n];
            let mut sw_fast = vec![0.0; n];
            scalar::swiglu_into(&a, &b, &mut sw_ref);
            swiglu_into(&a, &b, &mut sw_fast);
            assert!(
                max_abs_diff(&sw_ref, &sw_fast) <= 1e-6,
                "swiglu diff={} n={n}",
                max_abs_diff(&sw_ref, &sw_fast)
            );

            let mut sm_ref = a.clone();
            let mut sm_fast = a.clone();
            scalar::softmax_inplace(&mut sm_ref);
            softmax_inplace(&mut sm_fast);
            assert!(
                max_abs_diff(&sm_ref, &sm_fast) <= 1e-6,
                "softmax diff={} n={n}",
                max_abs_diff(&sm_ref, &sm_fast)
            );
        }

        // 2. Bit-exact RoPE head rotation (no FMA rounding drift vs scalar)
        let table = RopeCosSinTable::new(64, 16, 10_000.0);
        let (cos, sin) = table.cos_sin_at(7).unwrap();
        let mut h_ref = synth_vec(64, 2501);
        let mut h_fast = h_ref.clone();
        scalar::rope_apply_head_inplace(&mut h_ref, cos, sin);
        rope_apply_head_inplace(&mut h_fast, cos, sin);
        for i in 0..64 {
            assert_eq!(
                h_ref[i].to_bits(),
                h_fast[i].to_bits(),
                "rope bit diff i={i}"
            );
        }

        // 3. Edge cases: extreme magnitudes, NaN, +Inf, -Inf in softmax / swiglu / geglu
        let edge_g = [
            -200.0f32,
            -88.0,
            -10.0,
            -1e-5,
            0.0,
            1e-5,
            10.0,
            200.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        let edge_u = [1.0f32; 11];
        let mut sw_ref = [0.0f32; 11];
        let mut sw_fast = [0.0f32; 11];
        scalar::swiglu_into(&edge_g, &edge_u, &mut sw_ref);
        swiglu_into(&edge_g, &edge_u, &mut sw_fast);
        for i in 0..edge_g.len() {
            if sw_ref[i].is_nan() {
                assert!(sw_fast[i].is_nan(), "swiglu edge NaN mismatch at {i}");
            } else if sw_ref[i] == sw_fast[i] {
                continue;
            } else {
                assert!(
                    (sw_ref[i] - sw_fast[i]).abs() <= 1e-5 * sw_ref[i].abs().max(1.0),
                    "swiglu edge mismatch at {i}: ref={} fast={}",
                    sw_ref[i],
                    sw_fast[i]
                );
            }
        }
        let mut ge_ref = [0.0f32; 11];
        let mut ge_fast = [0.0f32; 11];
        scalar::geglu_into(&edge_g, &edge_u, &mut ge_ref);
        geglu_into(&edge_g, &edge_u, &mut ge_fast);
        for i in 0..edge_g.len() {
            if ge_ref[i].is_nan() {
                assert!(ge_fast[i].is_nan(), "geglu edge NaN mismatch at {i}");
            } else if ge_ref[i] == ge_fast[i] {
                continue;
            } else {
                assert!(
                    (ge_ref[i] - ge_fast[i]).abs() <= 1e-5 * ge_ref[i].abs().max(1.0),
                    "geglu edge mismatch at {i}: ref={} fast={}",
                    ge_ref[i],
                    ge_fast[i]
                );
            }
        }
        // Softmax with NaN and -Inf/+Inf matches scalar behavior without silently corrupting
        for mut sm_case in [
            vec![1.0, 2.0, f32::NAN, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
            vec![f32::NEG_INFINITY; 9],
            vec![
                -200.0, -100.0, 0.0, -200.0, -100.0, 0.0, -200.0, -100.0, 0.0,
            ],
        ] {
            let mut sm_ref = sm_case.clone();
            scalar::softmax_inplace(&mut sm_ref);
            softmax_inplace(&mut sm_case);
            for i in 0..sm_ref.len() {
                if sm_ref[i].is_nan() {
                    assert!(sm_case[i].is_nan(), "softmax NaN mismatch at {i}");
                } else {
                    assert!(
                        (sm_ref[i] - sm_case[i]).abs() <= 1e-6,
                        "softmax edge mismatch at {i}: ref={} fast={}",
                        sm_ref[i],
                        sm_case[i]
                    );
                }
            }
        }
    }

    #[test]
    fn gqa_and_gdn_short_slice_guards_no_panic() {
        let mut out = [42.0f32; 4];
        let mut scratch = Vec::new();
        gqa_attention_decode_into(
            &[1.0; 2],
            &[1.0; 4],
            &[1.0; 4],
            2,
            1,
            4,
            2,
            4,
            1.0,
            None,
            &mut out,
            &mut scratch,
        );
        assert_eq!(out, [42.0; 4]);
        let mut state = [0.0f32; 8];
        gdn_recurrent_step_into(
            &[1.0; 4], &[1.0; 4], &[1.0; 4], &mut state, 0.9, 0.1, 4, 1e-6, &mut out,
        );
        assert_eq!(out, [42.0; 4]);
        // Longer q/k slices only normalize the first `head_dim` elements
        let q_long = [1.0f32, 2.0, 3.0, 4.0, 1000.0, 2000.0];
        let k_long = [0.5f32, -0.5, 1.0, -1.0, 999.0, -999.0];
        let v = [0.2f32, 0.3, 0.4, 0.5];
        let mut st_a = [0.1f32; 16];
        let mut st_b = st_a;
        let mut o_a = [0.0f32; 4];
        let mut o_b = [0.0f32; 4];
        gdn_recurrent_step_into(
            &q_long[..4],
            &k_long[..4],
            &v,
            &mut st_a,
            0.9,
            0.1,
            4,
            1e-6,
            &mut o_a,
        );
        gdn_recurrent_step_into(&q_long, &k_long, &v, &mut st_b, 0.9, 0.1, 4, 1e-6, &mut o_b);
        assert_eq!(o_a, o_b);
        assert_eq!(st_a, st_b);
    }
}
