// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! High-throughput FP32 <-> INT8 quantization/dequantization with runtime AVX2 SIMD dispatch.
//!
//! Uses exact IEEE-754 float32 division (`v / scale`) and round-to-nearest-even (`_mm256_cvtps_epi32`
//! on x86-64 AVX2, `f32::round_ties_even` on scalar fallback) to guarantee bit-exact parity across
//! every input tensor geometry (including 3-channel RGB scatter-gather layouts and multi-head outputs).

use aries_mxq::ScatterGatherMap;

#[inline(always)]
fn quant_scalar_one(v: f32, scale: f32, zp: f32) -> u8 {
    let q = (v / scale).round_ties_even() + zp;
    q.clamp(-128.0, 127.0) as i8 as u8
}

fn quantize_scalar_1(input: &[f32], scale: f32, zero_point: i32, dst: &mut [u8]) {
    let zp = zero_point as f32;
    for (o, &v) in dst.iter_mut().zip(input.iter()) {
        *o = quant_scalar_one(v, scale, zp);
    }
}

fn quantize_scalar_n(input: &[f32], scales: &[f32], zero_point: i32, dst: &mut [u8]) {
    let n_scales = scales.len();
    let zp = zero_point as f32;
    for (in_chunk, out_chunk) in input.chunks(n_scales).zip(dst.chunks_mut(n_scales)) {
        for ((o, &v), &scale) in out_chunk.iter_mut().zip(in_chunk.iter()).zip(scales.iter()) {
            *o = quant_scalar_one(v, scale, zp);
        }
    }
}

fn quantize_scalar_n_offset(
    input: &[f32],
    scales: &[f32],
    start_channel: usize,
    zero_point: i32,
    dst: &mut [u8],
) {
    let n_scales = scales.len();
    let zp = zero_point as f32;
    let mut sc_i = start_channel % n_scales;
    for (o, &v) in dst.iter_mut().zip(input.iter()) {
        *o = quant_scalar_one(v, scales[sc_i], zp);
        sc_i += 1;
        if sc_i == n_scales {
            sc_i = 0;
        }
    }
}

fn dequantize_scalar_1_into(raw: &[u8], scale: f32, zero_point: i32, out: &mut [f32]) {
    for (o, &b) in out.iter_mut().zip(raw.iter()) {
        *o = (i32::from(b as i8) - zero_point) as f32 * scale;
    }
}

fn dequantize_scalar_n_into(raw: &[u8], scales: &[f32], zero_point: i32, out: &mut [f32]) {
    let n_scales = scales.len();
    for (in_chunk, out_chunk) in raw.chunks(n_scales).zip(out.chunks_mut(n_scales)) {
        for ((o, &b), &scale) in out_chunk.iter_mut().zip(in_chunk.iter()).zip(scales.iter()) {
            *o = (i32::from(b as i8) - zero_point) as f32 * scale;
        }
    }
}

fn dequantize_scalar_n_offset_into(
    raw: &[u8],
    scales: &[f32],
    start_channel: usize,
    zero_point: i32,
    out: &mut [f32],
) {
    let n_scales = scales.len();
    let mut sc_i = start_channel % n_scales;
    for (o, &b) in out.iter_mut().zip(raw.iter()) {
        *o = (i32::from(b as i8) - zero_point) as f32 * scales[sc_i];
        sc_i += 1;
        if sc_i == n_scales {
            sc_i = 0;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod avx2 {
    use std::arch::x86_64::*;

    /// Convert 8 clamped f32 values (`v / scale`) into 8 `i32`s in `[-128, 127]` using exact
    /// round-to-nearest-even (`vcvtps2dq`).
    #[inline(always)]
    unsafe fn quant8(
        v: __m256,
        vscale: __m256,
        vmin: __m256,
        vmax: __m256,
        vzp: __m256i,
    ) -> __m256i {
        // SAFETY: Caller guarantees AVX2 target feature.
        unsafe {
            let qf = _mm256_div_ps(v, vscale);
            // Clamp in float32 prior to integer conversion so Inf/large values never trap to INT32_MIN.
            let clamped = _mm256_min_ps(_mm256_max_ps(qf, vmin), vmax);
            let qi = _mm256_cvtps_epi32(clamped);
            _mm256_add_epi32(qi, vzp)
        }
    }

    /// Pack 4 vectors of 8 `i32`s (each in `[-128, 127]`) into 32 contiguous `i8` bytes.
    #[inline(always)]
    unsafe fn pack32_i32_to_i8(
        v0: __m256i,
        v1: __m256i,
        v2: __m256i,
        v3: __m256i,
        perm: __m256i,
    ) -> __m256i {
        // SAFETY: Caller guarantees AVX2 target feature.
        unsafe {
            let p02 = _mm256_packs_epi32(v0, v2);
            let p13 = _mm256_packs_epi32(v1, v3);
            let packed = _mm256_packs_epi16(p02, p13);
            _mm256_permutevar8x32_epi32(packed, perm)
        }
    }

    /// Pack 1 vector of 8 `i32`s (in `[-128, 127]`) into the low 8 bytes of an `__m128i`.
    #[inline(always)]
    unsafe fn pack8_i32_to_u64(v: __m256i) -> u64 {
        // SAFETY: Caller guarantees AVX2 target feature.
        unsafe {
            let lo = _mm256_castsi256_si128(v);
            let hi = _mm256_extracti128_si256::<1>(v);
            let p16 = _mm_packs_epi32(lo, hi);
            let p8 = _mm_packs_epi16(p16, p16);
            _mm_cvtsi128_si64(p8) as u64
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn quantize_1(input: &[f32], scale: f32, zero_point: i32, dst: &mut [u8]) {
        let len = input.len().min(dst.len());
        let vscale = _mm256_set1_ps(scale);
        let vmin = _mm256_set1_ps(-128.0 - zero_point as f32);
        let vmax = _mm256_set1_ps(127.0 - zero_point as f32);
        let vzp = _mm256_set1_epi32(zero_point);
        let perm = _mm256_setr_epi32(0, 4, 2, 6, 1, 5, 3, 7);

        let src_ptr = input.as_ptr();
        let dst_ptr = dst.as_mut_ptr();
        let mut i = 0usize;

        while i + 32 <= len {
            // SAFETY: Loop guard ensures `i + 32 <= len <= input.len()` and `dst.len()`.
            unsafe {
                let q0 = quant8(_mm256_loadu_ps(src_ptr.add(i)), vscale, vmin, vmax, vzp);
                let q1 = quant8(_mm256_loadu_ps(src_ptr.add(i + 8)), vscale, vmin, vmax, vzp);
                let q2 = quant8(
                    _mm256_loadu_ps(src_ptr.add(i + 16)),
                    vscale,
                    vmin,
                    vmax,
                    vzp,
                );
                let q3 = quant8(
                    _mm256_loadu_ps(src_ptr.add(i + 24)),
                    vscale,
                    vmin,
                    vmax,
                    vzp,
                );
                let out32 = pack32_i32_to_i8(q0, q1, q2, q3, perm);
                _mm256_storeu_si256(dst_ptr.add(i) as *mut __m256i, out32);
            }
            i += 32;
        }

        while i + 8 <= len {
            // SAFETY: Loop guard ensures `i + 8 <= len`.
            unsafe {
                let q = quant8(_mm256_loadu_ps(src_ptr.add(i)), vscale, vmin, vmax, vzp);
                let bytes = pack8_i32_to_u64(q);
                std::ptr::write_unaligned(dst_ptr.add(i) as *mut u64, bytes);
            }
            i += 8;
        }

        if i < len {
            super::quantize_scalar_1(&input[i..len], scale, zero_point, &mut dst[i..len]);
        }
    }

    /// Specialized 3-channel RGB quantizer: 24 floats (8 RGB pixels) per iteration via
    /// 3 pre-tiled 8-float scale vectors (`lcm(3, 8) = 24`).
    #[target_feature(enable = "avx2")]
    pub unsafe fn quantize_3(input: &[f32], scales: [f32; 3], zero_point: i32, dst: &mut [u8]) {
        let len = input.len().min(dst.len());
        let [r, g, b] = scales;
        let s0 = _mm256_setr_ps(r, g, b, r, g, b, r, g);
        let s1 = _mm256_setr_ps(b, r, g, b, r, g, b, r);
        let s2 = _mm256_setr_ps(g, b, r, g, b, r, g, b);
        let vmin = _mm256_set1_ps(-128.0 - zero_point as f32);
        let vmax = _mm256_set1_ps(127.0 - zero_point as f32);
        let vzp = _mm256_set1_epi32(zero_point);
        let perm = _mm256_setr_epi32(0, 4, 2, 6, 1, 5, 3, 7);
        let zero = _mm256_setzero_si256();

        let src_ptr = input.as_ptr();
        let dst_ptr = dst.as_mut_ptr();
        let mut i = 0usize;

        while i + 24 <= len {
            // SAFETY: Loop guard ensures `i + 24 <= len <= input.len()` and `dst.len()`.
            unsafe {
                let q0 = quant8(_mm256_loadu_ps(src_ptr.add(i)), s0, vmin, vmax, vzp);
                let q1 = quant8(_mm256_loadu_ps(src_ptr.add(i + 8)), s1, vmin, vmax, vzp);
                let q2 = quant8(_mm256_loadu_ps(src_ptr.add(i + 16)), s2, vmin, vmax, vzp);
                let out32 = pack32_i32_to_i8(q0, q1, q2, zero, perm);
                // Store bytes 0..16 (low lane) and 16..24 (low 64 bits of high lane).
                let lo16 = _mm256_castsi256_si128(out32);
                let hi16 = _mm256_extracti128_si256::<1>(out32);
                _mm_storeu_si128(dst_ptr.add(i) as *mut __m128i, lo16);
                let tail8 = _mm_cvtsi128_si64(hi16) as u64;
                std::ptr::write_unaligned(dst_ptr.add(i + 16) as *mut u64, tail8);
            }
            i += 24;
        }

        if i < len {
            super::quantize_scalar_n(&input[i..len], &scales, zero_point, &mut dst[i..len]);
        }
    }

    /// AVX2 per-channel quantizer when `scales.len()` is a non-zero multiple of 8 (e.g. LLM hidden
    /// sizes 896, 1024, 2048, 4096).
    #[target_feature(enable = "avx2")]
    pub unsafe fn quantize_mult8(input: &[f32], scales: &[f32], zero_point: i32, dst: &mut [u8]) {
        let len = input.len().min(dst.len());
        let n_scales = scales.len();
        let vmin = _mm256_set1_ps(-128.0 - zero_point as f32);
        let vmax = _mm256_set1_ps(127.0 - zero_point as f32);
        let vzp = _mm256_set1_epi32(zero_point);
        let perm = _mm256_setr_epi32(0, 4, 2, 6, 1, 5, 3, 7);
        let src_ptr = input.as_ptr();
        let sc_ptr = scales.as_ptr();
        let dst_ptr = dst.as_mut_ptr();

        let full = (len / n_scales) * n_scales;
        let mut base = 0usize;
        while base < full {
            let mut c = 0usize;
            while c + 32 <= n_scales {
                // SAFETY: `base + c + 32 <= full <= len` and `c + 32 <= n_scales`.
                unsafe {
                    let q0 = quant8(
                        _mm256_loadu_ps(src_ptr.add(base + c)),
                        _mm256_loadu_ps(sc_ptr.add(c)),
                        vmin,
                        vmax,
                        vzp,
                    );
                    let q1 = quant8(
                        _mm256_loadu_ps(src_ptr.add(base + c + 8)),
                        _mm256_loadu_ps(sc_ptr.add(c + 8)),
                        vmin,
                        vmax,
                        vzp,
                    );
                    let q2 = quant8(
                        _mm256_loadu_ps(src_ptr.add(base + c + 16)),
                        _mm256_loadu_ps(sc_ptr.add(c + 16)),
                        vmin,
                        vmax,
                        vzp,
                    );
                    let q3 = quant8(
                        _mm256_loadu_ps(src_ptr.add(base + c + 24)),
                        _mm256_loadu_ps(sc_ptr.add(c + 24)),
                        vmin,
                        vmax,
                        vzp,
                    );
                    let out32 = pack32_i32_to_i8(q0, q1, q2, q3, perm);
                    _mm256_storeu_si256(dst_ptr.add(base + c) as *mut __m256i, out32);
                }
                c += 32;
            }
            while c < n_scales {
                // SAFETY: `base + c + 8 <= full <= len` and `c + 8 <= n_scales`.
                unsafe {
                    let q = quant8(
                        _mm256_loadu_ps(src_ptr.add(base + c)),
                        _mm256_loadu_ps(sc_ptr.add(c)),
                        vmin,
                        vmax,
                        vzp,
                    );
                    let bytes = pack8_i32_to_u64(q);
                    std::ptr::write_unaligned(dst_ptr.add(base + c) as *mut u64, bytes);
                }
                c += 8;
            }
            base += n_scales;
        }

        if full < len {
            super::quantize_scalar_n(&input[full..len], scales, zero_point, &mut dst[full..len]);
        }
    }

    /// AVX2 hoisted 3-channel RGB scatter-gather quantizer (eliminates per-row constant setup).
    #[target_feature(enable = "avx2")]
    pub unsafe fn quantize_3_sg(
        input: &[f32],
        scales: [f32; 3],
        zero_point: i32,
        sg: &super::ScatterGatherMap,
        dst: &mut [u8],
    ) {
        let [r, g, b] = scales;
        let s0 = _mm256_setr_ps(r, g, b, r, g, b, r, g);
        let s1 = _mm256_setr_ps(b, r, g, b, r, g, b, r);
        let s2 = _mm256_setr_ps(g, b, r, g, b, r, g, b);
        let vmin = _mm256_set1_ps(-128.0 - zero_point as f32);
        let vmax = _mm256_set1_ps(127.0 - zero_point as f32);
        let vzp = _mm256_set1_epi32(zero_point);
        let perm = _mm256_setr_epi32(0, 4, 2, 6, 1, 5, 3, 7);
        let zero = _mm256_setzero_si256();
        let in_len = input.len();
        let dst_len = dst.len();

        for ((&so, &len), &doff) in sg
            .src_offsets
            .iter()
            .zip(sg.lengths.iter())
            .zip(sg.dst_offsets.iter())
        {
            let (s, d, l) = (so as usize, doff as usize, len as usize);
            if s.saturating_add(l) > in_len || d.saturating_add(l) > dst_len {
                continue;
            }
            if !s.is_multiple_of(3) {
                super::quantize_scalar_n_offset(
                    &input[s..s + l],
                    &scales,
                    s,
                    zero_point,
                    &mut dst[d..d + l],
                );
                continue;
            }
            // SAFETY: Bounds `s + l <= in_len` and `d + l <= dst_len` checked above.
            let src_ptr = unsafe { input.as_ptr().add(s) };
            let dst_ptr = unsafe { dst.as_mut_ptr().add(d) };
            let mut i = 0usize;
            while i + 24 <= l {
                unsafe {
                    let q0 = quant8(_mm256_loadu_ps(src_ptr.add(i)), s0, vmin, vmax, vzp);
                    let q1 = quant8(_mm256_loadu_ps(src_ptr.add(i + 8)), s1, vmin, vmax, vzp);
                    let q2 = quant8(_mm256_loadu_ps(src_ptr.add(i + 16)), s2, vmin, vmax, vzp);
                    let out32 = pack32_i32_to_i8(q0, q1, q2, zero, perm);
                    let lo16 = _mm256_castsi256_si128(out32);
                    let hi16 = _mm256_extracti128_si256::<1>(out32);
                    _mm_storeu_si128(dst_ptr.add(i) as *mut __m128i, lo16);
                    let tail8 = _mm_cvtsi128_si64(hi16) as u64;
                    std::ptr::write_unaligned(dst_ptr.add(i + 16) as *mut u64, tail8);
                }
                i += 24;
            }
            if i < l {
                super::quantize_scalar_n(
                    &input[s + i..s + l],
                    &scales,
                    zero_point,
                    &mut dst[d + i..d + l],
                );
            }
        }
    }

    /// AVX2 exact signed-int8 argmax + min + max in a single 32-byte/cycle pass.
    /// Breaks ties strictly by lowest index (identical to scalar `if v > best`).
    #[target_feature(enable = "avx2")]
    pub unsafe fn argmax_i8_min_max(raw: &[u8]) -> Option<(usize, i8, i8)> {
        if raw.is_empty() {
            return None;
        }
        let len = raw.len();
        let ptr = raw.as_ptr();
        let mut best_idx = 0usize;
        let mut best_val = raw[0] as i8;
        let mut vmin_vec = _mm256_set1_epi8(best_val);
        let mut vmax_vec = _mm256_set1_epi8(best_val);
        let mut i = 0usize;

        while i + 32 <= len {
            // SAFETY: Loop guard ensures `i + 32 <= len`.
            unsafe {
                let v = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
                vmin_vec = _mm256_min_epi8(vmin_vec, v);
                let gt = _mm256_cmpgt_epi8(v, vmax_vec);
                let mask = _mm256_movemask_epi8(gt) as u32;
                if mask != 0 {
                    // Rare branch (~log(N) times total across 151,936 elements): scan this 32-byte lane.
                    let mut m = mask;
                    while m != 0 {
                        let bit = m.trailing_zeros() as usize;
                        let val = *ptr.add(i + bit) as i8;
                        if val > best_val {
                            best_val = val;
                            best_idx = i + bit;
                        }
                        m &= m - 1;
                    }
                    vmax_vec = _mm256_set1_epi8(best_val);
                }
            }
            i += 32;
        }

        let mut min_arr = [0i8; 32];
        // SAFETY: `min_arr` is 32 bytes.
        unsafe {
            _mm256_storeu_si256(min_arr.as_mut_ptr() as *mut __m256i, vmin_vec);
        }
        let mut min_val = min_arr[0];
        for &x in &min_arr[1..] {
            if x < min_val {
                min_val = x;
            }
        }
        while i < len {
            let val = raw[i] as i8;
            if val < min_val {
                min_val = val;
            }
            if val > best_val {
                best_val = val;
                best_idx = i;
            }
            i += 1;
        }
        Some((best_idx, min_val, best_val))
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn dequantize_1_into(raw: &[u8], scale: f32, zero_point: i32, out: &mut [f32]) {
        let len = raw.len().min(out.len());
        let vscale = _mm256_set1_ps(scale);
        let vzp = _mm256_set1_epi32(zero_point);
        let src_ptr = raw.as_ptr();
        let dst_ptr = out.as_mut_ptr();
        let mut i = 0usize;

        while i + 8 <= len {
            // SAFETY: Loop guard ensures `i + 8 <= len <= raw.len()` and `out.len()`.
            unsafe {
                let v8 = _mm_loadl_epi64(src_ptr.add(i) as *const __m128i);
                let i32s = _mm256_cvtepi8_epi32(v8);
                let diff = _mm256_sub_epi32(i32s, vzp);
                let f32s = _mm256_mul_ps(_mm256_cvtepi32_ps(diff), vscale);
                _mm256_storeu_ps(dst_ptr.add(i), f32s);
            }
            i += 8;
        }

        if i < len {
            super::dequantize_scalar_1_into(&raw[i..len], scale, zero_point, &mut out[i..len]);
        }
    }

    /// AVX2 per-channel dequantizer when `scales.len()` is a non-zero multiple of 8 (e.g. 64, 80).
    #[target_feature(enable = "avx2")]
    pub unsafe fn dequantize_mult8_into(
        raw: &[u8],
        scales: &[f32],
        zero_point: i32,
        out: &mut [f32],
    ) {
        let len = raw.len().min(out.len());
        let n_scales = scales.len();
        let vzp = _mm256_set1_epi32(zero_point);
        let sc_ptr = scales.as_ptr();
        let src_ptr = raw.as_ptr();
        let dst_ptr = out.as_mut_ptr();

        let full = (len / n_scales) * n_scales;
        let mut base = 0usize;
        while base < full {
            let mut c = 0usize;
            while c < n_scales {
                // SAFETY: `base + c + 8 <= full <= len` and `c + 8 <= n_scales`.
                unsafe {
                    let v8 = _mm_loadl_epi64(src_ptr.add(base + c) as *const __m128i);
                    let i32s = _mm256_cvtepi8_epi32(v8);
                    let diff = _mm256_sub_epi32(i32s, vzp);
                    let vscale = _mm256_loadu_ps(sc_ptr.add(c));
                    let f32s = _mm256_mul_ps(_mm256_cvtepi32_ps(diff), vscale);
                    _mm256_storeu_ps(dst_ptr.add(base + c), f32s);
                }
                c += 8;
            }
            base += n_scales;
        }

        if full < len {
            super::dequantize_scalar_n_into(
                &raw[full..len],
                scales,
                zero_point,
                &mut out[full..len],
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod avx512 {
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn quant16_pack(
        v: __m512,
        vscale: __m512,
        vmin: __m512,
        vmax: __m512,
        vzp: __m512i,
    ) -> __m128i {
        // SAFETY: Caller guarantees AVX-512F + AVX-512BW + AVX-512VL target features.
        unsafe {
            let qf = _mm512_div_ps(v, vscale);
            let clamped = _mm512_min_ps(_mm512_max_ps(qf, vmin), vmax);
            let qi = _mm512_add_epi32(_mm512_cvtps_epi32(clamped), vzp);
            _mm512_cvtsepi32_epi8(qi)
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn quantize_1(input: &[f32], scale: f32, zero_point: i32, dst: &mut [u8]) {
        let len = input.len().min(dst.len());
        let vscale = _mm512_set1_ps(scale);
        let vmin = _mm512_set1_ps(-128.0 - zero_point as f32);
        let vmax = _mm512_set1_ps(127.0 - zero_point as f32);
        let vzp = _mm512_set1_epi32(zero_point);
        let src_ptr = input.as_ptr();
        let dst_ptr = dst.as_mut_ptr();
        let mut i = 0usize;

        while i + 64 <= len {
            unsafe {
                let p0 = quant16_pack(_mm512_loadu_ps(src_ptr.add(i)), vscale, vmin, vmax, vzp);
                let p1 = quant16_pack(
                    _mm512_loadu_ps(src_ptr.add(i + 16)),
                    vscale,
                    vmin,
                    vmax,
                    vzp,
                );
                let p2 = quant16_pack(
                    _mm512_loadu_ps(src_ptr.add(i + 32)),
                    vscale,
                    vmin,
                    vmax,
                    vzp,
                );
                let p3 = quant16_pack(
                    _mm512_loadu_ps(src_ptr.add(i + 48)),
                    vscale,
                    vmin,
                    vmax,
                    vzp,
                );
                _mm_storeu_si128(dst_ptr.add(i) as *mut __m128i, p0);
                _mm_storeu_si128(dst_ptr.add(i + 16) as *mut __m128i, p1);
                _mm_storeu_si128(dst_ptr.add(i + 32) as *mut __m128i, p2);
                _mm_storeu_si128(dst_ptr.add(i + 48) as *mut __m128i, p3);
            }
            i += 64;
        }
        while i + 16 <= len {
            unsafe {
                let p = quant16_pack(_mm512_loadu_ps(src_ptr.add(i)), vscale, vmin, vmax, vzp);
                _mm_storeu_si128(dst_ptr.add(i) as *mut __m128i, p);
            }
            i += 16;
        }
        if i < len {
            unsafe {
                super::avx2::quantize_1(&input[i..len], scale, zero_point, &mut dst[i..len]);
            }
        }
    }

    /// AVX-512 3-channel RGB quantizer: 48 floats (16 RGB pixels) per iteration via 3 pre-tiled
    /// 16-float scale vectors (`lcm(3, 16) = 48`), zero cross-lane shuffles (`vpmovsdb`).
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn quantize_3(input: &[f32], scales: [f32; 3], zero_point: i32, dst: &mut [u8]) {
        let len = input.len().min(dst.len());
        let [r, g, b] = scales;
        let s0 = _mm512_setr_ps(r, g, b, r, g, b, r, g, b, r, g, b, r, g, b, r);
        let s1 = _mm512_setr_ps(g, b, r, g, b, r, g, b, r, g, b, r, g, b, r, g);
        let s2 = _mm512_setr_ps(b, r, g, b, r, g, b, r, g, b, r, g, b, r, g, b);
        let vmin = _mm512_set1_ps(-128.0 - zero_point as f32);
        let vmax = _mm512_set1_ps(127.0 - zero_point as f32);
        let vzp = _mm512_set1_epi32(zero_point);
        let src_ptr = input.as_ptr();
        let dst_ptr = dst.as_mut_ptr();
        let mut i = 0usize;

        while i + 48 <= len {
            unsafe {
                let p0 = quant16_pack(_mm512_loadu_ps(src_ptr.add(i)), s0, vmin, vmax, vzp);
                let p1 = quant16_pack(_mm512_loadu_ps(src_ptr.add(i + 16)), s1, vmin, vmax, vzp);
                let p2 = quant16_pack(_mm512_loadu_ps(src_ptr.add(i + 32)), s2, vmin, vmax, vzp);
                _mm_storeu_si128(dst_ptr.add(i) as *mut __m128i, p0);
                _mm_storeu_si128(dst_ptr.add(i + 16) as *mut __m128i, p1);
                _mm_storeu_si128(dst_ptr.add(i + 32) as *mut __m128i, p2);
            }
            i += 48;
        }
        if i < len {
            unsafe {
                super::avx2::quantize_3(&input[i..len], scales, zero_point, &mut dst[i..len]);
            }
        }
    }

    /// AVX-512 hoisted 3-channel RGB scatter-gather quantizer (`224x224x3` = 14 exact 48-float
    /// chunks per row with zero tail and zero per-row constant setup).
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn quantize_3_sg(
        input: &[f32],
        scales: [f32; 3],
        zero_point: i32,
        sg: &super::ScatterGatherMap,
        dst: &mut [u8],
    ) {
        let [r, g, b] = scales;
        let s0 = _mm512_setr_ps(r, g, b, r, g, b, r, g, b, r, g, b, r, g, b, r);
        let s1 = _mm512_setr_ps(g, b, r, g, b, r, g, b, r, g, b, r, g, b, r, g);
        let s2 = _mm512_setr_ps(b, r, g, b, r, g, b, r, g, b, r, g, b, r, g, b);
        let vmin = _mm512_set1_ps(-128.0 - zero_point as f32);
        let vmax = _mm512_set1_ps(127.0 - zero_point as f32);
        let vzp = _mm512_set1_epi32(zero_point);
        let in_len = input.len();
        let dst_len = dst.len();

        for ((&so, &len), &doff) in sg
            .src_offsets
            .iter()
            .zip(sg.lengths.iter())
            .zip(sg.dst_offsets.iter())
        {
            let (s, d, l) = (so as usize, doff as usize, len as usize);
            if s.saturating_add(l) > in_len || d.saturating_add(l) > dst_len {
                continue;
            }
            if !s.is_multiple_of(3) {
                super::quantize_scalar_n_offset(
                    &input[s..s + l],
                    &scales,
                    s,
                    zero_point,
                    &mut dst[d..d + l],
                );
                continue;
            }
            let src_ptr = unsafe { input.as_ptr().add(s) };
            let dst_ptr = unsafe { dst.as_mut_ptr().add(d) };
            let mut i = 0usize;
            while i + 48 <= l {
                unsafe {
                    let p0 = quant16_pack(_mm512_loadu_ps(src_ptr.add(i)), s0, vmin, vmax, vzp);
                    let p1 =
                        quant16_pack(_mm512_loadu_ps(src_ptr.add(i + 16)), s1, vmin, vmax, vzp);
                    let p2 =
                        quant16_pack(_mm512_loadu_ps(src_ptr.add(i + 32)), s2, vmin, vmax, vzp);
                    _mm_storeu_si128(dst_ptr.add(i) as *mut __m128i, p0);
                    _mm_storeu_si128(dst_ptr.add(i + 16) as *mut __m128i, p1);
                    _mm_storeu_si128(dst_ptr.add(i + 32) as *mut __m128i, p2);
                }
                i += 48;
            }
            if i < l {
                unsafe {
                    super::avx2::quantize_3(
                        &input[s + i..s + l],
                        scales,
                        zero_point,
                        &mut dst[d + i..d + l],
                    );
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn quantize_mult16(input: &[f32], scales: &[f32], zero_point: i32, dst: &mut [u8]) {
        let len = input.len().min(dst.len());
        let n_scales = scales.len();
        let vmin = _mm512_set1_ps(-128.0 - zero_point as f32);
        let vmax = _mm512_set1_ps(127.0 - zero_point as f32);
        let vzp = _mm512_set1_epi32(zero_point);
        let src_ptr = input.as_ptr();
        let sc_ptr = scales.as_ptr();
        let dst_ptr = dst.as_mut_ptr();

        let full = (len / n_scales) * n_scales;
        let mut base = 0usize;
        while base < full {
            let mut c = 0usize;
            while c + 64 <= n_scales {
                unsafe {
                    let p0 = quant16_pack(
                        _mm512_loadu_ps(src_ptr.add(base + c)),
                        _mm512_loadu_ps(sc_ptr.add(c)),
                        vmin,
                        vmax,
                        vzp,
                    );
                    let p1 = quant16_pack(
                        _mm512_loadu_ps(src_ptr.add(base + c + 16)),
                        _mm512_loadu_ps(sc_ptr.add(c + 16)),
                        vmin,
                        vmax,
                        vzp,
                    );
                    let p2 = quant16_pack(
                        _mm512_loadu_ps(src_ptr.add(base + c + 32)),
                        _mm512_loadu_ps(sc_ptr.add(c + 32)),
                        vmin,
                        vmax,
                        vzp,
                    );
                    let p3 = quant16_pack(
                        _mm512_loadu_ps(src_ptr.add(base + c + 48)),
                        _mm512_loadu_ps(sc_ptr.add(c + 48)),
                        vmin,
                        vmax,
                        vzp,
                    );
                    _mm_storeu_si128(dst_ptr.add(base + c) as *mut __m128i, p0);
                    _mm_storeu_si128(dst_ptr.add(base + c + 16) as *mut __m128i, p1);
                    _mm_storeu_si128(dst_ptr.add(base + c + 32) as *mut __m128i, p2);
                    _mm_storeu_si128(dst_ptr.add(base + c + 48) as *mut __m128i, p3);
                }
                c += 64;
            }
            while c < n_scales {
                unsafe {
                    let p = quant16_pack(
                        _mm512_loadu_ps(src_ptr.add(base + c)),
                        _mm512_loadu_ps(sc_ptr.add(c)),
                        vmin,
                        vmax,
                        vzp,
                    );
                    _mm_storeu_si128(dst_ptr.add(base + c) as *mut __m128i, p);
                }
                c += 16;
            }
            base += n_scales;
        }
        if full < len {
            super::quantize_scalar_n(&input[full..len], scales, zero_point, &mut dst[full..len]);
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn dequantize_1_into(raw: &[u8], scale: f32, zero_point: i32, out: &mut [f32]) {
        let len = raw.len().min(out.len());
        let vscale = _mm512_set1_ps(scale);
        let vzp = _mm512_set1_epi32(zero_point);
        let src_ptr = raw.as_ptr();
        let dst_ptr = out.as_mut_ptr();
        let mut i = 0usize;

        while i + 16 <= len {
            unsafe {
                let v16 = _mm_loadu_si128(src_ptr.add(i) as *const __m128i);
                let i32s = _mm512_cvtepi8_epi32(v16);
                let diff = _mm512_sub_epi32(i32s, vzp);
                let f32s = _mm512_mul_ps(_mm512_cvtepi32_ps(diff), vscale);
                _mm512_storeu_ps(dst_ptr.add(i), f32s);
            }
            i += 16;
        }
        if i < len {
            unsafe {
                super::avx2::dequantize_1_into(&raw[i..len], scale, zero_point, &mut out[i..len]);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn dequantize_mult16_into(
        raw: &[u8],
        scales: &[f32],
        zero_point: i32,
        out: &mut [f32],
    ) {
        let len = raw.len().min(out.len());
        let n_scales = scales.len();
        let vzp = _mm512_set1_epi32(zero_point);
        let sc_ptr = scales.as_ptr();
        let src_ptr = raw.as_ptr();
        let dst_ptr = out.as_mut_ptr();

        let full = (len / n_scales) * n_scales;
        let mut base = 0usize;
        while base < full {
            let mut c = 0usize;
            while c < n_scales {
                unsafe {
                    let v16 = _mm_loadu_si128(src_ptr.add(base + c) as *const __m128i);
                    let i32s = _mm512_cvtepi8_epi32(v16);
                    let diff = _mm512_sub_epi32(i32s, vzp);
                    let vscale = _mm512_loadu_ps(sc_ptr.add(c));
                    let f32s = _mm512_mul_ps(_mm512_cvtepi32_ps(diff), vscale);
                    _mm512_storeu_ps(dst_ptr.add(base + c), f32s);
                }
                c += 16;
            }
            base += n_scales;
        }
        if full < len {
            super::dequantize_scalar_n_into(
                &raw[full..len],
                scales,
                zero_point,
                &mut out[full..len],
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod f16c {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,f16c")]
    pub unsafe fn pack_f32_to_f16(input: &[f32], dst_bytes: &mut [u8]) {
        let n = input.len().min(dst_bytes.len() / 2);
        let src_ptr = input.as_ptr();
        let dst_ptr = dst_bytes.as_mut_ptr();
        let mut i = 0usize;
        while i + 8 <= n {
            unsafe {
                let v = _mm256_loadu_ps(src_ptr.add(i));
                let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(v);
                _mm_storeu_si128(dst_ptr.add(i * 2) as *mut __m128i, h);
            }
            i += 8;
        }
        while i < n {
            let le = super::f32_to_f16_bits(input[i]).to_le_bytes();
            dst_bytes[i * 2] = le[0];
            dst_bytes[i * 2 + 1] = le[1];
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,f16c")]
    pub unsafe fn unpack_f16_to_f32_into(raw_bytes: &[u8], out: &mut [f32]) {
        let n = (raw_bytes.len() / 2).min(out.len());
        let src_ptr = raw_bytes.as_ptr();
        let dst_ptr = out.as_mut_ptr();
        let mut i = 0usize;
        while i + 8 <= n {
            unsafe {
                let h = _mm_loadu_si128(src_ptr.add(i * 2) as *const __m128i);
                let v = _mm256_cvtph_ps(h);
                _mm256_storeu_ps(dst_ptr.add(i), v);
            }
            i += 8;
        }
        while i < n {
            out[i] = super::f16_bits_to_f32(u16::from_le_bytes([
                raw_bytes[i * 2],
                raw_bytes[i * 2 + 1],
            ]));
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx512() -> bool {
    std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vl")
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_f16c() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("f16c")
}

/// Exact signed-int8 argmax + min + max (strictly lowest-index tie breaking).
/// Used for zero-dequant greedy LLM/VLM decode when output logits are per-tensor INT8 with `scale > 0`.
pub fn argmax_i8_min_max(raw: &[u8]) -> Option<(usize, i8, i8)> {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: Runtime feature check confirmed AVX2 support.
        #[allow(unsafe_code)]
        return unsafe { avx2::argmax_i8_min_max(raw) };
    }
    if raw.is_empty() {
        return None;
    }
    let mut best_idx = 0usize;
    let mut best_val = raw[0] as i8;
    let mut min_val = best_val;
    for (i, &b) in raw.iter().enumerate().skip(1) {
        let v = b as i8;
        if v < min_val {
            min_val = v;
        }
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    Some((best_idx, min_val, best_val))
}

/// Quantize contiguous FP32 slice into INT8 (`u8` raw bytes) using exact `v / scale` and
/// round-to-nearest-even.
pub fn quantize_f32_to_i8(input: &[f32], scales: &[f32], zero_point: i32, dst: &mut [u8]) {
    let n_scales = scales.len();
    if n_scales <= 1 {
        let scale = if n_scales == 1 { scales[0] } else { 1.0 };
        #[cfg(target_arch = "x86_64")]
        if has_avx512() {
            // SAFETY: Runtime feature check confirmed AVX-512F/BW/VL support.
            #[allow(unsafe_code)]
            unsafe {
                avx512::quantize_1(input, scale, zero_point, dst);
            }
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            // SAFETY: Runtime feature check confirmed AVX2 support.
            #[allow(unsafe_code)]
            unsafe {
                avx2::quantize_1(input, scale, zero_point, dst);
            }
            return;
        }
        quantize_scalar_1(input, scale, zero_point, dst);
    } else if n_scales == 3 {
        #[cfg(target_arch = "x86_64")]
        if has_avx512() {
            // SAFETY: Runtime feature check confirmed AVX-512F/BW/VL support.
            #[allow(unsafe_code)]
            unsafe {
                avx512::quantize_3(input, [scales[0], scales[1], scales[2]], zero_point, dst);
            }
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            // SAFETY: Runtime feature check confirmed AVX2 support.
            #[allow(unsafe_code)]
            unsafe {
                avx2::quantize_3(input, [scales[0], scales[1], scales[2]], zero_point, dst);
            }
            return;
        }
        quantize_scalar_n(input, scales, zero_point, dst);
    } else if n_scales.is_multiple_of(16) {
        #[cfg(target_arch = "x86_64")]
        if has_avx512() {
            // SAFETY: Runtime feature check confirmed AVX-512F/BW/VL support.
            #[allow(unsafe_code)]
            unsafe {
                avx512::quantize_mult16(input, scales, zero_point, dst);
            }
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            // SAFETY: Runtime feature check confirmed AVX2 support.
            #[allow(unsafe_code)]
            unsafe {
                avx2::quantize_mult8(input, scales, zero_point, dst);
            }
            return;
        }
        quantize_scalar_n(input, scales, zero_point, dst);
    } else if n_scales.is_multiple_of(8) {
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            // SAFETY: Runtime feature check confirmed AVX2 support.
            #[allow(unsafe_code)]
            unsafe {
                avx2::quantize_mult8(input, scales, zero_point, dst);
            }
            return;
        }
        quantize_scalar_n(input, scales, zero_point, dst);
    } else {
        quantize_scalar_n(input, scales, zero_point, dst);
    }
}

/// Quantize a `[seq_len, channels]` FP32 embedding matrix into the 64-channel tiled INT8 layout
/// `[channels / 64, seq_len, 64]` expected by MXQv8 dynamic-sequence LLM/VLM graphs.
///
/// Offset formula verified on live ARIES silicon:
/// `dst[(c / 64) * (seq_len * 64) + t * 64 + (c % 64)] = quant(input[t * channels + c], scales[c])`.
pub fn quantize_f32_to_i8_tiled64(
    input: &[f32],
    scales: &[f32],
    zero_point: i32,
    seq_len: usize,
    channels: usize,
    dst: &mut [u8],
) {
    if seq_len <= 1 || channels == 0 || !channels.is_multiple_of(64) {
        quantize_f32_to_i8(input, scales, zero_point, dst);
        return;
    }
    let tiles = channels / 64;
    let tile_stride = seq_len * 64;
    let per_channel = scales.len() >= channels;
    let uniform_scale = if scales.is_empty() { 1.0 } else { scales[0] };

    for t in 0..seq_len {
        let row_src = t * channels;
        for tile in 0..tiles {
            let c0 = tile * 64;
            let src_slice = &input[row_src + c0..row_src + c0 + 64];
            let dst_off = tile * tile_stride + t * 64;
            let dst_slice = &mut dst[dst_off..dst_off + 64];
            if per_channel {
                quantize_f32_to_i8(src_slice, &scales[c0..c0 + 64], zero_point, dst_slice);
            } else {
                quantize_f32_to_i8(src_slice, &[uniform_scale], zero_point, dst_slice);
            }
        }
    }
}

/// Scatter-quantize FP32 logical tensor into a padded INT8 DMA buffer according to `sg`.
pub fn quantize_f32_to_i8_sg(
    input: &[f32],
    scales: &[f32],
    zero_point: i32,
    sg: &ScatterGatherMap,
    dst: &mut [u8],
) {
    let n_scales = scales.len();
    #[cfg(target_arch = "x86_64")]
    let use_avx512 = has_avx512();
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = has_avx2();

    if n_scales <= 1 {
        let scale = if n_scales == 1 { scales[0] } else { 1.0 };
        for ((&so, &len), &doff) in sg
            .src_offsets
            .iter()
            .zip(sg.lengths.iter())
            .zip(sg.dst_offsets.iter())
        {
            let (s, d, l) = (so as usize, doff as usize, len as usize);
            if s.saturating_add(l) <= input.len() && d.saturating_add(l) <= dst.len() {
                #[cfg(target_arch = "x86_64")]
                if use_avx512 {
                    // SAFETY: Runtime feature check confirmed AVX-512F/BW/VL support.
                    #[allow(unsafe_code)]
                    unsafe {
                        avx512::quantize_1(&input[s..s + l], scale, zero_point, &mut dst[d..d + l]);
                    }
                    continue;
                }
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    // SAFETY: Runtime feature check confirmed AVX2 support.
                    #[allow(unsafe_code)]
                    unsafe {
                        avx2::quantize_1(&input[s..s + l], scale, zero_point, &mut dst[d..d + l]);
                    }
                    continue;
                }
                quantize_scalar_1(&input[s..s + l], scale, zero_point, &mut dst[d..d + l]);
            }
        }
    } else if n_scales == 3 {
        #[cfg(target_arch = "x86_64")]
        {
            let rgb = [scales[0], scales[1], scales[2]];
            if use_avx512 {
                // SAFETY: Runtime feature check confirmed AVX-512F/BW/VL support.
                #[allow(unsafe_code)]
                unsafe {
                    avx512::quantize_3_sg(input, rgb, zero_point, sg, dst);
                }
                return;
            }
            if use_avx2 {
                // SAFETY: Runtime feature check confirmed AVX2 support.
                #[allow(unsafe_code)]
                unsafe {
                    avx2::quantize_3_sg(input, rgb, zero_point, sg, dst);
                }
                return;
            }
        }
        for ((&so, &len), &doff) in sg
            .src_offsets
            .iter()
            .zip(sg.lengths.iter())
            .zip(sg.dst_offsets.iter())
        {
            let (s, d, l) = (so as usize, doff as usize, len as usize);
            if s.saturating_add(l) <= input.len() && d.saturating_add(l) <= dst.len() {
                if s.is_multiple_of(3) {
                    quantize_scalar_n(&input[s..s + l], scales, zero_point, &mut dst[d..d + l]);
                } else {
                    quantize_scalar_n_offset(
                        &input[s..s + l],
                        scales,
                        s,
                        zero_point,
                        &mut dst[d..d + l],
                    );
                }
            }
        }
    } else {
        for ((&so, &len), &doff) in sg
            .src_offsets
            .iter()
            .zip(sg.lengths.iter())
            .zip(sg.dst_offsets.iter())
        {
            let (s, d, l) = (so as usize, doff as usize, len as usize);
            if s.saturating_add(l) <= input.len() && d.saturating_add(l) <= dst.len() {
                if s.is_multiple_of(n_scales) {
                    quantize_f32_to_i8(&input[s..s + l], scales, zero_point, &mut dst[d..d + l]);
                } else {
                    quantize_scalar_n_offset(
                        &input[s..s + l],
                        scales,
                        s,
                        zero_point,
                        &mut dst[d..d + l],
                    );
                }
            }
        }
    }
}

/// Dequantize contiguous INT8 bytes directly into caller-provided FP32 output slice.
pub fn dequantize_i8_to_f32_into(raw: &[u8], scales: &[f32], zero_point: i32, out: &mut [f32]) {
    let n_scales = scales.len();
    if n_scales <= 1 {
        let scale = if n_scales == 1 { scales[0] } else { 1.0 };
        #[cfg(target_arch = "x86_64")]
        if has_avx512() {
            // SAFETY: Runtime feature check confirmed AVX-512F/BW/VL support.
            #[allow(unsafe_code)]
            unsafe {
                avx512::dequantize_1_into(raw, scale, zero_point, out);
            }
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            // SAFETY: Runtime feature check confirmed AVX2 support.
            #[allow(unsafe_code)]
            unsafe {
                avx2::dequantize_1_into(raw, scale, zero_point, out);
            }
            return;
        }
        dequantize_scalar_1_into(raw, scale, zero_point, out);
    } else if n_scales.is_multiple_of(16) {
        #[cfg(target_arch = "x86_64")]
        if has_avx512() {
            // SAFETY: Runtime feature check confirmed AVX-512F/BW/VL support.
            #[allow(unsafe_code)]
            unsafe {
                avx512::dequantize_mult16_into(raw, scales, zero_point, out);
            }
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            // SAFETY: Runtime feature check confirmed AVX2 support.
            #[allow(unsafe_code)]
            unsafe {
                avx2::dequantize_mult8_into(raw, scales, zero_point, out);
            }
            return;
        }
        dequantize_scalar_n_into(raw, scales, zero_point, out);
    } else if n_scales.is_multiple_of(8) {
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            // SAFETY: Runtime feature check confirmed AVX2 support.
            #[allow(unsafe_code)]
            unsafe {
                avx2::dequantize_mult8_into(raw, scales, zero_point, out);
            }
            return;
        }
        dequantize_scalar_n_into(raw, scales, zero_point, out);
    } else {
        dequantize_scalar_n_into(raw, scales, zero_point, out);
    }
}

/// Dequantize contiguous INT8 bytes into a newly allocated FP32 `Vec`.
pub fn dequantize_i8_to_f32(raw: &[u8], scales: &[f32], zero_point: i32) -> Vec<f32> {
    let mut out = vec![0.0f32; raw.len()];
    dequantize_i8_to_f32_into(raw, scales, zero_point, &mut out);
    out
}

/// Gather-dequantize padded INT8 DMA buffer directly into caller-provided logical FP32 slice.
pub fn dequantize_i8_to_f32_sg_into(
    raw: &[u8],
    sg: &ScatterGatherMap,
    scales: &[f32],
    zero_point: i32,
    out: &mut [f32],
) {
    let n_scales = scales.len();
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = has_avx2();
    let logical_len = out.len();

    if n_scales <= 1 {
        let scale = if n_scales == 1 { scales[0] } else { 1.0 };
        for ((&so, &len), &doff) in sg
            .src_offsets
            .iter()
            .zip(sg.lengths.iter())
            .zip(sg.dst_offsets.iter())
        {
            let (s, d, l) = (so as usize, doff as usize, len as usize);
            if s.saturating_add(l) <= raw.len() && d.saturating_add(l) <= logical_len {
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    // SAFETY: Runtime feature check confirmed AVX2 support.
                    #[allow(unsafe_code)]
                    unsafe {
                        avx2::dequantize_1_into(
                            &raw[s..s + l],
                            scale,
                            zero_point,
                            &mut out[d..d + l],
                        );
                    }
                    continue;
                }
                dequantize_scalar_1_into(&raw[s..s + l], scale, zero_point, &mut out[d..d + l]);
            }
        }
    } else if n_scales.is_multiple_of(8) {
        for ((&so, &len), &doff) in sg
            .src_offsets
            .iter()
            .zip(sg.lengths.iter())
            .zip(sg.dst_offsets.iter())
        {
            let (s, d, l) = (so as usize, doff as usize, len as usize);
            if s.saturating_add(l) <= raw.len() && d.saturating_add(l) <= logical_len {
                if d.is_multiple_of(n_scales) {
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        // SAFETY: Runtime feature check confirmed AVX2 support.
                        #[allow(unsafe_code)]
                        unsafe {
                            avx2::dequantize_mult8_into(
                                &raw[s..s + l],
                                scales,
                                zero_point,
                                &mut out[d..d + l],
                            );
                        }
                        continue;
                    }
                    dequantize_scalar_n_into(
                        &raw[s..s + l],
                        scales,
                        zero_point,
                        &mut out[d..d + l],
                    );
                } else {
                    dequantize_scalar_n_offset_into(
                        &raw[s..s + l],
                        scales,
                        d,
                        zero_point,
                        &mut out[d..d + l],
                    );
                }
            }
        }
    } else {
        for ((&so, &len), &doff) in sg
            .src_offsets
            .iter()
            .zip(sg.lengths.iter())
            .zip(sg.dst_offsets.iter())
        {
            let (s, d, l) = (so as usize, doff as usize, len as usize);
            if s.saturating_add(l) <= raw.len() && d.saturating_add(l) <= logical_len {
                if d.is_multiple_of(n_scales) {
                    dequantize_scalar_n_into(
                        &raw[s..s + l],
                        scales,
                        zero_point,
                        &mut out[d..d + l],
                    );
                } else {
                    dequantize_scalar_n_offset_into(
                        &raw[s..s + l],
                        scales,
                        d,
                        zero_point,
                        &mut out[d..d + l],
                    );
                }
            }
        }
    }
}

/// Gather-dequantize padded INT8 DMA buffer into a newly allocated logical FP32 `Vec`.
pub fn dequantize_i8_to_f32_sg(
    raw: &[u8],
    sg: &ScatterGatherMap,
    logical_len: usize,
    scales: &[f32],
    zero_point: i32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; logical_len];
    dequantize_i8_to_f32_sg_into(raw, sg, scales, zero_point, &mut out);
    out
}

/// Convert an IEEE-754 `f32` to IEEE-754 binary16 (`f16`) bits using round-to-nearest-even.
#[inline(always)]
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if mant == 0 {
            return sign | 0x7C00;
        }
        return sign | 0x7E00 | ((mant >> 13) as u16).max(1);
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -25 {
        return sign;
    }
    if unbiased < -14 {
        let full_mant = mant | 0x0080_0000;
        let shift = (-14 - unbiased) + 13;
        let half = 1u32 << (shift - 1);
        let rem_mask = (1u32 << shift) - 1;
        let rem = full_mant & rem_mask;
        let mut frac = full_mant >> shift;
        if rem > half || (rem == half && (frac & 1) != 0) {
            frac += 1;
        }
        return sign | (frac as u16);
    }

    let biased_exp = (unbiased + 15) as u32;
    let rem = mant & 0x1FFF;
    let mut frac = mant >> 13;
    if rem > 0x1000 || (rem == 0x1000 && (frac & 1) != 0) {
        frac += 1;
        if frac == 0x0400 {
            let next_exp = biased_exp + 1;
            if next_exp >= 31 {
                return sign | 0x7C00;
            }
            return sign | ((next_exp as u16) << 10);
        }
    }
    sign | ((biased_exp as u16) << 10) | (frac as u16)
}

/// Convert IEEE-754 binary16 (`f16`) bits into `f32`.
#[inline(always)]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    crate::safetensors::f16_to_f32(bits)
}

/// Pack contiguous FP32 elements into IEEE-754 binary16 little-endian bytes (`dtype_code == 0x8003`).
pub fn pack_f32_to_f16(input: &[f32], dst_bytes: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    if has_f16c() {
        // SAFETY: Runtime feature check confirmed AVX2 + F16C support.
        #[allow(unsafe_code)]
        unsafe {
            f16c::pack_f32_to_f16(input, dst_bytes);
        }
        return;
    }
    let n = input.len().min(dst_bytes.len() / 2);
    for (idx, &v) in input[..n].iter().enumerate() {
        let le = f32_to_f16_bits(v).to_le_bytes();
        dst_bytes[idx * 2] = le[0];
        dst_bytes[idx * 2 + 1] = le[1];
    }
}

/// Pack dynamic `[seq_len, channels]` FP32 embeddings into the 64-channel tiled IEEE-754 binary16
/// layout `[channels / 64, seq_len, 64]` expected by dynamic `dtype_code == 0x8003` inputs.
pub fn pack_f32_to_f16_tiled64(
    input: &[f32],
    seq_len: usize,
    channels: usize,
    dst_bytes: &mut [u8],
) {
    if seq_len <= 1 || channels < 64 || !channels.is_multiple_of(64) {
        pack_f32_to_f16(input, dst_bytes);
        return;
    }
    let blocks = channels / 64;
    for t in 0..seq_len {
        let row = &input[t * channels..(t + 1) * channels];
        for blk in 0..blocks {
            let c0 = blk * 64;
            let byte_off = (blk * seq_len + t) * 128;
            if byte_off + 128 <= dst_bytes.len() {
                pack_f32_to_f16(&row[c0..c0 + 64], &mut dst_bytes[byte_off..byte_off + 128]);
            }
        }
    }
}

/// Unpack contiguous IEEE-754 binary16 little-endian bytes (`dtype_code == 0x8003`) into FP32.
pub fn unpack_f16_to_f32_into(raw_bytes: &[u8], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_f16c() {
        // SAFETY: Runtime feature check confirmed AVX2 + F16C support.
        #[allow(unsafe_code)]
        unsafe {
            f16c::unpack_f16_to_f32_into(raw_bytes, out);
        }
        return;
    }
    let n = (raw_bytes.len() / 2).min(out.len());
    for (idx, dst) in out[..n].iter_mut().enumerate() {
        *dst = f16_bits_to_f32(u16::from_le_bytes([
            raw_bytes[idx * 2],
            raw_bytes[idx * 2 + 1],
        ]));
    }
}

/// Unpack tiled `[channels / 64, tokens, 64]` IEEE-754 binary16 outputs into row-major
/// `[tokens, channels]` FP32.
pub fn unpack_f16_to_f32_tiled64_into(
    raw_bytes: &[u8],
    tokens: usize,
    channels: usize,
    out: &mut [f32],
) {
    if tokens <= 1 || channels < 64 || !channels.is_multiple_of(64) {
        unpack_f16_to_f32_into(raw_bytes, out);
        return;
    }
    let blocks = channels / 64;
    for blk in 0..blocks {
        let c0 = blk * 64;
        for t in 0..tokens {
            let byte_off = (blk * tokens + t) * 128;
            let dst_base = t * channels + c0;
            if byte_off + 128 <= raw_bytes.len() && dst_base + 64 <= out.len() {
                unpack_f16_to_f32_into(
                    &raw_bytes[byte_off..byte_off + 128],
                    &mut out[dst_base..dst_base + 64],
                );
            }
        }
    }
}

/// Dequantize ALL `seq_len` rows of a dynamic `[seq_len, channels]` INT8 buffer (supporting
/// both 64-channel tiled `[C/64, seq_len, 64]` and linear `[seq_len, C]`) into row-major FP32.
pub fn dequantize_i8_to_f32_tiled64_all_into(
    raw: &[u8],
    scales: &[f32],
    zero_point: i32,
    seq_len: usize,
    channels: usize,
    tiled64: bool,
    out: &mut [f32],
) {
    let total = seq_len.saturating_mul(channels);
    if !tiled64 || seq_len <= 1 || channels < 64 || !channels.is_multiple_of(64) {
        let n = total.min(raw.len()).min(out.len());
        dequantize_i8_to_f32_into(&raw[..n], scales, zero_point, &mut out[..n]);
        return;
    }
    let blocks = channels / 64;
    let n_scales = scales.len().max(1);
    let per_channel_exact = scales.len() >= channels;
    for blk in 0..blocks {
        let c0 = blk * 64;
        for t in 0..seq_len {
            let src_off = (blk * seq_len + t) * 64;
            let dst_off = t * channels + c0;
            if src_off + 64 <= raw.len() && dst_off + 64 <= out.len() {
                if n_scales == 1 {
                    dequantize_i8_to_f32_into(
                        &raw[src_off..src_off + 64],
                        scales,
                        zero_point,
                        &mut out[dst_off..dst_off + 64],
                    );
                } else if per_channel_exact {
                    dequantize_i8_to_f32_into(
                        &raw[src_off..src_off + 64],
                        &scales[c0..c0 + 64],
                        zero_point,
                        &mut out[dst_off..dst_off + 64],
                    );
                } else {
                    dequantize_scalar_n_offset_into(
                        &raw[src_off..src_off + 64],
                        scales,
                        c0,
                        zero_point,
                        &mut out[dst_off..dst_off + 64],
                    );
                }
            }
        }
    }
}

/// Extract and dequantize the last token (`seq_len - 1`) from a dynamic `[seq_len, channels]` INT8
/// output buffer (supporting both 64-channel tiled `[C/64, seq_len, 64]` and linear `[seq_len, C]`).
pub fn dequantize_i8_to_f32_last_token_into(
    raw: &[u8],
    scales: &[f32],
    zero_point: i32,
    seq_len: usize,
    channels: usize,
    tiled64: bool,
    out: &mut [f32],
) {
    if seq_len <= 1 {
        let out_len = channels.min(out.len());
        dequantize_i8_to_f32_into(
            &raw[..channels.min(raw.len())],
            scales,
            zero_point,
            &mut out[..out_len],
        );
        return;
    }
    let last_t = seq_len - 1;
    if tiled64 && channels >= 64 && channels.is_multiple_of(64) {
        let blocks = channels / 64;
        let n_scales = scales.len().max(1);
        let per_channel_exact = scales.len() >= channels;
        for blk in 0..blocks {
            let src_off = (blk * seq_len + last_t) * 64;
            let dst_off = blk * 64;
            if src_off + 64 <= raw.len() && dst_off + 64 <= out.len() {
                if n_scales == 1 {
                    dequantize_i8_to_f32_into(
                        &raw[src_off..src_off + 64],
                        scales,
                        zero_point,
                        &mut out[dst_off..dst_off + 64],
                    );
                } else if per_channel_exact {
                    dequantize_i8_to_f32_into(
                        &raw[src_off..src_off + 64],
                        &scales[dst_off..dst_off + 64],
                        zero_point,
                        &mut out[dst_off..dst_off + 64],
                    );
                } else {
                    dequantize_scalar_n_offset_into(
                        &raw[src_off..src_off + 64],
                        scales,
                        dst_off,
                        zero_point,
                        &mut out[dst_off..dst_off + 64],
                    );
                }
            }
        }
    } else {
        let src_off = last_t * channels;
        let out_len = channels.min(out.len());
        if src_off + channels <= raw.len() {
            dequantize_i8_to_f32_into(
                &raw[src_off..src_off + channels],
                scales,
                zero_point,
                &mut out[..out_len],
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_floats(n: usize, lo: f32, hi: f32) -> Vec<f32> {
        let mut s: u64 = 0x1234_5678_9ABC_DEF0;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
                lo + u * (hi - lo)
            })
            .collect()
    }

    #[test]
    fn quantize_and_dequantize_bit_exact_parity() {
        // 1) 1-scale including exact half-to-even ties, saturation bounds, and non-multiple-of-32 tail
        let scale = 0.007874016f32;
        let mut input = vec![
            -200.0,
            -128.6 * scale,
            -128.4 * scale,
            -2.5 * scale,
            -1.5 * scale,
            -0.5 * scale,
            0.0,
            0.5 * scale,
            1.5 * scale,
            2.5 * scale,
            127.4 * scale,
            127.6 * scale,
            200.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        input.extend(lcg_floats(257, -1.5, 1.5));

        for zp in [0, -57, 32] {
            let mut dst_simd = vec![0u8; input.len()];
            let mut dst_ref = vec![0u8; input.len()];
            quantize_f32_to_i8(&input, &[scale], zp, &mut dst_simd);
            quantize_scalar_1(&input, scale, zp, &mut dst_ref);
            assert_eq!(dst_simd, dst_ref, "1-scale quant mismatch for zp={zp}");

            let mut out_simd = vec![0.0f32; dst_simd.len()];
            let mut out_ref = vec![0.0f32; dst_simd.len()];
            dequantize_i8_to_f32_into(&dst_simd, &[scale], zp, &mut out_simd);
            dequantize_scalar_1_into(&dst_simd, scale, zp, &mut out_ref);
            assert_eq!(out_simd, out_ref, "1-scale dequant mismatch for zp={zp}");
        }

        // 2) 3-scale RGB ImageNet scatter-gather (224x224x3 -> 224x256x3)
        let rgb_scales = [0.017707951f32, 0.019122623f32, 0.02078741f32];
        let img = lcg_floats(224 * 224 * 3, -2.5, 2.5);
        let sg = ScatterGatherMap {
            src_offsets: (0..224).map(|r| r * 672).collect(),
            lengths: vec![672; 224],
            dst_offsets: (0..224).map(|r| r * 768).collect(),
        };
        let mut sg_simd = vec![0u8; 224 * 768];
        let mut sg_ref = vec![0u8; 224 * 768];
        quantize_f32_to_i8_sg(&img, &rgb_scales, 0, &sg, &mut sg_simd);
        for r in 0..224 {
            let s = r * 672;
            let d = r * 768;
            quantize_scalar_n(&img[s..s + 672], &rgb_scales, 0, &mut sg_ref[d..d + 672]);
        }
        assert_eq!(sg_simd, sg_ref, "3-scale RGB scatter-gather mismatch");

        // 3) 3-scale with non-multiple-of-24 tail (e.g. 29 elements)
        let tail_in = lcg_floats(29, -2.0, 2.0);
        let mut tail_simd = vec![0u8; 29];
        let mut tail_ref = vec![0u8; 29];
        quantize_f32_to_i8(&tail_in, &rgb_scales, -12, &mut tail_simd);
        quantize_scalar_n(&tail_in, &rgb_scales, -12, &mut tail_ref);
        assert_eq!(tail_simd, tail_ref, "3-scale tail mismatch");

        // 4) 80-channel YOLO11s-style scatter-gather dequantization (stride 128 -> logical 80)
        let yolo_scales: Vec<f32> = (0..80).map(|i| 0.05 + i as f32 * 0.004).collect();
        let raw_yolo: Vec<u8> = (0..(16 * 128)).map(|i| ((i * 37) % 256) as u8).collect();
        let yolo_sg = ScatterGatherMap {
            src_offsets: (0..16).map(|r| r * 128).collect(),
            lengths: vec![80; 16],
            dst_offsets: (0..16).map(|r| r * 80).collect(),
        };
        let mut yolo_simd = vec![0.0f32; 16 * 80];
        let mut yolo_ref = vec![0.0f32; 16 * 80];
        dequantize_i8_to_f32_sg_into(&raw_yolo, &yolo_sg, &yolo_scales, -13, &mut yolo_simd);
        for r in 0..16 {
            let s = r * 128;
            let d = r * 80;
            dequantize_scalar_n_into(
                &raw_yolo[s..s + 80],
                &yolo_scales,
                -13,
                &mut yolo_ref[d..d + 80],
            );
        }
        assert_eq!(yolo_simd, yolo_ref, "80-channel YOLO dequant mismatch");

        // 5) 64-channel tiled [C/64, seq_len, 64] dynamic-seq LLM prefill packing
        let seq_len = 5usize;
        let channels = 128usize;
        let llm_scales: Vec<f32> = (0..channels).map(|c| 0.01 + (c as f32) * 0.001).collect();
        let mut llm_in = vec![0.0f32; seq_len * channels];
        for t in 0..seq_len {
            for c in 0..channels {
                llm_in[t * channels + c] = ((t * 17 + c) as f32 - 40.0) * llm_scales[c];
            }
        }
        let mut tiled = vec![0u8; seq_len * channels];
        quantize_f32_to_i8_tiled64(&llm_in, &llm_scales, 0, seq_len, channels, &mut tiled);
        for t in 0..seq_len {
            for c in 0..channels {
                let off = (c / 64) * (seq_len * 64) + t * 64 + (c % 64);
                let expected = quant_scalar_one(llm_in[t * channels + c], llm_scales[c], 0.0);
                assert_eq!(tiled[off], expected, "tiled64 mismatch at t={t} c={c}");
            }
        }

        let mut dyn_out = vec![0u8; 3 * 128];
        for blk in 0..2 {
            for k in 0..64 {
                dyn_out[(blk * 3 + 2) * 64 + k] = ((blk * 64 + k) as i8) as u8;
            }
        }
        let mut last = vec![0.0f32; 128];
        dequantize_i8_to_f32_last_token_into(&dyn_out, &[0.25], 0, 3, 128, true, &mut last);
        assert_eq!(last[0], 0.0);
        assert_eq!(last[70], 70.0 * 0.25);
    }

    #[test]
    fn fp16_0x8003_exhaustive_roundtrip_and_tiled64() {
        // Exhaustive round-trip across all 65,536 IEEE-754 binary16 bit patterns (non-NaN),
        // exercising both scalar helpers and batch F16C SIMD pack/unpack paths.
        let mut all_f16_bytes = vec![0u8; 65_536 * 2];
        for bits in 0u16..=u16::MAX {
            let le = bits.to_le_bytes();
            all_f16_bytes[(bits as usize) * 2] = le[0];
            all_f16_bytes[(bits as usize) * 2 + 1] = le[1];
        }
        let mut unpacked_simd = vec![0.0f32; 65_536];
        unpack_f16_to_f32_into(&all_f16_bytes, &mut unpacked_simd);
        let mut repacked_simd = vec![0u8; 65_536 * 2];
        pack_f32_to_f16(&unpacked_simd, &mut repacked_simd);
        for bits in 0u16..=u16::MAX {
            let f = f16_bits_to_f32(bits);
            let u_simd = unpacked_simd[bits as usize];
            let r_simd = u16::from_le_bytes([
                repacked_simd[(bits as usize) * 2],
                repacked_simd[(bits as usize) * 2 + 1],
            ]);
            if f.is_nan() {
                assert!(u_simd.is_nan());
                assert!(f16_bits_to_f32(f32_to_f16_bits(f)).is_nan());
                assert!(f16_bits_to_f32(r_simd).is_nan());
            } else {
                assert_eq!(u_simd.to_bits(), f.to_bits(), "unpack mismatch {bits:#06x}");
                assert_eq!(
                    f32_to_f16_bits(f),
                    bits,
                    "scalar f16 roundtrip mismatch for {bits:#06x} ({f})"
                );
                assert_eq!(
                    r_simd, bits,
                    "SIMD f16 roundtrip mismatch for {bits:#06x} ({f})"
                );
            }
        }

        // Spot-check round-to-nearest-even ties, subnormal boundary, and live silicon bit patterns.
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
        assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
        assert_eq!(f32_to_f16_bits(-1.0), 0xBC00);
        assert_eq!(f32_to_f16_bits(3.5625), 0x4320);
        assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xFC00);
        assert_eq!(f32_to_f16_bits(2.0f32.powi(-25)), 0x0000); // exact tie to even (0)
        assert_eq!(f32_to_f16_bits(2.0f32.powi(-25) * 1.001), 0x0001); // > half -> smallest subnormal
        assert_eq!(f32_to_f16_bits(1.0 + 2.0f32.powi(-11)), 0x3C00); // tie to even
        assert_eq!(f32_to_f16_bits(1.0 + 3.0 * 2.0f32.powi(-11)), 0x3C02); // tie to even

        // Tiled64 FP16 dynamic prefill packing & untiling round-trip.
        let channels = 128usize;
        for seq_len in [1usize, 3usize] {
            let mut inp = vec![0.0f32; seq_len * channels];
            for t in 0..seq_len {
                for c in 0..channels {
                    let v = ((t * 100 + c) as f32 - 120.0) * 0.015625; // exact in f16
                    inp[t * channels + c] = v;
                }
            }
            let mut packed = vec![0u8; seq_len * channels * 2];
            pack_f32_to_f16_tiled64(&inp, seq_len, channels, &mut packed);
            if seq_len == 3 {
                let off = (3 + 2) * 128 + 5 * 2; // blk=1, t=2, k=5 => c=69
                let expected_bits = f32_to_f16_bits(inp[2 * channels + 69]);
                assert_eq!(
                    u16::from_le_bytes([packed[off], packed[off + 1]]),
                    expected_bits
                );
            }
            let mut back = vec![0.0f32; seq_len * channels];
            unpack_f16_to_f32_tiled64_into(&packed, seq_len, channels, &mut back);
            assert_eq!(back, inp);
        }
    }

    #[test]
    fn argmax_i8_and_per_channel_llm_quant_parity() {
        assert_eq!(argmax_i8_min_max(&[]), None);
        assert_eq!(argmax_i8_min_max(&[0x80]), Some((0, -128, -128)));

        // Exact lowest-index tie-breaking across SIMD 32-byte lanes and scalar tail
        let mut v = vec![(-120i8) as u8; 1029];
        v[17] = (-125i8) as u8;
        v[63] = 42u8;
        v[500] = 99u8;
        v[777] = 99u8; // tie with idx 500 -> must keep 500!
        v[1028] = 99u8; // tie in tail -> must keep 500!
        assert_eq!(argmax_i8_min_max(&v), Some((500, -125, 99)));

        // Peak in tail after all 32-byte blocks
        v[1027] = 127u8;
        assert_eq!(argmax_i8_min_max(&v), Some((1027, -125, 127)));

        // All negative values (ensures signed comparison, NOT unsigned u8!)
        let neg: Vec<u8> = (-128i8..=-10i8).map(|x| x as u8).collect();
        assert_eq!(argmax_i8_min_max(&neg), Some((neg.len() - 1, -128, -10)));

        // Per-channel LLM hidden_size=896 (multiple of 64) quantization parity
        let hidden = 896usize;
        let scales: Vec<f32> = (0..hidden).map(|i| 0.005 + (i as f32) * 0.0001).collect();
        let inp = lcg_floats(hidden * 3, -1.2, 1.2);
        let mut q_simd = vec![0u8; inp.len()];
        let mut q_ref = vec![0u8; inp.len()];
        quantize_f32_to_i8(&inp, &scales, -3, &mut q_simd);
        quantize_scalar_n(&inp, &scales, -3, &mut q_ref);
        assert_eq!(q_simd, q_ref, "per-channel 896 quantize mismatch");
    }
}
