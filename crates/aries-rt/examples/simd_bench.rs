// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Reproducible release-mode microbenchmark comparing exact scalar baselines vs SIMD fast paths
//! (NEON on aarch64, AVX2/FMA/AVX-512/F16C on x86-64) across all host inference kernels:
//!
//! ```sh
//! cargo run --release -p aries-rt --example simd_bench
//! ```

use aries_rt::asr::{
    AudioWaveform, extract_whisper_log_mel_chunks_scalar,
    extract_whisper_log_mel_chunks_with_frames,
};
use aries_rt::quant::{
    argmax_i8_min_max, argmax_i8_min_max_scalar, dequantize_i8_to_f32_into,
    dequantize_i8_to_f32_scalar_into, pack_f32_to_f16, pack_f32_to_f16_scalar, quantize_f32_to_i8,
    quantize_f32_to_i8_dynamic, quantize_f32_to_i8_scalar, unpack_f16_to_f32_into,
    unpack_f16_to_f32_scalar_into,
};
use aries_rt::safetensors::{unpack_bf16_to_f32_into, unpack_bf16_to_f32_scalar_into};
use aries_rt::simd_ops::{
    self, RopeCosSinTable, fwht_blocks_inplace, gdn_recurrent_step_into, geglu_into,
    gqa_attention_decode_into, layer_norm_into, rms_norm_into, rope_inplace, softmax_inplace,
    swiglu_into,
};
use std::hint::black_box;
use std::time::Instant;

fn make_f32(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 4.0
        })
        .collect()
}

fn bench_us<F: FnMut()>(iters: usize, mut f: F) -> f64 {
    for _ in 0..(iters / 10).max(2) {
        f();
    }
    let t0 = Instant::now();
    for _ in 0..iters {
        f();
    }
    t0.elapsed().as_secs_f64() * 1_000_000.0 / (iters as f64)
}

fn print_row(name: &str, scalar_us: f64, simd_us: f64) {
    let speedup = if simd_us > 0.0 {
        scalar_us / simd_us
    } else {
        0.0
    };
    println!(
        "{:<42} {:>10.2} us {:>10.2} us {:>8.2}x",
        name, scalar_us, simd_us, speedup
    );
}

fn main() {
    println!(
        "=== ARIES Open Runtime Host Kernel Microbenchmark (arch={}) ===",
        std::env::consts::ARCH
    );
    println!(
        "{:<42} {:>13} {:>13} {:>9}",
        "Kernel / Workload", "Scalar", "SIMD/Fast", "Speedup"
    );
    println!("{}", "-".repeat(80));

    // 1. Per-tensor INT8 quantize (224x224x3 = 150,528 elems)
    let x_img = make_f32(150_528, 1);
    let mut q_dst = vec![0u8; x_img.len()];
    let sc_q1 = bench_us(200, || {
        quantize_f32_to_i8_scalar(
            black_box(&x_img),
            black_box(&[0.02]),
            0,
            black_box(&mut q_dst),
        );
    });
    let fm_q1 = bench_us(200, || {
        quantize_f32_to_i8(
            black_box(&x_img),
            black_box(&[0.02]),
            0,
            black_box(&mut q_dst),
        );
    });
    print_row("quantize_f32_to_i8 (150k per-tensor)", sc_q1, fm_q1);

    // 2. Per-channel INT8 quantize (64 tokens x 2048 hidden = 131,072 elems)
    let x_tok = make_f32(64 * 2048, 2);
    let scales_2048: Vec<f32> = (0..2048).map(|i| 0.01 + (i % 17) as f32 * 0.001).collect();
    let mut q_tok = vec![0u8; x_tok.len()];
    let sc_qn = bench_us(200, || {
        quantize_f32_to_i8_scalar(
            black_box(&x_tok),
            black_box(&scales_2048),
            0,
            black_box(&mut q_tok),
        );
    });
    let fm_qn = bench_us(200, || {
        quantize_f32_to_i8(
            black_box(&x_tok),
            black_box(&scales_2048),
            0,
            black_box(&mut q_tok),
        );
    });
    print_row("quantize_f32_to_i8 (64x2048 per-ch)", sc_qn, fm_qn);

    // 3. Dynamic symmetric INT8 quantize (4096 hidden)
    let x_4k = make_f32(4096, 3);
    let mut q_4k = vec![0u8; 4096];
    let sc_qdyn = bench_us(5000, || {
        let m = black_box(&x_4k).iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        let s = (m / 127.0).max(0.01);
        quantize_f32_to_i8_scalar(black_box(&x_4k), &[s], 0, black_box(&mut q_4k));
    });
    let fm_qdyn = bench_us(5000, || {
        black_box(quantize_f32_to_i8_dynamic(
            black_box(&x_4k),
            0.01,
            black_box(&mut q_4k),
        ));
    });
    print_row("quantize_f32_to_i8_dynamic (4096)", sc_qdyn, fm_qdyn);

    // 4. Dequantize INT8 -> FP32 (vocab 151,936 logits)
    let raw_vocab: Vec<u8> = (0..151_936).map(|i| ((i * 73) % 251) as u8).collect();
    let mut f32_vocab = vec![0.0f32; raw_vocab.len()];
    let sc_deq = bench_us(300, || {
        dequantize_i8_to_f32_scalar_into(
            black_box(&raw_vocab),
            &[0.125],
            0,
            black_box(&mut f32_vocab),
        );
    });
    let fm_deq = bench_us(300, || {
        dequantize_i8_to_f32_into(
            black_box(&raw_vocab),
            &[0.125],
            0,
            black_box(&mut f32_vocab),
        );
    });
    print_row("dequantize_i8_to_f32 (152k vocab)", sc_deq, fm_deq);

    // 5. Fused greedy INT8 argmax (vocab 151,936 logits)
    let sc_arg = bench_us(1000, || {
        black_box(argmax_i8_min_max_scalar(black_box(&raw_vocab)));
    });
    let fm_arg = bench_us(1000, || {
        black_box(argmax_i8_min_max(black_box(&raw_vocab)));
    });
    print_row("argmax_i8_min_max (152k vocab)", sc_arg, fm_arg);

    // 6. FP32 <-> FP16 & BF16 -> FP32 (32,768 elems)
    let x_32k = make_f32(32_768, 6);
    let mut f16_buf = vec![0u8; x_32k.len() * 2];
    let mut f32_out = vec![0.0f32; x_32k.len()];
    let sc_p16 = bench_us(500, || {
        pack_f32_to_f16_scalar(black_box(&x_32k), black_box(&mut f16_buf));
    });
    let fm_p16 = bench_us(500, || {
        pack_f32_to_f16(black_box(&x_32k), black_box(&mut f16_buf));
    });
    print_row("pack_f32_to_f16 (32k elems)", sc_p16, fm_p16);

    let sc_u16 = bench_us(500, || {
        unpack_f16_to_f32_scalar_into(black_box(&f16_buf), black_box(&mut f32_out));
    });
    let fm_u16 = bench_us(500, || {
        unpack_f16_to_f32_into(black_box(&f16_buf), black_box(&mut f32_out));
    });
    print_row("unpack_f16_to_f32 (32k elems)", sc_u16, fm_u16);

    let sc_ubf = bench_us(500, || {
        unpack_bf16_to_f32_scalar_into(black_box(&f16_buf), black_box(&mut f32_out));
    });
    let fm_ubf = bench_us(500, || {
        unpack_bf16_to_f32_into(black_box(&f16_buf), black_box(&mut f32_out));
    });
    print_row("unpack_bf16_to_f32 (32k elems)", sc_ubf, fm_ubf);

    // 7. RMSNorm & LayerNorm (4096 hidden)
    let w_4k = make_f32(4096, 7);
    let b_4k = make_f32(4096, 8);
    let mut out_4k = vec![0.0f32; 4096];
    let sc_rms = bench_us(5000, || {
        simd_ops::scalar::rms_norm_into(
            black_box(&x_4k),
            black_box(&w_4k),
            1e-6,
            black_box(&mut out_4k),
        );
    });
    let fm_rms = bench_us(5000, || {
        rms_norm_into(
            black_box(&x_4k),
            black_box(&w_4k),
            1e-6,
            black_box(&mut out_4k),
        );
    });
    print_row("rms_norm_into (4096 hidden)", sc_rms, fm_rms);

    let sc_ln = bench_us(5000, || {
        simd_ops::scalar::layer_norm_into(
            black_box(&x_4k),
            black_box(&w_4k),
            Some(black_box(&b_4k)),
            1e-5,
            black_box(&mut out_4k),
        );
    });
    let fm_ln = bench_us(5000, || {
        layer_norm_into(
            black_box(&x_4k),
            black_box(&w_4k),
            Some(black_box(&b_4k)),
            1e-5,
            black_box(&mut out_4k),
        );
    });
    print_row("layer_norm_into (4096 hidden)", sc_ln, fm_ln);

    // 8. RoPE 1D (32 heads x 128 head_dim)
    let rope_tbl = RopeCosSinTable::new(128, 256, 1_000_000.0);
    let mut x_rope = make_f32(32 * 128, 9);
    let sc_rope = bench_us(5000, || {
        let hd = black_box(128usize);
        let pos = black_box(42usize);
        if let Some((cos, sin)) = rope_tbl.cos_sin_at(pos) {
            for head in black_box(&mut x_rope).chunks_exact_mut(hd) {
                simd_ops::scalar::rope_apply_head_inplace(head, cos, sin);
            }
        }
    });
    let fm_rope = bench_us(5000, || {
        rope_inplace(
            black_box(&mut x_rope),
            black_box(128usize),
            black_box(42usize),
            &rope_tbl,
        );
    });
    print_row("rope_inplace (32h x 128d)", sc_rope, fm_rope);

    // 9. SwiGLU, GeGLU, Softmax (11,008 intermediate)
    let gate = make_f32(11_008, 10);
    let up = make_f32(11_008, 11);
    let mut mlp_out = vec![0.0f32; 11_008];
    let sc_swi = bench_us(2000, || {
        simd_ops::scalar::swiglu_into(black_box(&gate), black_box(&up), black_box(&mut mlp_out));
    });
    let fm_swi = bench_us(2000, || {
        swiglu_into(black_box(&gate), black_box(&up), black_box(&mut mlp_out));
    });
    print_row("swiglu_into (11008 FFN)", sc_swi, fm_swi);

    let sc_geg = bench_us(2000, || {
        simd_ops::scalar::geglu_into(black_box(&gate), black_box(&up), black_box(&mut mlp_out));
    });
    let fm_geg = bench_us(2000, || {
        geglu_into(black_box(&gate), black_box(&up), black_box(&mut mlp_out));
    });
    print_row("geglu_into (11008 FFN)", sc_geg, fm_geg);

    let mut sm_buf = make_f32(4096, 12);
    let sc_sm = bench_us(2000, || {
        sm_buf.copy_from_slice(&x_4k);
        simd_ops::scalar::softmax_inplace(black_box(&mut sm_buf));
    });
    let fm_sm = bench_us(2000, || {
        sm_buf.copy_from_slice(&x_4k);
        softmax_inplace(black_box(&mut sm_buf));
    });
    print_row("softmax_inplace (4096)", sc_sm, fm_sm);

    // 10. GQA Attention Decode (16 Q / 4 KV heads, seq_len=1024, head_dim=128)
    let (nq, nkv, seq, hd) = (16, 4, 1024, 128);
    let q = make_f32(nq * hd, 13);
    let kc = make_f32(nkv * seq * hd, 14);
    let vc = make_f32(nkv * seq * hd, 15);
    let mut gqa_out = vec![0.0f32; nq * hd];
    let mut sc_buf = Vec::with_capacity(seq);
    let scale = 1.0 / (hd as f32).sqrt();
    let sc_gqa = bench_us(30, || {
        simd_ops::scalar::gqa_attention_decode_into(
            black_box(&q),
            black_box(&kc),
            black_box(&vc),
            nq,
            nkv,
            seq,
            seq,
            hd,
            scale,
            None,
            black_box(&mut gqa_out),
            &mut sc_buf,
        );
    });
    let fm_gqa = bench_us(30, || {
        gqa_attention_decode_into(
            black_box(&q),
            black_box(&kc),
            black_box(&vc),
            nq,
            nkv,
            seq,
            seq,
            hd,
            scale,
            None,
            black_box(&mut gqa_out),
            &mut sc_buf,
        );
    });
    print_row("gqa_attention_decode (16Q/4KV, L=1024)", sc_gqa, fm_gqa);

    // 11. GDN recurrent linear-attention step (head_dim=128)
    let qg = make_f32(128, 16);
    let kg = make_f32(128, 17);
    let vg = make_f32(128, 18);
    let mut st = make_f32(128 * 128, 19);
    let mut go = vec![0.0f32; 128];
    let sc_gdn = bench_us(2000, || {
        simd_ops::scalar::gdn_recurrent_step_into(
            black_box(&qg),
            black_box(&kg),
            black_box(&vg),
            black_box(&mut st),
            0.95,
            0.1,
            128,
            1e-6,
            black_box(&mut go),
        );
    });
    let fm_gdn = bench_us(2000, || {
        gdn_recurrent_step_into(
            black_box(&qg),
            black_box(&kg),
            black_box(&vg),
            black_box(&mut st),
            0.95,
            0.1,
            128,
            1e-6,
            black_box(&mut go),
        );
    });
    print_row("gdn_recurrent_step (head_dim=128)", sc_gdn, fm_gdn);

    // 12. FWHT block transform (dim=4096, block_size=128)
    let mut fw_buf = x_4k.clone();
    let sc_fw = bench_us(2000, || {
        simd_ops::scalar::fwht_blocks_inplace(black_box(&mut fw_buf), 128);
    });
    let fm_fw = bench_us(2000, || {
        fwht_blocks_inplace(black_box(&mut fw_buf), 128);
    });
    print_row("fwht_blocks_inplace (4096, B=128)", sc_fw, fm_fw);

    // 13. Whisper 128-bin log-mel spectrogram (2.0s 16 kHz audio)
    let wf = AudioWaveform::synthetic_sine(2.0, 440.0);
    let sc_mel = bench_us(5, || {
        black_box(extract_whisper_log_mel_chunks_scalar(
            black_box(&wf.samples),
            128,
            400,
            160,
            100,
        ));
    });
    let fm_mel = bench_us(20, || {
        black_box(extract_whisper_log_mel_chunks_with_frames(
            black_box(&wf.samples),
            128,
            400,
            160,
            100,
        ));
    });
    print_row("whisper_log_mel_128 (2s audio)", sc_mel, fm_mel);
}
