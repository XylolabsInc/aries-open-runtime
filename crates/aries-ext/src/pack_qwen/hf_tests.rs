// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use super::tests::{
    SynthEntry, build_synthetic_i8_mxq, write_synthetic_pack,
    write_synthetic_pack_with_hadamard_entry,
};
use super::{
    ArchFamily, PackBackend, PackLlmOptions, PartialRopeTable, QwenLlamaPackRunner, RopeScaling,
};
use crate::PackLlmRunner;
use crate::archive::MxqPackArchive;
use crate::error::ExtRuntimeError;
use crate::pack_llm::text_arena_requirements;
use serde_json::{Value, json};

const WIDTH: usize = 64;
const PROMPT: [u32; 5] = [1, 5, 12, 3, 27];

fn weight_scale(name: &str) -> f32 {
    if name == "lm_head.weight" {
        1.0 / 32768.0
    } else if name.ends_with("embed_tokens.weight")
        || name.ends_with("conv1d.weight")
        || name.ends_with("A_log")
        || name.ends_with("dt_bias")
    {
        1.0 / 32.0
    } else if name.ends_with("in_proj_a.weight") || name.ends_with("in_proj_b.weight") {
        1.0 / 128.0
    } else if name.ends_with(".bias") {
        1.0 / 256.0
    } else {
        1.0 / 64.0
    }
}

/// FNV-1a seeds SplitMix64 with the HF tensor name. The weights are exact multiples of powers of two.
fn det_weights(family: ArchFamily, name: &str, size: usize) -> Vec<f32> {
    let seed = name.bytes().fold(0xCBF2_9CE4_8422_2325u64, |seed, byte| {
        (seed ^ u64::from(byte)).wrapping_mul(0x0100_0000_01B3)
    });
    let sparse = name.ends_with("_proj.weight") || name == "lm_head.weight";
    let scale = weight_scale(name);
    let offset = if name.ends_with("A_log") {
        -1.0
    } else if name.ends_with("dt_bias") {
        -0.5
    } else if name.ends_with("norm.weight")
        && match family {
            ArchFamily::Qwen3_5 => name.ends_with("linear_attn.norm.weight"),
            ArchFamily::MuseGlimmer => name == "model.norm.weight",
            _ => true,
        }
    {
        1.0
    } else {
        0.0
    };
    (1..=size)
        .map(|index| {
            let mut value = seed.wrapping_add((index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            value ^= value >> 31;
            let code = if sparse && value & 7 != 0 {
                0
            } else {
                (value >> 60) as i8 - 8
            };
            offset + scale * f32::from(code)
        })
        .collect()
}

fn build_synthetic_single_i8_mxq_from_f32(
    ic: usize,
    oc: usize,
    weights: &[f32],
    weight_scale: f32,
) -> Vec<u8> {
    assert!(ic <= 64 && weights.len() == ic * oc);
    let tiles = oc.div_ceil(64);
    let mut weg = vec![0; tiles * 4096];
    let mut prm = vec![0; tiles * 512];
    let mut out_scales = Vec::with_capacity(oc);
    for (row, weights) in weights.chunks_exact(ic).enumerate() {
        let tile = row / 64;
        let lane = row % 64;
        let mut l1 = 0u32;
        let mut l2_squared = 0u32;
        for (col, &w) in weights.iter().enumerate() {
            let code = (w / weight_scale).round() as i8;
            assert_eq!(f32::from(code) * weight_scale, w);
            weg[tile * 4096 + col * 64 + lane] = code as u8;
            let magnitude = u32::from(code.unsigned_abs());
            l1 += magnitude;
            l2_squared += magnitude * magnitude;
        }

        // Use a per-channel power-of-two divisor. For dense rows, size the int8 range for
        // the RMS of the dot product of the independent test weights and activations.
        // With a base shift of 23, a multiplier of 2^15 supplies the first bit of the shift.
        let rms_bound = 2 * l2_squared.isqrt().max(1);
        let divisor = l1.min(rms_bound).next_power_of_two().max(2);
        let shift = (divisor.ilog2() - 1) as u8;
        assert!(shift < 16);
        let base = tile * 512;
        prm[base + 256 + lane] = 0x80;
        prm[base + 384 + lane] = 0x80;
        prm[base + 448 + lane / 2] |= shift << (4 * (lane % 2));
        prm[base + 496] = 23;
        out_scales.push(weight_scale * divisor as f32 / 127.0);
    }
    build_synthetic_i8_mxq(ic, oc, &weg, &prm, &out_scales)
}

fn projection(family: ArchFamily, name: String, hf_name: &str, k: usize, n: usize) -> SynthEntry {
    let weights = det_weights(family, hf_name, k * n);
    SynthEntry::mxq(
        format!("{name}.mxq"),
        build_synthetic_single_i8_mxq_from_f32(k, n, &weights, weight_scale(hf_name)),
    )
}

fn pack_config(family: ArchFamily) -> Value {
    let mut config = json!({
        "hidden_size": WIDTH,
        "intermediate_size": WIDTH,
        "vocab_size": WIDTH,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "max_position_embeddings": 512,
        "rope_parameters": {"rope_theta": 1_000_000.0, "rope_type": "default"},
        "rms_norm_eps": 1e-6,
    });
    if family != ArchFamily::Qwen2_5 {
        config["head_dim"] = json!(32);
    }
    if family == ArchFamily::Qwen3_5 {
        config["num_hidden_layers"] = json!(2);
        config["layer_types"] = json!(["linear_attention", "full_attention"]);
        config["linear_num_key_heads"] = json!(2);
        config["linear_num_value_heads"] = json!(4);
        config["linear_key_head_dim"] = json!(16);
        config["linear_value_head_dim"] = json!(16);
        config["linear_conv_kernel_dim"] = json!(4);
        config["rope_parameters"]["rope_theta"] = json!(10_000_000.0);
        config["rope_parameters"]["partial_rotary_factor"] = json!(0.5);
    } else if family == ArchFamily::MuseGlimmer {
        // The multiplier and the softcap are far from the model's own so that both shape the small
        // logits of this test.
        let glimmer = json!({
            "num_hidden_layers": 2, "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87, "output_multiplier": 64.0, "final_logit_softcapping": 0.05,
            "sliding_window": 3, "layer_types": ["sliding_attention", "full_attention"],
            "layer_rope_theta": [500_000.0, 0],
            "rope_parameters": {"rope_theta": 500_000.0, "rope_type": "default"},
        });
        for (key, value) in glimmer.as_object().unwrap() {
            config[key] = value.clone();
        }
    } else if family == ArchFamily::Llama3 {
        config["max_position_embeddings"] = json!(131072);
        config["rms_norm_eps"] = json!(1e-5);
        config["rope_parameters"] = json!({
            "rope_theta": 500_000.0, "rope_type": "llama3", "factor": 32.0,
            "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 8192
        });
    }
    config
}

fn pack_weights(family: ArchFamily) -> Vec<SynthEntry> {
    let qwen35 = family == ArchFamily::Qwen3_5;
    let glimmer = family == ArchFamily::MuseGlimmer;
    let centered = qwen35 || glimmer;
    let mut norm = det_weights(family, "model.norm.weight", WIDTH);
    if qwen35 {
        norm.iter_mut().for_each(|w| *w += 1.0);
    }
    let mut entries = vec![
        SynthEntry::tensor(
            "embed_tokens",
            vec![WIDTH as u64, WIDTH as u64],
            &det_weights(family, "model.embed_tokens.weight", WIDTH * WIDTH),
        ),
        SynthEntry::tensor("final_norm", vec![WIDTH as u64], &norm),
        projection(family, "lm_head".into(), "lm_head.weight", WIDTH, WIDTH),
    ];
    for layer in 0..if centered { 2 } else { 1 } {
        let name = |suffix| format!("layer_{layer:02}_{suffix}");
        let hf = |suffix| format!("model.layers.{layer}.{suffix}");
        let tensor = |suffix, hf_suffix, shape: Vec<u64>, one_centered| {
            let mut w = det_weights(
                family,
                &hf(hf_suffix),
                shape.iter().product::<u64>() as usize,
            );
            if one_centered {
                w.iter_mut().for_each(|w| *w += 1.0);
            }
            SynthEntry::tensor(name(suffix), shape, &w)
        };
        let proj = |suffix, hf_suffix, k, n| projection(family, name(suffix), &hf(hf_suffix), k, n);
        entries.extend([
            tensor(
                "input_layernorm",
                "input_layernorm.weight",
                vec![64],
                centered,
            ),
            tensor(
                "post_attention_layernorm",
                if glimmer {
                    "pre_feedforward_layernorm.weight"
                } else {
                    "post_attention_layernorm.weight"
                },
                vec![64],
                centered,
            ),
            proj("gate_proj", "mlp.gate_proj.weight", 64, 64),
            proj("up_proj", "mlp.up_proj.weight", 64, 64),
            proj("down_proj", "mlp.down_proj.weight", 64, 64),
        ]);
        if qwen35 && layer == 0 {
            entries.extend([
                proj("gdn_qkv_proj", "linear_attn.in_proj_qkv.weight", 64, 128),
                proj("gdn_z_proj", "linear_attn.in_proj_z.weight", 64, 64),
                proj("gdn_out_proj", "linear_attn.out_proj.weight", 64, 64),
                tensor(
                    "gdn_in_proj_a",
                    "linear_attn.in_proj_a.weight",
                    vec![4, 64],
                    false,
                ),
                tensor(
                    "gdn_in_proj_b",
                    "linear_attn.in_proj_b.weight",
                    vec![4, 64],
                    false,
                ),
                tensor(
                    "gdn_conv1d",
                    "linear_attn.conv1d.weight",
                    vec![128, 1, 4],
                    false,
                ),
                tensor("gdn_a_log", "linear_attn.A_log", vec![4], false),
                tensor("gdn_dt_bias", "linear_attn.dt_bias", vec![4], false),
                tensor("gdn_norm", "linear_attn.norm.weight", vec![16], false),
            ]);
        } else {
            entries.extend([
                proj(
                    "q_proj",
                    "self_attn.q_proj.weight",
                    64,
                    if qwen35 { 128 } else { 64 },
                ),
                proj("k_proj", "self_attn.k_proj.weight", 64, 32),
                proj("v_proj", "self_attn.v_proj.weight", 64, 32),
                proj("o_proj", "self_attn.o_proj.weight", 64, 64),
            ]);
            if glimmer {
                entries.extend([
                    proj("attn_gate_proj", "self_attn.gate_proj.weight", 64, 64),
                    tensor(
                        "post_operator_norm",
                        "post_attention_layernorm.weight",
                        vec![64],
                        true,
                    ),
                    tensor(
                        "post_ffn_norm",
                        "post_feedforward_layernorm.weight",
                        vec![64],
                        true,
                    ),
                ]);
            }
            if family == ArchFamily::Qwen2_5 {
                entries.extend([
                    tensor("q_bias", "self_attn.q_proj.bias", vec![64], false),
                    tensor("k_bias", "self_attn.k_proj.bias", vec![32], false),
                    tensor("v_bias", "self_attn.v_proj.bias", vec![32], false),
                ]);
            }
            if family == ArchFamily::Qwen3 || qwen35 {
                entries.extend([
                    tensor("q_norm", "self_attn.q_norm.weight", vec![32], qwen35),
                    tensor("k_norm", "self_attn.k_norm.weight", vec![32], qwen35),
                ]);
            }
        }
    }
    entries
}

fn load_opts() -> PackLlmOptions {
    PackLlmOptions {
        backend: PackBackend::CpuSim,
        max_seq_len: 16,
        ..PackLlmOptions::default()
    }
}

fn assert_fp32_parity(family: ArchFamily, expected: &[[u32; WIDTH]; PROMPT.len()], tolerance: f64) {
    let pack = write_synthetic_pack(family, pack_config(family), 0, &pack_weights(family));
    let mut runner = PackLlmRunner::load(&pack.0, load_opts()).unwrap();
    let actual = runner.eval_prompt_logits(&PROMPT).unwrap();
    assert_logits(&format!("{family:?}"), &actual, expected, tolerance);
}

fn assert_logits(
    what: &str,
    actual: &[f32],
    expected: &[[u32; WIDTH]; PROMPT.len()],
    tolerance: f64,
) {
    assert_eq!(actual.len(), PROMPT.len() * WIDTH);
    for (pos, (actual, expected)) in actual
        .as_chunks::<WIDTH>()
        .0
        .iter()
        .zip(expected)
        .enumerate()
    {
        let (mut dot, mut norm, mut ref_norm, mut max_error) = (0.0, 0.0, 0.0, 0.0f64);
        for (&actual, &expected) in actual.iter().zip(expected) {
            assert!(actual.is_finite());
            let actual = f64::from(actual);
            let expected = f64::from(f32::from_bits(expected));
            dot += actual * expected;
            norm += actual * actual;
            ref_norm += expected * expected;
            max_error = max_error.max((actual - expected).abs());
        }
        let cosine = dot / (norm * ref_norm).sqrt();
        assert!(
            max_error < tolerance && cosine > 0.999,
            "{what} position {pos}: max error={max_error}, cosine={cosine}"
        );
    }
}

#[test]
fn qwen25_logits_match_hf_fp32() {
    assert_fp32_parity(ArchFamily::Qwen2_5, &QWEN25_LOGITS, 1e-4);
}

#[test]
fn qwen3_logits_match_hf_fp32() {
    assert_fp32_parity(ArchFamily::Qwen3, &QWEN3_LOGITS, 1e-4);
}

#[test]
fn qwen35_logits_match_hf_fp32() {
    assert_fp32_parity(ArchFamily::Qwen3_5, &QWEN35_LOGITS, 1e-4);
}

#[test]
fn llama32_logits_match_hf_fp32() {
    assert_fp32_parity(ArchFamily::Llama3, &LLAMA32_LOGITS, 1e-4);
}

/// From Transformers 5.27.1 with the 8-bit rounding of these test projections put into every linear
/// layer. FP32 itself is up to 5e-3 away. Without the embedding, Q/K or sandwich norms, the gate, the
/// Q/K scale or the softcap, with RoPE on both layers or on none, a window of 2 or 4, or a
/// `post_norm_eps` of 1e-5, a logit moves by 7e-3 or more.
#[test]
fn muse_glimmer_logits_match_hf_with_8_bit_rounding() {
    let family = ArchFamily::MuseGlimmer;
    assert_fp32_parity(family, &MUSE_GLIMMER_LOGITS, 1e-6);

    // The default `post_norm_eps` is the model's.
    let mut config = pack_config(family);
    config.as_object_mut().unwrap().remove("post_norm_eps");
    let pack = write_synthetic_pack(family, config, 0, &pack_weights(family));
    let mut runner = PackLlmRunner::load(&pack.0, load_opts()).unwrap();
    let logits = runner.eval_prompt_logits(&PROMPT).unwrap();
    assert_logits("default epsilon", &logits, &MUSE_GLIMMER_LOGITS, 1e-6);

    // Both prompt paths with batches, in chunks of three tokens.
    let pack = write_synthetic_pack(family, pack_config(family), 0, &pack_weights(family));
    for overlap in [false, true] {
        let mut runner = QwenLlamaPackRunner::load(&pack.0, load_opts()).unwrap();
        let mut ns = 0;
        let rows = if overlap {
            runner.forward_prompt_batched_overlap::<false>(&PROMPT, true, &mut ns, 3)
        } else {
            runner.forward_prompt_batched_chunked::<false>(&PROMPT, true, &mut ns, 3)
        }
        .unwrap();
        let mut logits = Vec::new();
        for row in rows {
            runner.scratch.xn_rot.copy_from_slice(&row);
            runner.compute_logits::<false>(&mut ns).unwrap();
            logits.extend_from_slice(&runner.scratch.logits);
        }
        let what = format!("batched, overlap {overlap}");
        assert_logits(&what, &logits, &MUSE_GLIMMER_LOGITS, 1e-6);
    }
}

#[test]
fn muse_glimmer_loads_sharded_projections_and_refuses_half_of_them() {
    let family = ArchFamily::MuseGlimmer;
    let mut sharded = pack_weights(family);
    for entry in &mut sharded {
        if let Some(base) = entry.name.strip_suffix(".mxq") {
            entry.name = format!("{base}_s0.mxq");
        }
    }
    let pack = write_synthetic_pack(family, pack_config(family), 0, &sharded);
    let mut runner = PackLlmRunner::load(&pack.0, load_opts()).unwrap();
    let logits = runner.eval_prompt_logits(&PROMPT).unwrap();
    assert_logits("sharded", &logits, &MUSE_GLIMMER_LOGITS, 1e-6);

    for part in ["q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"] {
        let mut entries = pack_weights(family);
        entries.retain(|entry| entry.name != format!("layer_01_{part}.mxq"));
        let pack = write_synthetic_pack(family, pack_config(family), 0, &entries);
        // Refused before the device opens, so this path is never touched.
        let opts = PackLlmOptions {
            backend: PackBackend::Device("/no_such_device".into()),
            ..load_opts()
        };
        let err = PackLlmRunner::load(&pack.0, opts)
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("Muse Glimmer pack without"), "{part}: {err}");
    }
}

#[test]
fn muse_glimmer_plans_its_gate_and_writes_a_date() {
    let family = ArchFamily::MuseGlimmer;
    let pack = write_synthetic_pack(family, pack_config(family), 0, &pack_weights(family));
    let reader = MxqPackArchive::open(&pack.0).unwrap();
    let (max_in, max_out) = text_arena_requirements(&reader).unwrap();
    assert!(max_in >= WIDTH && max_out >= WIDTH);

    let mut runner = QwenLlamaPackRunner::load(&pack.0, load_opts()).unwrap();
    for layer in &mut runner.layers {
        // q, k, v, gate, o, then gate, up and down of the MLP
        assert_eq!(layer.prefill_projs_mut().len(), 8);
    }

    let runner = PackLlmRunner::load(&pack.0, load_opts()).unwrap();
    assert!(runner.uses_dated_chat_template() && !runner.uses_llama3_chat_template());
    let date = runner.default_chat_date().unwrap();
    let parts: Vec<u32> = date.split('-').map(|part| part.parse().unwrap()).collect();
    assert_eq!((date.len(), parts.len()), (10, 3));
    assert!(parts[0] >= 2026 && (1..=12).contains(&parts[1]) && (1..=31).contains(&parts[2]));
    let prompt = runner.format_chat_prompt_with_date("Hi", None, None);
    assert!(prompt.contains("Current date: 2"));
    let prompt = runner.format_chat_prompt_with_date("Hi", None, Some("2026-12-23"));
    assert!(prompt.contains("Current date: 2026-12-23.\n"));
}

#[test]
fn llama3_packs_reject_missing_rope_types_and_conflicting_scaling() {
    let family = ArchFamily::Llama3;
    let weights = pack_weights(family);
    for (parameters, scaling, expected) in [
        (
            json!({}),
            Value::Null,
            "rope_parameters must specify rope_type or type",
        ),
        (
            json!({"rope_theta": 500_000.0}),
            Value::Null,
            "rope_parameters must specify rope_type or type",
        ),
        (
            Value::Null,
            json!({}),
            "rope_scaling must specify rope_type or type",
        ),
        (
            json!({"rope_type": "llama3", "factor": 32.0}),
            json!({"type": "llama3", "factor": 8.0}),
            "conflicting rope_scaling and rope_parameters",
        ),
    ] {
        let mut config = pack_config(family);
        config["rope_parameters"] = parameters;
        config["rope_scaling"] = scaling;
        let pack = write_synthetic_pack(family, config, 0, &weights);
        let opts = PackLlmOptions {
            backend: PackBackend::CpuSim,
            max_seq_len: 16,
            ..PackLlmOptions::default()
        };
        let result = PackLlmRunner::load(&pack.0, opts);
        assert!(
            matches!(result, Err(ExtRuntimeError::Validation(ref message)) if message == expected),
            "expected {expected:?}, got {:?}",
            result.err(),
        );
    }
}

fn gemma_config() -> Value {
    json!({
        "model_name": "tiny-gemma4",
        "hidden_size": WIDTH, "vocab_size": WIDTH, "intermediate_size": WIDTH,
        "num_hidden_layers": 0, "layer_types": [],
        "num_attention_heads": 2, "num_key_value_heads": 1, "num_global_key_value_heads": 1,
        "head_dim": 32, "global_head_dim": 32, "sliding_window": 16, "sliding_rope_theta": 10_000.0,
        "full_rope_theta": 1_000_000.0, "full_partial_rotary_factor": 0.5,
        "rms_norm_eps": 1e-6, "final_logit_softcapping": 30.0,
    })
}

#[test]
fn malformed_hadamard_caps_are_rejected_at_load() {
    let cases: &[(bool, Option<&[f32]>, &str)] = &[
        (false, Some(&[f32::MAX]), "integer"),
        (false, Some(&[f32::INFINITY]), "integer"),
        (false, Some(&[f32::NAN]), "integer"),
        (false, Some(&[-4.0]), "integer"),
        (false, Some(&[(1u64 << 63) as f32]), "integer"),
        (false, Some(&[(1u64 << 31) as f32]), "integer"),
        (false, Some(&[1e20]), "integer"),
        (false, Some(&[2.5]), "integer"),
        (false, Some(&[]), "length"),
        (false, Some(&[2.0, 4.0]), "length"),
        (true, None, "requires"),
        (true, Some(&[1.0]), "requires"),
    ];
    for (family, config) in [
        (ArchFamily::Llama3, pack_config(ArchFamily::Llama3)),
        (ArchFamily::Gemma4, gemma_config()),
    ] {
        for &(required, values, detail) in cases {
            let entry =
                values.map(|v| SynthEntry::tensor("hadamard_max_block", vec![v.len() as u64], v));
            let pack = write_synthetic_pack_with_hadamard_entry(
                family,
                config.clone(),
                required,
                entry.as_ref(),
                &[],
            );
            let opts = PackLlmOptions {
                backend: PackBackend::CpuSim,
                ..PackLlmOptions::default()
            };
            let result = PackLlmRunner::load(&pack.0, opts);
            assert!(
                matches!(result, Err(ExtRuntimeError::Validation(ref message))
                    if message.contains("hadamard_max_block") && message.contains(detail)),
                "{family:?} required={required}, tensor={values:?}: {:?}",
                result.err(),
            );
        }
    }
}

#[test]
fn prompt_logits_match_first_generated_token() {
    let qwen = ArchFamily::Qwen3_5;
    let qwen_pack = write_synthetic_pack(qwen, pack_config(qwen), 0, &pack_weights(qwen));
    let gemma_weights: Vec<_> = pack_weights(ArchFamily::Qwen2_5)
        .into_iter()
        .take(3)
        .collect();
    let gemma_pack = write_synthetic_pack(ArchFamily::Gemma4, gemma_config(), 0, &gemma_weights);
    for pack in [qwen_pack, gemma_pack] {
        let opts = PackLlmOptions {
            backend: PackBackend::CpuSim,
            max_seq_len: 16,
            ..PackLlmOptions::default()
        };
        let mut runner = PackLlmRunner::load(&pack.0, opts).unwrap();
        assert_eq!(runner.default_llama3_chat_date(), None);
        let logits = runner.eval_prompt_logits(&PROMPT).unwrap();
        assert_eq!(logits.len(), PROMPT.len() * WIDTH);
        assert!(logits.iter().all(|v| v.is_finite()));
        assert_ne!(logits[..WIDTH], logits[WIDTH..2 * WIDTH]);
        let last = logits.as_chunks::<WIDTH>().0.last().unwrap();
        let max_logit = last.iter().copied().max_by(f32::total_cmp).unwrap();
        let argmax = last.iter().position(|&v| v == max_logit).unwrap() as u32;
        assert_eq!(
            runner
                .generate_ids(&PROMPT, 1, false)
                .unwrap()
                .generated_ids,
            [argmax]
        );
        assert!(matches!(
            runner.generate_ids(&[WIDTH as u32], 1, false),
            Err(ExtRuntimeError::Validation(message)) if message.contains("token_id 64")
        ));
        assert!(matches!(
            runner.eval_prompt_logits(&[PROMPT[0], WIDTH as u32]),
            Err(ExtRuntimeError::Validation(message)) if message.contains("token_id 64")
        ));
        assert_eq!(runner.eval_prompt_logits(&PROMPT).unwrap(), logits);
    }
}

type RopeSample<const N: usize> = (usize, [f64; N], [f64; N]);

fn assert_rope<const N: usize>(
    head_dim: usize,
    theta: f64,
    scaling: RopeScaling,
    reference: &[RopeSample<N>],
) {
    let max_seq = reference.last().unwrap().0 + 1;
    let rope = PartialRopeTable::new(max_seq, head_dim, 2 * N, theta, scaling).unwrap();
    for (pos, cos, sin) in reference {
        for i in 0..N {
            let index = pos * N + i;
            assert!(
                (f64::from(rope.cos[index]) - cos[i]).abs() < 1e-6,
                "cos at position {pos}, lane {i}"
            );
            assert!(
                (f64::from(rope.sin[index]) - sin[i]).abs() < 1e-6,
                "sin at position {pos}, lane {i}"
            );
        }
    }
}

#[test]
fn full_and_partial_rope_match_hf_reference() {
    assert_rope(64, 1e6, RopeScaling::None, &FULL_HD64);
    assert_rope(64, 1e7, RopeScaling::None, &PARTIAL_HD64_R16);
}

#[test]
fn llama3_scaled_rope_matches_hf_fp32() {
    let scaling = RopeScaling::Llama3 {
        factor: 32.0,
        low_freq_factor: 1.0,
        high_freq_factor: 4.0,
        original_max_position_embeddings: 8192.0,
    };
    assert_rope(64, 500_000.0, scaling, &LLAMA3_HD64);
    assert_rope(32, 500_000.0, scaling, &LLAMA3_HD32);
}

#[test]
fn llama3_custom_inverse_frequencies_match_hf_fp32_bits() {
    // Transformers 5.27.1 CPU reference for the custom Llama 3 scaling config.
    const HEAD_DIM: usize = 128;
    #[rustfmt::skip]
    const EXPECTED: [u32; HEAD_DIM / 2] = [
        0x3f800000, 0x3f508ac1, 0x3f29e1c6, 0x3f0a6384, 0x3ee177bc, 0x3eb7ab7d, 0x3e959ee3, 0x3e73c461,
        0x3e4693b0, 0x3e21c3a0, 0x3e03c6a0, 0x3dd6b19c, 0x3daee4ad, 0x3d8e7898, 0x3d681e67, 0x3d3d1684,
        0x3d1a08c8, 0x3cfaf53f, 0x3ccc6f49, 0x3ca68939, 0x3c87a9c3, 0x3c5d06ec, 0x3c340d6d, 0x3c12ac7f,
        0x3beef74f, 0x3bc2aa76, 0x3b9e9402, 0x3b812e35, 0x3b527720, 0x3b2b72dc, 0x3af8e67e, 0x3a99ebf4,
        0x3a39f548, 0x39d8f1ea, 0x396f4852, 0x38ee5174, 0x38ae23ca, 0x388ddb76, 0x38671e67, 0x383c45f9,
        0x38195ee6, 0x37f9e076, 0x37cb8dd1, 0x37a5d18e, 0x37871424, 0x375c1327, 0x373346d9, 0x37120abb,
        0x36edefc0, 0x36c1d3c3, 0x369de51d, 0x36809fbc, 0x36518f00, 0x362ab5c5, 0x360b1037, 0x35e2911a,
        0x35b890b2, 0x3596599a, 0x3574f496, 0x35478b7f, 0x35228d7f, 0x35046b12, 0x34d7bd89, 0x34afbeee,
    ];
    let scaling = RopeScaling::Llama3 {
        factor: 7.5,
        low_freq_factor: 1.2,
        high_freq_factor: 3.8,
        original_max_position_embeddings: 10_240.0,
    };
    for (lane, expected) in EXPECTED.into_iter().enumerate() {
        let exponent = 2.0 * lane as f64 / HEAD_DIM as f64;
        let actual = scaling.llama3_inv_freq(500_000.0, exponent).unwrap();
        assert_eq!(actual.to_bits(), expected, "lane {lane}");
    }
}

// RoPE reference values from Transformers 5.27.1. The full and partial cases
// use f64 angles, including the additional 4096 and 16384 samples.
#[rustfmt::skip]
const FULL_HD64: [RopeSample<32>; 6] = [
    (0, [
        1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0,
    ], [
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
    ]),
    (1, [
        0.5403023058681398, 0.7964578744859591, 0.9123958596462561, 0.962739013512927,
        0.9842302344700946, 0.9933397990439348, 0.9971896107427816, 0.9988145474375343,
        0.9995000416652778, 0.9997891591576791, 0.999911087347106, 0.9999625055238417,
        0.9999841886533658, 0.9999933324002487, 0.9999971882946916, 0.9999988143133814,
        0.9999995000000417, 0.9999997891517557, 0.9999999110860308, 0.9999999625052898,
        0.9999999841886117, 0.9999999933323929, 0.9999999971882934, 0.9999999988143131,
        0.9999999995, 0.9999999997891518, 0.999999999911086, 0.9999999999625053,
        0.9999999999841886, 0.9999999999933324, 0.9999999999971882, 0.9999999999988143,
    ], [
        0.8414709848078965, 0.6046940169782634, 0.4093089240419384, 0.27043223154823115,
        0.17689218624615002, 0.11522171512069776, 0.07491915794147602, 0.04867750843206234,
        0.03161750640243371, 0.020533807021130064, 0.01333481909619642, 0.00865953500373453,
        0.005623383613960186, 0.0036517331564283693, 0.0023713714831265597, 0.0015399259174360186,
        0.0009999998333333417, 0.000649381585935885, 0.0004216964909303456, 0.00027384196000389445,
        0.00017782794006665674, 0.0001154781982122914, 7.498942086296283e-05, 4.869675249733995e-05,
        3.162277659641333e-05, 2.053525026312819e-05, 1.3335214321238012e-05, 8.659643233492423e-06,
        5.6234132518738535e-06, 3.651741272540261e-06, 2.3713737056594326e-06, 1.5399265260588833e-06,
    ]),
    (17, [
        -0.27516333805159693, 0.04389933687520827, 0.6327822569205055, -0.0570446187036873,
        -0.992984999628448, -0.38234523493378975, 0.29167371388773705, 0.6764645864867596,
        0.8589466897207955, 0.9396811953869642, 0.9744137227564752, 0.9891835842559185,
        0.9954339877627617, 0.9980736802996748, 0.9991875268277187, 0.9996573560687972,
        0.9998555034800082, 0.9999390654741007, 0.9999743039725734, 0.9999891640482449,
        0.9999954305122611, 0.9999980730621494, 0.9999991874168952, 0.9999996573365191,
        0.9999998555000035, 0.9999999390648558, 0.9999999743038627, 0.9999999891640287,
        0.9999999954305088, 0.9999999980730615, 0.9999999991874168, 0.9999999996573365,
    ], [
        -0.9613974918795568, -0.9990359594238423, 0.774329784605107, -0.9983716299439558,
        0.11824039289892029, 0.9240195459639504, 0.9565178747033086, 0.7364751613118378,
        0.5120650195216302, 0.3420515327200364, 0.22476186710353496, 0.14668277553487444,
        0.0954524803592133, 0.06203973479200721, 0.04030243456550556, 0.026175760877993143,
        0.01699918117849873, 0.011039263507234222, 0.007168779154606176, 0.0046552965633202105,
        0.0030230703924300547, 0.0019631281130291518, 0.0012748198105660496, 0.0008278446982245724,
        0.0005375871763348413, 0.00034909924740691035, 0.00022669864152600525, 0.0001472139344394758,
        9.559802513674791e-05, 6.207960159344788e-05, 4.031335298532882e-05, 2.6178750940021194e-05,
    ]),
    (1024, [
        0.9873536182198484, 0.4968319729396964, -0.15118837589664327, -0.6877404616247492,
        0.9932143009545821, 0.42589488072411247, 0.17888492414168825, 0.9210579251816107,
        0.5687617658207632, -0.5710168964695509, 0.46347025578367207, -0.8486844839190802,
        0.8654190877150476, -0.8265812277765548, -0.7562027869092952, -0.0060883982746687,
        0.5199533413309696, 0.7869372767753489, 0.9082067035037753, 0.9609408975150501,
        0.9834663200786038, 0.9930166501861578, 0.9970531603620377, 0.9987569748265976,
        0.9994757578113832, 0.999778917730319, 0.9999067683931917, 0.9999606842041024,
        0.999983420603514, 0.9999930085153006, 0.9999970517133617, 0.9999987567174803,
    ], [
        -0.15853338004399595, -0.867846755288541, -0.9885049696353253, -0.7259566498381131,
        -0.1162985484832066, -0.9047726513179949, 0.9838700035649133, -0.3894256006737956,
        0.8225023123009729, 0.8209383070281726, 0.8861124770613591, 0.5288994675314057,
        -0.5010487028408064, -0.5628174427711025, 0.6543373327807417, 0.9999814655314613,
        0.8541946633167175, 0.6170329994590225, 0.41852190350184254, 0.27675366570827925,
        0.18109112974149025, 0.11797428725388386, 0.07671372375313769, 0.04984481151757824,
        0.032376064420512767, 0.021026546601663136, 0.013654835095454305, 0.008867358460294373,
        0.005758343346452315, 0.0037393743484723193, 0.0024282842881686805, 0.0015768841091804453,
    ]),
    (4096, [
        0.803990613485849, -0.48728825410029053, 0.8213164778346185, -0.9941623578201408,
        0.8932606622214679, -0.18788324313016147, 0.752193377154461, -0.029231030655209333,
        -0.7507536074283554, -0.7579598351286468, -0.34930902645711037, -0.6118653932788586,
        -0.5041903937895172, -0.731395003985501, -0.9587090634615786, 0.9997034622442371,
        -0.5780924476638034, -0.8861968070905858, -0.15583482899916368, 0.43419066869685713,
        0.7462515918877146, 0.8902062111256487, 0.9531971020714192, 0.9801733402483276,
        0.9916231135671519, 0.9964646384341334, 0.9985086419504362, 0.9993710090929663,
        0.9997347406511335, 0.9998881382000324, 0.9999528277614824, 0.9999801075415137,
    ], [
        -0.5946419876082147, 0.8732411794091542, -0.5704728242759128, -0.10789442197582932,
        -0.44953908542824667, 0.9821913698210205, -0.6589424279593527, -0.9995726821231332,
        -0.6605823347118138, 0.6523012251496654, -0.937007579497405, -0.7909619083797321,
        -0.8635925235956895, 0.6819540660081506, -0.2843886981520591, 0.024351336244345656,
        -0.8159712752015678, 0.46330898879953863, 0.9877831270429767, 0.9008209939919118,
        0.6656640005325898, 0.4555577918039784, 0.3023496065859, 0.19814192657394905,
        0.1291650132171533, 0.08401323913724504, 0.05459388198594693, 0.035462461625023055,
        0.023031464026648164, 0.014956974522705222, 0.009712993967618887, 0.006307497226531307,
    ]),
    (16384, [
        -0.8285341964360056, -0.44853931872712816, -0.75622833758757, 0.9079544911237557,
        -0.28997507798360594, 0.7275678794573792, -0.965368273668646, 0.9931702154962013,
        -0.9676087880241165, -0.9555942908139915, 0.14297042026405812, -0.8737554364343614,
        -0.5166901577981451, -0.9902343248524682, 0.4053131714746562, 0.9952589124590493,
        -0.7800586806145557, -0.3486268481162382, 0.8104419417295896, -0.22384933561792067,
        -0.9741069138988304, -0.3157039711709623, 0.33553175725067774, 0.6982491363903209,
        0.8687579351272575, 0.9439327534451816, 0.9762271310557622, 0.9899519627080419,
        0.9957586643218043, 0.9982107116782203, 0.9992453331891639, 0.9996817364923635,
    ], [
        -0.559938465669347, 0.8937631003547885, -0.6543078032772803, 0.4190687796152343,
        -0.9570341969587093, 0.6860356993494526, -0.26089096610273455, -0.11667443186589338,
        0.25245441833824234, -0.29468551264645615, -0.9897269618079112, -0.4863655387683206,
        -0.8561724597500949, -0.13941299037025348, 0.9141779000988571, 0.09726097455213226,
        -0.6257063646774568, -0.9372616074354787, 0.5858189644297737, -0.974623760711494,
        0.22608785967958675, 0.9488577356942842, 0.9420288954571788, 0.7158548341180431,
        0.49523696363803854, 0.33013778483142164, 0.21675006018600246, 0.141404071831386,
        0.09200370877337627, 0.05979444030059112, 0.03884281271582938, 0.025227479533492747,
    ]),
];

#[rustfmt::skip]
const PARTIAL_HD64_R16: [RopeSample<8>; 6] = [
    (0, [
        1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0,
    ], [
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
    ]),
    (1, [
        0.5403023058681398, 0.9911217712989062, 0.9998418902836144, 0.9999971882946916,
        0.9999999500000004, 0.9999999991108603, 0.9999999999841886, 0.9999999999997188,
    ], [
        0.8414709848078965, 0.13295726553038986, 0.01778185687966613, 0.0023713714831265597,
        0.0003162277607463752, 4.2169650330359994e-05, 5.6234132518738535e-06, 7.498942093323855e-07,
    ]),
    (17, [
        -0.27516333805159693, -0.6412990525731805, 0.9546520335709208, 0.9991875268277187,
        0.9999855500348004, 0.9999997430386363, 0.9999999954305088, 0.9999999999187417,
    ], [
        -0.9613974918795568, 0.7672910302934219, 0.29772385661700956, 0.04030243456550556,
        0.0053758461285400875, 0.000716883994424754, 9.559802513674791e-05, 1.274820155830645e-05,
    ]),
    (512, [
        -0.996833390848202, 0.6683997634540901, -0.9492393874058765, 0.34913980945368056,
        0.9869214081070176, 0.9997669264156128, 0.9999958551422886, 0.9999999262927988,
    ], [
        0.07951849401287635, -0.7438022292347047, 0.3145545825406398, 0.9370706448580318,
        0.16120215327365117, 0.02158918352969196, 0.0028791836070325336, 0.00038394582574502635,
    ]),
    (4096, [
        0.803990613485849, 0.910318628557725, -0.8355333159703695, -0.9587090634615786,
        0.27205447951223777, 0.9851197618358891, 0.9997347406511335, 0.9999952827427695,
    ], [
        -0.5946419876082147, -0.4139081957400489, -0.5494397855120784, -0.2843886981520591,
        0.962281850695172, 0.17186929580469296, 0.023031464026648164, 0.0030715618516341746,
    ]),
    (16384, [
        -0.8285341964360056, -0.13575563188027553, -0.6860006512950145, 0.4053131714746562,
        0.451715032457008, 0.7706680073637053, 0.9957586643218043, 0.9999245247744099,
    ], [
        -0.559938465669347, -0.990742352184859, 0.7276009252487354, 0.9141779000988571,
        -0.8921622775327167, 0.6372368652440439, 0.09200370877337627, 0.012285957621230026,
    ]),
];

#[rustfmt::skip]
const LLAMA3_HD64: [RopeSample<32>; 5] = [
    (0, [
        1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0,
    ], [
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
    ]),
    (1, [
        0.5403023362159729, 0.7877790927886963, 0.9045954346656799, 0.9576044678688049,
        0.981255829334259, 0.9917311668395996, 0.9963558912277222, 0.9983947277069092,
        0.9992929697036743, 0.9996886253356934, 0.9998628497123718, 0.9999396204948425,
        0.9999734163284302, 0.999988317489624, 0.9999948740005493, 0.9999991655349731,
        0.9999999403953552, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0,
    ], [
        0.8414709568023682, 0.6159578561782837, 0.42627114057540894, 0.28808632493019104,
        0.19270959496498108, 0.1283324956893921, 0.08529334515333176, 0.05663929134607315,
        0.0375971682369709, 0.02495281770825386, 0.01655968464910984, 0.010989307425916195,
        0.0072926003485918045, 0.004839402157813311, 0.0032114405184984207, 0.0012905476614832878,
        0.000429556705057621, 9.708286233944818e-05, 1.9461638657958247e-05, 1.291476746700937e-05,
        8.570255886297673e-06, 5.687232260243036e-06, 3.7740544485131977e-06, 2.504467147446121e-06,
        1.6619674170215148e-06, 1.1028836297555245e-06, 7.318749339901842e-07, 4.856731266045244e-07,
        3.2229328894572973e-07, 2.1387423032592778e-07, 1.4192720243499934e-07, 9.418306490260875e-08,
    ]),
    (17, [
        -0.27516335248947144, 0.28177839517593384, 0.3595157265663147, 0.2527138292789459,
        -0.9879969954490662, -0.578500509262085, 0.11876458674669266, 0.5707449913024902,
        0.8025121092796326, 0.9113510251045227, 0.9606322050094604, 0.9825994968414307,
        0.9923248887062073, 0.9966177344322205, 0.9985100626945496, 0.999759316444397,
        0.9999733567237854, 0.9999986290931702, 0.9999999403953552, 1.0,
        1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0,
    ], [
        -0.9613974690437317, -0.9594795107841492, 0.9331390261650085, -0.9675410985946655,
        -0.1544732004404068, 0.8156819939613342, 0.9929224252700806, 0.8211273550987244,
        0.5966358184814453, 0.4116300642490387, 0.2778233289718628, 0.18573713302612305,
        0.12365797162055969, 0.08217738568782806, 0.05456746742129326, 0.021937556564807892,
        0.007302399259060621, 0.0016504079103469849, 0.0003308478626422584, 0.00021955104602966458,
        0.00014569435734301805, 9.66829466051422e-05, 6.415892858058214e-05, 4.2575942643452436e-05,
        2.82534456346184e-05, 1.8749022274278104e-05, 1.2441873877833132e-05, 8.25644292490324e-06,
        5.478985713125439e-06, 3.6358619581733365e-06, 2.412762341919006e-06, 1.6011121033443487e-06,
    ]),
    (4096, [
        0.8039906024932861, -0.8061413764953613, 0.8926904797554016, -0.9998305439949036,
        -0.8701329827308655, 0.775019645690918, -0.4803479015827179, 0.9362144470214844,
        -0.9953703880310059, -0.11533533036708832, 0.283386766910553, 0.514120876789093,
        0.025623135268688202, 0.5630590915679932, 0.8322110772132874, 0.542739748954773,
        -0.1875506341457367, 0.9219730496406555, 0.9968244433403015, 0.9986011981964111,
        0.9993839263916016, 0.9997286796569824, 0.9998804926872253, 0.9999473690986633,
        0.9999768137931824, 0.9999898076057434, 0.9999955296516418, 0.9999980330467224,
        0.9999991059303284, 0.9999996423721313, 0.9999998211860657, 0.9999999403953552,
    ], [
        -0.5946419835090637, -0.5917229652404785, 0.4506703019142151, -0.018407903611660004,
        0.4928169548511505, -0.6319371461868286, -0.8770780563354492, -0.35142916440963745,
        -0.09611313790082932, 0.9933266043663025, -0.9590057134628296, 0.857717752456665,
        -0.9996716976165771, 0.8264166116714478, 0.5544589161872864, -0.8399009108543396,
        0.9822549223899841, 0.3872540593147278, 0.07963047176599503, 0.05287421867251396,
        0.035096559673547745, 0.023292796686291695, 0.015457911416888237, 0.010258117690682411,
        0.006807365920394659, 0.004517395980656147, 0.002997755305841565, 0.00198931572958827,
        0.0013201129622757435, 0.0008760287309996784, 0.0005813337629660964, 0.00038577383384108543,
    ]),
    (16384, [
        -0.8285341858863831, -0.8203264474868774, -0.29482072591781616, 0.9972901344299316,
        -0.47106730937957764, -0.9189478754997253, -0.41996705532073975, 0.1340031623840332,
        0.9267808198928833, 0.8949976563453674, 0.40913063287734985, -0.5556405186653137,
        0.9947510957717896, -0.7321920990943909, -0.7033179402351379, -0.6623764038085938,
        0.7284964323043823, -0.01980799436569214, 0.9495935440063477, 0.9776970744132996,
        0.990157961845398, 0.9956619143486023, 0.9980888962745667, 0.9991582632064819,
        0.9996293187141418, 0.9998367428779602, 0.9999281167984009, 0.9999683499336243,
        0.9999860525131226, 0.9999938607215881, 0.9999973177909851, 0.9999988079071045,
    ], [
        -0.5599384903907776, 0.5718955397605896, 0.9555525779724121, 0.07356924563646317,
        -0.8820972442626953, -0.3943789601325989, -0.9075393676757812, -0.9909809231758118,
        0.3756026327610016, 0.4460707902908325, 0.9124758243560791, -0.8314226865768433,
        0.10232435166835785, -0.6810981631278992, 0.710875391960144, 0.7491711974143982,
        0.6850495934486389, 0.9998037815093994, 0.31348374485969543, 0.21002012491226196,
        0.1399541199207306, 0.09304483234882355, 0.061794713139534, 0.0410216748714447,
        0.027226310223340988, 0.01806866191327572, 0.011990751139819622, 0.007957184687256813,
        0.0052804285660386086, 0.0035041081719100475, 0.0023253331892192364, 0.0015430947532877326,
    ]),
];

#[rustfmt::skip]
const LLAMA3_HD32: [RopeSample<16>; 5] = [
    (0, [
        1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0,
    ], [
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
    ]),
    (1, [
        0.5403023362159729, 0.9045954346656799, 0.981255829334259, 0.9963558912277222,
        0.9992929697036743, 0.9998628497123718, 0.9999734163284302, 0.9999948740005493,
        0.9999999403953552, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0,
    ], [
        0.8414709568023682, 0.42627114057540894, 0.19270959496498108, 0.08529334515333176,
        0.0375971682369709, 0.01655968464910984, 0.0072926003485918045, 0.0032114405184984207,
        0.000429556705057621, 1.9461638657958247e-05, 8.570255886297673e-06, 3.7740544485131977e-06,
        1.6619674170215148e-06, 7.318749339901842e-07, 3.2229328894572973e-07, 1.4192720243499934e-07,
    ]),
    (17, [
        -0.27516335248947144, 0.3595157265663147, -0.9879969954490662, 0.11876458674669266,
        0.8025121092796326, 0.9606322050094604, 0.9923248887062073, 0.9985100626945496,
        0.9999733567237854, 0.9999999403953552, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0,
    ], [
        -0.9613974690437317, 0.9331390261650085, -0.1544732004404068, 0.9929224252700806,
        0.5966358184814453, 0.2778233289718628, 0.12365797162055969, 0.05456746742129326,
        0.007302399259060621, 0.0003308478626422584, 0.00014569435734301805, 6.415892858058214e-05,
        2.82534456346184e-05, 1.2441873877833132e-05, 5.478985713125439e-06, 2.412762341919006e-06,
    ]),
    (4096, [
        0.8039906024932861, 0.8926904797554016, -0.8701329827308655, -0.4803479015827179,
        -0.9953703880310059, 0.283386766910553, 0.025623135268688202, 0.8322110772132874,
        -0.1875506341457367, 0.9968244433403015, 0.9993839263916016, 0.9998804926872253,
        0.9999768137931824, 0.9999955296516418, 0.9999991059303284, 0.9999998211860657,
    ], [
        -0.5946419835090637, 0.4506703019142151, 0.4928169548511505, -0.8770780563354492,
        -0.09611313790082932, -0.9590057134628296, -0.9996716976165771, 0.5544589161872864,
        0.9822549223899841, 0.07963047176599503, 0.035096559673547745, 0.015457911416888237,
        0.006807365920394659, 0.002997755305841565, 0.0013201129622757435, 0.0005813337629660964,
    ]),
    (16384, [
        -0.8285341858863831, -0.29482072591781616, -0.47106730937957764, -0.41996705532073975,
        0.9267808198928833, 0.40913063287734985, 0.9947510957717896, -0.7033179402351379,
        0.7284964323043823, 0.9495935440063477, 0.990157961845398, 0.9980888962745667,
        0.9996293187141418, 0.9999281167984009, 0.9999860525131226, 0.9999973177909851,
    ], [
        -0.5599384903907776, 0.9555525779724121, -0.8820972442626953, -0.9075393676757812,
        0.3756026327610016, 0.9124758243560791, 0.10232435166835785, 0.710875391960144,
        0.6850495934486389, 0.31348374485969543, 0.1399541199207306, 0.061794713139534,
        0.027226310223340988, 0.011990751139819622, 0.0052804285660386086, 0.0023253331892192364,
    ]),
];

// IEEE-754 bits of the Transformers 5.27.1 FP32 logits, in prompt order.
#[rustfmt::skip]
const QWEN25_LOGITS: [[u32; WIDTH]; PROMPT.len()] = [
    [
        0xb99d_0e9f, 0xb9d5_ef0a, 0xb9c2_707e, 0xb9a6_51ca, 0x39a8_cbde, 0xb9e4_de56, 0xb919_6ece, 0x3912_b19c,
        0x39aa_78f0, 0xb971_9eae, 0xb995_4c51, 0xba0e_b10c, 0x3a05_5439, 0x39f9_8b70, 0x394f_29aa, 0xb8c3_0ea8,
        0x3a71_e31b, 0x381c_c463, 0x398b_28f7, 0x3985_4e6d, 0xb9d0_c0bf, 0xb928_16df, 0x39b3_4b0a, 0x3a3a_84f4,
        0xba28_3b3e, 0xb804_dcde, 0xba28_7110, 0xba17_c665, 0xba00_6c30, 0x3a02_2e80, 0x3903_4760, 0x3896_ffb8,
        0x39ad_351b, 0xb947_d038, 0x380b_042e, 0x3886_dab2, 0x3a35_e60a, 0x38bb_265e, 0xb8c7_e5ea, 0xb99c_3514,
        0xba48_6a8c, 0xb854_19c8, 0xba05_2968, 0x38ed_c7a0, 0x39a8_7bc7, 0xb88a_4b90, 0xb9dd_65eb, 0x3984_e8e8,
        0xb66a_02c8, 0x3943_01c3, 0xba10_2414, 0xb9b9_fbce, 0xba2f_3157, 0xb935_b5c8, 0x3952_1e00, 0xb994_c974,
        0xb888_94f6, 0xb91a_5f58, 0xb7b6_d208, 0x39a5_0c98, 0xb884_e578, 0xb969_72d5, 0xb980_48b1, 0x39eb_6090,
    ],
    [
        0xb8e2_c9b0, 0xb908_e19a, 0x3984_faa5, 0x3947_05c0, 0xb9bf_a436, 0xb8a2_8bfc, 0x3835_14c4, 0xb91e_51da,
        0x3944_ffce, 0xba1a_7944, 0xb98e_7d1b, 0x38c9_5db4, 0xb9d5_683f, 0xb78b_f2b4, 0xba45_d738, 0xb985_e28a,
        0x39f1_563d, 0x39f4_9c00, 0x397b_d4f2, 0x3a4c_e8e5, 0xb8e6_9d66, 0x393e_cc48, 0xba17_7540, 0xb826_dde8,
        0xba02_f942, 0x39e8_2e76, 0xb9ba_f25f, 0x3995_7797, 0x3a7c_7b7a, 0x3980_c2d2, 0xba12_a782, 0xb3de_7800,
        0x3a04_063c, 0x3a9d_19cf, 0x39ee_e38e, 0xb9ef_d09d, 0x3a68_cae0, 0x3896_e07a, 0x380e_c520, 0xba6f_ed22,
        0x3a6a_3758, 0x3948_e508, 0x390c_2c37, 0x397d_c4af, 0x3982_5d20, 0x388b_1f4a, 0x3a4f_4c18, 0x392c_eec4,
        0xb67b_1400, 0xb888_5768, 0xba20_4f8b, 0x3996_4248, 0x388c_cd5a, 0x37fe_7630, 0x399f_caaf, 0x39b9_1d8b,
        0xb90f_2b6e, 0x39f0_04b3, 0x3a34_d994, 0xb89a_a116, 0x39d9_c02e, 0x3a04_2f0a, 0x3a2c_af16, 0xb924_9aa1,
    ],
    [
        0x3950_aea6, 0xb909_f81e, 0xb9a0_886e, 0xb804_87fc, 0xb9b7_7874, 0x39fa_fc92, 0xba04_0d64, 0x382b_9226,
        0xb988_f145, 0xb968_efa2, 0x38eb_3212, 0x3907_267d, 0xba01_1014, 0xb90e_0d06, 0x3a18_eaa5, 0xb998_ba78,
        0x3ab4_04d4, 0x3982_a428, 0x3a19_368f, 0x3a0f_12b3, 0x394b_560c, 0xba36_15d3, 0x38ff_4d4a, 0x39d1_e6ee,
        0xb9f7_0fb7, 0x3a18_eb28, 0xb8ef_2545, 0x3890_00ed, 0xb9a9_470e, 0x3a81_984b, 0xb7b6_3808, 0x3961_b688,
        0xb88f_a6da, 0xb935_04e4, 0xb9c3_6632, 0xb9c1_47e8, 0x39b3_2afa, 0xb8ee_1d6a, 0x3954_dcd3, 0xba26_b9f7,
        0xb98d_ed84, 0xb904_c285, 0xb8c3_b047, 0xb9b7_84f5, 0x3978_2f96, 0x39ae_e4c0, 0x38d1_4370, 0xb9de_b253,
        0xb99e_7bbd, 0x39cf_82c6, 0x3711_873c, 0x3931_d886, 0xb9e3_e541, 0xb9af_1264, 0x3968_847c, 0xb8f5_0480,
        0x39b6_eb41, 0x3a1c_8520, 0x39de_de21, 0x383d_91ec, 0xb912_cb32, 0xb85f_11fc, 0xb9d0_15b0, 0x394c_4a7f,
    ],
    [
        0x39e1_fc5d, 0x3a34_99a0, 0x39c8_eae5, 0x3869_9c84, 0x3a07_97e0, 0x38e6_992a, 0x39cf_e5fc, 0x39b9_2fad,
        0x38e4_966a, 0xb870_8878, 0x3993_483e, 0x3991_4d96, 0xb789_6010, 0x3a2d_df77, 0xba85_786c, 0xba02_f306,
        0x3a53_19b6, 0x39bc_ee28, 0xb993_bd41, 0xb72e_0d98, 0xba15_9776, 0x3927_8868, 0xb8b8_8f60, 0x3a7f_ffae,
        0xb96b_7fac, 0x39ed_f747, 0xba21_757a, 0x39c3_a52f, 0x3a0f_e426, 0x3a39_5e70, 0x39d6_dbc9, 0xb89a_d027,
        0x3980_553c, 0xb97e_ba54, 0xb897_79b2, 0x3a45_0599, 0x39e3_2410, 0x3964_a582, 0x3882_cce7, 0x39af_5542,
        0x3a9c_f0cc, 0x396a_0f7d, 0xb949_3fa2, 0x3a55_ef32, 0xb8f9_abac, 0x38b4_be7d, 0xbaad_76e2, 0xb7e6_9814,
        0xb96e_fcbd, 0xb811_3b28, 0x3913_f8c7, 0x3912_b62a, 0xb9bd_b278, 0xb9be_0e25, 0xb8b2_8ba0, 0x39d2_5fee,
        0x397b_212c, 0xb888_1494, 0x38c9_975b, 0x38d9_e8aa, 0x3965_ae63, 0xb82f_0083, 0xb95f_ef1d, 0x3a02_74ce,
    ],
    [
        0x39d2_ac70, 0xb958_9058, 0x3a2a_191c, 0x3701_99c0, 0xb94e_a350, 0xb9a7_9bcc, 0x3797_3900, 0xb873_ed19,
        0x39dc_0b85, 0x3861_713c, 0x3992_7c47, 0x3a15_0b8f, 0xba3e_c766, 0x3a99_33aa, 0xb9e6_9d26, 0xb6d4_4aa0,
        0xb9a3_a4e6, 0xb81f_698c, 0xb964_db12, 0xb94b_e335, 0x3901_acea, 0xb96b_5f2d, 0xb8f0_28d2, 0x38dc_b5a0,
        0xb8a2_1cb8, 0xb94e_da0a, 0x381d_5ea0, 0x393b_65a4, 0x399f_df94, 0x3a0d_087d, 0xb91c_917c, 0xb81f_2e10,
        0x39c6_9074, 0xb9a7_ea14, 0x3932_9b6e, 0x3a0a_3288, 0xb98f_47ba, 0x3a10_fc22, 0xba94_5f5c, 0x3936_e2fd,
        0x389a_0ed4, 0x38c9_c8b8, 0x39c2_52da, 0x395b_00ff, 0x38fc_cb02, 0xb91c_94e0, 0x3860_1de8, 0x3945_e3ee,
        0xb901_0f63, 0xba24_631c, 0x39a4_a071, 0xba47_b022, 0xb99f_0d73, 0x3816_b840, 0x385a_7730, 0x398e_9061,
        0xb7c0_2248, 0x38b3_00f4, 0x38c7_1814, 0xb953_82ce, 0x3919_cdce, 0x38c2_3e29, 0x392a_f4ce, 0x388e_885d,
    ],
];

#[rustfmt::skip]
const QWEN3_LOGITS: [[u32; WIDTH]; PROMPT.len()] = [
    [
        0xb997_36bb, 0xb9ce_8b74, 0xb9ba_ba77, 0xb9a3_d99b, 0x399c_9095, 0xb9e3_1962, 0xb919_aaba, 0x3914_7649,
        0x39a9_bfd4, 0xb953_c0f0, 0xb993_a9e9, 0xba0d_20dd, 0x3a04_4570, 0x39f2_0a74, 0x3954_aaac, 0xb8b7_9307,
        0x3a73_e77a, 0x3823_0e37, 0x3992_69bd, 0x3983_a5a7, 0xb9cb_63ee, 0xb91c_ffa2, 0x39bd_0a32, 0x3a39_6888,
        0xba28_d73f, 0xb859_34e4, 0xba28_6346, 0xba15_4347, 0xb9f9_86f0, 0x3a06_7ef9, 0x38f7_4fa8, 0x387b_9489,
        0x39aa_d0d8, 0xb940_231c, 0x37dc_4640, 0x389b_df72, 0x3a35_d23f, 0x38be_77fe, 0xb8c3_ab90, 0xb99a_c3d2,
        0xba45_eaa4, 0xb84f_3afc, 0xba06_0c70, 0x38d9_2d34, 0x39a0_f102, 0xb887_6e80, 0xb9dd_d65e, 0x3989_2802,
        0xb716_9be4, 0x3946_981b, 0xba10_8f20, 0xb9be_2f68, 0xba30_0708, 0xb924_76ea, 0x3957_ba30, 0xb989_f78b,
        0xb88e_e764, 0xb924_b305, 0xb71a_c380, 0x39a3_8f3c, 0xb871_7830, 0xb975_2dbd, 0xb96f_8373, 0x39f8_24c1,
    ],
    [
        0xb819_f2b6, 0xb8a9_c2f3, 0x398e_7fba, 0x3948_0d82, 0xb9d9_93d2, 0xb877_9a60, 0x37e7_9948, 0xb911_e5a9,
        0x394d_3b07, 0xba09_5f70, 0xb98c_96fa, 0x38fe_dd51, 0xb9d2_3ce4, 0xb83b_75b8, 0xba44_2b48, 0xb962_a3af,
        0x39f0_0e59, 0x39f7_046b, 0x397a_8ba7, 0x3a44_5306, 0xb8be_d134, 0x3946_2fba, 0xba16_3bcc, 0xb86a_d2e8,
        0xba06_a998, 0x39d7_6508, 0xb9bb_9c54, 0x39a1_66ad, 0x3a83_21b3, 0x3988_3083, 0xba16_ba10, 0xb790_19c8,
        0x3a02_346a, 0x3aa1_7cc2, 0x39ed_f0c9, 0xb9f7_e7c7, 0x3a6a_0f0e, 0x38a2_d4ed, 0x37fa_2f60, 0xba75_dfde,
        0x3a77_2210, 0x394e_f549, 0x3902_f8a2, 0x3979_378a, 0x3982_b1fd, 0x3878_3c00, 0x3a4f_dc82, 0x392e_2394,
        0xb65a_3980, 0xb894_2b10, 0xba21_042e, 0x399b_bfdc, 0x3880_5aa8, 0x3887_9d80, 0x399e_99f0, 0x39cc_cf45,
        0xb90e_36f0, 0x39ec_b6d9, 0x3a37_279d, 0xb8bc_8701, 0x39dd_5906, 0x39fd_139a, 0x3a36_33ae, 0xb919_5c07,
    ],
    [
        0x398a_3342, 0xb865_3438, 0xb99b_f5e1, 0x3767_0e80, 0xb9dc_f0f8, 0x3a0c_6f76, 0xba07_03aa, 0x3851_c980,
        0xb972_2d6a, 0xb941_8fb0, 0x38fc_2692, 0x3911_c9ee, 0xba06_151a, 0xb927_6b5e, 0x3a0e_959f, 0xb98a_0654,
        0x3ab5_d5f6, 0x397e_d06a, 0x3a1f_10d3, 0x3a04_78d7, 0x3953_d303, 0xba2b_9c8e, 0x3902_46c3, 0x39b3_b0bc,
        0xb9fb_706d, 0x3a19_50a1, 0xb8c7_811f, 0x38cc_583a, 0xb99d_659e, 0x3a85_e29e, 0xb820_8336, 0x3955_95ed,
        0xb835_d07c, 0xb8d1_1660, 0xb9b5_779e, 0xb9c0_0bce, 0x39c5_c860, 0xb8a2_d25c, 0x3940_6bb3, 0xba2f_9522,
        0xb932_f1e0, 0xb8d9_cfe5, 0xb88d_1db7, 0xb9d5_411f, 0x3950_b989, 0x39ab_d64b, 0x38b4_2622, 0xb9e5_fe4e,
        0xb9af_5e18, 0x39ce_57c1, 0x37ff_f01e, 0x3969_2c45, 0xb9df_87ca, 0xb99d_a5c0, 0x3983_1979, 0xb886_e440,
        0x39bc_9042, 0x3a27_794e, 0x39ec_7546, 0x380c_9cf2, 0xb8f5_97f2, 0xb825_d654, 0xb9ab_991c, 0x3945_40cd,
    ],
    [
        0x3a07_9f94, 0x3a37_2f14, 0x39e0_79ce, 0x380d_1060, 0x39e9_4dee, 0x388b_f16c, 0x39d7_2e58, 0x39bc_d0af,
        0x38fc_7f52, 0xb74d_da60, 0x3983_7430, 0x3992_2b48, 0x3828_e28c, 0x3a23_7fc8, 0xba81_105a, 0xb9ec_84fe,
        0x3a4c_323e, 0x39c8_284b, 0xb994_55b3, 0xb889_2a9d, 0xba10_22ed, 0x3936_e279, 0xb90d_fee1, 0x3a82_8c17,
        0xb970_cc01, 0x39d3_1efe, 0xba1e_bf13, 0x39bf_388e, 0x3a25_e22a, 0x3a36_36bc, 0x39cc_2f58, 0xb8b9_25bc,
        0x3961_15b6, 0xb986_7610, 0xb8bb_12f4, 0x3a40_6b2d, 0x39d9_c00e, 0x394b_7665, 0x3822_3c1a, 0x39b6_3ed2,
        0x3aa5_2f90, 0x396b_c04a, 0xb97b_3f72, 0x3a55_a8cb, 0xb8a3_8040, 0x3885_3736, 0xbaaa_5328, 0xb7bd_4338,
        0xb941_c6d8, 0xb870_ade0, 0x38fa_7c3c, 0x391a_7794, 0xb9cc_2a2f, 0xb9ac_52d3, 0xb8e8_c7a6, 0x39e0_2970,
        0x396b_ab22, 0xb8fa_94c2, 0x38ac_1502, 0x38ba_bb80, 0x394e_5120, 0xb89e_3767, 0xb961_5284, 0x3a06_7fec,
    ],
    [
        0x39ec_94a1, 0xb93d_40ed, 0x3a37_53f4, 0xb629_c5c0, 0xb964_c2d2, 0xb991_b48e, 0x37c9_99a0, 0xb84b_c865,
        0x39cd_1d58, 0x3905_4740, 0x39a2_c9f2, 0x3a12_b0d7, 0xba31_0102, 0x3a98_2b06, 0xb9d9_dc4c, 0x37a0_a658,
        0xb9b7_0a9c, 0xb7fa_e64a, 0xb971_4373, 0xb98e_d8c8, 0x38f3_a85b, 0xb935_0dd8, 0xb901_7d74, 0x38e1_a070,
        0xb799_86d0, 0xb994_b336, 0x383f_2fb2, 0x393a_710e, 0x399f_a521, 0x3a11_4a7f, 0xb930_527a, 0xb897_a99f,
        0x39bd_07ce, 0xb9a9_9d28, 0x393f_2dfc, 0x3a13_02cb, 0xb99c_0626, 0x3a14_a090, 0xba93_4fe3, 0x394a_dd3c,
        0x388a_540c, 0x38ad_6173, 0x39ba_4c93, 0x3951_6865, 0x38d5_ee7e, 0xb928_6770, 0x3822_97a0, 0x393f_0175,
        0xb909_0014, 0xba21_bb82, 0x39af_bd5b, 0xba4a_a500, 0xb99a_673c, 0x381e_66c0, 0x380c_c6a0, 0x399e_daa0,
        0x371e_8238, 0x3833_e80a, 0x38a0_b488, 0xb955_9893, 0x3949_8f14, 0x3888_94f6, 0x3902_0ee9, 0x38c6_c67c,
    ],
];

#[rustfmt::skip]
const QWEN35_LOGITS: [[u32; WIDTH]; PROMPT.len()] = [
    [
        0x389e_594a, 0xb9a2_45fd, 0xb9bd_3d15, 0xb9d4_8b50, 0xb742_c212, 0xba21_4a60, 0xb921_6f62, 0x3893_0b81,
        0x3a01_32f6, 0xb91b_658c, 0xb99b_bcd2, 0xba13_cc15, 0x3a00_4b82, 0x39e5_2665, 0x39dd_e1ac, 0x3988_da62,
        0x39b7_e860, 0x381a_6ade, 0xb7af_aea0, 0xb973_7045, 0xb9d0_97f1, 0xb8aa_36fc, 0x368a_9fa0, 0x3a48_7d2b,
        0xb9ee_ea80, 0xb94a_0f52, 0xba1b_8d72, 0xba2f_70e0, 0xb8d2_9aa0, 0x397e_0f2f, 0x396d_ec87, 0x3882_9edc,
        0x39a4_f5ad, 0xb978_e39a, 0xb86b_2548, 0xb942_2b1b, 0x3a20_2067, 0x39ad_1d24, 0x382b_d328, 0xba10_e8bf,
        0xba1b_9eca, 0xb908_a4fe, 0xb9b0_e1da, 0x3932_ceca, 0x39cf_cbc2, 0xb901_8c8e, 0xb97e_4bca, 0x3984_5288,
        0x389b_7856, 0x398f_ed96, 0xba1c_d620, 0xb9c4_fac5, 0xb9fd_78f2, 0x38df_bd70, 0x3986_69ab, 0xb97b_ecd0,
        0x3728_7ad0, 0xb998_ecf8, 0xb883_8ee4, 0x397e_88fe, 0xb907_bb45, 0xb877_2a31, 0x3813_e45f, 0x39c3_f70e,
    ],
    [
        0xb863_3bdc, 0xb9c8_a5a2, 0x39b3_f08f, 0x398e_b232, 0xb8bb_21c8, 0x388c_7258, 0xb7a2_07e0, 0xb91c_b65d,
        0x3995_10c0, 0xba55_697d, 0xb9b0_c92c, 0x393a_afe0, 0xb9c7_4059, 0xb91f_66ec, 0xba24_836e, 0xb96b_1048,
        0xb89d_6a3a, 0x398e_496e, 0x38b3_4b0a, 0x39f3_c7ca, 0xb99e_53af, 0x38ce_fb98, 0xba2d_3bee, 0x37c1_3288,
        0xb9de_990e, 0x39ee_3615, 0xb9b4_bef3, 0x38d6_2e93, 0x3a13_6d4d, 0x3900_741e, 0xba06_0e1f, 0xb88f_da30,
        0x39fc_6053, 0x3aa4_f390, 0x39d2_4ff6, 0xb9d2_da3e, 0x3a49_301b, 0x37e0_4f00, 0x360a_6200, 0xba1a_3f02,
        0x3a11_776a, 0x3927_ed1f, 0x3973_502a, 0x39b7_965d, 0x3987_d7af, 0x38e7_9142, 0x3a68_e17f, 0x38e3_ef6f,
        0x38bb_8160, 0xb921_0928, 0xba18_c1c2, 0x39b8_189d, 0x394c_10ac, 0x3873_53d8, 0x39a0_f76e, 0x392a_eb62,
        0xb95e_4300, 0x3a04_efd1, 0x3a1c_fd49, 0xb8e0_52dc, 0x3929_20de, 0x3a0c_a5df, 0x3a01_e6d8, 0xba02_b377,
    ],
    [
        0x397b_5b87, 0xb70e_afc0, 0xb98a_9187, 0xb87b_0646, 0xb964_02fa, 0x39df_5baa, 0xb958_0c85, 0xb8ae_1172,
        0xba06_ae64, 0xb9a2_703d, 0x390f_90ee, 0x3942_7c7f, 0xba27_7aba, 0xb8ca_ae20, 0x3a04_ab64, 0xb9d9_3490,
        0x3ab5_0b46, 0x38cb_3bb3, 0x39ce_8900, 0x38f9_f754, 0x398a_4b3a, 0xba3c_9498, 0xb799_c2c8, 0x39e8_b61c,
        0xb9e9_f50c, 0x3a00_e386, 0x385e_bc02, 0x38ed_f1d6, 0xb955_bc88, 0x3a62_71be, 0xb818_a64c, 0x38dc_d136,
        0x394f_a5b0, 0xb9ef_1d56, 0xb972_fe60, 0xb999_e0dc, 0x3931_c336, 0xb9ce_b364, 0x39bf_43bc, 0xba0a_3124,
        0xb95d_0d6a, 0xb93e_cb06, 0xb88d_ec25, 0xb954_c20c, 0x3868_ba64, 0x392c_ba48, 0x35d0_f200, 0xb9f3_df8a,
        0xb9e9_ab51, 0x39db_364f, 0x392d_e6bd, 0x393b_0b80, 0xb9b9_6a48, 0xb98d_dad7, 0x393c_438a, 0x3849_fd8e,
        0x39be_139c, 0x39e4_68c1, 0x3970_3abd, 0x3873_1e4f, 0x3714_0678, 0xb907_23de, 0xb966_795b, 0x397d_3746,
    ],
    [
        0x3a1e_df90, 0x3a18_9cc5, 0x3a31_9c34, 0x387c_38e8, 0x39d1_1622, 0x393a_6f83, 0x3a0b_42b6, 0x39aa_166d,
        0xb8dc_daf2, 0xb907_687f, 0x39a9_ffaf, 0x3a09_fff9, 0xb9ab_b13e, 0x3a33_0972, 0xba44_92f0, 0xb960_8f64,
        0x3a13_4312, 0x3999_b215, 0xb9e6_bef2, 0xb9cc_3692, 0xba14_b4ee, 0xb89b_f7a4, 0xb9c6_c962, 0x3a7c_1178,
        0x3636_1580, 0x39de_8f21, 0xb9ab_5f16, 0x3a01_4dad, 0x39ae_8fca, 0x39f0_5f86, 0x39ec_631b, 0xb8e4_15b1,
        0x3942_edc2, 0x3851_31ac, 0xb95d_1944, 0x3a10_18cc, 0x3976_2d1e, 0x39c5_fc5c, 0x38a3_2277, 0x398c_ce60,
        0x3a9a_e506, 0x3918_b29b, 0x399e_0836, 0x3a81_1964, 0xb976_a3c6, 0x38c0_9d08, 0xba86_6a1e, 0xb838_bdfd,
        0xb947_64ca, 0xb960_0288, 0x38f7_61c7, 0x3966_8933, 0xb9d5_d5e2, 0xb928_3837, 0xb896_b240, 0x398d_df5f,
        0x38e7_4560, 0xb8e9_880e, 0x3838_5948, 0xb72b_63d5, 0xb89b_da43, 0x3933_7613, 0xb992_c0c1, 0x39a6_6eca,
    ],
    [
        0x3956_12f0, 0x3894_608a, 0x3972_e275, 0x394c_2a9e, 0xba06_7688, 0x3795_8d14, 0xb7c8_b3b8, 0x374e_fd24,
        0x3875_cab0, 0x39f4_f9fb, 0x39a8_fd1c, 0x3a20_f004, 0xba0d_e241, 0x3a45_8fb4, 0xba28_4df0, 0x38be_ca58,
        0x394e_8f0b, 0x3911_99d2, 0x3904_31e3, 0x3a1d_7b6c, 0x3a26_ec72, 0xb9a9_2a28, 0xb93b_fb12, 0x38d8_01b8,
        0xb9f3_87ad, 0xb823_0082, 0x392f_455a, 0x39ad_dc16, 0x3884_8ab2, 0x3a34_0d62, 0xb763_22a0, 0x38ac_92c0,
        0x39ec_bb56, 0xb928_3384, 0xb98a_f134, 0xb90f_34f4, 0xb939_d4f1, 0x39c8_1e58, 0xba78_5c8b, 0xb925_7eb1,
        0x3914_a018, 0x3901_167f, 0x3905_1a1a, 0xb900_c413, 0xb7f4_d5e0, 0xb960_8373, 0x3997_e503, 0x38df_1f15,
        0xb959_3fa5, 0xba3d_cc60, 0x3919_f837, 0xba8d_217e, 0xba45_14e2, 0x3902_cea8, 0x391a_ea57, 0x3a30_6d5f,
        0x3a0c_0057, 0x3756_02b0, 0x37c2_fbc0, 0xb97e_0318, 0x3a45_fb86, 0x3971_bb7a, 0x395e_e30a, 0xb97a_2068,
    ],
];

#[rustfmt::skip]
const LLAMA32_LOGITS: [[u32; WIDTH]; PROMPT.len()] = [
    [
        0xb997_258f, 0xb9ce_7e70, 0xb9ba_b425, 0xb9a3_d229, 0x399c_83cc, 0xb9e3_0f6a, 0xb919_a062, 0x3914_6e00,
        0x39a9_b7b4, 0xb953_b096, 0xb993_a54a, 0xba0d_19a9, 0x3a04_3e4e, 0x39f1_fc88, 0x3954_9fb8, 0xb8b7_7074,
        0x3a73_db34, 0x3823_0518, 0x3992_5f76, 0x3983_97e4, 0xb9cb_55c2, 0xb91c_f78b, 0x39bc_fbce, 0x3a39_5f29,
        0xba28_d0b8, 0xb859_2a28, 0xba28_5a7e, 0xba15_3b47, 0xb9f9_7aea, 0x3a06_76fa, 0x38f7_413d, 0x387b_836b,
        0x39aa_c9a4, 0xb940_114f, 0x37dc_4b00, 0x389b_c198, 0x3a35_cb1d, 0x38be_7322, 0xb8c3_aae4, 0xb99a_c280,
        0xba45_de39, 0xb84f_30cc, 0xba06_06c9, 0x38d9_2828, 0x39a0_ecc1, 0xb887_7194, 0xb9dd_c89c, 0x3989_2005,
        0xb716_6784, 0x3946_87b6, 0xba10_8893, 0xb9be_2703, 0xba30_013a, 0xb924_6988, 0x3957_ad7e, 0xb989_ed3b,
        0xb88e_db51, 0xb924_aa63, 0xb71b_2850, 0x39a3_844e, 0xb871_58f0, 0xb975_1f82, 0xb96f_7002, 0x39f8_11e5,
    ],
    [
        0xb8c8_ffb1, 0xb8ee_0e52, 0x398d_da1f, 0x394d_8b76, 0xb9ce_7230, 0xb898_1784, 0x3835_3510, 0xb91c_9a2a,
        0x3941_d77d, 0xba11_f960, 0xb98c_66f0, 0x38dc_6ae2, 0xb9d8_e9a2, 0xb80d_f416, 0xba44_cb82, 0xb982_5aff,
        0x39f4_6def, 0x39f5_e4aa, 0x3985_bc59, 0x3a4c_037c, 0xb8cb_963e, 0x394b_1fb4, 0xba12_89d2, 0xb83d_bd78,
        0xba03_16ac, 0x39dc_b99e, 0xb9ba_79cb, 0x399b_d1e5, 0x3a80_bdec, 0x3989_6382, 0xba14_e8fc, 0xb762_0db0,
        0x3a02_b9b2, 0x3a9e_8400, 0x39ea_def0, 0xb9e9_a019, 0x3a68_64dd, 0x3897_bef6, 0x381e_0f40, 0xba6e_f46a,
        0x3a6d_9f3e, 0x3949_f4c9, 0x390a_1f7b, 0x3972_f524, 0x3973_4fd4, 0x388e_6479, 0x3a4f_89d0, 0x3935_2a5b,
        0xb725_8f20, 0xb87e_ef40, 0xba20_a442, 0x3992_62b3, 0x388b_c972, 0x384f_c570, 0x39a2_cd0a, 0x39c5_c474,
        0xb913_6948, 0x39eb_09ce, 0x3a38_c636, 0xb8a3_5303, 0x39dd_0770, 0x3a01_128e, 0x3a31_eed0, 0xb90a_0886,
    ],
    [
        0x395a_1728, 0xb8f2_3570, 0xb997_52dc, 0xb7db_7f58, 0xb9c3_0288, 0x39fb_31e2, 0xba03_11d4, 0x3830_2766,
        0xb988_fff8, 0xb948_ee2c, 0x38f0_e0d3, 0x390d_b00e, 0xba01_7983, 0xb91c_6959, 0x3a18_e291, 0xb994_b6a5,
        0x3ab3_3ee1, 0x3982_e544, 0x3a1b_8f0e, 0x3a0d_0a5c, 0x3955_bde7, 0xba31_f5dd, 0x390f_4e36, 0x39cd_96b0,
        0xb9f5_8669, 0x3a12_a92e, 0xb8eb_b034, 0x38a5_5c50, 0xb99f_5e32, 0x3a82_7144, 0xb7f4_d3f0, 0x3953_e673,
        0xb898_e808, 0xb92a_ea26, 0xb9c5_24c4, 0xb9ba_8c20, 0x39b0_cc91, 0xb8eb_5856, 0x3956_a37f, 0xba24_b069,
        0xb986_d318, 0xb902_c32c, 0xb8c6_8b80, 0xb9bb_1258, 0x3966_aaeb, 0x39ae_4ba9, 0x38d0_db15, 0xb9d9_509c,
        0xb99f_e974, 0x39cf_d1c2, 0x3705_06a8, 0x3929_1d06, 0xb9e2_9051, 0xb9a5_61cc, 0x396b_7e0e, 0xb8c7_8e3d,
        0x39b4_0d81, 0x3a18_fdb6, 0x39e3_98e2, 0x382d_698a, 0xb90b_e65e, 0xb884_794c, 0xb9c5_bf46, 0x3961_ddb7,
    ],
    [
        0x39e7_2124, 0x3a38_ae2a, 0x39d1_9281, 0x3883_293c, 0x3a00_0f22, 0x38f0_0e5c, 0x39cf_c8cc, 0x39b9_805f,
        0x38de_1274, 0xb7cc_a680, 0x3995_47df, 0x3995_a9c2, 0xb7c4_cb60, 0x3a29_0755, 0xba84_a99e, 0xba00_fe0a,
        0x3a54_052c, 0x39be_69f0, 0xb98b_b844, 0xb76c_41d0, 0xba11_ab24, 0x3932_f48f, 0xb891_4e24, 0x3a7d_fe54,
        0xb96c_1723, 0x39e2_5a5b, 0xba20_c70a, 0x39c9_7e7c, 0x3a14_080a, 0x3a3c_f049, 0x39d1_8e06, 0xb8b5_9022,
        0x397a_92ef, 0xb972_e4b8, 0xb8a4_a330, 0x3a47_6bc1, 0x39e1_233c, 0x3964_183b, 0x3887_e399, 0x39b0_933b,
        0x3a9e_2e44, 0x396a_48a8, 0xb94a_a497, 0x3a52_d2dd, 0xb90e_4298, 0x38b7_c0a6, 0xbaac_d871, 0xb7a4_9a38,
        0xb975_5380, 0xb801_e588, 0x3912_a85f, 0x3909_a04a, 0xb9bd_e12a, 0xb9b4_0828, 0xb8a6_6a8f, 0x39de_13c2,
        0x3978_66cd, 0xb89c_b384, 0x38e6_95ec, 0x38d0_48c6, 0x396b_1d19, 0xb860_7d59, 0xb94b_619c, 0x3a08_d14b,
    ],
    [
        0x39d9_f12c, 0xb945_51cd, 0x3a2e_f2a8, 0x3780_1ad8, 0xb96d_cfd3, 0xb9a4_d245, 0x37a1_6d70, 0xb86e_bc3f,
        0x39da_5893, 0x38bb_70e4, 0x3995_4b08, 0x3a17_7c66, 0xba40_88b3, 0x3a96_e4e3, 0xb9e4_4db4, 0x3558_1400,
        0xb9a0_fd4b, 0xb815_8118, 0xb954_e905, 0xb950_92aa, 0x3910_19d1, 0xb95e_24d6, 0xb8c5_2ef4, 0x38ce_3650,
        0xb8a2_e6b0, 0xb967_480e, 0x3829_8d42, 0x3949_90c1, 0x39a9_d656, 0x3a11_8099, 0xb926_e115, 0xb85e_8616,
        0x39c3_3281, 0xb9a2_989d, 0x392a_fcbb, 0x3a0d_84f7, 0xb991_4585, 0x3a11_739c, 0xba94_415b, 0x393b_4650,
        0x38b8_3e58, 0x38cc_73c2, 0x39c1_8a11, 0x394e_2d92, 0x38d6_fcd6, 0xb91a_abe4, 0x3864_5038, 0x394e_ea54,
        0xb908_49c9, 0xba23_bfec, 0x39a4_97f4, 0xba4a_02ee, 0xb99f_b35c, 0x386e_8748, 0x3872_ecf0, 0x399c_2ec9,
        0xb7d6_f608, 0x389c_baac, 0x38e6_d976, 0xb958_d95e, 0x3921_2e19, 0x38a9_2e52, 0x3940_8564, 0x38ca_0a42,
    ],
];

#[rustfmt::skip]
const MUSE_GLIMMER_LOGITS: [[u32; WIDTH]; PROMPT.len()] = [
    [
        0xbd2a_428c, 0xbbc7_6493, 0x3cdf_50af, 0x3c9a_bf84, 0xbcdf_50af, 0xbc2c_b562, 0x3c5b_e937, 0x3c44_7b98,
        0x3cb9_cb6e, 0x3c5b_e937, 0xbc9a_bf84, 0xbd1a_1712, 0xbcdf_50af, 0x3c8f_e3bb, 0xbbf8_8c95, 0xbbf8_8c95,
        0x3c44_7b98, 0x3ce7_f837, 0x3d11_5c57, 0x3d03_d2c5, 0xbc72_f533, 0x3ac8_52dc, 0x3c9a_bf84, 0x3d03_d2c5,
        0xbc44_7b98, 0xbc14_a038, 0xbcd6_5e10, 0xbd1f_4777, 0x3cdf_50af, 0x3c8f_e3bb, 0x3c84_cb98, 0xbc14_a038,
        0xbbf8_8c95, 0xbb48_22fd, 0xbb48_22fd, 0x3d1f_4777, 0x3cb9_cb6e, 0x3d00_154f, 0x3d07_6b47, 0x3cb9_cb6e,
        0xbcaf_b5ef, 0xbbe0_05bb, 0xbccd_20f5, 0xbc9a_bf84, 0xbbc7_6493, 0xbb16_2f2c, 0xbb48_22fd, 0x3c08_7b33,
        0xbbae_abe8, 0x3d00_154f, 0xbc8f_e3bb, 0xbca5_5bd7, 0xbac8_52dc, 0xbce7_f837, 0x3c14_a038, 0xbac8_52dc,
        0x3c72_f533, 0xbbf8_8c95, 0x3cb9_cb6e, 0x3c95_595f, 0xbcdf_50af, 0xbc14_a038, 0x3bf8_8c95, 0x3d2a_428c,
    ],
    [
        0xbbfb_f530, 0x3cf2_d540, 0x3cea_7238, 0x3c86_82ab, 0xbc91_b8cb, 0x3c2f_0a9e, 0x3c2f_0a9e, 0x3c9c_b053,
        0x3b4a_eb0a, 0xbbca_2498, 0xbc5e_d298, 0x3cbc_015d, 0xbcbc_015d, 0xbacb_1cef, 0xbd1d_ecdc, 0xbb97_f219,
        0x0000_0000, 0x3d22_d501, 0x3c91_b8cb, 0x3d1d_ecdc, 0x3acb_1cef, 0xbb4a_eb0a, 0xbd15_a203, 0x0000_0000,
        0xbd33_ae0b, 0x3bca_2498, 0xbcb1_d734, 0x3acb_1cef, 0x3d1b_4a0a, 0x0000_0000, 0xbcf2_d540, 0x3bca_2498,
        0x3cea_7238, 0x3d3d_20a7, 0x3d1b_4a0a, 0xbd2b_4be8, 0x3cb1_d734, 0x0000_0000, 0xbbfb_f530, 0xbd37_b96f,
        0x3d2b_4be8, 0x3c16_a666, 0x3bca_2498, 0x3c76_2308, 0x3c9c_b053, 0x0000_0000, 0x3ce1_c1a3, 0x3c97_3c98,
        0xbb18_4619, 0xbacb_1cef, 0xbcc0_fb2e, 0xbb97_f219, 0xbacb_1cef, 0x3b97_f219, 0x3be3_1a97, 0xbbca_2498,
        0x3c91_b8cb, 0x3b97_f219, 0x3d12_9af5, 0xbbca_2498, 0x3c86_82ab, 0x3c22_e222, 0x3d05_1795, 0xbc91_b8cb,
    ],
    [
        0xbc39_6341, 0x3aa7_a7c4, 0xbc8c_c29b, 0x3c11_2e62, 0xbcee_553f, 0x3cc9_1a5b, 0xbc39_6341, 0x3b7b_0b83,
        0xbaa7_a7c4, 0xbc39_6341, 0x3c39_6341, 0xbcc9_1a5b, 0xbd0a_1f11, 0xbcc1_0c9b, 0x3d1d_f5f0, 0xbce7_4c28,
        0x3d29_4530, 0x3d0f_a3c6, 0x3c73_eb80, 0x3d27_9301, 0x3cc9_1a5b, 0xbcee_553f, 0xbcc9_1a5b, 0xbcd0_f4f5,
        0xbd36_bc3e, 0x3d04_3574, 0x3c39_6341, 0x3cb8_cc87, 0xbbf9_947f, 0x3c39_6341, 0xbb92_56e3, 0xbc8c_c29b,
        0xbcb8_cc87, 0x3ce0_0e45, 0x3c4d_282b, 0xbd01_1a05, 0x3c83_6fef, 0xbc25_6365, 0xbca7_b993, 0xbd3d_e0c4,
        0x3cd0_f4f5, 0x3b92_56e3, 0x3c73_eb80, 0xbd07_370b, 0x3ba7_1bdb, 0x3cbc_f2cc, 0x3ca7_b993, 0xbce0_0e45,
        0xbc4d_282b, 0xbbf9_947f, 0x3b92_56e3, 0xbbd0_7a8a, 0x3b7b_0b83, 0xbc60_aca5, 0x3c95_ebaf, 0xbaa7_a7c4,
        0x0000_0000, 0x3d14_c6a9, 0x3c60_aca5, 0xbb51_5458, 0x3cc9_1a5b, 0x3bd0_7a8a, 0xbc4d_282b, 0x3d04_3574,
    ],
    [
        0x3c6d_884f, 0x3c6d_884f, 0x3cf0_0e7d, 0xbc84_9bf3, 0xbcf0_0e7d, 0xbce5_cd87, 0x3d25_59c3, 0x3cca_420f,
        0x3c51_3dbd, 0xbb74_17fa, 0xbc92_1f2f, 0xba74_84af, 0x3ccf_fbbb, 0x3b98_665b, 0xbd15_e634, 0xbc17_17b1,
        0xbbb6_a5ce, 0x3d12_40d8, 0x3c17_17b1, 0x3cac_0fa4, 0xbc42_e32d, 0xbb98_665b, 0xbd14_19d2, 0x3cdb_1c5a,
        0xbcc4_6d22, 0x3c84_9bf3, 0x3c34_67d9, 0xbcf9_df27, 0x3d0a_5b89, 0xbc34_67d9, 0x3b89_3c36, 0x3bf2_bf25,
        0x3b74_17fa, 0xbc17_17b1, 0x3cca_420f, 0x3c9f_4791, 0xbbf2_bf25, 0x3c08_4770, 0xbd1c_9db1, 0x3c25_cdef,
        0x3d1e_2e12, 0x3ba7_89c6, 0xbc42_e32d, 0x3cac_0fa4, 0x3d21_2cec, 0xbc17_17b1, 0xbc51_3dbd, 0xbcbe_7d40,
        0x3cb2_4e15, 0xbcea_fc0d, 0x3c2d_1e93, 0x3cf5_04d7, 0xbce0_82ed, 0xbc17_17b1, 0xbb74_17fa, 0x3c08_4770,
        0xbcb8_72c5, 0xbb98_665b, 0x3c51_3dbd, 0xbb89_3c36, 0xbcbe_7d40, 0xbbf2_bf25, 0xbbf2_bf25, 0x3ce0_82ed,
    ],
    [
        0x3cc0_493f, 0xbc2d_dab5, 0x3cf8_ea4b, 0xbbdf_492d, 0xbd20_bd5a, 0xbce9_304d, 0x3d12_d0be, 0x3b00_533a,
        0x3cc6_7bfb, 0xba80_5fd5, 0xbbbf_b43b, 0x3b00_533a, 0x3cf8_ea4b, 0xbbbf_b43b, 0xbca6_5c8d, 0x3b40_5d5d,
        0xbcee_8d42, 0x3cd2_879b, 0xba80_5fd5, 0xbc3d_1d6c, 0x3b9f_fa24, 0x3a80_5fd5, 0xbd10_d66b, 0x3bdf_492d,
        0xbccc_90e0, 0xbc83_95ee, 0x3cee_8d42, 0xbce9_304d, 0x3d12_d0be, 0xbbbf_b43b, 0x3b00_533a, 0xbc0e_f612,
        0x3b9f_fa24, 0x0000_0000, 0xbbfe_b313, 0xbcb9_f90f, 0xbc9f_9ba3, 0x3c5b_36e0, 0xbd2c_cf73, 0x3bdf_492d,
        0x3c78_b083, 0x3bfe_b313, 0x3b40_5d5d, 0xba80_5fd5, 0x3d1d_8ff0, 0xbc26_2cf3, 0x3d01_65fe, 0xbc0e_f612,
        0x3c7f_f3dd, 0xbd16_9b8a, 0x3cad_022b, 0x3c0e_f612, 0xbc1e_775f, 0xba80_5fd5, 0xba00_62fc, 0x3cc6_7bfb,
        0x3b00_533a, 0xbc91_cac7, 0x3b40_5d5d, 0xbbcf_83b8, 0x3bbf_b43b, 0xbc26_2cf3, 0x3c0e_f612, 0x3cc0_493f,
    ],
];
