// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use std::ops::ControlFlow;
use std::time::Duration;

use aries_ioctl::MockDevice;
use serde_json::json;

use super::*;
use crate::archive::{FEATURE_BATCHED_GEMM_V1, FLAG_HAS_A16_ACTIVATIONS, FLAG_HAS_BATCHED_PREFILL};
use crate::pack_llm::tests::{
    synthetic_gemm_params, synthetic_global8_gemm, weight_reading_gemm_hook,
};
use crate::pack_llm::{PackLlmRunner, TEST_MOCK_DEVICE};
use crate::pack_qwen::tests::{SynthEntry, TempPack, write_synthetic_pack_full};

const H: usize = 512;
const INTER: usize = 256;
const VOCAB: usize = 512;
const HEAD_DIM: usize = 64;
const EXPERTS: usize = 6;
/// Rotation block of the packs: the projections' inputs are Walsh-Hadamard transformed.
const HADAMARD: usize = 64;
/// Output scale and shift that keep the outputs of [`weights`] in range: weight = code * 0.0025.
const OUT_SCALE: f32 = 0.16;
const SHIFT: u8 = 15 + 13;
const PROMPT: [u32; 5] = [2, 77, 130, 401, 9];

fn weights(k: usize, n: usize, seed: usize) -> Vec<u8> {
    let mut s = seed as u64 * 0x9e37_79b9 + 1;
    (0..k * n)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (((s >> 40) % 61) as i8 - 30) as u8
        })
        .collect()
}

fn gemm(name: &str, k: usize, n: usize, seed: usize) -> SynthEntry {
    let mxq = synthetic_global8_gemm(
        k,
        n,
        &weights(k, n, seed),
        &synthetic_gemm_params(n, SHIFT),
        OUT_SCALE,
    );
    SynthEntry::mxq(name, mxq)
}

/// Entries and metadata of one expert projection.
fn expert_bank(role: &str, k: usize, n: usize, seed: usize) -> (Value, Vec<SynthEntry>) {
    let name = |s: &str| format!("layer_01_moe_{role}_g0_{s}");
    let per = k * n / 4;
    let all: Vec<Vec<u8>> = (0..EXPERTS).map(|e| weights(k, n, seed + e)).collect();
    let mut entries = vec![gemm(&name("tmpl.mxq"), k, n, seed)];
    for b in 0..4 {
        let slab = all
            .iter()
            .flat_map(|w| w[b * per..(b + 1) * per].to_vec())
            .collect();
        entries.push(SynthEntry::raw_bytes(name(&format!("weg_b{b}")), slab));
    }
    entries.push(SynthEntry::raw_bytes(
        name("prm"),
        synthetic_gemm_params(n, SHIFT).repeat(EXPERTS),
    ));
    let e = EXPERTS as u64;
    entries.push(SynthEntry::tensor(
        name("out_scales"),
        vec![e],
        &[OUT_SCALE; EXPERTS],
    ));
    entries.push(SynthEntry::tensor(
        name("max_w_l2"),
        vec![e],
        &[700.0; EXPERTS],
    ));
    let meta = json!({"k": k, "n": n, "groups": [{
        "bits": 8,
        "template_mxq": name("tmpl.mxq"),
        "expert_ids": (0..EXPERTS).collect::<Vec<_>>(),
        "weg_entries": (0..4).map(|b| name(&format!("weg_b{b}"))).collect::<Vec<_>>(),
        "weg_per_expert_bytes": vec![per; 4],
        "prm_entry": name("prm"),
        "prm_per_expert_bytes": n / 64 * 512,
        "out_scales_entry": name("out_scales"),
        "out_scales_per_expert": 1,
        "max_w_l2_entry": name("max_w_l2"),
    }]});
    (meta, entries)
}

/// The parts of a two-layer pack (dense, then MoE).
struct Parts {
    config: Value,
    moe_meta: Value,
    entries: Vec<SynthEntry>,
}

fn parts() -> Parts {
    parts_with_gate(true)
}

/// `fused`: the gate comes out of `q_proj`, as in packs of the released checkpoint. Otherwise it
/// has its own `att_gate` projection.
fn parts_with_gate(fused: bool) -> Parts {
    let (heads, kv_heads) = if fused { (3, 1) } else { (8, 4) };
    let config = json!({
        "architectures": ["MiniCPM5MoEForCausalLM"], "model_type": "minicpm5_moe",
        "hidden_act": "silu", "hidden_size": H, "intermediate_size": INTER,
        "moe_intermediate_size": INTER, "num_hidden_layers": 2, "first_k_dense_replace": 1,
        "n_routed_experts": EXPERTS, "num_experts_per_tok": 2, "n_shared_experts": 1,
        "routed_scaling_factor": 3.66, "use_gated_attention": true, "rope_scaling": null,
        "num_attention_heads": heads, "num_key_value_heads": kv_heads, "head_dim": HEAD_DIM,
        "vocab_size": VOCAB, "rope_theta": 5_000_000.0, "rms_norm_eps": 1e-6,
        "bos_token_id": 0, "eos_token_id": [1, 511],
    });
    let (up_bank, up) = expert_bank("gate_up", H, 2 * INTER, 100);
    let (down_bank, down) = expert_bank("down", INTER, H, 200);
    let moe_meta = json!({
        "version": 1, "num_experts": EXPERTS, "top_k": 2,
        "moe_intermediate_size": INTER, "shared_intermediate_size": INTER,
        "routed_scaling_factor": 3.66, "norm_topk_prob": true,
        "scoring": "sigmoid_with_bias_top_k", "activation": {"kind": "swiglu"},
        "up_bank": up_bank, "down_bank": down_bank,
    });

    let wave =
        |len: usize, f: f32| -> Vec<f32> { (0..len).map(|i| (i as f32 * f).sin() * 0.5).collect() };
    let router: Vec<f32> = wave(EXPERTS * H, 0.71).iter().map(|w| w * 0.2).collect();
    let h = H as u64;
    let q_dim = heads * HEAD_DIM;
    let qkv = q_dim * if fused { 2 } else { 1 } + 2 * kv_heads * HEAD_DIM;
    let mut entries = vec![
        SynthEntry::tensor(
            "embed_tokens",
            vec![VOCAB as u64, h],
            &wave(VOCAB * H, 0.013),
        ),
        SynthEntry::tensor("final_norm", vec![h], &[1.0; H]),
        gemm("lm_head.mxq", H, VOCAB, 1),
        gemm("layer_00_gate_up_proj.mxq", H, 2 * INTER, 2),
        gemm("layer_00_down_proj.mxq", INTER, H, 3),
        SynthEntry::tensor("layer_01_moe_router_w", vec![EXPERTS as u64, h], &router),
        SynthEntry::tensor(
            "layer_01_moe_router_bias",
            vec![EXPERTS as u64],
            &[0.02, -0.03, 0.01, 0.0, -0.01, 0.03],
        ),
        gemm("layer_01_shared_gate_up_proj.mxq", H, 2 * INTER, 4),
        gemm("layer_01_shared_down_proj.mxq", INTER, H, 5),
    ];
    for l in 0..2 {
        let name = |s: &str| format!("layer_{l:02}_{s}");
        entries.extend([
            SynthEntry::tensor(name("input_layernorm"), vec![h], &[1.0; H]),
            SynthEntry::tensor(name("post_attention_layernorm"), vec![h], &[1.0; H]),
            gemm(&name("qkv_proj.mxq"), H, qkv, 10 + l),
            gemm(&name("o_proj.mxq"), q_dim, H, 20 + l),
        ]);
        if !fused {
            entries.push(gemm(&name("att_gate.mxq"), H, q_dim, 30 + l));
        }
    }
    entries.extend(up);
    entries.extend(down);
    Parts {
        config,
        moe_meta,
        entries,
    }
}

fn write(mut p: Parts) -> TempPack {
    p.entries.push(SynthEntry::config_json(
        "layer_01_moe_meta.json",
        &p.moe_meta,
    ));
    write_synthetic_pack_full(
        ArchFamily::MiniCpm5MoE,
        p.config,
        true,
        Some(&SynthEntry::tensor(
            "hadamard_max_block",
            vec![1],
            &[HADAMARD as f32],
        )),
        &p.entries,
        &[FEATURE_A16_S8S8_V1, FEATURE_BATCHED_GEMM_V1],
        FLAG_HAS_A16_ACTIVATIONS | FLAG_HAS_BATCHED_PREFILL,
    )
}

pub(crate) fn synthetic_moe_pack() -> TempPack {
    write(parts())
}

fn load(pack: &TempPack, opts: PackLlmOptions) -> Result<PackLlmRunner> {
    PackLlmRunner::load(
        &pack.0,
        PackLlmOptions {
            max_seq_len: 16,
            dispatch_stats: true,
            ..opts
        },
    )
}

fn load_on(mock: &Arc<MockDevice>, pack: &TempPack, opts: PackLlmOptions) -> Result<PackLlmRunner> {
    TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(mock.clone()));
    let runner = load(
        pack,
        PackLlmOptions {
            backend: PackBackend::Mock,
            ..opts
        },
    );
    TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = None);
    runner
}

fn cpu_sim(pack: &TempPack) -> PackLlmRunner {
    load(
        pack,
        PackLlmOptions {
            backend: PackBackend::CpuSim,
            ..PackLlmOptions::default()
        },
    )
    .unwrap()
}

/// The whole model on a mock that computes from the relocated addresses gives the CPU simulator's
/// logits and tokens, with the blocking submit, completion polling and the compact KV cache.
#[test]
fn device_path_matches_cpu_sim() {
    let pack = synthetic_moe_pack();
    let mut sim = cpu_sim(&pack);
    assert_eq!(sim.arch_family(), ArchFamily::MiniCpm5MoE);
    let want = sim.eval_prompt_logits(&PROMPT).unwrap();
    assert_eq!(want.len(), PROMPT.len() * VOCAB);
    assert!(want.iter().all(|v| v.is_finite()));
    assert_ne!(want[..VOCAB], want[VOCAB..2 * VOCAB]);
    let want_ids = sim.generate_ids(&PROMPT, 4, false).unwrap().generated_ids;

    for (poll, kv_compact) in [(false, false), (true, false), (false, true)] {
        let mock = Arc::new(MockDevice::new());
        mock.set_exec_model(Duration::from_micros(200), true);
        let opts = PackLlmOptions {
            kv_compact,
            ..PackLlmOptions::default()
        };
        let mut runner = load_on(&mock, &pack, opts).unwrap();
        mock.set_compute_hook(weight_reading_gemm_hook());
        runner.arena_mut().unwrap().set_done_poll(poll);
        assert_eq!(runner.eval_prompt_logits(&PROMPT).unwrap(), want);
        let (last, _, _) = runner.eval_last_logits(&PROMPT).unwrap();
        assert_eq!(last, want[(PROMPT.len() - 1) * VOCAB..]);
        let report = runner.generate_ids(&PROMPT, 4, false).unwrap();
        if !kv_compact {
            assert_eq!(report.generated_ids, want_ids);
        }

        // Per token: attention and dense MLP of layer 0 (4), attention and shared expert of
        // layer 1 (4), two experts of two projections each (4), and `lm_head` (1).
        let decode = report.dispatch.unwrap().decode;
        assert_eq!(decode.dispatches, 3 * 13);
        if poll {
            assert_eq!(decode.done_polls, Some(3 * 13));
            assert_eq!(decode.done_poll_fallbacks, Some(0));
            // 9 static projections and one estimate per expert projection.
            assert_eq!(runner.arena_mut().unwrap().done_poll_waves(), 11);
        }
        runner.shutdown().unwrap();
        drop(runner);
        assert_eq!(mock.active_ddr_allocations(), 0);
    }
}

/// A gate with its own projection runs the same way, and changes the output.
#[test]
fn separate_gate_projection_matches_cpu_sim() {
    let pack = write(parts_with_gate(false));
    let want = cpu_sim(&pack).eval_prompt_logits(&PROMPT).unwrap();
    let mock = Arc::new(MockDevice::new());
    let mut runner = load_on(&mock, &pack, PackLlmOptions::default()).unwrap();
    mock.set_compute_hook(weight_reading_gemm_hook());
    assert_eq!(runner.eval_prompt_logits(&PROMPT).unwrap(), want);

    let mut p = parts_with_gate(false);
    for l in 0..2 {
        let name = format!("layer_{l:02}_att_gate.mxq");
        let gate = p.entries.iter_mut().find(|e| e.name == name).unwrap();
        gate.data = gemm("x", H, 512, 90 + l).data;
    }
    let other = cpu_sim(&write(p)).eval_prompt_logits(&PROMPT).unwrap();
    assert_ne!(other, want);
}

/// A pack that cannot run is refused before the device sees any call.
#[test]
fn malformed_packs_are_refused_before_device_memory_is_allocated() {
    fn entry<'a>(p: &'a mut Parts, name: &str) -> &'a mut SynthEntry {
        p.entries.iter_mut().find(|e| e.name == name).unwrap()
    }
    fn without(p: &mut Parts, name: &str) {
        let n = p.entries.len();
        p.entries.retain(|e| e.name != name);
        assert_eq!(p.entries.len(), n - 1, "{name}");
    }
    type Edit = fn(&mut Parts);
    let cases: &[(&str, Edit)] = &[
        ("layer_01_o_proj", |p| without(p, "layer_01_o_proj.mxq")),
        ("lm_head", |p| without(p, "lm_head.mxq")),
        ("layer_01_shared_down_proj", |p| {
            without(p, "layer_01_shared_down_proj.mxq");
        }),
        ("layer_01_input_layernorm", |p| {
            without(p, "layer_01_input_layernorm");
        }),
        ("layer_01_moe_router_w", |p| {
            without(p, "layer_01_moe_router_w");
        }),
        ("layer_01_moe_down_g0_weg_b3", |p| {
            without(p, "layer_01_moe_down_g0_weg_b3");
        }),
        ("layer_01_moe_router_w bias", |p| {
            entry(p, "layer_01_moe_router_bias").data.truncate(8);
        }),
        ("layer_01_moe_gate_up_g0_prm", |p| {
            entry(p, "layer_01_moe_gate_up_g0_prm").data.truncate(4096);
        }),
        ("layer_01_o_proj.mxq: input shape", |p| {
            entry(p, "layer_01_o_proj.mxq").data = gemm("x", INTER, H, 1).data;
        }),
        ("layer_01_shared_expert_gate: this runtime", |p| {
            let gate = SynthEntry::tensor("layer_01_shared_expert_gate", vec![1], &[1.0]);
            p.entries.push(gate);
        }),
        ("lm_head_smooth_inv: this runtime", |p| {
            let extra = SynthEntry::tensor("lm_head_smooth_inv", vec![1], &[1.0]);
            p.entries.push(extra);
        }),
        ("layer_00_att_gate_head: this runtime", |p| {
            let gate = SynthEntry::tensor("layer_00_att_gate_head", vec![1], &[1.0]);
            p.entries.push(gate);
        }),
        ("expert 5 is missing", |p| {
            p.moe_meta["up_bank"]["groups"][0]["expert_ids"] = json!([0, 1, 2, 3, 4]);
        }),
        ("does not match the model config", |p| {
            p.moe_meta["top_k"] = json!(3);
        }),
        ("unsupported version 2", |p| {
            p.moe_meta["version"] = json!(2)
        }),
        ("unknown variant `relu2`", |p| {
            p.moe_meta["activation"] = json!({"kind": "relu2"});
        }),
        ("rope_scaling", |p| {
            p.config["rope_scaling"] = json!({"type": "linear", "factor": 2.0});
        }),
        ("hidden_act", |p| p.config["hidden_act"] = json!("gelu")),
        ("num_experts_per_tok must be positive", |p| {
            p.config["num_experts_per_tok"] = json!(0);
        }),
        ("n_group", |p| p.config["n_group"] = json!(4)),
        ("topk_group", |p| p.config["topk_group"] = json!(2)),
        ("attention_bias", |p| {
            p.config["attention_bias"] = json!(true)
        }),
        ("rope_type", |p| {
            p.config["rope_parameters"] = json!({"rope_type": "yarn", "rope_theta": 5e6});
        }),
        ("mlp_layer_types", |p| {
            p.config["mlp_layer_types"] = json!(["dense", "dense"]);
        }),
        ("does not match the model config", |p| {
            p.config["routed_scaling_factor"] = json!(1.0);
        }),
        ("does not match the model config", |p| {
            p.config["norm_topk_prob"] = json!(false);
        }),
        ("exceeds the pack's", |p| {
            p.config["num_hidden_layers"] = json!(1u64 << 60);
        }),
        ("layer_01_moe_down_in_smooth_inv: this runtime", |p| {
            let extra = SynthEntry::tensor("layer_01_moe_down_in_smooth_inv", vec![1], &[1.0]);
            p.entries.push(extra);
        }),
        ("moe_router_temperature: this runtime", |p| {
            let extra = SynthEntry::tensor("moe_router_temperature", vec![1], &[1.0]);
            p.entries.push(extra);
        }),
        ("layer_02_input_layernorm: this runtime", |p| {
            let extra = SynthEntry::tensor("layer_02_input_layernorm", vec![1], &[1.0]);
            p.entries.push(extra);
        }),
        ("weight norms must be positive", |p| {
            entry(p, "layer_01_moe_down_g0_max_w_l2").data[..4].fill(0);
        }),
        ("'n_shared_experts'", |p| {
            p.config.as_object_mut().unwrap().remove("n_shared_experts");
        }),
    ];
    for (want, edit) in cases {
        let mut p = parts();
        edit(&mut p);
        let mock = Arc::new(MockDevice::new());
        let err = load_on(&mock, &write(p), PackLlmOptions::default())
            .err()
            .unwrap_or_else(|| panic!("{want}: accepted"))
            .to_string();
        assert!(err.contains(want), "want {want:?}, got {err:?}");
        let stats = mock.stats();
        assert_eq!(
            (stats.ddr_alloc_count, stats.dma_writes, stats.dma_pin_count),
            (0, 0, 0),
            "{want}"
        );
    }
}

#[test]
fn positions_past_the_context_are_refused() {
    let pack = write(parts());
    let mut r = cpu_sim(&pack);
    let long: Vec<u32> = (0..17).collect();
    assert!(r.eval_prompt_logits(&long).is_err());
    assert!(r.eval_last_logits(&long).is_err());
    assert!(r.generate_ids(&long, 1, false).is_err());
    // Refused before the first dispatch, not at position 16.
    let mock = Arc::new(MockDevice::new());
    let mut on_mock = load_on(&mock, &pack, PackLlmOptions::default()).unwrap();
    assert!(on_mock.generate_ids(&long, 1, false).is_err());
    assert!(on_mock.eval_last_logits(&long).is_err());
    assert!(on_mock.eval_prompt_logits(&long).is_err());
    assert_eq!(mock.stats().infer_count, 0);
    assert!(r.eval_last_logits(&[VOCAB as u32]).is_err());
    // The context holds 16 tokens: a 15-token prompt leaves room for one step.
    let ids = r.generate_ids(&long[..15], 8, false).unwrap().generated_ids;
    assert_eq!(ids.len(), 2);
}

/// The callback sees every ID in order, `Break` ends the run after that ID, and the runner then
/// starts the next prompt from scratch.
#[test]
fn token_callback_sees_every_id_and_can_stop() {
    let pack = write(parts());
    let mut r = cpu_sim(&pack);
    let all = r.generate_ids(&PROMPT, 4, false).unwrap().generated_ids;
    assert_eq!(all.len(), 4);
    for stop_after in [4, 2, 1] {
        let mut seen = Vec::new();
        let report = r
            .generate_ids_with(&PROMPT, 4, false, &mut |id| {
                seen.push(id);
                if seen.len() == stop_after {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            })
            .unwrap();
        assert_eq!(seen, all[..stop_after]);
        assert_eq!(report.generated_ids, seen);
        assert_eq!(report.generated_tokens, stop_after);
    }
    let again = r.generate_ids(&PROMPT, 4, false).unwrap();
    assert_eq!(again.generated_ids, all);
}

#[test]
fn chat_prompt_follows_the_model_template() {
    assert_eq!(
        ChatTemplate::MiniCpm5 { default_open: true }.render("Hi", Some(false), None),
        "<s><|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n"
    );
    assert_eq!(
        ChatTemplate::MiniCpm5 { default_open: true }.render("Hi", Some(true), None),
        "<s><|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
}

/// Every 32nd logit of each prompt token, from `MiniCPM5MoeForCausalLM` of Transformers 5.27.1 in
/// FP32 with the weights of [`parts`], the rotation folded back into them.
#[rustfmt::skip]
const REFERENCE: [[f32; 16]; PROMPT.len()] = [
    [-1.39787, 0.61167, 1.67925, 0.46279, 0.46844, 1.06253, 0.89212, -0.53813, 0.04454, 1.18606, -0.47395, -0.32308, 0.68004, -1.34099, 0.10991, 1.11217],
    [1.95727, -0.40932, -0.81914, 1.46043, 0.23707, -0.01083, 0.13070, 0.91920, -0.64416, 0.21727, 0.13071, 1.27224, -0.56129, -0.25867, -0.29910, 0.95658],
    [1.22496, 0.41174, -1.00377, 1.14268, 0.15709, 0.24681, -1.83750, 0.89701, -0.12368, 0.18677, -1.33489, 1.95390, -1.22592, -0.61444, 0.29893, -1.68502],
    [0.43477, 0.90931, 0.40761, 1.13106, -0.36434, 0.49852, -0.60868, 0.39292, -0.04978, 0.84983, -1.91537, 1.09329, -1.07000, -0.31475, 0.97492, -1.99429],
    [3.02009, 1.39198, -1.77776, 2.11437, 0.01962, -0.55017, -0.64254, 2.09591, -1.87214, -1.00748, 0.67532, 0.05937, -0.97799, 0.88358, -1.21474, 0.85454],
];

/// The host math against another implementation: norms, rotation, RoPE, attention, the order of
/// query and gate, the router's input and the expert sum. The device path runs the same host
/// code as the CPU simulator, so comparing those two cannot find an error there.
#[test]
fn logits_match_transformers() {
    let pack = write(parts());
    let got = cpu_sim(&pack).eval_prompt_logits(&PROMPT).unwrap();
    let worst = (0..PROMPT.len() * 16)
        .map(|j| (got[j / 16 * VOCAB + j % 16 * 32] - REFERENCE[j / 16][j % 16]).abs())
        .fold(0.0f32, f32::max);
    // The projections round inputs and outputs to 16 bits; the logits reach 3.9.
    assert!(worst < 0.015, "largest difference {worst}");
}
