// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::pack_llm::{PackLlmRunner, TEST_MOCK_OPEN_COUNT};
use crate::pack_qwen::tests::{SynthEntry, TempPack, build_synthetic_i8_mxq, write_synthetic_pack};
use aries_mxq::{BlobKind, CoreMode, MXQ_SENTINEL, MxqArchive, mxq_byte_sum};
use serde_json::json;

/// Keep the original v7 fixture's tensors, weights and quantization. The expert templates
/// need real relocation records to pass the v0.2.0 checks.
fn relocatable_template(
    k: usize,
    n: usize,
    weights: &[u8],
    params: &[u8],
    omit_parameter_patch: bool,
) -> Vec<u8> {
    let mut raw = build_synthetic_i8_mxq(k, n, weights, params, &[1.0 / 127.0]);
    let archive = MxqArchive::parse(&raw).unwrap();
    let bundle = &archive.bundles[0];
    let blob = |kind| bundle.static_blobs.iter().find(|b| b.kind == kind).unwrap();
    let boot = blob(BlobKind::ImemBootstrap);
    let boot_addr = boot.addr_for_mode(CoreMode::Single).unwrap();
    let boot_offset = boot.data_offset;
    let boot_len = boot.data_len;
    let input = bundle.inputs[0].addr_for_mode(CoreMode::Single).unwrap();
    let output = bundle.outputs[0].addr_for_mode(CoreMode::Single).unwrap();
    let weight = blob(BlobKind::Weights)
        .addr_for_mode(CoreMode::Single)
        .unwrap();
    let param = blob(BlobKind::Descriptor)
        .addr_for_mode(CoreMode::Single)
        .unwrap();

    // Both entries reach the same address loads. These streams exercise relocation on Mock.
    let mut words = vec![(0, 0); 8];
    words[0] = (0x6800_0000, 0x40);
    words.extend([(0x2000_0004, 64), (0x2000_0005, 1)]);
    let mut patches = Vec::new();
    for (base, is_dst) in [
        (input, false),
        (output, true),
        (weight, false),
        (param, false),
    ] {
        if omit_parameter_patch && base == param {
            continue;
        }
        let addr_word = words.len() as u32;
        let addr_reg = if is_dst { 3 } else { 2 };
        words.push((0x2000_0000 | addr_reg, base as u32));
        let bank = (base >> 32) as u32;
        let (src_reg, dst_reg, banks) = if is_dst {
            (0, 3, bank)
        } else {
            (2, 0, bank << 8)
        };
        let dma = (0x0c << 24) | (src_reg << 15) | (4 << 3);
        words.push((dma, (5 << 29) | (dst_reg << 23) | banks));
        patches.push((base, addr_word, is_dst));
    }
    words.push((0x7c00_0000, 0));
    let boot: Vec<u8> = words
        .into_iter()
        .flat_map(|(hi, lo): (u32, u32)| lo.to_le_bytes().into_iter().chain(hi.to_le_bytes()))
        .collect();

    let mut replacement = (boot.len() as u64).to_le_bytes().to_vec();
    replacement.extend_from_slice(&boot);
    replacement.extend_from_slice(&mxq_byte_sum(&boot).to_le_bytes());
    raw.splice(boot_offset - 8..boot_offset + boot_len + 4, replacement);

    // Replace the patch table of the existing single-region group.
    let group = raw.windows(4).rposition(|tag| tag == b"@RLC").unwrap();
    let patch_table = group + 4 + 4 + 4 + 8 + 8 + 4 + MXQ_SENTINEL.len();
    raw.truncate(patch_table);
    raw.extend_from_slice(&(patches.len() as u32).to_le_bytes());
    for (base, addr_word, is_dst) in patches {
        raw.extend_from_slice(&base.to_le_bytes());
        raw.extend_from_slice(&1u32.to_le_bytes());
        raw.extend_from_slice(&addr_word.to_le_bytes());
        for uses_bank in [!is_dst, is_dst] {
            raw.extend_from_slice(&u32::from(uses_bank).to_le_bytes());
            if uses_bank {
                raw.extend_from_slice(&(addr_word + 1).to_le_bytes());
            }
        }
        raw.extend_from_slice(&MXQ_SENTINEL);
    }
    raw.extend_from_slice(&1u32.to_le_bytes());
    raw.extend_from_slice(&boot_addr.to_le_bytes());
    raw.extend_from_slice(&0u32.to_le_bytes());
    raw.extend_from_slice(&MXQ_SENTINEL);
    raw.extend_from_slice(&MXQ_SENTINEL);
    raw
}

fn make_weg_prm(ic: usize, oc: usize, seed: u8) -> (Vec<u8>, Vec<u8>) {
    let ic_blk = ic.div_ceil(64);
    let oc_blk = oc.div_ceil(64);
    let mut weg = vec![0u8; ic_blk * oc_blk * 64 * 64];
    for (idx, b) in weg.iter_mut().enumerate() {
        let v = (((idx as u32)
            .wrapping_mul(37)
            .wrapping_add(u32::from(seed) * 13)
            % 7) as i8)
            - 3;
        *b = v as u8;
    }
    let mut prm = vec![0u8; oc_blk * 512];
    for blk in 0..oc_blk {
        let base = blk * 512;
        prm[base + 192..base + 256].fill(1);
        prm[base + 320..base + 384].fill(1);
        // Right-shift by 7 bits (14 - 7) so ic=64 dot products in [-3..3]*127 produce
        // non-zero i8 outputs instead of underflowing to 0.
        prm[base + 496] = 14;
    }
    (weg, prm)
}

const TEST_VOCAB: usize = 64;

fn synthetic_pack(
    mamba_heads: usize,
    ssm_state_size: usize,
    omit_expert_parameter_patch: bool,
) -> TempPack {
    let (cfg, entries) =
        synthetic_pack_parts(mamba_heads, ssm_state_size, omit_expert_parameter_patch);
    write_synthetic_pack(ArchFamily::NemotronH, cfg, 0, &entries)
}

fn synthetic_pack_parts(
    mamba_heads: usize,
    ssm_state_size: usize,
    omit_expert_parameter_patch: bool,
) -> (Value, Vec<SynthEntry>) {
    let h = 64usize;
    let vocab = 64usize;
    // Mamba-2 (L0)
    let mamba_hd = 16usize;
    let d_inner = mamba_heads * mamba_hd;
    let n_groups = 2usize;
    let conv_kernel = 4usize;
    let conv_dim = d_inner + 2 * n_groups * ssm_state_size;
    let in_proj_dim = d_inner + conv_dim + mamba_heads;
    // NoPE Attention (L1)
    let n_attn_heads = 2usize;
    let n_kv_heads = 1usize;
    let head_dim = 32usize;
    let q_dim = n_attn_heads * head_dim; // 64
    let kv_dim = n_kv_heads * head_dim; // 32
    // ReLU^2 MoE (L2)
    let n_experts = 4usize;
    let top_k = 2usize;
    let moe_inter = 64usize;
    let shared_inter = 64usize;

    let embed: Vec<f32> = (0..vocab * h)
        .map(|i| (((i * 29 + 3) % 89) as f32 - 44.0) * 0.02)
        .collect();
    let ones_h = vec![1.0f32; h];
    let ones_inner = vec![1.0f32; d_inner];
    let conv_w: Vec<f32> = (0..conv_dim * conv_kernel)
        .map(|i| (((i * 17 + 7) % 31) as f32 - 15.0) * 0.02)
        .collect();
    let conv_b: Vec<f32> = (0..conv_dim)
        .map(|i| (((i * 11 + 2) % 19) as f32 - 9.0) * 0.01)
        .collect();
    let a_log: Vec<f32> = (0..mamba_heads).map(|i| -0.5 + 0.1 * i as f32).collect();
    let d_vec: Vec<f32> = vec![1.0; mamba_heads];
    let dt_bias: Vec<f32> = (0..mamba_heads).map(|i| -1.0 + 0.25 * i as f32).collect();

    let router_w: Vec<f32> = (0..n_experts * h)
        .map(|i| (((i * 19 + 5) % 41) as f32 - 20.0) * 0.03)
        .collect();
    let router_bias: Vec<f32> = (0..n_experts).map(|i| 0.05 * i as f32 - 0.075).collect();

    let mk_mxq = |ic: usize, oc: usize, seed: u8| {
        let (w, p) = make_weg_prm(ic, oc, seed);
        build_synthetic_i8_mxq(ic, oc, &w, &p, &[1.0 / 127.0])
    };

    // Build 4-expert contiguous slabs for layer 2 ReLU^2 MoE: up (64 -> 64) and down (64 -> 64).
    let mut up_weg = Vec::new();
    let mut up_prm = Vec::new();
    let mut dn_weg = Vec::new();
    let mut dn_prm = Vec::new();
    for e in 0..n_experts {
        let (uw, up) = make_weg_prm(h, moe_inter, 40 + e as u8);
        up_weg.extend_from_slice(&uw);
        up_prm.extend_from_slice(&up);
        let (dw, dp) = make_weg_prm(moe_inter, h, 80 + e as u8);
        dn_weg.extend_from_slice(&dw);
        dn_prm.extend_from_slice(&dp);
    }
    let (up_w0, up_p0) = make_weg_prm(h, moe_inter, 40);
    let (dn_w0, dn_p0) = make_weg_prm(moe_inter, h, 80);
    let up_tmpl = relocatable_template(h, moe_inter, &up_w0, &up_p0, omit_expert_parameter_patch);
    let dn_tmpl = relocatable_template(moe_inter, h, &dn_w0, &dn_p0, false);

    let group = |name: &str, weg: usize, prm: usize| {
        let name = |role: &str| format!("layer_02_moe_{name}_g0_{role}");
        json!({
            "bits": 8,
            "template_mxq": name("tmpl.mxq"),
            "expert_ids": [0, 1, 2, 3],
            "weg_entries": [name("weg_b0"), null, null, null],
            "weg_per_expert_bytes": [weg, 0, 0, 0],
            "prm_entry": name("prm"),
            "prm_per_expert_bytes": prm,
            "out_scales_entry": name("out_scales"),
            "out_scales_per_expert": 1,
            "max_w_l2_entry": name("max_w_l2"),
        })
    };
    let moe_meta = json!({
        "version": 1,
        "num_experts": n_experts,
        "top_k": top_k,
        "moe_intermediate_size": moe_inter,
        "shared_intermediate_size": shared_inter,
        "routed_scaling_factor": 2.5,
        "norm_topk_prob": true,
        "scoring": "sigmoid_with_bias_top_k",
        "activation": {"kind": "relu2"},
        "up_bank": {"k": h, "n": moe_inter, "groups": [group("up", up_w0.len(), up_p0.len())]},
        "down_bank": {"k": moe_inter, "n": h, "groups": [group("down", dn_w0.len(), dn_p0.len())]},
    });

    let cfg = json!({
        "architectures": ["NemotronHForCausalLM"],
        "model_type": "nemotron_h",
        "hybrid_override_pattern": "M*E",
        "hidden_size": h,
        "intermediate_size": 128,
        "num_hidden_layers": 3,
        "vocab_size": vocab,
        "layer_norm_epsilon": 1e-5,
        "mamba_num_heads": mamba_heads,
        "mamba_head_dim": mamba_hd,
        "n_groups": n_groups,
        "ssm_state_size": ssm_state_size,
        "conv_kernel": conv_kernel,
        "use_conv_bias": true,
        "time_step_min": 0.001,
        "time_step_limit": [0.0, null],
        "num_attention_heads": n_attn_heads,
        "num_key_value_heads": n_kv_heads,
        "head_dim": head_dim,
        "n_routed_experts": n_experts,
        "num_experts_per_tok": top_k,
        "moe_intermediate_size": moe_inter,
        "n_shared_experts": 1,
        "moe_shared_expert_intermediate_size": shared_inter,
        "routed_scaling_factor": 2.5,
        "norm_topk_prob": true,
        "bos_token_id": 1,
        "eos_token_id": [11]
    });

    let entries = vec![
        SynthEntry::tensor("embed_tokens", vec![vocab as u64, h as u64], &embed),
        // Layer 0: Mamba-2
        SynthEntry::tensor("layer_00_norm", vec![h as u64], &ones_h),
        SynthEntry::mxq("layer_00_mamba_in_proj.mxq", mk_mxq(h, in_proj_dim, 1)),
        SynthEntry::tensor(
            "layer_00_mamba_conv_w",
            vec![conv_dim as u64, conv_kernel as u64],
            &conv_w,
        ),
        SynthEntry::tensor("layer_00_mamba_conv_b", vec![conv_dim as u64], &conv_b),
        SynthEntry::tensor("layer_00_mamba_a_log", vec![mamba_heads as u64], &a_log),
        SynthEntry::tensor("layer_00_mamba_d", vec![mamba_heads as u64], &d_vec),
        SynthEntry::tensor("layer_00_mamba_dt_bias", vec![mamba_heads as u64], &dt_bias),
        SynthEntry::tensor("layer_00_mamba_norm", vec![d_inner as u64], &ones_inner),
        SynthEntry::mxq("layer_00_mamba_out_proj.mxq", mk_mxq(d_inner, h, 2)),
        // Layer 1: NoPE Attention
        SynthEntry::tensor("layer_01_norm", vec![h as u64], &ones_h),
        SynthEntry::mxq("layer_01_qkv_proj.mxq", mk_mxq(h, q_dim + 2 * kv_dim, 3)),
        SynthEntry::mxq("layer_01_o_proj.mxq", mk_mxq(q_dim, h, 4)),
        // Layer 2: ReLU^2 MoE + shared ReLU^2 expert
        SynthEntry::tensor("layer_02_norm", vec![h as u64], &ones_h),
        SynthEntry::config_json("layer_02_moe_meta.json", &moe_meta),
        SynthEntry::tensor(
            "layer_02_moe_router_w",
            vec![n_experts as u64, h as u64],
            &router_w,
        ),
        SynthEntry::tensor(
            "layer_02_moe_router_bias",
            vec![n_experts as u64],
            &router_bias,
        ),
        SynthEntry::mxq("layer_02_shared_up_proj.mxq", mk_mxq(h, shared_inter, 5)),
        SynthEntry::mxq("layer_02_shared_down_proj.mxq", mk_mxq(shared_inter, h, 6)),
        SynthEntry::mxq("layer_02_moe_up_g0_tmpl.mxq", up_tmpl),
        SynthEntry::raw_bytes("layer_02_moe_up_g0_weg_b0", up_weg),
        SynthEntry::raw_bytes("layer_02_moe_up_g0_prm", up_prm),
        SynthEntry::tensor(
            "layer_02_moe_up_g0_out_scales",
            vec![n_experts as u64],
            &vec![1.0 / 127.0; n_experts],
        ),
        SynthEntry::tensor(
            "layer_02_moe_up_g0_max_w_l2",
            vec![n_experts as u64],
            &vec![8.0; n_experts],
        ),
        SynthEntry::mxq("layer_02_moe_down_g0_tmpl.mxq", dn_tmpl),
        SynthEntry::raw_bytes("layer_02_moe_down_g0_weg_b0", dn_weg),
        SynthEntry::raw_bytes("layer_02_moe_down_g0_prm", dn_prm),
        SynthEntry::tensor(
            "layer_02_moe_down_g0_out_scales",
            vec![n_experts as u64],
            &vec![1.0 / 127.0; n_experts],
        ),
        SynthEntry::tensor(
            "layer_02_moe_down_g0_max_w_l2",
            vec![n_experts as u64],
            &vec![8.0; n_experts],
        ),
        // Head
        SynthEntry::tensor("final_norm", vec![h as u64], &ones_h),
        SynthEntry::mxq("lm_head.mxq", mk_mxq(h, vocab, 9)),
    ];

    (cfg, entries)
}

#[test]
fn nemotron_h_pack_runs_cpu_sim_and_mock_mamba_attn_and_relu2_moe() {
    let pack = synthetic_pack(4, 8, false);
    let vocab = TEST_VOCAB;

    let prompt = [2u32, 7, 13, 21];

    // 1. Direct NemotronHPackRunner on CpuSim: prefill_tokens & eval_prompt must match
    //    token-by-token step_token bit-for-bit across Mamba-2 + NoPE Attn + ReLU^2 MoE.
    let mut direct = NemotronHPackRunner::load(
        &pack.0,
        PackLlmOptions {
            backend: PackBackend::CpuSim,
            max_seq_len: 16,
            ..PackLlmOptions::default()
        },
    )
    .unwrap();
    assert_eq!(direct.config().effective_dt_min(), 0.0);
    assert_eq!(direct.config().effective_dt_max(), None);

    let mut npu_ns = 0u64;
    let prefill_last = direct
        .prefill_tokens(&prompt, true, &mut npu_ns)
        .unwrap()
        .unwrap();
    assert_eq!(prefill_last.len(), vocab);
    assert!(prefill_last.iter().all(|v| v.is_finite()));

    direct.reset();
    let mut step_all = Vec::with_capacity(prompt.len() * vocab);
    for (pos, &tid) in prompt.iter().enumerate() {
        let row = direct
            .step_token(tid as usize, pos, true, &mut npu_ns)
            .unwrap()
            .unwrap();
        step_all.extend_from_slice(&row);
    }
    let step_last = &step_all[(prompt.len() - 1) * vocab..];
    for (&a, &b) in prefill_last.iter().zip(step_last.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    let eval_all = direct.eval_prompt(&prompt).unwrap();
    assert_eq!(eval_all.len(), step_all.len());
    for (&a, &b) in eval_all.iter().zip(step_all.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    // Verify Mamba-2 recurrent state evolves across identical repeated tokens.
    let repeat_logits = direct.eval_prompt(&[5, 5]).unwrap();
    let row0 = &repeat_logits[..vocab];
    let row1 = &repeat_logits[vocab..];
    let max_diff = row0
        .iter()
        .zip(row1.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff > 1e-6,
        "Mamba-2 state must evolve across repeated tokens, max_diff={max_diff}"
    );

    // 2. Unified PackLlmRunner on CpuSim.
    let mut runner = PackLlmRunner::load(
        &pack.0,
        PackLlmOptions {
            backend: PackBackend::CpuSim,
            max_seq_len: 16,
            ..PackLlmOptions::default()
        },
    )
    .unwrap();
    assert_eq!(runner.arch_family(), ArchFamily::NemotronH);
    assert_eq!(runner.eos_token_ids(), &[11, 2]);
    let expected = "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n a \n<|im_end|>\n<|im_start|>assistant\n<think>";
    assert_eq!(runner.format_chat_prompt(" a \n", None), expected);
    assert_eq!(runner.format_chat_prompt(" a \n", Some(false)), expected);
    assert_eq!(
        runner.format_chat_prompt(" a \n", Some(true)),
        format!("{expected}</think>")
    );
    let logits = runner.eval_prompt_logits(&prompt).unwrap();
    assert_eq!(logits.len(), prompt.len() * vocab);
    for (&a, &b) in logits.iter().zip(step_all.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    let rep = runner.generate_ids(&prompt, 3, false).unwrap();
    assert_eq!(rep.generated_tokens, 3);
    let rep = runner
        .generate_ids_with(&prompt, 3, false, &mut |id| {
            assert_eq!(id, rep.generated_ids[0]);
            ControlFlow::Break(())
        })
        .unwrap();
    assert_eq!(rep.generated_tokens, 1);

    // 3. Unified PackLlmRunner on Mock (4-bank DDR allocation + dynamic expert-offset dispatch).
    let mut mock_runner = PackLlmRunner::load(
        &pack.0,
        PackLlmOptions {
            backend: PackBackend::Mock,
            num_banks: 4,
            max_seq_len: 16,
            ..PackLlmOptions::default()
        },
    )
    .unwrap();
    assert!(mock_runner.ddr_allocated_bytes() > 0);
    let (last_logits, _, _) = mock_runner.eval_last_logits(&prompt).unwrap();
    assert_eq!(last_logits.len(), vocab);
    mock_runner.shutdown().unwrap();
}

fn assert_rejected_before_open(pack: &TempPack, expected_error: &str) {
    let opts = PackLlmOptions {
        backend: PackBackend::Mock,
        num_banks: 4,
        max_seq_len: 16,
        ..PackLlmOptions::default()
    };
    let opens = TEST_MOCK_OPEN_COUNT.get();
    let direct_err = NemotronHPackRunner::load(&pack.0, opts.clone()).err();
    assert_eq!(
        TEST_MOCK_OPEN_COUNT.get(),
        opens,
        "direct loader opened Mock"
    );
    let direct_err = direct_err.expect("invalid pack was accepted by the direct loader");
    assert!(
        direct_err.to_string().contains(expected_error),
        "{direct_err}"
    );

    let mut prepared = false;
    let unified_err = PackLlmRunner::load_with_prepare(&pack.0, opts, |_| {
        prepared = true;
        Ok(())
    })
    .err();
    assert_eq!(
        TEST_MOCK_OPEN_COUNT.get(),
        opens,
        "unified loader opened Mock"
    );
    assert!(
        !prepared,
        "unified loader prepared sidecars for an invalid pack"
    );
    let unified_err = unified_err.expect("invalid pack was accepted by the unified loader");
    assert!(
        unified_err.to_string().contains(expected_error),
        "{unified_err}"
    );
}

#[test]
fn nemotron_h_missing_last_layer_tensor_keeps_mock_closed() {
    let (cfg, mut entries) = synthetic_pack_parts(4, 8, false);
    entries.retain(|entry| entry.name != "layer_02_norm");
    let pack = write_synthetic_pack(ArchFamily::NemotronH, cfg, 0, &entries);
    assert_rejected_before_open(&pack, "layer_02_norm");
}

#[test]
fn nemotron_h_wrong_last_layer_tensor_shape_keeps_mock_closed() {
    let (cfg, mut entries) = synthetic_pack_parts(4, 8, false);
    let norm = entries
        .iter_mut()
        .find(|entry| entry.name == "layer_02_norm")
        .unwrap();
    *norm = SynthEntry::tensor("layer_02_norm", vec![8, 8], &[1.0; 64]);
    let pack = write_synthetic_pack(ArchFamily::NemotronH, cfg, 0, &entries);
    assert_rejected_before_open(&pack, "layer_02_norm");
}

#[test]
fn nemotron_h_requires_conv_bias_to_match_config() {
    let (mut cfg, mut entries) = synthetic_pack_parts(4, 8, false);
    let name = "layer_00_mamba_conv_b";
    cfg["use_conv_bias"] = json!(false);
    let unexpected = write_synthetic_pack(ArchFamily::NemotronH, cfg.clone(), 0, &entries);
    assert_rejected_before_open(&unexpected, name);

    entries.retain(|entry| entry.name != name);
    let disabled = write_synthetic_pack(ArchFamily::NemotronH, cfg.clone(), 0, &entries);
    NemotronHPackRunner::load(
        &disabled.0,
        PackLlmOptions {
            backend: PackBackend::CpuSim,
            max_seq_len: 16,
            ..PackLlmOptions::default()
        },
    )
    .unwrap();

    cfg["use_conv_bias"] = json!(true);
    let missing = write_synthetic_pack(ArchFamily::NemotronH, cfg, 0, &entries);
    assert_rejected_before_open(&missing, name);
}

#[test]
fn nemotron_h_rejects_an_unused_shard_before_open() {
    let (cfg, mut entries) = synthetic_pack_parts(4, 8, false);
    let o_proj = entries
        .iter()
        .find(|entry| entry.name == "layer_01_o_proj.mxq")
        .unwrap();
    entries.push(SynthEntry::mxq(
        "layer_01_o_proj_s0.mxq",
        o_proj.data.clone(),
    ));
    let pack = write_synthetic_pack(ArchFamily::NemotronH, cfg, 0, &entries);
    assert_rejected_before_open(&pack, "layer_01_o_proj_s0.mxq");
}

#[test]
fn nemotron_h_rejects_an_mlp_projection_of_the_wrong_width_before_open() {
    let (mut cfg, mut entries) = synthetic_pack_parts(4, 8, false);
    cfg["hybrid_override_pattern"] = json!("M*-");
    entries.retain(|entry| !entry.name.starts_with("layer_02_") || entry.name == "layer_02_norm");
    // The MLP needs width 128. Both projections here have width 64.
    let (w, p) = make_weg_prm(64, 64, 10);
    let projection = build_synthetic_i8_mxq(64, 64, &w, &p, &[1.0 / 127.0]);
    entries.push(SynthEntry::mxq(
        "layer_02_mlp_up_proj.mxq",
        projection.clone(),
    ));
    entries.push(SynthEntry::mxq("layer_02_mlp_down_proj.mxq", projection));
    let pack = write_synthetic_pack(ArchFamily::NemotronH, cfg, 0, &entries);
    assert_rejected_before_open(&pack, "layer_02_mlp_up_proj");
}

#[test]
fn nemotron_h_unspecified_time_step_limit_uses_nvidia_default() {
    let (mut cfg, entries) = synthetic_pack_parts(4, 8, false);
    cfg.as_object_mut().unwrap().remove("time_step_limit");
    let pack = write_synthetic_pack(ArchFamily::NemotronH, cfg, 0, &entries);
    let reader = MxqPackArchive::open(&pack.0).unwrap();
    let arch = reader.xylo_ext().xylo_arch.as_ref().unwrap();
    let cfg = NemotronHPackConfig::from_pack(&reader, arch, None).unwrap();
    assert_eq!(cfg.effective_dt_min(), 0.0);
    assert_eq!(cfg.effective_dt_max(), None);
}

#[test]
fn nemotron_h_rejects_an_expert_with_a_missing_patch_before_opening_device() {
    let pack = synthetic_pack(4, 8, true);
    let opts = PackLlmOptions {
        backend: PackBackend::Device("missing-test-device".into()),
        ..PackLlmOptions::default()
    };
    let Err(err) = NemotronHPackRunner::load(&pack.0, opts.clone()) else {
        panic!("incomplete expert relocations were accepted");
    };
    assert!(
        err.to_string().contains("no stream relocates address"),
        "{err}"
    );
    let Err(err) = PackLlmRunner::load(&pack.0, opts) else {
        panic!("incomplete expert relocations were accepted");
    };
    assert!(
        err.to_string().contains("no stream relocates address"),
        "{err}"
    );
}

#[test]
fn nemotron_h_reads_the_stop_ids_of_the_generation_config() {
    let (config, mut entries) = synthetic_pack_parts(4, 8, false);
    entries.push(SynthEntry::config_json(
        "generation_config.json",
        &json!({"eos_token_id": [2, 11, 5]}),
    ));
    let pack = write_synthetic_pack(ArchFamily::NemotronH, config, 0, &entries);
    let runner = NemotronHPackRunner::load(
        &pack.0,
        PackLlmOptions {
            backend: PackBackend::CpuSim,
            max_seq_len: 16,
            ..PackLlmOptions::default()
        },
    )
    .unwrap();
    assert_eq!(runner.eos_token_ids(), &[11, 2, 5]);
}

#[test]
fn nemotron_h_phase_timings_cover_prefill_and_decode() {
    let pack = synthetic_pack(4, 8, false);
    for backend in [PackBackend::CpuSim, PackBackend::Mock] {
        let is_mock = matches!(backend, PackBackend::Mock);
        let mut runner = NemotronHPackRunner::load(
            &pack.0,
            PackLlmOptions {
                backend,
                max_seq_len: 16,
                ..PackLlmOptions::default()
            },
        )
        .unwrap();
        let prompt = [2, 7, 13, 21];
        let ordinary = runner.generate_ids(&prompt, 3, false).unwrap();
        assert!(ordinary.phase_timings.is_none());
        runner.phase_timing = true;
        let timed = runner
            .generate_ids_with(&prompt, 3, false, &mut |_| {
                std::thread::sleep(Duration::from_millis(1));
                ControlFlow::Continue(())
            })
            .unwrap();
        assert_eq!(timed.generated_ids, ordinary.generated_ids);
        assert!(timed.dispatch.is_none());
        let phases = timed.phase_timings.unwrap();
        for (stage, wall_ms) in [
            (&phases.prefill, timed.prefill_ms),
            (&phases.decode, timed.decode_ms),
        ] {
            let json = serde_json::to_value(stage).unwrap();
            let sum: f64 = json
                .as_object()
                .unwrap()
                .values()
                .map(|v| v.as_f64().unwrap())
                .sum();
            assert!((sum - wall_ms).abs() <= 0.001, "{sum:.3}/{wall_ms:.3} ms");
            assert!(stage.mamba_ssm_ms > 0.0 && stage.router_ms > 0.0);
            if is_mock {
                assert!(stage.expert_slot_patch_ms > 0.0 && stage.npu_wait_ms > 0.0);
            } else {
                assert!(stage.cpu_sim_projection_ms > 0.0);
            }
        }
        runner.shutdown().unwrap();
    }
}

#[test]
fn nemotron_h_decode_logits_match_scalar_for_128_tokens() {
    use crate::host_simd::{SimdLevel, host_thread_cap, supported_simd_levels, with_simd_level};

    const TOKENS: usize = 128;
    // Enough heads and state per block to use the pool at the requested 6- and 12-thread caps.
    let pack = synthetic_pack(16, 128, false);
    let mut runner = NemotronHPackRunner::load(
        &pack.0,
        PackLlmOptions {
            backend: PackBackend::CpuSim,
            max_seq_len: TOKENS,
            ..PackLlmOptions::default()
        },
    )
    .unwrap();
    let mut decode = |host| {
        runner.mamba_host = host;
        runner.reset();
        let mut bits = Vec::with_capacity(TOKENS * TEST_VOCAB);
        let mut npu_ns = 0;
        for pos in 0..TOKENS {
            let id = (pos * 29 + pos / 3) % TEST_VOCAB;
            runner
                .forward_to_final_xn::<false>(id, pos, &mut npu_ns, true, None)
                .unwrap();
            runner.compute_logits::<false>(&mut npu_ns, None).unwrap();
            assert!(runner.scratch.logits.iter().all(|v| v.is_finite()));
            bits.extend(runner.scratch.logits.iter().map(|v| v.to_bits()));
        }
        bits
    };
    let reference = with_simd_level(SimdLevel::Scalar, || decode(MambaHost::scalar()));
    assert!(
        reference
            .as_chunks::<TEST_VOCAB>()
            .0
            .iter()
            .any(|row| row != &reference[..TEST_VOCAB])
    );
    let threads = host_thread_cap();
    for level in supported_simd_levels() {
        let host = MambaHost { level, threads };
        let logits = if threads == 1 {
            with_simd_level(level, || decode(host))
        } else {
            decode(host)
        };
        assert_eq!(logits.len(), reference.len());
        for (i, (&actual, &expected)) in logits.iter().zip(&reference).enumerate() {
            assert_eq!(actual, expected, "{level:?}, {threads} threads, logit {i}");
        }
        println!(
            "{level:?}, {threads} threads: {} logit bytes match",
            logits.len() * 4
        );
    }
}
