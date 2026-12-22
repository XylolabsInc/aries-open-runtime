// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! `.mxqpack` multi-core runner for `Qwen/Qwen4-35B-A3B` (`ArchFamily::Qwen4MoE`) on Mobilint
//! ARIES (MLA100) across `Device`, `Mock`, and `CpuSim` backends.
//!
//! Architecture summary (`Qwen4MoeForConditionalGeneration` / `qwen4_moe_text`):
//! - 40 layers in an `LLLF * 10` hybrid schedule: 30 `"linear_attention"` (sigmoid-gated Gated
//!   DeltaNet) + 10 `"full_attention"` (layers 3, 7, ..., 39: gated GQA with fused `[Q, Gate]`
//!   interleaved per head, zero-centered `q_norm`/`k_norm`, partial RoPE `0.25`, `theta=1e7`).
//! - 4-stream `Qwen4GatedResidual` (mHC, `hc_count=4`, `hc_lowrank=256`): residual state
//!   `hyper: [hc_count, H]` initialized by replicating the token embedding across all 4 streams;
//!   host INT8/FP32 `attn_hyper_connection`, `mlp_hyper_connection`, and final
//!   `hyper_connection_mixer` (replacing `model.norm`).
//! - Layer-1 Host PLE (`ple_layer_ids = [2]` 1-based -> layer index `1`): 64-bit integer n-gram
//!   hashing into an embedded or memory-mapped external block-32 symmetric INT2 sidecar table
//!   (`--ple-file`, `40 B/row` for `dim=128`), host `key_proj`/`value_proj`, `signed_sqrt`
//!   sigmoid gate, and 9-slot dilated causal depthwise `conv1d` (`k=4, dilation=3`).
//! - All 40 layers carry a 256-expert SwiGLU MoE (`SoftmaxTopK`, `norm_topk_prob=true`) with
//!   heterogeneous expert bitwidth groups (`W4` hot + `W2` cold) and a scalar-gated shared expert
//!   (`sigmoid(x @ shared_expert_gate.T) * shared_swiglu(x)`), executed via
//!   [`crate::moe_dispatch::MoeLayerDispatch`].

use std::fs::File;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use aries_ioctl::{AriesDevice, CoreSelection, LockCoreMode};
use aries_rt::{AriesRuntime, SimpleTokenizer};
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::archive::{FEATURE_A16_S8S8_V1, FEATURE_W6_PLANES_V1, HostTensorDtype, MxqPackArchive};
use crate::error::{ExtRuntimeError, Result};
use crate::moe_dispatch::{MoeLayerDispatch, MoeScratch};
use crate::pack_llm::{
    BankAllocator, DispatchPhase, DispatchReport, DispatchTraceFile, FlatKvCache, HostTable,
    PackBackend, PackGenReport, PackLlmOptions, ShardedProj, SharedIoArena, apply_prep_inplace,
    checked_arena_bytes, checked_dimension, extract_pack_compiler_info, fwht_blocks_inplace,
    has_proj_entry, load_sharded_proj, open_mock_device, pack_batched_arena_requirements,
    parse_hadamard_max_block, prompt_logits_buffer, read_host_f32, read_host_table,
    rms_norm_heads_inplace, rms_norm_into, run_sharded_argmax, run_sharded_proj,
    run_with_dispatch_trace, runtime_build_info, top5_logits, validate_length, zeroed_f32,
};
use crate::pack_qwen::format_qwen_chat_prompt;
use crate::portable_math::{portable_exp_f32, portable_ln_f32};
use crate::schema::{ArchFamily, XyloArch};

/// 8-byte magic header for external or embedded block-32 symmetric INT2 Host PLE tables.
pub const PLE_INT2_SIDECAR_MAGIC: [u8; 8] = *b"Q4PLE2B0";
/// Header size in bytes for `Q4PLE2B0` sidecar files.
pub const PLE_INT2_SIDECAR_HEADER_BYTES: usize = 64;
const PLE_INT2_BLOCK: usize = 32;
const PLE_INT2_LUT: [f32; 4] = [-1.5, -0.5, 0.5, 1.5];

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + portable_exp_f32(-x))
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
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

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[inline]
fn ple_int2_row_bytes(row_dim: usize) -> usize {
    let n_blocks = row_dim / PLE_INT2_BLOCK;
    (row_dim / 4) + n_blocks * 2
}

fn dequant_ple_int2_b32_sym_row(row_bytes: &[u8], row_dim: usize, dst: &mut [f32]) -> Result<()> {
    if !row_dim.is_multiple_of(PLE_INT2_BLOCK) {
        return Err(ExtRuntimeError::Validation(format!(
            "PLE INT2 row_dim {row_dim} must be a multiple of {PLE_INT2_BLOCK}"
        )));
    }
    let q_bytes = row_dim / 4;
    let n_blocks = row_dim / PLE_INT2_BLOCK;
    let expected = q_bytes + n_blocks * 2;
    if row_bytes.len() < expected || dst.len() < row_dim {
        return Err(ExtRuntimeError::Validation(format!(
            "PLE INT2 row buffer too small (got {}, need {expected})",
            row_bytes.len()
        )));
    }
    let packed = &row_bytes[..q_bytes];
    let scales = &row_bytes[q_bytes..expected];
    for blk in 0..n_blocks {
        let sc = bf16_to_f32(u16::from_le_bytes([scales[2 * blk], scales[2 * blk + 1]]));
        let q_off = blk * (PLE_INT2_BLOCK / 4);
        let d_off = blk * PLE_INT2_BLOCK;
        for b in 0..(PLE_INT2_BLOCK / 4) {
            let byte = packed[q_off + b];
            dst[d_off + 4 * b] = PLE_INT2_LUT[(byte & 0x03) as usize] * sc;
            dst[d_off + 4 * b + 1] = PLE_INT2_LUT[((byte >> 2) & 0x03) as usize] * sc;
            dst[d_off + 4 * b + 2] = PLE_INT2_LUT[((byte >> 4) & 0x03) as usize] * sc;
            dst[d_off + 4 * b + 3] = PLE_INT2_LUT[((byte >> 6) & 0x03) as usize] * sc;
        }
    }
    Ok(())
}

/// Exact single-token 64-bit integer n-gram hash matching `Qwen4MoeTextNGramEmbedding`
/// (uses `i64::rem_euclid` matching `torch.remainder`, and resets context across `eos_token_id`).
#[allow(clippy::too_many_arguments)]
fn qwen4_ngram_row_ids_step(
    token_id: usize,
    prev_context: &mut [i64],
    layer_multipliers: &[i64],
    ngram_heads_vocab_sizes: &[i64],
    ngram_heads_offsets: &[i64],
    eos_token_id: usize,
    ngram_size: usize,
    heads_per_ngram: usize,
    out_ids: &mut [usize],
) {
    let p = ngram_size - 1;
    let eos = eos_token_id as i64;
    let cur = token_id as i64;

    for k_idx in 0..p {
        let k = k_idx + 2;
        let mut h_val = cur.wrapping_mul(layer_multipliers[0]);
        let mut seen_eos = false;
        for m in 1..k {
            let raw_tok = prev_context[p - m];
            if raw_tok == eos {
                seen_eos = true;
            }
            let tok_m = if seen_eos { eos } else { raw_tok };
            h_val ^= tok_m.wrapping_mul(layer_multipliers[m]);
        }
        let base_head = k_idx * heads_per_ngram;
        for hi in 0..heads_per_ngram {
            let head_idx = base_head + hi;
            let vs = ngram_heads_vocab_sizes[head_idx];
            let off = ngram_heads_offsets[head_idx];
            let rem = h_val.rem_euclid(vs);
            out_ids[head_idx] = (off + rem) as usize;
        }
    }

    if p > 1 {
        prev_context.copy_within(1..p, 0);
    }
    if p > 0 {
        prev_context[p - 1] = cur;
    }
}

fn config_usize(v: &Value, key: &str) -> Result<Option<usize>> {
    v.get(key)
        .map(|val| {
            val.as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| {
                    ExtRuntimeError::Validation(format!(
                        "config field '{key}' must be an unsigned integer"
                    ))
                })
        })
        .transpose()
}

fn config_f64(v: &Value, key: &str) -> Result<Option<f64>> {
    v.get(key)
        .map(|val| {
            val.as_f64().ok_or_else(|| {
                ExtRuntimeError::Validation(format!("config field '{key}' must be a number"))
            })
        })
        .transpose()
}

// ============================================================================
// Configuration & Arena Sizing
// ============================================================================

/// Parsed configuration for a `Qwen/Qwen4-35B-A3B` (`qwen4_moe` / `qwen4_moe_text`) `.mxqpack`.
#[derive(Debug, Clone)]
pub struct Qwen4MoEPackConfig {
    pub model_name: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub layer_types: Vec<String>,
    // mHC (4-stream GatedResidual)
    pub hc_count: usize,
    pub hc_lowrank: usize,
    // Gated DeltaNet
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub output_gate_type: String,
    pub gdn_key_dim: usize,
    pub gdn_val_dim: usize,
    pub gdn_conv_dim: usize,
    pub gdn_in_proj_dim: usize,
    // Full Attention (gated GQA + partial RoPE)
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub attn_output_gate: bool,
    pub partial_rotary_factor: f64,
    pub rope_theta: f64,
    pub q_dim: usize,
    pub q_proj_out_dim: usize,
    pub kv_dim: usize,
    pub qkv_proj_dim: usize,
    pub rotary_dim: usize,
    // MoE + Gated Shared Expert
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub norm_topk_prob: bool,
    // Host PLE
    pub ple_layer_ids: Vec<usize>,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel_size: usize,
    pub ple_conv_dilation: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    // Tokens
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
}

/// Arena sizing helper for `pack-probe --m1-stages` and `Qwen4MoEPackRunner::load`.
pub(crate) fn qwen4_moe_arena_requirements(
    reader: &MxqPackArchive,
    arch: &XyloArch,
) -> Result<(usize, usize)> {
    Qwen4MoEPackConfig::from_pack(reader, arch, None)?.arena_requirements(reader)
}

impl Qwen4MoEPackConfig {
    #[inline]
    pub fn is_linear_attn_layer(&self, l: usize) -> bool {
        self.layer_types
            .get(l)
            .is_some_and(|s| s == "linear_attention")
    }

    #[inline]
    pub fn uses_sigmoid_gdn_gate(&self) -> bool {
        self.output_gate_type.eq_ignore_ascii_case("sigmoid")
    }

    #[inline]
    pub fn eos_token_id_for_ple(&self) -> usize {
        self.eos_token_ids
            .first()
            .copied()
            .unwrap_or(248_044) as usize
    }

    fn arena_requirements(&self, reader: &MxqPackArchive) -> Result<(usize, usize)> {
        let a16_scale = if reader.has_required_feature(FEATURE_A16_S8S8_V1) {
            2
        } else {
            1
        };
        let w6_scale = if reader.has_required_feature(FEATURE_W6_PLANES_V1) {
            2
        } else {
            1
        };
        let max_in_elems = self
            .hidden_size
            .max(self.gdn_val_dim)
            .max(self.q_dim)
            .max(self.moe_intermediate_size)
            .max(self.shared_expert_intermediate_size);
        let max_out_elems = self
            .vocab_size
            .max(self.gdn_in_proj_dim)
            .max(self.qkv_proj_dim)
            .max(self.moe_intermediate_size.saturating_mul(2))
            .max(self.shared_expert_intermediate_size.saturating_mul(2));
        let base_max_in =
            checked_arena_bytes(max_in_elems, a16_scale * w6_scale, "Qwen4-MoE input arena")?;
        let base_max_out =
            checked_arena_bytes(max_out_elems, a16_scale, "Qwen4-MoE output arena")?;
        pack_batched_arena_requirements(reader, base_max_in, base_max_out)
    }

    fn from_pack(
        reader: &MxqPackArchive,
        arch: &XyloArch,
        tokenizer: Option<&SimpleTokenizer>,
    ) -> Result<Self> {
        let top: Value = if reader.manifest().find_entry("config.json").is_some() {
            let raw = reader.read_entry("config.json")?;
            serde_json::from_slice(&raw)
                .map_err(|e| ExtRuntimeError::Validation(format!("config.json: {e}")))?
        } else {
            serde_json::json!({})
        };
        let v = top
            .get("text_config")
            .filter(|x| x.is_object())
            .unwrap_or(&top);

        let get_usize = |key: &str, fallback: Option<u32>| -> Result<usize> {
            config_usize(v, key)?
                .or_else(|| fallback.map(|x| x as usize))
                .ok_or_else(|| {
                    ExtRuntimeError::Validation(format!("missing required config field '{key}'"))
                })
        };

        let hidden_size = get_usize("hidden_size", arch.hidden_size)?;
        let cfg_layers = get_usize("num_hidden_layers", arch.num_hidden_layers)?;
        let num_hidden_layers = match arch.num_hidden_layers.map(|x| x as usize) {
            Some(al) if al > 0 && al <= cfg_layers => al,
            _ => cfg_layers,
        };
        let vocab_size = get_usize("vocab_size", arch.vocab_size)?;
        let rms_norm_eps = config_f64(v, "rms_norm_eps")?
            .or(arch.rms_norm_eps)
            .unwrap_or(1e-6) as f32;

        let mut layer_types: Vec<String> = v
            .get("layer_types")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_else(|| {
                let interval = config_usize(v, "full_attention_interval")
                    .ok()
                    .flatten()
                    .unwrap_or(4)
                    .max(1);
                (0..num_hidden_layers)
                    .map(|l| {
                        if (l + 1).is_multiple_of(interval) {
                            "full_attention".to_string()
                        } else {
                            "linear_attention".to_string()
                        }
                    })
                    .collect()
            });
        if layer_types.len() > num_hidden_layers {
            layer_types.truncate(num_hidden_layers);
        }
        if layer_types.len() != num_hidden_layers {
            return Err(ExtRuntimeError::Validation(format!(
                "layer_types len {} != num_hidden_layers {num_hidden_layers}",
                layer_types.len()
            )));
        }

        let hc_count = config_usize(v, "hc_count")?.unwrap_or(4);
        let hc_lowrank = config_usize(v, "hc_lowrank")?.unwrap_or(256);

        let linear_num_key_heads = config_usize(v, "linear_num_key_heads")?.unwrap_or(16);
        let linear_num_value_heads = config_usize(v, "linear_num_value_heads")?.unwrap_or(32);
        let linear_key_head_dim = config_usize(v, "linear_key_head_dim")?.unwrap_or(128);
        let linear_value_head_dim = config_usize(v, "linear_value_head_dim")?.unwrap_or(128);
        let linear_conv_kernel_dim = config_usize(v, "linear_conv_kernel_dim")?.unwrap_or(4);
        let output_gate_type = v
            .get("output_gate_type")
            .and_then(Value::as_str)
            .unwrap_or("sigmoid")
            .to_string();

        let num_attention_heads = config_usize(v, "num_attention_heads")?
            .or_else(|| arch.num_attention_heads.map(|x| x as usize))
            .unwrap_or(16);
        let num_key_value_heads = config_usize(v, "num_key_value_heads")?
            .or_else(|| arch.num_key_value_heads.map(|x| x as usize))
            .unwrap_or(2);
        let head_dim = config_usize(v, "head_dim")?
            .or_else(|| arch.head_dim.map(|x| x as usize))
            .unwrap_or(256);
        let attn_output_gate = v
            .get("attn_output_gate")
            .and_then(Value::as_bool)
            .unwrap_or(true);

        let rope_params = v.get("rope_parameters").filter(|x| x.is_object());
        let partial_rotary_factor = rope_params
            .and_then(|rp| rp.get("partial_rotary_factor"))
            .and_then(Value::as_f64)
            .or(config_f64(v, "partial_rotary_factor")?)
            .unwrap_or(0.25);
        let rope_theta = rope_params
            .and_then(|rp| rp.get("rope_theta"))
            .and_then(Value::as_f64)
            .or(config_f64(v, "rope_theta")?)
            .or(arch.rope_theta)
            .unwrap_or(10_000_000.0);

        let num_experts = config_usize(v, "num_experts")?
            .or_else(|| arch.num_experts.map(|x| x as usize))
            .unwrap_or(256);
        let num_experts_per_tok = config_usize(v, "num_experts_per_tok")?
            .or_else(|| arch.num_experts_per_tok.map(|x| x as usize))
            .unwrap_or(8);
        let moe_intermediate_size = config_usize(v, "moe_intermediate_size")?.unwrap_or(512);
        let shared_expert_intermediate_size =
            config_usize(v, "shared_expert_intermediate_size")?.unwrap_or(512);
        let norm_topk_prob = v
            .get("norm_topk_prob")
            .and_then(Value::as_bool)
            .unwrap_or(true);

        let ple_layer_ids: Vec<usize> = v
            .get("ple_layer_ids")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_u64().map(|u| u as usize))
                    .collect()
            })
            .unwrap_or_default();
        let ple_embed_dim = config_usize(v, "ple_embed_dim")?.unwrap_or(hidden_size);
        let ple_conv_kernel_size = config_usize(v, "ple_conv_kernel_size")?.unwrap_or(4);
        let ple_conv_dilation = config_usize(v, "ple_conv_dilation")?.unwrap_or(3);
        let ngram_size = config_usize(v, "ngram_size")?.unwrap_or(3);
        let heads_per_ngram = config_usize(v, "heads_per_ngram")?.unwrap_or(8);

        for (name, dim) in [
            ("hidden_size", hidden_size),
            ("num_hidden_layers", num_hidden_layers),
            ("vocab_size", vocab_size),
            ("hc_count", hc_count),
            ("hc_lowrank", hc_lowrank),
            ("linear_num_key_heads", linear_num_key_heads),
            ("linear_num_value_heads", linear_num_value_heads),
            ("linear_key_head_dim", linear_key_head_dim),
            ("linear_value_head_dim", linear_value_head_dim),
            ("linear_conv_kernel_dim", linear_conv_kernel_dim),
            ("num_attention_heads", num_attention_heads),
            ("num_key_value_heads", num_key_value_heads),
            ("head_dim", head_dim),
            ("num_experts", num_experts),
            ("num_experts_per_tok", num_experts_per_tok),
            ("moe_intermediate_size", moe_intermediate_size),
        ] {
            if dim == 0 {
                return Err(ExtRuntimeError::Validation(format!(
                    "{name} must be positive"
                )));
            }
        }
        if !linear_num_value_heads.is_multiple_of(linear_num_key_heads) {
            return Err(ExtRuntimeError::Validation(
                "linear_num_value_heads must be divisible by linear_num_key_heads".into(),
            ));
        }
        if !num_attention_heads.is_multiple_of(num_key_value_heads) {
            return Err(ExtRuntimeError::Validation(
                "num_attention_heads must be divisible by num_key_value_heads".into(),
            ));
        }

        let gdn_key_dim = checked_dimension(
            linear_num_key_heads.checked_mul(linear_key_head_dim),
            "GDN key dimension",
        )?;
        let gdn_val_dim = checked_dimension(
            linear_num_value_heads.checked_mul(linear_value_head_dim),
            "GDN value dimension",
        )?;
        let gdn_conv_dim = checked_dimension(
            gdn_key_dim
                .checked_mul(2)
                .and_then(|n| n.checked_add(gdn_val_dim)),
            "GDN conv dimension",
        )?;
        let gdn_in_proj_dim = checked_dimension(
            gdn_conv_dim.checked_add(gdn_val_dim),
            "GDN fused in_proj dimension",
        )?;

        let q_dim = checked_dimension(num_attention_heads.checked_mul(head_dim), "Q dimension")?;
        let q_proj_out_dim = checked_dimension(
            q_dim.checked_mul(if attn_output_gate { 2 } else { 1 }),
            "Q projection dimension",
        )?;
        let kv_dim = checked_dimension(num_key_value_heads.checked_mul(head_dim), "KV dimension")?;
        let qkv_proj_dim = checked_dimension(
            kv_dim
                .checked_mul(2)
                .and_then(|n| q_proj_out_dim.checked_add(n)),
            "QKV projection dimension",
        )?;
        let rotary_dim = ((head_dim as f64 * partial_rotary_factor).round() as usize & !1)
            .min(head_dim);

        let bos_token_id = v
            .get("bos_token_id")
            .or_else(|| top.get("bos_token_id"))
            .and_then(Value::as_u64)
            .map(|x| x as u32)
            .or(arch.bos_token_id);

        let mut eos_token_ids = Vec::new();
        let mut push_eos = |id: u32| {
            if !eos_token_ids.contains(&id) {
                eos_token_ids.push(id);
            }
        };
        for &id in &arch.eos_token_ids {
            push_eos(id);
        }
        if let Some(eos) = v
            .get("eos_token_id")
            .or_else(|| top.get("eos_token_id"))
            .or_else(|| v.get("eos_token_ids"))
        {
            match eos {
                Value::Number(n) => {
                    if let Some(u) = n.as_u64() {
                        push_eos(u as u32);
                    }
                }
                Value::Array(arr) => {
                    for item in arr {
                        if let Some(u) = item.as_u64() {
                            push_eos(u as u32);
                        }
                    }
                }
                _ => {}
            }
        }
        if let Some(tok) = tokenizer {
            for stop in ["<|im_end|>", "<|endoftext|>"] {
                if let Some(id) = tok.token_id(stop) {
                    push_eos(id);
                }
            }
        }

        let model_name = arch
            .model_name
            .clone()
            .or_else(|| {
                top.get("_name_or_path")
                    .and_then(Value::as_str)
                    .map(str::to_string)
            })
            .unwrap_or_else(|| "qwen4-moe".to_string());

        Ok(Self {
            model_name,
            hidden_size,
            num_hidden_layers,
            vocab_size,
            rms_norm_eps,
            layer_types,
            hc_count,
            hc_lowrank,
            linear_num_key_heads,
            linear_num_value_heads,
            linear_key_head_dim,
            linear_value_head_dim,
            linear_conv_kernel_dim,
            output_gate_type,
            gdn_key_dim,
            gdn_val_dim,
            gdn_conv_dim,
            gdn_in_proj_dim,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            attn_output_gate,
            partial_rotary_factor,
            rope_theta,
            q_dim,
            q_proj_out_dim,
            kv_dim,
            qkv_proj_dim,
            rotary_dim,
            num_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            norm_topk_prob,
            ple_layer_ids,
            ple_embed_dim,
            ple_conv_kernel_size,
            ple_conv_dilation,
            ngram_size,
            heads_per_ngram,
            bos_token_id,
            eos_token_ids,
        })
    }
}

// ============================================================================
// Host Matrix (Q8 per-row or FP32) + mHC + Host PLE + Partial RoPE
// ============================================================================

enum HostMatrix {
    Q8 {
        data: Vec<i8>,
        scales: Vec<f32>,
        rows: usize,
        cols: usize,
    },
    Fp32 {
        data: Vec<f32>,
        rows: usize,
        cols: usize,
    },
}

impl HostMatrix {
    fn load(reader: &MxqPackArchive, name: &str, rows: usize, cols: usize) -> Result<Self> {
        let entry = reader
            .manifest()
            .find_entry(name)
            .ok_or_else(|| ExtRuntimeError::Validation(format!("missing host tensor '{name}'")))?;
        let expected = checked_dimension(rows.checked_mul(cols), name)?;
        if entry.dtype == Some(HostTensorDtype::Q8) {
            let raw = reader.read_entry(name)?;
            validate_length(name, "Q8 byte", raw.len(), expected)?;
            let data: Vec<i8> = raw.into_iter().map(|b| b as i8).collect();
            let scales_name = format!("{name}_scales");
            let scales = read_host_f32(reader, &scales_name)?;
            validate_length(&scales_name, "scale", scales.len(), rows)?;
            Ok(Self::Q8 {
                data,
                scales,
                rows,
                cols,
            })
        } else {
            let data = read_host_f32(reader, name)?;
            validate_length(name, "element", data.len(), expected)?;
            Ok(Self::Fp32 { data, rows, cols })
        }
    }

    fn matvec_into(&self, x: &[f32], dst: &mut [f32]) {
        match self {
            Self::Q8 {
                data,
                scales,
                rows,
                cols,
            } => {
                let x = &x[..*cols];
                for r in 0..*rows {
                    let row = &data[r * *cols..(r + 1) * *cols];
                    let mut acc = 0.0f32;
                    for (&q, &xv) in row.iter().zip(x.iter()) {
                        acc += f32::from(q) * xv;
                    }
                    dst[r] = acc * scales[r];
                }
            }
            Self::Fp32 { data, rows, cols } => {
                let x = &x[..*cols];
                for r in 0..*rows {
                    dst[r] = crate::host_simd::dot_f32(&data[r * *cols..(r + 1) * *cols], x);
                }
            }
        }
    }
}

struct Qwen4HcBlock {
    norm_gamma: Vec<f32>, // [hc * H], pre-baked (1 + w)
    w_down: HostMatrix,   // [lowrank, hc * H]
    w_up: HostMatrix,     // [hc * H, lowrank]
    block_inject: Option<Vec<f32>>, // [hc, hc * H]
}

impl Qwen4HcBlock {
    fn load(
        reader: &MxqPackArchive,
        prefix: &str,
        hc: usize,
        h: usize,
        lowrank: usize,
        with_inject: bool,
    ) -> Result<Self> {
        let hc_h = checked_dimension(hc.checked_mul(h), "mHC hc*H")?;
        let norm_name = format!("{prefix}_norm");
        let norm_gamma = read_host_f32(reader, &norm_name)?;
        validate_length(&norm_name, "element", norm_gamma.len(), hc_h)?;
        let w_down = HostMatrix::load(reader, &format!("{prefix}_w_down"), lowrank, hc_h)?;
        let w_up = HostMatrix::load(reader, &format!("{prefix}_w_up"), hc_h, lowrank)?;
        let block_inject = if with_inject {
            let inj_name = format!("{prefix}_block_inject");
            let inj = read_host_f32(reader, &inj_name)?;
            let inj_len = checked_dimension(hc.checked_mul(hc_h), "mHC block_inject")?;
            validate_length(&inj_name, "element", inj.len(), inj_len)?;
            Some(inj)
        } else {
            None
        };
        Ok(Self {
            norm_gamma,
            w_down,
            w_up,
            block_inject,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn route_into(
        &self,
        hyper: &[f32],
        hc: usize,
        h: usize,
        lowrank: usize,
        eps: f32,
        normed_buf: &mut [f32],
        lr_buf: &mut [f32],
        up_buf: &mut [f32],
        mixed_out: &mut [f32],
        inject_out: Option<&mut [f32]>,
    ) {
        let hc_h = hc * h;
        for c in 0..hc {
            let lo = c * h;
            let hi = lo + h;
            rms_norm_into(
                &hyper[lo..hi],
                &self.norm_gamma[lo..hi],
                eps,
                &mut normed_buf[lo..hi],
            );
        }
        self.w_down
            .matvec_into(&normed_buf[..hc_h], &mut lr_buf[..lowrank]);
        let inv_hc = (hc as f32).recip();
        for v in &mut lr_buf[..lowrank] {
            *v = silu_f32(*v * inv_hc);
        }
        self.w_up
            .matvec_into(&lr_buf[..lowrank], &mut up_buf[..hc_h]);

        mixed_out[..h].fill(0.0);
        for c in 0..hc {
            let base = c * h;
            for d in 0..h {
                mixed_out[d] += sigmoid_f32(up_buf[base + d]) * normed_buf[base + d];
            }
        }
        for d in &mut mixed_out[..h] {
            *d *= inv_hc;
        }

        if let (Some(w_inj), Some(inj_dst)) = (&self.block_inject, inject_out) {
            for (c, dst_c) in inj_dst.iter_mut().take(hc).enumerate() {
                let row = &w_inj[c * hc_h..(c + 1) * hc_h];
                let dot = crate::host_simd::dot_f32(&normed_buf[..hc_h], row);
                *dst_c = 2.0 * sigmoid_f32(dot * inv_hc);
            }
        }
    }

    #[inline]
    fn inject_inplace(hyper: &mut [f32], branch_out: &[f32], inject: &[f32], hc: usize, h: usize) {
        for (c, &g) in inject.iter().take(hc).enumerate() {
            let base = c * h;
            for d in 0..h {
                hyper[base + d] += g * branch_out[d];
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Qwen4PleMeta {
    layer_multipliers: Vec<i64>,
    ngram_heads_vocab_sizes: Vec<i64>,
    ngram_heads_offsets: Vec<i64>,
    ngram_size: usize,
    heads_per_ngram: usize,
    ple_embed_dim: usize,
    row_dim: usize,
    conv_kernel_size: usize,
    conv_dilation: usize,
    total_rows: u64,
    embedded_table: bool,
}

enum PleTableBacking {
    Embedded(Vec<u8>),
    Mmap(Mmap),
}

impl PleTableBacking {
    fn open_file(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        // SAFETY: The PLE sidecar file is opened read-only and the Mmap lives for the lifetime of Self.
        #[allow(unsafe_code)]
        let mmap = unsafe { Mmap::map(&file)? };
        Ok(Self::Mmap(mmap))
    }

    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Embedded(v) => v,
            Self::Mmap(m) => m,
        }
    }
}

struct Qwen4PleBlock {
    state_idx: usize,
    meta: Qwen4PleMeta,
    table: PleTableBacking,
    table_data_offset: usize,
    row_bytes: usize,
    key_proj: HostMatrix,   // [hc*H, ple_embed_dim]
    value_proj: HostMatrix, // [H, ple_embed_dim]
    gamma_key: Vec<f32>,    // [hc*H], pre-baked 1+w
    gamma_query: Vec<f32>,  // [hc*H], pre-baked 1+w
    gamma_conv: Vec<f32>,   // [hc*H], pre-baked 1+w
    conv1d_w: Vec<f32>,     // [hc*H, conv_k]
}

struct Qwen4PleState {
    eos_token_id: usize,
    prev_context: Vec<i64>, // [ngram_size - 1]
    conv_ring: Vec<f32>,    // [state_len * hc * H], oldest first
}

impl Qwen4PleState {
    fn new(
        ngram_size: usize,
        conv_kernel_size: usize,
        conv_dilation: usize,
        hc_h: usize,
        eos_token_id: usize,
    ) -> Result<Self> {
        let state_len = conv_kernel_size.saturating_sub(1).saturating_mul(conv_dilation);
        let ring_len = checked_dimension(state_len.checked_mul(hc_h), "PLE conv_ring")?;
        Ok(Self {
            eos_token_id,
            prev_context: vec![eos_token_id as i64; ngram_size.saturating_sub(1)],
            conv_ring: zeroed_f32(ring_len, "PLE conv_ring")?,
        })
    }

    fn reset(&mut self) {
        self.prev_context.fill(self.eos_token_id as i64);
        self.conv_ring.fill(0.0);
    }
}

impl Qwen4PleBlock {
    fn load(
        reader: &MxqPackArchive,
        l: usize,
        state_idx: usize,
        hc_h: usize,
        h: usize,
        ple_file: Option<&Path>,
    ) -> Result<Self> {
        let prefix = format!("layer_{l:02}_ple");
        let meta_name = format!("{prefix}_meta.json");
        let meta_raw = reader.read_entry(&meta_name)?;
        let meta: Qwen4PleMeta = serde_json::from_slice(&meta_raw)
            .map_err(|e| ExtRuntimeError::Validation(format!("parsing {meta_name}: {e}")))?;

        let n_heads = meta
            .ngram_size
            .saturating_sub(1)
            .saturating_mul(meta.heads_per_ngram);
        if n_heads == 0 || meta.row_dim == 0 || !meta.row_dim.is_multiple_of(PLE_INT2_BLOCK) {
            return Err(ExtRuntimeError::Validation(format!(
                "{meta_name}: invalid PLE heads={n_heads} or row_dim={}",
                meta.row_dim
            )));
        }
        if meta.ple_embed_dim != n_heads * meta.row_dim {
            return Err(ExtRuntimeError::Validation(format!(
                "{meta_name}: ple_embed_dim {} != n_heads({n_heads}) * row_dim({})",
                meta.ple_embed_dim, meta.row_dim
            )));
        }
        validate_length(
            "ple.layer_multipliers",
            "entry",
            meta.layer_multipliers.len(),
            meta.ngram_size,
        )?;
        validate_length(
            "ple.ngram_heads_vocab_sizes",
            "entry",
            meta.ngram_heads_vocab_sizes.len(),
            n_heads,
        )?;
        validate_length(
            "ple.ngram_heads_offsets",
            "entry",
            meta.ngram_heads_offsets.len(),
            n_heads,
        )?;

        let embedded_name = format!("{prefix}_ngram_int2");
        let table = if let Some(path) = ple_file {
            PleTableBacking::open_file(path)?
        } else if reader.manifest().find_entry(&embedded_name).is_some() {
            PleTableBacking::Embedded(reader.read_entry(&embedded_name)?)
        } else {
            return Err(ExtRuntimeError::Validation(format!(
                "layer {l} PLE table is external (not embedded in pack); pass `--ple-file <path>`"
            )));
        };

        let row_bytes = ple_int2_row_bytes(meta.row_dim);
        let raw = table.as_slice();
        let table_data_offset = if raw.len() >= PLE_INT2_SIDECAR_HEADER_BYTES
            && raw[..8] == PLE_INT2_SIDECAR_MAGIC
        {
            let hdr_dim = u32::from_le_bytes(raw[12..16].try_into().expect("4B")) as usize;
            let hdr_rows = u64::from_le_bytes(raw[16..24].try_into().expect("8B"));
            let hdr_row_bytes = u32::from_le_bytes(raw[24..28].try_into().expect("4B")) as usize;
            if hdr_dim != meta.row_dim {
                return Err(ExtRuntimeError::Validation(format!(
                    "PLE sidecar row_dim {hdr_dim} != pack meta row_dim {}",
                    meta.row_dim
                )));
            }
            if hdr_row_bytes != 0 && hdr_row_bytes != row_bytes {
                return Err(ExtRuntimeError::Validation(format!(
                    "PLE sidecar row_bytes {hdr_row_bytes} != expected {row_bytes}"
                )));
            }
            if hdr_rows < meta.total_rows {
                return Err(ExtRuntimeError::Validation(format!(
                    "PLE sidecar total_rows {hdr_rows} < pack meta total_rows {}",
                    meta.total_rows
                )));
            }
            PLE_INT2_SIDECAR_HEADER_BYTES
        } else {
            0
        };
        let min_bytes = (meta.total_rows as usize)
            .checked_mul(row_bytes)
            .and_then(|n| n.checked_add(table_data_offset))
            .ok_or_else(|| ExtRuntimeError::Validation("PLE table size overflow".into()))?;
        if raw.len() < min_bytes {
            return Err(ExtRuntimeError::Validation(format!(
                "PLE INT2 table too short: got {} B, need at least {min_bytes} B",
                raw.len()
            )));
        }

        let key_proj = HostMatrix::load(
            reader,
            &format!("{prefix}_key_proj"),
            hc_h,
            meta.ple_embed_dim,
        )?;
        let value_proj = HostMatrix::load(
            reader,
            &format!("{prefix}_value_proj"),
            h,
            meta.ple_embed_dim,
        )?;
        let gamma_key = read_host_f32(reader, &format!("{prefix}_norm_key"))?;
        validate_length(&format!("{prefix}_norm_key"), "element", gamma_key.len(), hc_h)?;
        let gamma_query = read_host_f32(reader, &format!("{prefix}_norm_query"))?;
        validate_length(
            &format!("{prefix}_norm_query"),
            "element",
            gamma_query.len(),
            hc_h,
        )?;
        let gamma_conv = read_host_f32(reader, &format!("{prefix}_norm_conv"))?;
        validate_length(
            &format!("{prefix}_norm_conv"),
            "element",
            gamma_conv.len(),
            hc_h,
        )?;
        let conv1d_w = read_host_f32(reader, &format!("{prefix}_conv1d"))?;
        let conv_len = checked_dimension(
            hc_h.checked_mul(meta.conv_kernel_size),
            "PLE conv1d weight",
        )?;
        validate_length(&format!("{prefix}_conv1d"), "element", conv1d_w.len(), conv_len)?;

        Ok(Self {
            state_idx,
            meta,
            table,
            table_data_offset,
            row_bytes,
            key_proj,
            value_proj,
            gamma_key,
            gamma_query,
            gamma_conv,
            conv1d_w,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn step_inplace(
        &self,
        token_id: usize,
        state: &mut Qwen4PleState,
        hyper: &mut [f32],
        hc: usize,
        h: usize,
        eps: f32,
        row_ids_buf: &mut [usize],
        emb_buf: &mut [f32],
        key_buf: &mut [f32],
        val_buf: &mut [f32],
        gated_buf: &mut [f32],
        gated_normed_buf: &mut [f32],
        kn_buf: &mut [f32],
        qn_buf: &mut [f32],
    ) -> Result<()> {
        let hc_h = hc * h;
        let n_heads = self.meta.ngram_heads_vocab_sizes.len();
        let row_dim = self.meta.row_dim;
        let ped = self.meta.ple_embed_dim;

        qwen4_ngram_row_ids_step(
            token_id,
            &mut state.prev_context,
            &self.meta.layer_multipliers,
            &self.meta.ngram_heads_vocab_sizes,
            &self.meta.ngram_heads_offsets,
            state.eos_token_id,
            self.meta.ngram_size,
            self.meta.heads_per_ngram,
            &mut row_ids_buf[..n_heads],
        );

        let tbl_bytes = &self.table.as_slice()[self.table_data_offset..];
        for (hi, &rid) in row_ids_buf[..n_heads].iter().enumerate() {
            let off = rid * self.row_bytes;
            dequant_ple_int2_b32_sym_row(
                &tbl_bytes[off..off + self.row_bytes],
                row_dim,
                &mut emb_buf[hi * row_dim..(hi + 1) * row_dim],
            )?;
        }

        self.key_proj
            .matvec_into(&emb_buf[..ped], &mut key_buf[..hc_h]);
        self.value_proj
            .matvec_into(&emb_buf[..ped], &mut val_buf[..h]);

        let inv_sqrt_h = (h as f32).sqrt().recip();
        for c in 0..hc {
            let lo = c * h;
            let hi = lo + h;
            rms_norm_into(&key_buf[lo..hi], &self.gamma_key[lo..hi], eps, &mut kn_buf[..h]);
            rms_norm_into(&hyper[lo..hi], &self.gamma_query[lo..hi], eps, &mut qn_buf[..h]);
            let dot = crate::host_simd::dot_f32(&kn_buf[..h], &qn_buf[..h]) * inv_sqrt_h;
            let sign = if dot > 0.0 {
                1.0f32
            } else if dot < 0.0 {
                -1.0f32
            } else {
                0.0f32
            };
            let sig_g = sigmoid_f32(sign * dot.abs().max(1e-6).sqrt());
            for d in 0..h {
                gated_buf[lo + d] = sig_g * val_buf[d];
            }
            rms_norm_into(
                &gated_buf[lo..hi],
                &self.gamma_conv[lo..hi],
                eps,
                &mut gated_normed_buf[lo..hi],
            );
        }

        let ck = self.meta.conv_kernel_size;
        let cd = self.meta.conv_dilation;
        let state_len = (ck - 1) * cd;
        for idx in 0..hc_h {
            let w_base = idx * ck;
            let mut acc = gated_normed_buf[idx] * self.conv1d_w[w_base + (ck - 1)];
            for tap in 0..(ck - 1) {
                let slot = tap * cd;
                acc += state.conv_ring[slot * hc_h + idx] * self.conv1d_w[w_base + tap];
            }
            hyper[idx] += gated_buf[idx] + silu_f32(acc);
        }
        if state_len > 1 {
            state.conv_ring.copy_within(hc_h.., 0);
        }
        if state_len > 0 {
            let last_off = (state_len - 1) * hc_h;
            state.conv_ring[last_off..last_off + hc_h].copy_from_slice(&gated_normed_buf[..hc_h]);
        }
        Ok(())
    }
}

struct PartialRopeSimple {
    head_dim: usize,
    rot_half: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl PartialRopeSimple {
    fn new(max_seq: usize, head_dim: usize, rotary_dim: usize, theta: f64) -> Result<Self> {
        let rot_half = rotary_dim / 2;
        let len = checked_dimension(max_seq.checked_mul(rot_half), "Qwen4 RoPE table")?;
        let mut cos = zeroed_f32(len, "Qwen4 RoPE cos")?;
        let mut sin = zeroed_f32(len, "Qwen4 RoPE sin")?;
        for i in 0..rot_half {
            let inv_freq = theta.powf(2.0 * (i as f64) / (rotary_dim as f64)).recip();
            for pos in 0..max_seq {
                let angle = (pos as f64) * inv_freq;
                cos[pos * rot_half + i] = angle.cos() as f32;
                sin[pos * rot_half + i] = angle.sin() as f32;
            }
        }
        Ok(Self {
            head_dim,
            rot_half,
            cos,
            sin,
        })
    }

    #[inline]
    fn apply_inplace(&self, x: &mut [f32], pos: usize) {
        if self.rot_half == 0 {
            return;
        }
        let half = self.rot_half;
        let cs = &self.cos[pos * half..(pos + 1) * half];
        let sn = &self.sin[pos * half..(pos + 1) * half];
        crate::host_simd::rope_apply_inplace(x, self.head_dim, half, half, cs, sn);
    }
}

// ============================================================================
// Resident Layer Structures (GDN + FullAttn + MoE + mHC + Optional Host PLE)
// ============================================================================

enum GdnInProj {
    Fused(ShardedProj),
    Separate { qkv: ShardedProj, z: ShardedProj },
}

enum QkvProj {
    Fused(ShardedProj),
    Separate {
        q: ShardedProj,
        k: ShardedProj,
        v: ShardedProj,
    },
}

struct GdnRecurrent {
    conv_hist: Vec<f32>, // [(conv_k - 1) * conv_dim], oldest first
    state: Vec<f32>,     // [hv * dk * dv]
}

impl GdnRecurrent {
    fn new(cfg: &Qwen4MoEPackConfig) -> Result<Self> {
        let hist_len = checked_dimension(
            cfg.gdn_conv_dim
                .checked_mul(cfg.linear_conv_kernel_dim.saturating_sub(1)),
            "Qwen4 GDN conv_hist",
        )?;
        let state_len = checked_dimension(
            cfg.gdn_val_dim.checked_mul(cfg.linear_key_head_dim),
            "Qwen4 GDN state",
        )?;
        Ok(Self {
            conv_hist: zeroed_f32(hist_len, "Qwen4 GDN conv_hist")?,
            state: zeroed_f32(state_len, "Qwen4 GDN state")?,
        })
    }

    fn reset(&mut self) {
        self.conv_hist.fill(0.0);
        self.state.fill(0.0);
    }
}

enum Qwen4AttnMixer {
    Gdn {
        state_idx: usize,
        in_proj: GdnInProj,
        in_proj_a: Vec<f32>,
        in_proj_b: Vec<f32>,
        conv1d_w: Vec<f32>,
        a_log: Vec<f32>,
        dt_bias: Vec<f32>,
        gdn_norm: Vec<f32>,
        out_proj: ShardedProj,
        o_smooth_inv: Option<Vec<f32>>,
    },
    FullAttn {
        kv_idx: usize,
        qkv: QkvProj,
        q_norm: Option<Vec<f32>>,
        k_norm: Option<Vec<f32>>,
        o_proj: ShardedProj,
        o_smooth_inv: Option<Vec<f32>>,
    },
}

struct Qwen4MoELayer {
    ple: Option<Qwen4PleBlock>,
    attn_hc: Qwen4HcBlock,
    attn_mixer: Qwen4AttnMixer,
    mlp_hc: Qwen4HcBlock,
    moe: Box<MoeLayerDispatch>,
}

struct Qwen4MoEScratch {
    hyper: Vec<f32>,       // [hc * H]
    hc_normed: Vec<f32>,   // [hc * H]
    hc_lr: Vec<f32>,       // [hc_lowrank]
    hc_up: Vec<f32>,       // [hc * H]
    hc_inject: Vec<f32>,   // [hc]
    xn_raw: Vec<f32>,      // [H]
    xn_rot: Vec<f32>,      // [H]
    // PLE scratch
    ple_row_ids: Vec<usize>,
    ple_emb: Vec<f32>,
    ple_key: Vec<f32>,
    ple_val: Vec<f32>,
    ple_gated: Vec<f32>,
    ple_gated_normed: Vec<f32>,
    ple_kn: Vec<f32>,
    ple_qn: Vec<f32>,
    // GDN scratch
    gdn_in_buf: Vec<f32>,
    gdn_mixed_buf: Vec<f32>,
    gdn_core_buf: Vec<f32>,
    // Full Attn scratch
    qkv_buf: Vec<f32>,
    q_split: Vec<f32>,
    q_gate: Vec<f32>,
    attn_buf: Vec<f32>,
    scores_buf: Vec<f32>,
    // Branch outputs + MoE + logits
    branch_out: Vec<f32>,
    moe: MoeScratch,
    logits: Vec<f32>,
}

/// Multi-core `.mxqpack` runner for `Qwen/Qwen4-35B-A3B` (`ArchFamily::Qwen4MoE`).
pub struct Qwen4MoEPackRunner {
    cfg: Qwen4MoEPackConfig,
    opts: PackLlmOptions,
    dev: Option<Arc<dyn AriesDevice>>,
    io: Option<SharedIoArena>,
    tokenizer: Option<SimpleTokenizer>,
    embed_tokens: HostTable,
    hadamard_blk: usize,
    layers: Vec<Qwen4MoELayer>,
    ple_states: Vec<Qwen4PleState>,
    gdn_states: Vec<GdnRecurrent>,
    kv_caches: Vec<FlatKvCache>,
    rope: PartialRopeSimple,
    final_hc: Qwen4HcBlock,
    lm_head: ShardedProj,
    scratch: Qwen4MoEScratch,
    ddr_allocated_bytes: u64,
    load_ms: f64,
    pack_compiler: String,
}

impl Drop for Qwen4MoEPackRunner {
    fn drop(&mut self) {
        if let Some(dev) = &self.dev
            && self
                .io
                .as_mut()
                .is_none_or(|io| io.confirm_idle(dev.as_ref(), self.opts.timeout_ms))
        {
            let _ = dev.unlock_cores(CoreSelection::all());
        }
    }
}

impl Qwen4MoEPackRunner {
    #[cfg(test)]
    pub(crate) fn io_phys(&self) -> Option<(u64, u64)> {
        self.io.as_ref().map(SharedIoArena::phys)
    }

    pub fn load(pack_path: &Path, opts: PackLlmOptions) -> Result<Self> {
        let trace_file = opts.create_dispatch_trace_file()?;
        Self::load_with_trace_file(pack_path, opts, trace_file)
    }

    pub(crate) fn load_with_trace_file(
        pack_path: &Path,
        opts: PackLlmOptions,
        trace_file: Option<DispatchTraceFile>,
    ) -> Result<Self> {
        if opts.max_seq_len == 0 {
            return Err(ExtRuntimeError::Validation(
                "max_seq_len must be positive".into(),
            ));
        }
        let t_load = Instant::now();
        let reader = MxqPackArchive::open(pack_path)?;
        let arch = reader
            .xylo_ext()
            .xylo_arch
            .as_ref()
            .ok_or_else(|| ExtRuntimeError::Validation("mxqpack missing xylo_arch".into()))?;
        if arch.family != ArchFamily::Qwen4MoE {
            return Err(ExtRuntimeError::Validation(format!(
                "expected ArchFamily::Qwen4MoE in {}, got {:?}",
                pack_path.display(),
                arch.family
            )));
        }

        let tokenizer = if reader.manifest().find_entry("tokenizer.json").is_some() {
            let tok_raw = reader.read_entry("tokenizer.json")?;
            Some(
                SimpleTokenizer::from_hf_bytes(&tok_raw)
                    .map_err(|e| ExtRuntimeError::Validation(format!("tokenizer.json: {e}")))?,
            )
        } else {
            None
        };

        let cfg = Qwen4MoEPackConfig::from_pack(&reader, arch, tokenizer.as_ref())?;
        let hadamard_blk = parse_hadamard_max_block(&reader)?;
        let (max_in, max_out) = cfg.arena_requirements(&reader)?;
        let h = cfg.hidden_size;
        let hc = cfg.hc_count;
        let lr = cfg.hc_lowrank;
        let hc_h = checked_dimension(hc.checked_mul(h), "Qwen4 hc*H")?;
        let hv = cfg.linear_num_value_heads;
        let dv = cfg.linear_value_head_dim;
        let ck = cfg.linear_conv_kernel_dim;
        let gdn_conv = cfg.gdn_conv_dim;
        let gdn_val = cfg.gdn_val_dim;
        let q_dim = cfg.q_dim;
        let q_out = cfg.q_proj_out_dim;
        let kv_dim = cfg.kv_dim;

        let embed_tokens = read_host_table(
            &reader,
            "embed_tokens",
            "embed_tokens_scales",
            h,
            cfg.vocab_size,
        )?;
        let tensor = |name: &str, len| -> Result<Vec<f32>> {
            let data = read_host_f32(&reader, name)?;
            validate_length(name, "element", data.len(), len)?;
            Ok(data)
        };
        let optional_tensor = |name: &str, len| -> Result<Option<Vec<f32>>> {
            if reader.manifest().find_entry(name).is_some() {
                tensor(name, len).map(Some)
            } else {
                Ok(None)
            }
        };

        let dev: Option<Arc<dyn AriesDevice>> = match &opts.backend {
            PackBackend::Device(path) => {
                let rt = AriesRuntime::open_device(path)?;
                let d = rt.device().clone();
                d.lock_cores(CoreSelection::all(), LockCoreMode::All)?;
                Some(d)
            }
            PackBackend::Mock => {
                let d = open_mock_device(&opts);
                d.lock_cores(CoreSelection::all(), LockCoreMode::All)?;
                Some(d)
            }
            PackBackend::CpuSim => None,
        };

        let mut alloc = BankAllocator::new(opts.num_banks);
        let io = if let Some(ref d) = dev {
            Some(
                SharedIoArena::new(
                    d,
                    &mut alloc,
                    max_in,
                    max_out,
                    opts.use_mmap_imem,
                    opts.shared_io,
                )?
                .with_dispatch_trace(trace_file, t_load),
            )
        } else {
            None
        };

        let load_proj = |alloc: &mut BankAllocator, name: &str, k, n| -> Result<ShardedProj> {
            let p = load_sharded_proj(
                &reader,
                name,
                &opts.backend,
                dev.as_ref(),
                alloc,
                io.as_ref(),
                opts.shared_io,
            )?;
            p.validate_dims(k, n, name)?;
            Ok(p)
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut ple_states = Vec::new();
        let mut gdn_states = Vec::new();
        let mut kv_caches = Vec::new();
        let mut max_ple_heads = 0usize;
        let mut max_ple_embed = 0usize;

        for l in 0..cfg.num_hidden_layers {
            let prefix = format!("layer_{l:02}");
            let name = |suffix: &str| format!("{prefix}_{suffix}");

            // Optional Host PLE at start of layer (e.g., layer 1 for ple_layer_ids = [2]).
            let ple_meta_name = name("ple_meta.json");
            let ple = if reader.manifest().find_entry(&ple_meta_name).is_some() {
                let state_idx = ple_states.len();
                let block = Qwen4PleBlock::load(
                    &reader,
                    l,
                    state_idx,
                    hc_h,
                    h,
                    opts.ple_file.as_deref(),
                )?;
                max_ple_heads = max_ple_heads.max(block.meta.ngram_heads_vocab_sizes.len());
                max_ple_embed = max_ple_embed.max(block.meta.ple_embed_dim);
                ple_states.push(Qwen4PleState::new(
                    block.meta.ngram_size,
                    block.meta.conv_kernel_size,
                    block.meta.conv_dilation,
                    hc_h,
                    cfg.eos_token_id_for_ple(),
                )?);
                Some(block)
            } else {
                None
            };

            let attn_hc = Qwen4HcBlock::load(&reader, &name("attn_hc"), hc, h, lr, true)?;
            let attn_mixer = if cfg.is_linear_attn_layer(l) {
                let state_idx = gdn_states.len();
                gdn_states.push(GdnRecurrent::new(&cfg)?);
                let in_proj = if has_proj_entry(&reader, &name("gdn_in_proj")) {
                    GdnInProj::Fused(load_proj(
                        &mut alloc,
                        &name("gdn_in_proj"),
                        h,
                        cfg.gdn_in_proj_dim,
                    )?)
                } else {
                    GdnInProj::Separate {
                        qkv: load_proj(&mut alloc, &name("gdn_qkv_proj"), h, gdn_conv)?,
                        z: load_proj(&mut alloc, &name("gdn_z_proj"), h, gdn_val)?,
                    }
                };
                let ab_len = checked_dimension(hv.checked_mul(h), "GDN in_proj_a/b")?;
                let conv_w_len = checked_dimension(gdn_conv.checked_mul(ck), "GDN conv1d")?;
                let in_proj_a = tensor(&name("gdn_in_proj_a"), ab_len)?;
                let in_proj_b = tensor(&name("gdn_in_proj_b"), ab_len)?;
                let conv1d_w = tensor(&name("gdn_conv1d"), conv_w_len)?;
                let a_log = tensor(&name("gdn_a_log"), hv)?;
                let dt_bias = tensor(&name("gdn_dt_bias"), hv)?;
                let gdn_norm = tensor(&name("gdn_norm"), dv)?;
                let out_proj = load_proj(&mut alloc, &name("gdn_out_proj"), gdn_val, h)?;
                let o_smooth_inv = optional_tensor(&name("gdn_out_in_smooth_inv"), gdn_val)?;
                Qwen4AttnMixer::Gdn {
                    state_idx,
                    in_proj,
                    in_proj_a,
                    in_proj_b,
                    conv1d_w,
                    a_log,
                    dt_bias,
                    gdn_norm,
                    out_proj,
                    o_smooth_inv,
                }
            } else {
                let kv_idx = kv_caches.len();
                kv_caches.push(if opts.kv_compact {
                    FlatKvCache::new_compact(
                        opts.max_seq_len,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                    )?
                } else {
                    FlatKvCache::new(opts.max_seq_len, cfg.num_key_value_heads, cfg.head_dim)?
                });
                let qkv = if has_proj_entry(&reader, &name("qkv_proj")) {
                    QkvProj::Fused(load_proj(
                        &mut alloc,
                        &name("qkv_proj"),
                        h,
                        cfg.qkv_proj_dim,
                    )?)
                } else {
                    QkvProj::Separate {
                        q: load_proj(&mut alloc, &name("q_proj"), h, q_out)?,
                        k: load_proj(&mut alloc, &name("k_proj"), h, kv_dim)?,
                        v: load_proj(&mut alloc, &name("v_proj"), h, kv_dim)?,
                    }
                };
                let q_norm = optional_tensor(&name("q_norm"), cfg.head_dim)?;
                let k_norm = optional_tensor(&name("k_norm"), cfg.head_dim)?;
                let o_proj = load_proj(&mut alloc, &name("o_proj"), q_dim, h)?;
                let o_smooth_inv = optional_tensor(&name("o_in_smooth_inv"), q_dim)?;
                Qwen4AttnMixer::FullAttn {
                    kv_idx,
                    qkv,
                    q_norm,
                    k_norm,
                    o_proj,
                    o_smooth_inv,
                }
            };

            let mlp_hc = Qwen4HcBlock::load(&reader, &name("mlp_hc"), hc, h, lr, true)?;
            let moe = MoeLayerDispatch::load_layer(
                &reader,
                l,
                h,
                &opts.backend,
                dev.as_ref(),
                &mut alloc,
                io.as_ref(),
                opts.shared_io,
            )?;

            layers.push(Qwen4MoELayer {
                ple,
                attn_hc,
                attn_mixer,
                mlp_hc,
                moe: Box::new(moe),
            });
        }

        let final_hc = Qwen4HcBlock::load(&reader, "final_hc_mixer", hc, h, lr, false)?;
        let lm_head = load_proj(&mut alloc, "lm_head", h, cfg.vocab_size)?;
        let rope = PartialRopeSimple::new(
            opts.max_seq_len,
            cfg.head_dim,
            cfg.rotary_dim,
            cfg.rope_theta,
        )?;

        let has_gdn = !gdn_states.is_empty();
        let has_attn = !kv_caches.is_empty();
        let has_ple = !ple_states.is_empty();

        let scratch = Qwen4MoEScratch {
            hyper: zeroed_f32(hc_h, "Qwen4 hyper")?,
            hc_normed: zeroed_f32(hc_h, "Qwen4 hc_normed")?,
            hc_lr: zeroed_f32(lr, "Qwen4 hc_lr")?,
            hc_up: zeroed_f32(hc_h, "Qwen4 hc_up")?,
            hc_inject: zeroed_f32(hc, "Qwen4 hc_inject")?,
            xn_raw: zeroed_f32(h, "Qwen4 xn_raw")?,
            xn_rot: zeroed_f32(h, "Qwen4 xn_rot")?,
            ple_row_ids: vec![0usize; max_ple_heads],
            ple_emb: zeroed_f32(max_ple_embed, "Qwen4 ple_emb")?,
            ple_key: zeroed_f32(if has_ple { hc_h } else { 0 }, "Qwen4 ple_key")?,
            ple_val: zeroed_f32(if has_ple { h } else { 0 }, "Qwen4 ple_val")?,
            ple_gated: zeroed_f32(if has_ple { hc_h } else { 0 }, "Qwen4 ple_gated")?,
            ple_gated_normed: zeroed_f32(
                if has_ple { hc_h } else { 0 },
                "Qwen4 ple_gated_normed",
            )?,
            ple_kn: zeroed_f32(if has_ple { h } else { 0 }, "Qwen4 ple_kn")?,
            ple_qn: zeroed_f32(if has_ple { h } else { 0 }, "Qwen4 ple_qn")?,
            gdn_in_buf: zeroed_f32(
                if has_gdn { cfg.gdn_in_proj_dim } else { 0 },
                "Qwen4 gdn_in_buf",
            )?,
            gdn_mixed_buf: zeroed_f32(if has_gdn { gdn_conv } else { 0 }, "Qwen4 gdn_mixed")?,
            gdn_core_buf: zeroed_f32(if has_gdn { gdn_val } else { 0 }, "Qwen4 gdn_core")?,
            qkv_buf: zeroed_f32(
                if has_attn { cfg.qkv_proj_dim } else { 0 },
                "Qwen4 qkv_buf",
            )?,
            q_split: zeroed_f32(if has_attn { q_dim } else { 0 }, "Qwen4 q_split")?,
            q_gate: zeroed_f32(
                if has_attn && cfg.attn_output_gate {
                    q_dim
                } else {
                    0
                },
                "Qwen4 q_gate",
            )?,
            attn_buf: zeroed_f32(if has_attn { q_dim } else { 0 }, "Qwen4 attn_buf")?,
            scores_buf: zeroed_f32(
                if has_attn { opts.max_seq_len } else { 0 },
                "Qwen4 scores_buf",
            )?,
            branch_out: zeroed_f32(h, "Qwen4 branch_out")?,
            moe: MoeScratch::new(
                h,
                cfg.moe_intermediate_size,
                cfg.shared_expert_intermediate_size,
                cfg.num_experts_per_tok,
            ),
            logits: zeroed_f32(cfg.vocab_size, "Qwen4 logits")?,
        };

        let pack_compiler = extract_pack_compiler_info(&reader, lm_head.first_header());
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        if let Some(io) = &io {
            io.write_dispatch_trace_header(pack_path);
        }
        if opts.verbose {
            let (rt_ver, rt_sha) = runtime_build_info();
            eprintln!(
                "  [pack-llm] loaded {} (Qwen4MoE, runtime=aries-ext {rt_ver}@{rt_sha}, compiler={pack_compiler}, ddr={:.2} MiB, load={load_ms:.1} ms)",
                cfg.model_name,
                alloc.total_allocated as f64 / (1024.0 * 1024.0),
            );
        }

        Ok(Self {
            cfg,
            opts,
            dev,
            io,
            tokenizer,
            embed_tokens,
            hadamard_blk,
            layers,
            ple_states,
            gdn_states,
            kv_caches,
            rope,
            final_hc,
            lm_head,
            scratch,
            ddr_allocated_bytes: alloc.total_allocated,
            load_ms,
            pack_compiler,
        })
    }

    pub fn config(&self) -> &Qwen4MoEPackConfig {
        &self.cfg
    }

    pub fn arch_family(&self) -> ArchFamily {
        ArchFamily::Qwen4MoE
    }

    pub fn pack_compiler(&self) -> &str {
        &self.pack_compiler
    }

    pub fn tokenizer(&self) -> Option<&SimpleTokenizer> {
        self.tokenizer.as_ref()
    }

    pub fn bos_token_id(&self) -> Option<u32> {
        self.cfg.bos_token_id
    }

    pub fn eos_token_ids(&self) -> &[u32] {
        &self.cfg.eos_token_ids
    }

    pub fn load_ms(&self) -> f64 {
        self.load_ms
    }

    pub fn prefill_overlap_lag(&self) -> Option<usize> {
        None
    }

    pub fn ddr_allocated_bytes(&self) -> u64 {
        self.ddr_allocated_bytes
    }

    pub fn shutdown(&mut self) -> Result<()> {
        self.io.as_mut().map_or(Ok(()), SharedIoArena::shutdown)
    }

    pub fn format_chat_prompt(&self, user_prompt: &str, thought_stub: Option<bool>) -> String {
        format_qwen_chat_prompt(user_prompt, thought_stub.unwrap_or(false))
    }

    /// Reset all recurrent Host PLE (n-gram context + 9-slot dilated conv ring) and GDN states.
    /// Full-attention `FlatKvCache` overwrites positions `0..seq_len` sequentially.
    pub fn reset(&mut self) {
        for st in &mut self.ple_states {
            st.reset();
        }
        for st in &mut self.gdn_states {
            st.reset();
        }
    }

    /// Alias for [`Self::reset`] matching sibling runners.
    pub fn reset_state(&mut self) {
        self.reset();
    }

    fn dispatch_totals(&self) -> crate::pack_llm::DispatchTotals {
        self.io
            .as_ref()
            .map(|io| io.counters().totals())
            .unwrap_or_default()
    }

    fn forward_to_final_xn<const TRACE: bool>(
        &mut self,
        token_id: usize,
        pos: usize,
        npu_ns: &mut u64,
        kv_compact: bool,
    ) -> Result<()> {
        if pos >= self.opts.max_seq_len {
            return Err(ExtRuntimeError::Validation(format!(
                "position {pos} exceeds max_seq_len {}",
                self.opts.max_seq_len
            )));
        }
        if token_id >= self.cfg.vocab_size {
            return Err(ExtRuntimeError::Validation(format!(
                "token_id {token_id} >= vocab_size {}",
                self.cfg.vocab_size
            )));
        }
        let h = self.cfg.hidden_size;
        let hc = self.cfg.hc_count;
        let lr = self.cfg.hc_lowrank;
        let eps = self.cfg.rms_norm_eps;
        let hblk = self.hadamard_blk;
        let hk = self.cfg.linear_num_key_heads;
        let hv = self.cfg.linear_num_value_heads;
        let dk = self.cfg.linear_key_head_dim;
        let dv = self.cfg.linear_value_head_dim;
        let conv_k = self.cfg.linear_conv_kernel_dim;
        let rep = hv / hk;
        let gdn_key_dim = self.cfg.gdn_key_dim;
        let gdn_conv = self.cfg.gdn_conv_dim;
        let gdn_val = self.cfg.gdn_val_dim;
        let gdn_in_dim = self.cfg.gdn_in_proj_dim;
        let use_sigmoid_gdn = self.cfg.uses_sigmoid_gdn_gate();
        let q_dim = self.cfg.q_dim;
        let q_out = self.cfg.q_proj_out_dim;
        let kv_dim = self.cfg.kv_dim;
        let n_heads = self.cfg.num_attention_heads;
        let hd = self.cfg.head_dim;
        let attn_scale = (hd as f32).sqrt().recip();
        let attn_output_gate = self.cfg.attn_output_gate;

        let sc = &mut self.scratch;
        // Initialize 4-stream hyper state by replicating token embedding across all `hc` streams.
        self.embed_tokens
            .decode_row_scaled(token_id, 1.0, &mut sc.xn_raw[..h]);
        for c in 0..hc {
            sc.hyper[c * h..(c + 1) * h].copy_from_slice(&sc.xn_raw[..h]);
        }

        for layer in &self.layers {
            // 1. Optional Host PLE at start of layer before attn_hc.
            if let Some(ref ple) = layer.ple {
                ple.step_inplace(
                    token_id,
                    &mut self.ple_states[ple.state_idx],
                    &mut sc.hyper,
                    hc,
                    h,
                    eps,
                    &mut sc.ple_row_ids,
                    &mut sc.ple_emb,
                    &mut sc.ple_key,
                    &mut sc.ple_val,
                    &mut sc.ple_gated,
                    &mut sc.ple_gated_normed,
                    &mut sc.ple_kn,
                    &mut sc.ple_qn,
                )?;
            }

            // 2. Attention/GDN hyper-connection route.
            layer.attn_hc.route_into(
                &sc.hyper,
                hc,
                h,
                lr,
                eps,
                &mut sc.hc_normed,
                &mut sc.hc_lr,
                &mut sc.hc_up,
                &mut sc.xn_raw,
                Some(&mut sc.hc_inject),
            );
            sc.xn_rot.copy_from_slice(&sc.xn_raw);
            if hblk > 1 {
                fwht_blocks_inplace(&mut sc.xn_rot, hblk);
            }

            match &layer.attn_mixer {
                Qwen4AttnMixer::Gdn {
                    state_idx,
                    in_proj,
                    in_proj_a,
                    in_proj_b,
                    conv1d_w,
                    a_log,
                    dt_bias,
                    gdn_norm,
                    out_proj,
                    o_smooth_inv,
                } => {
                    match in_proj {
                        GdnInProj::Fused(p) => {
                            run_sharded_proj::<TRACE>(
                                p,
                                &sc.xn_rot,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut sc.gdn_in_buf[..gdn_in_dim],
                                npu_ns,
                            )?;
                        }
                        GdnInProj::Separate { qkv, z } => {
                            run_sharded_proj::<TRACE>(
                                qkv,
                                &sc.xn_rot,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut sc.gdn_in_buf[..gdn_conv],
                                npu_ns,
                            )?;
                            run_sharded_proj::<TRACE>(
                                z,
                                &sc.xn_rot,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut sc.gdn_in_buf[gdn_conv..gdn_in_dim],
                                npu_ns,
                            )?;
                        }
                    }

                    let raw_qkv = &sc.gdn_in_buf[..gdn_conv];
                    let z_vec = &sc.gdn_in_buf[gdn_conv..gdn_in_dim];
                    let rec = &mut self.gdn_states[*state_idx];
                    let hist_slots = conv_k - 1;
                    let q_scale = (dk as f32).sqrt().recip();

                    // Causal depthwise conv1d + SiLU, then shift history.
                    for c in 0..gdn_conv {
                        let cw = &conv1d_w[c * conv_k..(c + 1) * conv_k];
                        let mut acc = 0.0f32;
                        for (j, &wj) in cw.iter().take(hist_slots).enumerate() {
                            acc += rec.conv_hist[j * gdn_conv + c] * wj;
                        }
                        acc += raw_qkv[c] * cw[conv_k - 1];
                        sc.gdn_mixed_buf[c] = silu_f32(acc);
                    }
                    if hist_slots > 0 {
                        if hist_slots > 1 {
                            rec.conv_hist.copy_within(gdn_conv.., 0);
                        }
                        let last_off = (hist_slots - 1) * gdn_conv;
                        rec.conv_hist[last_off..last_off + gdn_conv].copy_from_slice(raw_qkv);
                    }

                    let (q_all, kv_rest) = sc.gdn_mixed_buf.split_at_mut(gdn_key_dim);
                    let (k_all, values) = kv_rest.split_at_mut(gdn_key_dim);
                    for (q, k) in q_all.chunks_exact_mut(dk).zip(k_all.chunks_exact_mut(dk)) {
                        let q_ss: f64 = q.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                        let q_inv = ((q_ss + 1e-6).sqrt().recip() as f32) * q_scale;
                        for x in q {
                            *x *= q_inv;
                        }
                        let k_ss: f64 = k.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                        let k_inv = (k_ss + 1e-6).sqrt().recip() as f32;
                        for x in k {
                            *x *= k_inv;
                        }
                    }

                    let state_lens = vec![dk * dv; hv];
                    let out_lens = vec![dv; hv];
                    let xn_raw_ref = &sc.xn_raw[..h];
                    crate::host_simd::parallel_for_chunks_mut2(
                        &mut rec.state[..hv * dk * dv],
                        &state_lens,
                        &mut sc.gdn_core_buf[..hv * dv],
                        &out_lens,
                        crate::host_simd::attn_thread_cap(),
                        |head, state, dst_h| {
                            let a_val = crate::host_simd::dot_f32(
                                &in_proj_a[head * h..(head + 1) * h],
                                xn_raw_ref,
                            );
                            let b_val = crate::host_simd::dot_f32(
                                &in_proj_b[head * h..(head + 1) * h],
                                xn_raw_ref,
                            );
                            let kh = head / rep;
                            let qn = &q_all[kh * dk..(kh + 1) * dk];
                            let kn = &k_all[kh * dk..(kh + 1) * dk];
                            let v_raw = &values[head * dv..(head + 1) * dv];
                            let z_h = &z_vec[head * dv..(head + 1) * dv];

                            let beta = sigmoid_f32(b_val);
                            let g = -portable_exp_f32(a_log[head])
                                * softplus_f32(a_val + dt_bias[head]);
                            let decay = portable_exp_f32(g);

                            let mut kv_m = [0.0f32; 256];
                            let mut y_h = [0.0f32; 256];
                            let mut kv_heap;
                            let mut y_heap;
                            let kv_slice: &mut [f32] = if dv <= 256 {
                                &mut kv_m[..dv]
                            } else {
                                kv_heap = vec![0.0f32; dv];
                                &mut kv_heap[..]
                            };
                            let y_slice: &mut [f32] = if dv <= 256 {
                                &mut y_h[..dv]
                            } else {
                                y_heap = vec![0.0f32; dv];
                                &mut y_heap[..]
                            };

                            for (i, &ki) in kn.iter().enumerate() {
                                let row = &mut state[i * dv..(i + 1) * dv];
                                crate::host_simd::gdn_decay_read_row(row, decay, ki, kv_slice);
                            }
                            for j in 0..dv {
                                kv_slice[j] = (v_raw[j] - kv_slice[j]) * beta;
                            }
                            for (i, (&ki, &qi)) in kn.iter().zip(qn.iter()).enumerate() {
                                let row = &mut state[i * dv..(i + 1) * dv];
                                crate::host_simd::gdn_delta_read_row(row, ki, qi, kv_slice, y_slice);
                            }

                            let y_ms: f64 = y_slice
                                .iter()
                                .map(|&v| f64::from(v) * f64::from(v))
                                .sum::<f64>()
                                / (dv as f64);
                            let y_inv = (y_ms + f64::from(eps)).sqrt().recip() as f32;
                            for j in 0..dv {
                                // Qwen4 uses SIGMOID gate on z (vs SiLU on Qwen3.5).
                                let gate = if use_sigmoid_gdn {
                                    sigmoid_f32(z_h[j])
                                } else {
                                    silu_f32(z_h[j])
                                };
                                dst_h[j] = (y_slice[j] * y_inv * gdn_norm[j]) * gate;
                            }
                        },
                    );

                    apply_prep_inplace(
                        &mut sc.gdn_core_buf[..gdn_val],
                        hblk,
                        o_smooth_inv.as_deref(),
                    );
                    run_sharded_proj::<TRACE>(
                        out_proj,
                        &sc.gdn_core_buf[..gdn_val],
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.branch_out[..h],
                        npu_ns,
                    )?;
                }
                Qwen4AttnMixer::FullAttn {
                    kv_idx,
                    qkv,
                    q_norm,
                    k_norm,
                    o_proj,
                    o_smooth_inv,
                } => {
                    match qkv {
                        QkvProj::Fused(proj) => {
                            run_sharded_proj::<TRACE>(
                                proj,
                                &sc.xn_rot,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut sc.qkv_buf[..self.cfg.qkv_proj_dim],
                                npu_ns,
                            )?;
                        }
                        QkvProj::Separate { q, k, v } => {
                            run_sharded_proj::<TRACE>(
                                q,
                                &sc.xn_rot,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut sc.qkv_buf[..q_out],
                                npu_ns,
                            )?;
                            run_sharded_proj::<TRACE>(
                                k,
                                &sc.xn_rot,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut sc.qkv_buf[q_out..q_out + kv_dim],
                                npu_ns,
                            )?;
                            run_sharded_proj::<TRACE>(
                                v,
                                &sc.xn_rot,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut sc.qkv_buf[q_out + kv_dim..self.cfg.qkv_proj_dim],
                                npu_ns,
                            )?;
                        }
                    }

                    let (q_raw, kv_rest) = sc.qkv_buf.split_at_mut(q_out);
                    let (k_part, v_rest) = kv_rest.split_at_mut(kv_dim);
                    let v_part = &v_rest[..kv_dim];

                    let q_slice: &mut [f32] = if attn_output_gate {
                        for h_idx in 0..n_heads {
                            let src_base = h_idx * 2 * hd;
                            let dst_base = h_idx * hd;
                            sc.q_split[dst_base..dst_base + hd]
                                .copy_from_slice(&q_raw[src_base..src_base + hd]);
                            sc.q_gate[dst_base..dst_base + hd]
                                .copy_from_slice(&q_raw[src_base + hd..src_base + 2 * hd]);
                        }
                        &mut sc.q_split[..q_dim]
                    } else {
                        q_raw
                    };

                    if let Some(qn) = q_norm {
                        rms_norm_heads_inplace(q_slice, qn, eps);
                    }
                    if let Some(kn) = k_norm {
                        rms_norm_heads_inplace(k_part, kn, eps);
                    }
                    self.rope.apply_inplace(q_slice, pos);
                    self.rope.apply_inplace(k_part, pos);

                    let kv = &mut self.kv_caches[*kv_idx];
                    kv.write_pos(pos, k_part, v_part);
                    kv.attend_into(
                        q_slice,
                        pos + 1,
                        n_heads,
                        attn_scale,
                        None,
                        &mut sc.scores_buf,
                        &mut sc.attn_buf[..q_dim],
                        kv_compact,
                    );
                    if attn_output_gate {
                        for (a, &g) in sc.attn_buf[..q_dim].iter_mut().zip(&sc.q_gate[..q_dim]) {
                            *a *= sigmoid_f32(g);
                        }
                    }
                    apply_prep_inplace(&mut sc.attn_buf[..q_dim], hblk, o_smooth_inv.as_deref());
                    run_sharded_proj::<TRACE>(
                        o_proj,
                        &sc.attn_buf[..q_dim],
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.branch_out[..h],
                        npu_ns,
                    )?;
                }
            }

            Qwen4HcBlock::inject_inplace(&mut sc.hyper, &sc.branch_out, &sc.hc_inject, hc, h);

            // 3. MLP hyper-connection route -> MoE (+ gated shared expert) -> inject.
            layer.mlp_hc.route_into(
                &sc.hyper,
                hc,
                h,
                lr,
                eps,
                &mut sc.hc_normed,
                &mut sc.hc_lr,
                &mut sc.hc_up,
                &mut sc.xn_raw,
                Some(&mut sc.hc_inject),
            );
            sc.xn_rot.copy_from_slice(&sc.xn_raw);
            if hblk > 1 {
                fwht_blocks_inplace(&mut sc.xn_rot, hblk);
            }
            layer.moe.forward_token::<TRACE>(
                &sc.xn_raw,
                &sc.xn_rot,
                hblk,
                &self.opts.backend,
                self.dev.as_ref(),
                self.io.as_mut(),
                self.opts.timeout_ms,
                &mut sc.moe,
                &mut sc.branch_out[..h],
                npu_ns,
            )?;
            Qwen4HcBlock::inject_inplace(&mut sc.hyper, &sc.branch_out, &sc.hc_inject, hc, h);
        }

        // 4. Final hyper_connection_mixer -> lm_head input.
        self.final_hc.route_into(
            &sc.hyper,
            hc,
            h,
            lr,
            eps,
            &mut sc.hc_normed,
            &mut sc.hc_lr,
            &mut sc.hc_up,
            &mut sc.xn_rot,
            None,
        );
        if hblk > 1 {
            fwht_blocks_inplace(&mut sc.xn_rot, hblk);
        }
        Ok(())
    }

    fn compute_logits<const TRACE: bool>(&mut self, npu_ns: &mut u64) -> Result<()> {
        run_sharded_proj::<TRACE>(
            &self.lm_head,
            &self.scratch.xn_rot,
            &self.opts.backend,
            self.dev.as_ref(),
            self.io.as_mut(),
            self.opts.timeout_ms,
            &mut self.scratch.logits,
            npu_ns,
        )
    }

    pub fn step_token(
        &mut self,
        token_id: usize,
        pos: usize,
        compute_logits: bool,
        npu_ns: &mut u64,
    ) -> Result<Option<Vec<f32>>> {
        run_with_dispatch_trace!(self, step_token_impl(token_id, pos, compute_logits, npu_ns))
    }

    fn step_token_impl<const TRACE: bool>(
        &mut self,
        token_id: usize,
        pos: usize,
        compute_logits: bool,
        npu_ns: &mut u64,
    ) -> Result<Option<Vec<f32>>> {
        if TRACE && let Some(io) = &mut self.io {
            io.set_dispatch_context(DispatchPhase::Decode, pos);
        }
        self.forward_to_final_xn::<TRACE>(token_id, pos, npu_ns, false)?;
        if !compute_logits {
            return Ok(None);
        }
        self.compute_logits::<TRACE>(npu_ns)?;
        Ok(Some(self.scratch.logits.clone()))
    }

    /// Reset state and prefill `token_ids` sequentially, optionally returning the final token's
    /// logits.
    pub fn prefill_tokens(
        &mut self,
        token_ids: &[u32],
        compute_last_logits: bool,
        npu_ns: &mut u64,
    ) -> Result<Option<Vec<f32>>> {
        run_with_dispatch_trace!(
            self,
            prefill_tokens_impl(token_ids, compute_last_logits, npu_ns)
        )
    }

    fn prefill_tokens_impl<const TRACE: bool>(
        &mut self,
        token_ids: &[u32],
        compute_last_logits: bool,
        npu_ns: &mut u64,
    ) -> Result<Option<Vec<f32>>> {
        if token_ids.is_empty() {
            return Err(ExtRuntimeError::Validation("empty token_ids".into()));
        }
        if token_ids.len() > self.opts.max_seq_len {
            return Err(ExtRuntimeError::Validation(format!(
                "prefill length {} exceeds max_seq_len {}",
                token_ids.len(),
                self.opts.max_seq_len
            )));
        }
        self.reset();
        if TRACE && let Some(io) = &mut self.io {
            io.set_dispatch_context(DispatchPhase::Prefill, 0);
        }
        for (pos, &tid) in token_ids.iter().enumerate() {
            if TRACE && let Some(io) = &mut self.io {
                io.set_dispatch_token(pos);
            }
            self.forward_to_final_xn::<TRACE>(tid as usize, pos, npu_ns, false)?;
        }
        if !compute_last_logits {
            return Ok(None);
        }
        self.compute_logits::<TRACE>(npu_ns)?;
        Ok(Some(self.scratch.logits.clone()))
    }

    /// Evaluate one logit row per prompt token in sequence order.
    pub fn eval_prompt(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>> {
        self.eval_prompt_logits(prompt_ids)
    }

    pub fn eval_prompt_logits(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>> {
        run_with_dispatch_trace!(self, eval_prompt_logits_impl(prompt_ids))
    }

    fn eval_prompt_logits_impl<const TRACE: bool>(
        &mut self,
        prompt_ids: &[u32],
    ) -> Result<Vec<f32>> {
        let mut logits =
            prompt_logits_buffer(prompt_ids.len(), self.cfg.vocab_size, self.opts.max_seq_len)?;
        self.reset();
        if TRACE && let Some(io) = &mut self.io {
            io.set_dispatch_context(DispatchPhase::Eval, 0);
        }
        let mut npu_ns = 0u64;
        for (pos, &tid) in prompt_ids.iter().enumerate() {
            if TRACE && let Some(io) = &mut self.io {
                io.set_dispatch_token(pos);
            }
            self.forward_to_final_xn::<TRACE>(tid as usize, pos, &mut npu_ns, false)?;
            self.compute_logits::<TRACE>(&mut npu_ns)?;
            logits.extend_from_slice(&self.scratch.logits);
        }
        Ok(logits)
    }

    pub fn eval_last_logits(&mut self, prompt_ids: &[u32]) -> Result<(Vec<f32>, f64, f64)> {
        run_with_dispatch_trace!(self, eval_last_logits_impl(prompt_ids))
    }

    fn eval_last_logits_impl<const TRACE: bool>(
        &mut self,
        prompt_ids: &[u32],
    ) -> Result<(Vec<f32>, f64, f64)> {
        if prompt_ids.is_empty() {
            return Err(ExtRuntimeError::Validation("empty prompt_ids".into()));
        }
        if prompt_ids.len() > self.opts.max_seq_len {
            return Err(ExtRuntimeError::Validation(format!(
                "prompt length {} exceeds max_seq_len {}",
                prompt_ids.len(),
                self.opts.max_seq_len
            )));
        }
        self.reset();
        if TRACE && let Some(io) = &mut self.io {
            io.set_dispatch_context(DispatchPhase::Eval, 0);
        }
        let mut npu_ns = 0u64;
        let t0 = Instant::now();
        for (pos, &tid) in prompt_ids.iter().enumerate() {
            if TRACE && let Some(io) = &mut self.io {
                io.set_dispatch_token(pos);
            }
            self.forward_to_final_xn::<TRACE>(tid as usize, pos, &mut npu_ns, false)?;
        }
        self.compute_logits::<TRACE>(&mut npu_ns)?;
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let prefill_npu_ms = npu_ns as f64 / 1e6;
        Ok((self.scratch.logits.clone(), prefill_ms, prefill_npu_ms))
    }

    pub fn generate_ids(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        stop_on_eos: bool,
    ) -> Result<PackGenReport> {
        run_with_dispatch_trace!(
            self,
            generate_ids_impl(prompt_ids, max_new_tokens, stop_on_eos)
        )
    }

    fn generate_ids_impl<const TRACE: bool>(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        stop_on_eos: bool,
    ) -> Result<PackGenReport> {
        if prompt_ids.is_empty() {
            return Err(ExtRuntimeError::Validation("empty prompt_ids".into()));
        }
        self.reset();
        if TRACE && let Some(io) = &mut self.io {
            io.set_dispatch_context(DispatchPhase::Prefill, 0);
        }
        let stats = self.opts.dispatch_stats;
        let dispatch_start = if stats {
            self.dispatch_totals()
        } else {
            crate::pack_llm::DispatchTotals::default()
        };
        let mut prefill_npu_ns = 0u64;
        let t_prefill = Instant::now();
        for (pos, &tid) in prompt_ids.iter().enumerate() {
            if TRACE && let Some(io) = &mut self.io {
                io.set_dispatch_token(pos);
            }
            self.forward_to_final_xn::<TRACE>(tid as usize, pos, &mut prefill_npu_ns, false)?;
        }
        self.compute_logits::<TRACE>(&mut prefill_npu_ns)?;
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        let prefill_npu_ms = prefill_npu_ns as f64 / 1e6;
        let prefill_host_ms = (prefill_ms - prefill_npu_ms).max(0.0);

        let last_logits_top5 = top5_logits(&self.scratch.logits);
        let mut next_tok = last_logits_top5.first().map(|x| x.0 as u32).unwrap_or(0);
        let mut gen_ids = Vec::with_capacity(max_new_tokens);
        let dispatch_prefill = if stats {
            self.dispatch_totals()
        } else {
            crate::pack_llm::DispatchTotals::default()
        };
        let mut decode_npu_ns = 0u64;
        let t_decode = Instant::now();

        for (step, pos) in (0..max_new_tokens).zip(prompt_ids.len()..) {
            gen_ids.push(next_tok);
            if stop_on_eos && self.cfg.eos_token_ids.contains(&next_tok) {
                break;
            }
            if step + 1 == max_new_tokens || pos >= self.opts.max_seq_len {
                break;
            }
            if TRACE && let Some(io) = &mut self.io {
                io.set_dispatch_context(DispatchPhase::Decode, pos);
            }
            self.forward_to_final_xn::<TRACE>(next_tok as usize, pos, &mut decode_npu_ns, true)?;
            next_tok = run_sharded_argmax::<TRACE>(
                &self.lm_head,
                &self.scratch.xn_rot,
                &self.opts.backend,
                self.dev.as_ref(),
                self.io.as_mut(),
                self.opts.timeout_ms,
                &mut self.scratch.logits,
                &mut decode_npu_ns,
            )?;
        }
        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        let decode_steps = gen_ids.len().saturating_sub(1);
        let decode_tok_s = if decode_steps > 0 && decode_ms > 0.0 {
            (decode_steps as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let npu_ms_per_tok = if decode_steps > 0 {
            (decode_npu_ns as f64 / 1e6) / (decode_steps as f64)
        } else {
            0.0
        };
        let host_ms_per_tok = if decode_steps > 0 {
            (decode_ms / (decode_steps as f64) - npu_ms_per_tok).max(0.0)
        } else {
            0.0
        };

        let generated_text = if let Some(ref tok) = self.tokenizer {
            tok.decode(&gen_ids).unwrap_or_default()
        } else {
            String::new()
        };
        let backend = match &self.opts.backend {
            PackBackend::Device(p) => format!("device:{}", p.display()),
            PackBackend::Mock => "mock".to_string(),
            PackBackend::CpuSim => "cpu-sim".to_string(),
        };
        let (runtime_version, runtime_commit) = runtime_build_info();
        Ok(PackGenReport {
            model_name: self.cfg.model_name.clone(),
            arch_family: format!("{:?}", ArchFamily::Qwen4MoE),
            backend,
            runtime_version: runtime_version.to_string(),
            runtime_commit: runtime_commit.to_string(),
            pack_compiler: self.pack_compiler.clone(),
            prompt_tokens: prompt_ids.len(),
            generated_tokens: gen_ids.len(),
            generated_ids: gen_ids,
            generated_text,
            load_ms: self.load_ms,
            prefill_ms,
            prefill_npu_ms,
            prefill_host_ms,
            decode_ms,
            decode_tok_s,
            host_ms_per_tok,
            npu_ms_per_tok,
            ddr_allocated_mib: self.ddr_allocated_bytes as f64 / (1024.0 * 1024.0),
            last_logits_top5,
            dispatch: self.opts.dispatch_stats.then(|| DispatchReport {
                prefill: dispatch_prefill.since(dispatch_start),
                decode: self.dispatch_totals().since(dispatch_prefill),
            }),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::moe_dispatch::{
        MoeActivation, MoeBankMeta, MoeGroupMeta, MoeLayerMeta, RouterScoring,
    };
    use crate::pack_llm::PackLlmRunner;
    use crate::pack_qwen::tests::{SynthEntry, build_synthetic_i8_mxq, write_synthetic_pack};
    use serde_json::json;

    struct TempFileGuard(std::path::PathBuf);
    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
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
            // Non-underflowing shift (14 - 7 = 7) so synthetic i8 outputs stay non-zero.
            prm[base + 496] = 14;
        }
        (weg, prm)
    }

    fn make_ple_int2_sidecar(total_rows: usize, row_dim: usize) -> Vec<u8> {
        let row_bytes = ple_int2_row_bytes(row_dim);
        let q_bytes = row_dim / 4;
        let n_blocks = row_dim / PLE_INT2_BLOCK;
        let mut out = vec![0u8; PLE_INT2_SIDECAR_HEADER_BYTES + total_rows * row_bytes];
        out[0..8].copy_from_slice(&PLE_INT2_SIDECAR_MAGIC);
        out[8..12].copy_from_slice(&1u32.to_le_bytes());
        out[12..16].copy_from_slice(&(row_dim as u32).to_le_bytes());
        out[16..24].copy_from_slice(&(total_rows as u64).to_le_bytes());
        out[24..28].copy_from_slice(&(row_bytes as u32).to_le_bytes());
        let scale_bf16 = ((0.125f32.to_bits() >> 16) as u16).to_le_bytes();
        for r in 0..total_rows {
            let base = PLE_INT2_SIDECAR_HEADER_BYTES + r * row_bytes;
            for b in 0..q_bytes {
                out[base + b] = ((r.wrapping_mul(17) + b.wrapping_mul(31) + 5) & 0xFF) as u8;
            }
            for blk in 0..n_blocks {
                out[base + q_bytes + 2 * blk] = scale_bf16[0];
                out[base + q_bytes + 2 * blk + 1] = scale_bf16[1];
            }
        }
        out
    }

    fn build_synthetic_qwen4_entries(
        embed_ple_table: bool,
        ple_sidecar: &[u8],
    ) -> (Value, Vec<SynthEntry>) {
        let h = 64usize;
        let hc = 4usize;
        let lr = 16usize;
        let hc_h = hc * h;
        let vocab = 64usize;
        // GDN (layers 0, 1, 2)
        let hk = 2usize;
        let hv = 4usize;
        let dk = 16usize;
        let dv = 16usize;
        let gdn_ck = 4usize;
        let gdn_key_dim = hk * dk; // 32
        let gdn_val_dim = hv * dv; // 64
        let gdn_conv_dim = 2 * gdn_key_dim + gdn_val_dim; // 128
        let gdn_in_dim = gdn_conv_dim + gdn_val_dim; // 192
        // Full Attention (layer 3)
        let n_heads = 2usize;
        let n_kv = 1usize;
        let head_dim = 32usize;
        let q_dim = n_heads * head_dim; // 64
        let q_out = 2 * q_dim; // 128 (attn_output_gate=true)
        let kv_dim = n_kv * head_dim; // 32
        let qkv_dim = q_out + 2 * kv_dim; // 192
        // MoE + Gated Shared Expert (all 4 layers, heterogeneous 2-group experts)
        let n_experts = 4usize;
        let top_k = 2usize;
        let moe_inter = 64usize;
        let shared_inter = 64usize;
        // Host PLE (layer 1, ple_layer_ids = [2])
        let ngram_size = 3usize;
        let heads_per_ngram = 2usize;
        let ple_heads = (ngram_size - 1) * heads_per_ngram; // 4
        let ple_row_dim = 32usize;
        let ple_embed_dim = ple_heads * ple_row_dim; // 128
        let ple_ck = 4usize;
        let ple_cd = 3usize;

        let make_vec = |len: usize, seed: usize, scale: f32| -> Vec<f32> {
            (0..len)
                .map(|i| (((i.wrapping_mul(29) + seed.wrapping_mul(13) + 3) % 89) as f32 - 44.0) * scale)
                .collect()
        };
        let mk_mxq = |ic: usize, oc: usize, seed: u8| {
            let (w, p) = make_weg_prm(ic, oc, seed);
            build_synthetic_i8_mxq(ic, oc, &w, &p, &[1.0 / 127.0])
        };

        let mut entries = vec![SynthEntry::tensor(
            "embed_tokens",
            vec![vocab as u64, h as u64],
            &make_vec(vocab * h, 1, 0.02),
        )];

        let push_hc = |entries: &mut Vec<SynthEntry>, prefix: &str, seed: usize, with_inj: bool| {
            entries.push(SynthEntry::tensor(
                format!("{prefix}_norm"),
                vec![hc_h as u64],
                &vec![1.0f32; hc_h],
            ));
            entries.push(SynthEntry::tensor(
                format!("{prefix}_w_down"),
                vec![lr as u64, hc_h as u64],
                &make_vec(lr * hc_h, seed, 0.01),
            ));
            entries.push(SynthEntry::tensor(
                format!("{prefix}_w_up"),
                vec![hc_h as u64, lr as u64],
                &make_vec(hc_h * lr, seed + 1, 0.02),
            ));
            if with_inj {
                entries.push(SynthEntry::tensor(
                    format!("{prefix}_block_inject"),
                    vec![hc as u64, hc_h as u64],
                    &make_vec(hc * hc_h, seed + 2, 0.005),
                ));
            }
        };

        for l in 0..4usize {
            let lp = format!("layer_{l:02}");

            // Layer 1 Host PLE
            if l == 1 {
                let p = format!("{lp}_ple");
                let ple_meta = Qwen4PleMeta {
                    layer_multipliers: vec![1_000_003, 1_000_033, 1_000_037],
                    ngram_heads_vocab_sizes: vec![31, 37, 41, 43],
                    ngram_heads_offsets: vec![0, 31, 68, 109],
                    ngram_size,
                    heads_per_ngram,
                    ple_embed_dim,
                    row_dim: ple_row_dim,
                    conv_kernel_size: ple_ck,
                    conv_dilation: ple_cd,
                    total_rows: 152,
                    embedded_table: embed_ple_table,
                };
                entries.push(SynthEntry::config_json(
                    format!("{p}_meta.json"),
                    &serde_json::to_value(&ple_meta).unwrap(),
                ));
                if embed_ple_table {
                    entries.push(SynthEntry::raw_bytes(
                        format!("{p}_ngram_int2"),
                        ple_sidecar.to_vec(),
                    ));
                }
                entries.push(SynthEntry::tensor(
                    format!("{p}_key_proj"),
                    vec![hc_h as u64, ple_embed_dim as u64],
                    &make_vec(hc_h * ple_embed_dim, 200, 0.01),
                ));
                entries.push(SynthEntry::tensor(
                    format!("{p}_value_proj"),
                    vec![h as u64, ple_embed_dim as u64],
                    &make_vec(h * ple_embed_dim, 201, 0.015),
                ));
                entries.push(SynthEntry::tensor(
                    format!("{p}_norm_key"),
                    vec![hc_h as u64],
                    &vec![1.0f32; hc_h],
                ));
                entries.push(SynthEntry::tensor(
                    format!("{p}_norm_query"),
                    vec![hc_h as u64],
                    &vec![1.0f32; hc_h],
                ));
                entries.push(SynthEntry::tensor(
                    format!("{p}_norm_conv"),
                    vec![hc_h as u64],
                    &vec![1.0f32; hc_h],
                ));
                entries.push(SynthEntry::tensor(
                    format!("{p}_conv1d"),
                    vec![hc_h as u64, ple_ck as u64],
                    &make_vec(hc_h * ple_ck, 205, 0.05),
                ));
            }

            push_hc(&mut entries, &format!("{lp}_attn_hc"), 10 + l * 10, true);
            if l < 3 {
                entries.push(SynthEntry::mxq(
                    format!("{lp}_gdn_in_proj.mxq"),
                    mk_mxq(h, gdn_in_dim, (10 + l) as u8),
                ));
                entries.push(SynthEntry::tensor(
                    format!("{lp}_gdn_in_proj_a"),
                    vec![hv as u64, h as u64],
                    &make_vec(hv * h, 30 + l, 0.02),
                ));
                entries.push(SynthEntry::tensor(
                    format!("{lp}_gdn_in_proj_b"),
                    vec![hv as u64, h as u64],
                    &make_vec(hv * h, 40 + l, 0.02),
                ));
                entries.push(SynthEntry::tensor(
                    format!("{lp}_gdn_conv1d"),
                    vec![gdn_conv_dim as u64, gdn_ck as u64],
                    &make_vec(gdn_conv_dim * gdn_ck, 50 + l, 0.03),
                ));
                entries.push(SynthEntry::tensor(
                    format!("{lp}_gdn_a_log"),
                    vec![hv as u64],
                    &vec![-1.2f32; hv],
                ));
                entries.push(SynthEntry::tensor(
                    format!("{lp}_gdn_dt_bias"),
                    vec![hv as u64],
                    &vec![-0.4f32; hv],
                ));
                entries.push(SynthEntry::tensor(
                    format!("{lp}_gdn_norm"),
                    vec![dv as u64],
                    &vec![1.0f32; dv],
                ));
                entries.push(SynthEntry::mxq(
                    format!("{lp}_gdn_out_proj.mxq"),
                    mk_mxq(gdn_val_dim, h, (20 + l) as u8),
                ));
            } else {
                entries.push(SynthEntry::mxq(
                    format!("{lp}_qkv_proj.mxq"),
                    mk_mxq(h, qkv_dim, 33),
                ));
                entries.push(SynthEntry::tensor(
                    format!("{lp}_q_norm"),
                    vec![head_dim as u64],
                    &vec![1.0f32; head_dim],
                ));
                entries.push(SynthEntry::tensor(
                    format!("{lp}_k_norm"),
                    vec![head_dim as u64],
                    &vec![1.0f32; head_dim],
                ));
                entries.push(SynthEntry::mxq(
                    format!("{lp}_o_proj.mxq"),
                    mk_mxq(q_dim, h, 34),
                ));
            }

            push_hc(&mut entries, &format!("{lp}_mlp_hc"), 100 + l * 10, true);

            // Heterogeneous 2-group SwiGLU MoE (`g0 = [0, 2]`, `g1 = [1, 3]`) + gated shared expert.
            let mut g0_gu_weg = Vec::new();
            let mut g0_gu_prm = Vec::new();
            let mut g1_gu_weg = Vec::new();
            let mut g1_gu_prm = Vec::new();
            for &e in &[0usize, 2usize] {
                let (w, p) = make_weg_prm(h, 2 * moe_inter, (60 + l * 8 + e) as u8);
                g0_gu_weg.extend_from_slice(&w);
                g0_gu_prm.extend_from_slice(&p);
            }
            for &e in &[1usize, 3usize] {
                let (w, p) = make_weg_prm(h, 2 * moe_inter, (60 + l * 8 + e) as u8);
                g1_gu_weg.extend_from_slice(&w);
                g1_gu_prm.extend_from_slice(&p);
            }
            let (gu_w0, gu_p0) = make_weg_prm(h, 2 * moe_inter, (60 + l * 8) as u8);
            let gu_tmpl0 =
                build_synthetic_i8_mxq(h, 2 * moe_inter, &gu_w0, &gu_p0, &[1.0 / 127.0]);
            let (gu_w1, gu_p1) = make_weg_prm(h, 2 * moe_inter, (61 + l * 8) as u8);
            let gu_tmpl1 =
                build_synthetic_i8_mxq(h, 2 * moe_inter, &gu_w1, &gu_p1, &[1.0 / 127.0]);

            let mut dn_weg = Vec::new();
            let mut dn_prm = Vec::new();
            for e in 0..n_experts {
                let (w, p) = make_weg_prm(moe_inter, h, (110 + l * 8 + e) as u8);
                dn_weg.extend_from_slice(&w);
                dn_prm.extend_from_slice(&p);
            }
            let (dn_w0, dn_p0) = make_weg_prm(moe_inter, h, (110 + l * 8) as u8);
            let dn_tmpl = build_synthetic_i8_mxq(moe_inter, h, &dn_w0, &dn_p0, &[1.0 / 127.0]);

            let moe_meta = MoeLayerMeta {
                version: 1,
                num_experts: n_experts,
                top_k,
                moe_intermediate_size: moe_inter,
                shared_intermediate_size: shared_inter,
                routed_scaling_factor: 1.0,
                norm_topk_prob: true,
                scoring: RouterScoring::SoftmaxTopK,
                activation: MoeActivation::swiglu(),
                up_bank: MoeBankMeta {
                    k: h,
                    n: 2 * moe_inter,
                    groups: vec![
                        MoeGroupMeta {
                            bits: 4,
                            template_mxq: format!("{lp}_moe_gate_up_g0_tmpl.mxq"),
                            expert_ids: vec![0, 2],
                            weg_entries: [
                                Some(format!("{lp}_moe_gate_up_g0_weg_b0")),
                                None,
                                None,
                                None,
                            ],
                            weg_per_expert_bytes: [gu_w0.len(), 0, 0, 0],
                            prm_entry: format!("{lp}_moe_gate_up_g0_prm"),
                            prm_per_expert_bytes: gu_p0.len(),
                            out_scales_entry: format!("{lp}_moe_gate_up_g0_out_scales"),
                            out_scales_per_expert: 1,
                            max_w_l2_entry: format!("{lp}_moe_gate_up_g0_max_w_l2"),
                        },
                        MoeGroupMeta {
                            bits: 2,
                            template_mxq: format!("{lp}_moe_gate_up_g1_tmpl.mxq"),
                            expert_ids: vec![1, 3],
                            weg_entries: [
                                Some(format!("{lp}_moe_gate_up_g1_weg_b0")),
                                None,
                                None,
                                None,
                            ],
                            weg_per_expert_bytes: [gu_w1.len(), 0, 0, 0],
                            prm_entry: format!("{lp}_moe_gate_up_g1_prm"),
                            prm_per_expert_bytes: gu_p1.len(),
                            out_scales_entry: format!("{lp}_moe_gate_up_g1_out_scales"),
                            out_scales_per_expert: 1,
                            max_w_l2_entry: format!("{lp}_moe_gate_up_g1_max_w_l2"),
                        },
                    ],
                },
                down_bank: MoeBankMeta {
                    k: moe_inter,
                    n: h,
                    groups: vec![MoeGroupMeta {
                        bits: 4,
                        template_mxq: format!("{lp}_moe_down_g0_tmpl.mxq"),
                        expert_ids: vec![0, 1, 2, 3],
                        weg_entries: [
                            Some(format!("{lp}_moe_down_g0_weg_b0")),
                            None,
                            None,
                            None,
                        ],
                        weg_per_expert_bytes: [dn_w0.len(), 0, 0, 0],
                        prm_entry: format!("{lp}_moe_down_g0_prm"),
                        prm_per_expert_bytes: dn_p0.len(),
                        out_scales_entry: format!("{lp}_moe_down_g0_out_scales"),
                        out_scales_per_expert: 1,
                        max_w_l2_entry: format!("{lp}_moe_down_g0_max_w_l2"),
                    }],
                },
            };

            entries.push(SynthEntry::config_json(
                format!("{lp}_moe_meta.json"),
                &serde_json::to_value(&moe_meta).unwrap(),
            ));
            entries.push(SynthEntry::tensor(
                format!("{lp}_moe_router_w"),
                vec![n_experts as u64, h as u64],
                &make_vec(n_experts * h, 150 + l, 0.03),
            ));
            entries.push(SynthEntry::tensor(
                format!("{lp}_shared_expert_gate"),
                vec![h as u64],
                &make_vec(h, 160 + l, 0.02),
            ));
            entries.push(SynthEntry::mxq(
                format!("{lp}_shared_gate_up_proj.mxq"),
                mk_mxq(h, 2 * shared_inter, (170 + l) as u8),
            ));
            entries.push(SynthEntry::mxq(
                format!("{lp}_shared_down_proj.mxq"),
                mk_mxq(shared_inter, h, (180 + l) as u8),
            ));
            entries.push(SynthEntry::mxq(
                format!("{lp}_moe_gate_up_g0_tmpl.mxq"),
                gu_tmpl0,
            ));
            entries.push(SynthEntry::raw_bytes(
                format!("{lp}_moe_gate_up_g0_weg_b0"),
                g0_gu_weg,
            ));
            entries.push(SynthEntry::raw_bytes(
                format!("{lp}_moe_gate_up_g0_prm"),
                g0_gu_prm,
            ));
            entries.push(SynthEntry::tensor(
                format!("{lp}_moe_gate_up_g0_out_scales"),
                vec![2],
                &[1.0 / 127.0; 2],
            ));
            entries.push(SynthEntry::tensor(
                format!("{lp}_moe_gate_up_g0_max_w_l2"),
                vec![2],
                &[8.0; 2],
            ));
            entries.push(SynthEntry::mxq(
                format!("{lp}_moe_gate_up_g1_tmpl.mxq"),
                gu_tmpl1,
            ));
            entries.push(SynthEntry::raw_bytes(
                format!("{lp}_moe_gate_up_g1_weg_b0"),
                g1_gu_weg,
            ));
            entries.push(SynthEntry::raw_bytes(
                format!("{lp}_moe_gate_up_g1_prm"),
                g1_gu_prm,
            ));
            entries.push(SynthEntry::tensor(
                format!("{lp}_moe_gate_up_g1_out_scales"),
                vec![2],
                &[1.0 / 127.0; 2],
            ));
            entries.push(SynthEntry::tensor(
                format!("{lp}_moe_gate_up_g1_max_w_l2"),
                vec![2],
                &[8.0; 2],
            ));
            entries.push(SynthEntry::mxq(
                format!("{lp}_moe_down_g0_tmpl.mxq"),
                dn_tmpl,
            ));
            entries.push(SynthEntry::raw_bytes(
                format!("{lp}_moe_down_g0_weg_b0"),
                dn_weg,
            ));
            entries.push(SynthEntry::raw_bytes(
                format!("{lp}_moe_down_g0_prm"),
                dn_prm,
            ));
            entries.push(SynthEntry::tensor(
                format!("{lp}_moe_down_g0_out_scales"),
                vec![n_experts as u64],
                &vec![1.0 / 127.0; n_experts],
            ));
            entries.push(SynthEntry::tensor(
                format!("{lp}_moe_down_g0_max_w_l2"),
                vec![n_experts as u64],
                &vec![8.0; n_experts],
            ));
        }

        push_hc(&mut entries, "final_hc_mixer", 250, false);
        entries.push(SynthEntry::mxq("lm_head.mxq", mk_mxq(h, vocab, 251)));

        let cfg = json!({
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "text_config": {
                "model_type": "qwen4_moe_text",
                "hidden_size": h,
                "num_hidden_layers": 4,
                "vocab_size": vocab,
                "rms_norm_eps": 1e-6,
                "hc_count": hc,
                "hc_lowrank": lr,
                "layer_types": [
                    "linear_attention",
                    "linear_attention",
                    "linear_attention",
                    "full_attention"
                ],
                "linear_num_key_heads": hk,
                "linear_num_value_heads": hv,
                "linear_key_head_dim": dk,
                "linear_value_head_dim": dv,
                "linear_conv_kernel_dim": gdn_ck,
                "output_gate_type": "sigmoid",
                "num_attention_heads": n_heads,
                "num_key_value_heads": n_kv,
                "head_dim": head_dim,
                "attn_output_gate": true,
                "partial_rotary_factor": 0.25,
                "rope_parameters": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 10000000
                },
                "num_experts": n_experts,
                "num_experts_per_tok": top_k,
                "moe_intermediate_size": moe_inter,
                "shared_expert_intermediate_size": shared_inter,
                "norm_topk_prob": true,
                "ple_layer_ids": [2],
                "ple_embed_dim": ple_embed_dim,
                "ple_conv_kernel_size": ple_ck,
                "ple_conv_dilation": ple_cd,
                "ngram_size": ngram_size,
                "heads_per_ngram": heads_per_ngram,
                "bos_token_id": 1,
                "eos_token_id": [2]
            }
        });
        (cfg, entries)
    }

    #[test]
    fn qwen4_moe_pack_runs_cpu_sim_and_mock_mhc_ple_gdn_and_heterogeneous_moe() {
        let vocab = 64usize;
        let ple_sidecar = make_ple_int2_sidecar(152, 32);
        let (cfg_emb, entries_emb) = build_synthetic_qwen4_entries(true, &ple_sidecar);
        let pack_emb = write_synthetic_pack(ArchFamily::Qwen4MoE, cfg_emb, 0, &entries_emb);

        // 11-token prompt exercises the entire 9-slot PLE dilated conv1d ring (k=4, d=3),
        // GDN sigmoid recurrence, FullAttn partial RoPE + gate, 4-stream mHC, gated shared expert,
        // and heterogeneous 2-group (W4+W2) MoE dispatch.
        let prompt = [3u32, 7, 13, 21, 5, 9, 17, 11, 25, 4, 19];

        // 1. Direct Qwen4MoEPackRunner on CpuSim (embedded PLE).
        let mut direct = Qwen4MoEPackRunner::load(
            &pack_emb.0,
            PackLlmOptions {
                backend: PackBackend::CpuSim,
                max_seq_len: 32,
                ..PackLlmOptions::default()
            },
        )
        .unwrap();
        assert!(direct.config().uses_sigmoid_gdn_gate());
        assert!(direct.layers[0].moe.has_shared_gate());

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

        // Verify recurrent state (GDN + PLE conv ring) evolves across identical repeated tokens.
        let repeat_logits = direct.eval_prompt(&[5, 5]).unwrap();
        let max_diff = repeat_logits[..vocab]
            .iter()
            .zip(repeat_logits[vocab..].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff > 1e-6,
            "Qwen4-MoE GDN + PLE state must evolve across repeated tokens, max_diff={max_diff}"
        );

        // 2. External mmap `--ple-file` sidecar via unified PackLlmRunner must match embedded PLE
        //    bit-for-bit across all 11 prompt tokens!
        let (cfg_ext, entries_ext) = build_synthetic_qwen4_entries(false, &ple_sidecar);
        let pack_ext = write_synthetic_pack(ArchFamily::Qwen4MoE, cfg_ext, 0, &entries_ext);
        let ple_path = std::env::temp_dir().join(format!(
            "aries_qwen4_ple_test_{}.bin",
            std::process::id()
        ));
        std::fs::write(&ple_path, &ple_sidecar).unwrap();
        let _ple_guard = TempFileGuard(ple_path.clone());

        let mut ext_runner = PackLlmRunner::load(
            &pack_ext.0,
            PackLlmOptions {
                backend: PackBackend::CpuSim,
                max_seq_len: 32,
                ple_file: Some(ple_path.clone()),
                ..PackLlmOptions::default()
            },
        )
        .unwrap();
        assert_eq!(ext_runner.arch_family(), ArchFamily::Qwen4MoE);
        let ext_logits = ext_runner.eval_prompt_logits(&prompt).unwrap();
        assert_eq!(ext_logits.len(), step_all.len());
        for (&a, &b) in ext_logits.iter().zip(step_all.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        let rep = ext_runner.generate_ids(&prompt, 3, false).unwrap();
        assert_eq!(rep.generated_tokens, 3);

        // 3. Unified PackLlmRunner on Mock (4-bank DDR allocation + heterogeneous expert-offset dispatch).
        let mut mock_runner = PackLlmRunner::load(
            &pack_emb.0,
            PackLlmOptions {
                backend: PackBackend::Mock,
                num_banks: 4,
                max_seq_len: 32,
                ..PackLlmOptions::default()
            },
        )
        .unwrap();
        assert!(mock_runner.ddr_allocated_bytes() > 0);
        let (last_logits, _, _) = mock_runner.eval_last_logits(&prompt).unwrap();
        assert_eq!(last_logits.len(), vocab);
        mock_runner.shutdown().unwrap();
    }
}
