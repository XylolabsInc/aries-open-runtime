// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! `.mxqpack` multi-core runner for `Nemotron-Labs-Cascade-3-30B-A3B` (`ArchFamily::NemotronH`)
//! on Mobilint ARIES (MLA100) across `Device`, `Mock`, and `CpuSim` backends.
//!
//! Architecture summary (`nvidia/Nemotron-Labs-Cascade-3-30B-A3B` / `NemotronHForCausalLM`):
//! - Hybrid layer schedule driven by `hybrid_override_pattern` (52 layers on Cascade-3:
//!   23 Mamba-2 `'M'`, 6 NoPE Attention `'*'`, 23 `ReLU^2` MoE `'E'`; also supports dense
//!   `ReLU^2` MLP `'-'` blocks used in 4B/other Nemotron-H checkpoints).
//! - Pre-norm only (`x = x + mixer(rms_norm(x, norm.weight, eps))`, plain one-centered RMSNorm
//!   with `layer_norm_epsilon = 1e-5`, no post-norm).
//! - Block `'M'` (Mamba-2): NPU `in_proj` (`[z | x | B | C | dt]`) -> host FP32 causal depthwise
//!   conv1d + SiLU + selective SSM recurrence (`dt = clamp(softplus(dt_raw + dt_bias), dt_min,
//!   dt_max)` using `time_step_limit`, which defaults to `(0.0, +inf)`) + gated group RMSNorm
//!   (`norm_before_gate = false`: `y * silu(z)` then
//!   group-wise RMSNorm across `n_groups` groups) -> NPU `out_proj`.
//! - Block `'*'` (Attention): NoPE GQA (no RoPE, no `q_norm`/`k_norm`, softmax scale
//!   `1 / sqrt(head_dim)`, standard causal KV cache).
//! - Block `'E'` (MoE `ReLU^2`): reuses [`crate::moe_dispatch::MoeLayerDispatch`] directly
//!   (`RouterScoring::SigmoidWithBiasTopK`, `MoeActivation::Relu2`, optional `ReLU^2` shared
//!   expert, 4-bank DDR expert-offset dispatch).

use std::collections::BTreeSet;
use std::ops::ControlFlow;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use aries_ioctl::{AriesDevice, CoreSelection, LockCoreMode};
use aries_rt::{AriesRuntime, SimpleTokenizer};
use serde_json::Value;

use crate::archive::{
    BundleEntryMeta, EntryKind, FEATURE_A16_S8S8_V1, FEATURE_W6_PLANES_V1, HostTensorDtype,
    MxqPackArchive,
};
use crate::error::{ExtRuntimeError, Result};
use crate::moe_dispatch::{MoeDims, MoeLayerDispatch, MoeLayerPlan, MoeScratch, unused_entry};
use crate::pack_chat::{ChatTemplate, PackChatTemplate, extend_generation_eos};
use crate::pack_llm::{
    BankAllocator, DispatchPhase, DispatchReport, DispatchTraceFile, FlatKvCache, HostTable,
    PackBackend, PackGenReport, PackLlmOptions, ShardedProj, SharedIoArena, TokenSink,
    apply_prep_inplace_timed, check_lm_head_bank_spans, check_pack_relocs, checked_arena_bytes,
    checked_dimension, extract_pack_compiler_info, fwht_blocks_inplace, has_proj_entry,
    load_sharded_proj, open_mock_device, pack_batched_arena_requirements, parse_hadamard_max_block,
    prompt_logits_buffer, read_host_f32, read_host_table, rms_norm_into, run_sharded_argmax,
    run_sharded_proj_timed, run_with_dispatch_trace, runtime_build_info, top5_logits,
    validate_length, validate_proj_entry, zeroed_f32,
};
use crate::portable_math::portable_exp_f32;
use crate::schema::{ArchFamily, XyloArch};

pub(crate) mod timing;
pub use timing::{NemotronHPhaseReport, NemotronHPhaseTimings};
use timing::{Phase, PhaseTimer};

mod mamba;
use mamba::{MambaHost, SsmInput};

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

/// Block type for each layer in `hybrid_override_pattern`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NemotronHBlockKind {
    /// `'M'`: Mamba-2 selective state-space block.
    Mamba,
    /// `'*'`: NoPE grouped-query attention block.
    Attention,
    /// `'E'`: `ReLU^2` MoE block with optional shared expert.
    Moe,
    /// `'-'`: Dense `ReLU^2` MLP block.
    Mlp,
}

fn parse_hybrid_pattern(pattern: &str) -> Result<Vec<NemotronHBlockKind>> {
    let mut kinds = Vec::with_capacity(pattern.len());
    for ch in pattern.chars() {
        let kind = match ch {
            'M' => NemotronHBlockKind::Mamba,
            '*' => NemotronHBlockKind::Attention,
            'E' => NemotronHBlockKind::Moe,
            '-' => NemotronHBlockKind::Mlp,
            other => {
                return Err(ExtRuntimeError::Validation(format!(
                    "unsupported Nemotron-H hybrid_override_pattern char {other:?}"
                )));
            }
        };
        kinds.push(kind);
    }
    Ok(kinds)
}

/// Parsed configuration for a `NemotronHForCausalLM` `.mxqpack` bundle.
#[derive(Debug, Clone)]
pub struct NemotronHPackConfig {
    pub model_name: String,
    pub hybrid_override_pattern: String,
    pub block_types: Vec<NemotronHBlockKind>,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    pub layer_norm_epsilon: f32,
    // Attention (NoPE)
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub q_dim: usize,
    pub kv_dim: usize,
    pub qkv_proj_dim: usize,
    // Mamba-2
    pub mamba_num_heads: usize,
    pub mamba_head_dim: usize,
    pub n_groups: usize,
    pub ssm_state_size: usize,
    pub conv_kernel: usize,
    pub use_conv_bias: bool,
    pub d_inner: usize,
    pub conv_dim: usize,
    pub mamba_in_proj_dim: usize,
    pub time_step_min: f32,
    pub time_step_limit: Option<(f32, Option<f32>)>,
    // MoE
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub n_shared_experts: usize,
    pub moe_shared_expert_intermediate_size: usize,
    pub routed_scaling_factor: f32,
    pub norm_topk_prob: bool,
    // Tokens
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
}

/// Arena sizing helper for `pack-probe --m1-stages` and `NemotronHPackRunner::load`.
pub(crate) fn nemotron_h_arena_requirements(
    reader: &MxqPackArchive,
    arch: &XyloArch,
) -> Result<(usize, usize)> {
    NemotronHPackConfig::from_pack(reader, arch, None)?.arena_requirements(reader)
}

impl NemotronHPackConfig {
    /// Effective `dt` floor from `time_step_limit`. NVIDIA defaults to zero.
    #[inline]
    pub fn effective_dt_min(&self) -> f32 {
        self.time_step_limit.map_or(0.0, |(lo, _)| lo)
    }

    /// Effective `dt` ceiling: `time_step_limit[1]` when finite, else `None`.
    #[inline]
    pub fn effective_dt_max(&self) -> Option<f32> {
        self.time_step_limit
            .and_then(|(_, hi)| hi.filter(|v| v.is_finite()))
    }

    /// Total shared expert intermediate width (`0` when disabled).
    #[inline]
    pub fn shared_intermediate_size(&self) -> usize {
        if self.n_shared_experts == 0 {
            0
        } else if self.moe_shared_expert_intermediate_size > 0 {
            self.moe_shared_expert_intermediate_size
        } else {
            self.moe_intermediate_size
                .saturating_mul(self.n_shared_experts)
        }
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
        let shared_inter = self.shared_intermediate_size();
        let has_mamba = self.block_types.contains(&NemotronHBlockKind::Mamba);
        let has_attn = self.block_types.contains(&NemotronHBlockKind::Attention);
        let has_moe = self.block_types.contains(&NemotronHBlockKind::Moe);
        let has_mlp = self.block_types.contains(&NemotronHBlockKind::Mlp);

        let mut max_in_elems = self.hidden_size;
        let mut max_out_elems = self.vocab_size.max(self.hidden_size);
        if has_mamba {
            max_in_elems = max_in_elems.max(self.d_inner);
            max_out_elems = max_out_elems.max(self.mamba_in_proj_dim);
        }
        if has_attn {
            max_in_elems = max_in_elems.max(self.q_dim);
            max_out_elems = max_out_elems.max(self.qkv_proj_dim);
        }
        if has_moe {
            max_in_elems = max_in_elems
                .max(self.moe_intermediate_size)
                .max(shared_inter);
            max_out_elems = max_out_elems
                .max(self.moe_intermediate_size)
                .max(shared_inter);
        }
        if has_mlp {
            max_in_elems = max_in_elems.max(self.intermediate_size);
            max_out_elems = max_out_elems.max(self.intermediate_size);
        }

        let base_max_in =
            checked_arena_bytes(max_in_elems, a16_scale * w6_scale, "Nemotron-H input arena")?;
        let base_max_out =
            checked_arena_bytes(max_out_elems, a16_scale, "Nemotron-H output arena")?;
        pack_batched_arena_requirements(reader, base_max_in, base_max_out)
    }

    fn plan_layer(
        &self,
        entries: &mut PackEntries<'_>,
        layer: usize,
        kind: NemotronHBlockKind,
        moe_dims: MoeDims,
        (max_in, max_out): (usize, usize),
    ) -> Result<LayerPlan> {
        let name = |role| format!("layer_{layer:02}_{role}");
        let h = self.hidden_size;
        let norm = entries.read_tensor(&name("norm"), &[h])?;
        let mixer = match kind {
            NemotronHBlockKind::Mamba => {
                entries.projection(&name("mamba_in_proj"), h, self.mamba_in_proj_dim)?;
                entries.projection(&name("mamba_out_proj"), self.d_inner, h)?;
                let conv_b_name = name("mamba_conv_b");
                let conv_b = entries.read_optional_tensor(&conv_b_name, &[self.conv_dim])?;
                if conv_b.is_some() != self.use_conv_bias {
                    return Err(ExtRuntimeError::Validation(format!(
                        "{conv_b_name}: presence must match use_conv_bias={}",
                        self.use_conv_bias
                    )));
                }
                let a_log = entries.read_tensor(&name("mamba_a_log"), &[self.mamba_num_heads])?;
                MixerPlan::Mamba {
                    conv_w: entries
                        .read_tensor(&name("mamba_conv_w"), &[self.conv_dim, self.conv_kernel])?,
                    conv_b,
                    a_neg: a_log.into_iter().map(|v| -portable_exp_f32(v)).collect(),
                    d: entries.read_tensor(&name("mamba_d"), &[self.mamba_num_heads])?,
                    dt_bias: entries
                        .read_tensor(&name("mamba_dt_bias"), &[self.mamba_num_heads])?,
                    norm_w: entries.read_tensor(&name("mamba_norm"), &[self.d_inner])?,
                    out_smooth_inv: entries
                        .read_optional_tensor(&name("mamba_out_in_smooth_inv"), &[self.d_inner])?,
                }
            }
            NemotronHBlockKind::Attention => {
                let qkv = name("qkv_proj");
                let fused_qkv = has_proj_entry(entries.reader, &qkv);
                if fused_qkv {
                    entries.projection(&qkv, h, self.qkv_proj_dim)?;
                } else {
                    entries.projection(&name("q_proj"), h, self.q_dim)?;
                    entries.projection(&name("k_proj"), h, self.kv_dim)?;
                    entries.projection(&name("v_proj"), h, self.kv_dim)?;
                }
                entries.projection(&name("o_proj"), self.q_dim, h)?;
                MixerPlan::Attention {
                    fused_qkv,
                    o_smooth_inv: entries
                        .read_optional_tensor(&name("o_in_smooth_inv"), &[self.q_dim])?,
                }
            }
            NemotronHBlockKind::Moe => {
                let plan =
                    MoeLayerPlan::read_relu2(entries.reader, layer, moe_dims, &mut entries.used)?;
                if plan.routing() != (self.routed_scaling_factor, self.norm_topk_prob) {
                    return Err(ExtRuntimeError::Validation(format!(
                        "layer {layer}: expert routing does not match the Nemotron-H config"
                    )));
                }
                let (plan_in, plan_out) = plan.max_io_bytes();
                if plan_in > max_in || plan_out > max_out {
                    return Err(ExtRuntimeError::Validation(format!(
                        "layer {layer}: expert transfers of {plan_in} and {plan_out} B exceed the I/O buffers ({max_in} and {max_out} B)"
                    )));
                }
                MixerPlan::Moe(Box::new(plan))
            }
            NemotronHBlockKind::Mlp => {
                let inter = self.intermediate_size;
                entries.projection(&name("mlp_up_proj"), h, inter)?;
                entries.projection(&name("mlp_down_proj"), inter, h)?;
                MixerPlan::Mlp {
                    down_smooth_inv: entries
                        .read_optional_tensor(&name("mlp_down_in_smooth_inv"), &[inter])?,
                }
            }
        };
        Ok(LayerPlan { norm, mixer })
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
        let vocab_size = get_usize("vocab_size", arch.vocab_size)?;
        let intermediate_size = config_usize(v, "intermediate_size")?
            .or_else(|| arch.intermediate_size.map(|x| x as usize))
            .unwrap_or(hidden_size * 4);

        let hybrid_override_pattern = v
            .get("hybrid_override_pattern")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                ExtRuntimeError::Validation(
                    "Nemotron-H config.json missing 'hybrid_override_pattern'".into(),
                )
            })?
            .to_string();
        let mut block_types = parse_hybrid_pattern(&hybrid_override_pattern)?;

        let cfg_layers = config_usize(v, "num_hidden_layers")?.unwrap_or(block_types.len());
        let arch_layers = arch.num_hidden_layers.map(|x| x as usize);
        let num_hidden_layers = match arch_layers {
            Some(al) if al > 0 && al <= cfg_layers => al,
            _ => cfg_layers,
        };
        if num_hidden_layers == 0 || num_hidden_layers > block_types.len() {
            return Err(ExtRuntimeError::Validation(format!(
                "Nemotron-H num_hidden_layers ({num_hidden_layers}) incompatible with hybrid_override_pattern length ({})",
                block_types.len()
            )));
        }
        block_types.truncate(num_hidden_layers);

        let layer_norm_epsilon = config_f64(v, "layer_norm_epsilon")?
            .or(config_f64(v, "rms_norm_eps")?)
            .or(config_f64(v, "norm_eps")?)
            .or(arch.rms_norm_eps)
            .unwrap_or(1e-5) as f32;

        // Attention (NoPE)
        let num_attention_heads = config_usize(v, "num_attention_heads")?
            .or_else(|| arch.num_attention_heads.map(|x| x as usize))
            .unwrap_or(32);
        let num_key_value_heads = config_usize(v, "num_key_value_heads")?
            .or_else(|| arch.num_key_value_heads.map(|x| x as usize))
            .unwrap_or(num_attention_heads);
        let head_dim = config_usize(v, "head_dim")?
            .or_else(|| arch.head_dim.map(|x| x as usize))
            .unwrap_or_else(|| hidden_size.checked_div(num_attention_heads).unwrap_or(0));

        // Mamba-2
        let mamba_num_heads = config_usize(v, "mamba_num_heads")?.unwrap_or(64);
        let mamba_head_dim = config_usize(v, "mamba_head_dim")?.unwrap_or(64);
        let n_groups = config_usize(v, "n_groups")?.unwrap_or(8);
        let ssm_state_size = config_usize(v, "ssm_state_size")?.unwrap_or(128);
        let conv_kernel = config_usize(v, "conv_kernel")?.unwrap_or(4);
        let use_conv_bias = v
            .get("use_conv_bias")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let time_step_min = config_f64(v, "time_step_min")?.unwrap_or(0.001) as f32;
        let time_step_limit = match v.get("time_step_limit") {
            Some(Value::Array(arr)) if arr.len() >= 2 => {
                let lo = arr[0].as_f64().unwrap_or(0.0) as f32;
                let hi = arr[1]
                    .as_f64()
                    .and_then(|x| if x.is_finite() { Some(x as f32) } else { None });
                Some((lo, hi))
            }
            _ => None,
        };

        // MoE
        let n_routed_experts = config_usize(v, "n_routed_experts")?
            .or(config_usize(v, "num_experts")?)
            .or_else(|| arch.num_experts.map(|x| x as usize))
            .unwrap_or(128);
        let num_experts_per_tok = config_usize(v, "num_experts_per_tok")?
            .or_else(|| arch.num_experts_per_tok.map(|x| x as usize))
            .unwrap_or(6);
        let moe_intermediate_size = config_usize(v, "moe_intermediate_size")?.unwrap_or(1856);
        let n_shared_experts = config_usize(v, "n_shared_experts")?.unwrap_or(1);
        let moe_shared_expert_intermediate_size =
            config_usize(v, "moe_shared_expert_intermediate_size")?
                .unwrap_or(moe_intermediate_size.saturating_mul(n_shared_experts));
        let routed_scaling_factor = config_f64(v, "routed_scaling_factor")?.unwrap_or(2.5) as f32;
        let norm_topk_prob = v
            .get("norm_topk_prob")
            .and_then(Value::as_bool)
            .unwrap_or(true);

        if hidden_size == 0 || vocab_size == 0 {
            return Err(ExtRuntimeError::Validation(
                "Nemotron-H hidden_size and vocab_size must be positive".into(),
            ));
        }

        let has_mamba = block_types.contains(&NemotronHBlockKind::Mamba);
        let has_attn = block_types.contains(&NemotronHBlockKind::Attention);
        let has_moe = block_types.contains(&NemotronHBlockKind::Moe);
        let has_mlp = block_types.contains(&NemotronHBlockKind::Mlp);

        if has_mamba {
            for (name, dim) in [
                ("mamba_num_heads", mamba_num_heads),
                ("mamba_head_dim", mamba_head_dim),
                ("n_groups", n_groups),
                ("ssm_state_size", ssm_state_size),
                ("conv_kernel", conv_kernel),
            ] {
                if dim == 0 {
                    return Err(ExtRuntimeError::Validation(format!(
                        "Nemotron-H {name} must be positive"
                    )));
                }
            }
            if !mamba_num_heads.is_multiple_of(n_groups) {
                return Err(ExtRuntimeError::Validation(
                    "Nemotron-H mamba_num_heads must be divisible by n_groups".into(),
                ));
            }
        }
        if has_attn {
            for (name, dim) in [
                ("num_attention_heads", num_attention_heads),
                ("num_key_value_heads", num_key_value_heads),
                ("head_dim", head_dim),
            ] {
                if dim == 0 {
                    return Err(ExtRuntimeError::Validation(format!(
                        "Nemotron-H {name} must be positive"
                    )));
                }
            }
            if !num_attention_heads.is_multiple_of(num_key_value_heads) {
                return Err(ExtRuntimeError::Validation(
                    "Nemotron-H num_attention_heads must be divisible by num_key_value_heads"
                        .into(),
                ));
            }
        }
        if has_moe
            && (n_routed_experts == 0 || num_experts_per_tok == 0 || moe_intermediate_size == 0)
        {
            return Err(ExtRuntimeError::Validation(
                "Nemotron-H MoE dimensions must be positive".into(),
            ));
        }
        if has_mlp && intermediate_size == 0 {
            return Err(ExtRuntimeError::Validation(
                "Nemotron-H intermediate_size must be positive".into(),
            ));
        }

        let q_dim = checked_dimension(num_attention_heads.checked_mul(head_dim), "Q dimension")?;
        let kv_dim = checked_dimension(num_key_value_heads.checked_mul(head_dim), "KV dimension")?;
        let qkv_proj_dim = checked_dimension(
            kv_dim.checked_mul(2).and_then(|n| q_dim.checked_add(n)),
            "QKV dimension",
        )?;

        let d_inner = checked_dimension(
            mamba_num_heads.checked_mul(mamba_head_dim),
            "Mamba-2 d_inner",
        )?;
        let ng_ds = checked_dimension(n_groups.checked_mul(ssm_state_size), "Mamba-2 ng*ds")?;
        let conv_dim = checked_dimension(
            ng_ds.checked_mul(2).and_then(|x| d_inner.checked_add(x)),
            "Mamba-2 conv_dim",
        )?;
        let mamba_in_proj_dim = checked_dimension(
            d_inner
                .checked_add(conv_dim)
                .and_then(|x| x.checked_add(mamba_num_heads)),
            "Mamba-2 in_proj_dim",
        )?;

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
        for key in ["eos_token_id", "eos_token_ids"] {
            match v.get(key).or_else(|| top.get(key)) {
                Some(Value::Number(n)) => {
                    if let Some(id) = n.as_u64() {
                        push_eos(id as u32);
                    }
                }
                Some(Value::Array(arr)) => {
                    for item in arr {
                        if let Some(id) = item.as_u64() {
                            push_eos(id as u32);
                        }
                    }
                }
                _ => {}
            }
        }
        for &id in &arch.eos_token_ids {
            push_eos(id);
        }
        // Cascade-3's generation config stops on either marker, including with raw prompt IDs
        // when the pack has no tokenizer.json.
        for (marker, fallback) in [("</s>", 2), ("<|im_end|>", 11)] {
            let id = tokenizer
                .and_then(|tok| tok.token_id(marker))
                .unwrap_or(fallback);
            if (id as usize) < vocab_size {
                push_eos(id);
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
            .unwrap_or_else(|| "Nemotron-H".to_string());

        Ok(Self {
            model_name,
            hybrid_override_pattern,
            block_types,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            vocab_size,
            layer_norm_epsilon,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            q_dim,
            kv_dim,
            qkv_proj_dim,
            mamba_num_heads,
            mamba_head_dim,
            n_groups,
            ssm_state_size,
            conv_kernel,
            use_conv_bias,
            d_inner,
            conv_dim,
            mamba_in_proj_dim,
            time_step_min,
            time_step_limit,
            n_routed_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            n_shared_experts,
            moe_shared_expert_intermediate_size,
            routed_scaling_factor,
            norm_topk_prob,
            bos_token_id,
            eos_token_ids,
        })
    }
}

/// Projection names and host tensors consumed by the load plan.
struct PackEntries<'a> {
    reader: &'a MxqPackArchive,
    used: BTreeSet<&'a str>,
}

impl<'a> PackEntries<'a> {
    fn projection(&mut self, name: &str, k: usize, n: usize) -> Result<()> {
        self.used
            .extend(validate_proj_entry(self.reader, name, k, n)?);
        Ok(())
    }

    fn tensor_meta(&mut self, name: &str, shape: &[usize]) -> Result<&'a BundleEntryMeta> {
        let entry = self
            .reader
            .manifest()
            .find_entry(name)
            .ok_or_else(|| ExtRuntimeError::EntryNotFound(name.to_owned()))?;
        if entry.kind != EntryKind::HostTensor {
            return Err(ExtRuntimeError::Validation(format!(
                "{name}: expected a host tensor, got {:?}",
                entry.kind
            )));
        }
        if !entry
            .shape
            .iter()
            .copied()
            .eq(shape.iter().map(|&d| d as u64))
        {
            return Err(ExtRuntimeError::Validation(format!(
                "{name}: tensor shape {:?}, expected {shape:?}",
                entry.shape
            )));
        }
        self.used.insert(entry.name.as_str());
        Ok(entry)
    }

    fn read_tensor(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        self.tensor_meta(name, shape)?;
        let len = checked_dimension(
            shape
                .iter()
                .try_fold(1usize, |len, dim| len.checked_mul(*dim)),
            name,
        )?;
        let data = read_host_f32(self.reader, name)?;
        validate_length(name, "element", data.len(), len)?;
        Ok(data)
    }

    fn read_optional_tensor(&mut self, name: &str, shape: &[usize]) -> Result<Option<Vec<f32>>> {
        self.reader
            .manifest()
            .find_entry(name)
            .map(|_| self.read_tensor(name, shape))
            .transpose()
    }

    fn reject_unused(&self) -> Result<()> {
        for entry in &self.reader.manifest().entries {
            let auxiliary = matches!(
                (entry.kind, entry.name.as_str()),
                (EntryKind::Tokenizer, "tokenizer.json")
                    | (EntryKind::ChatTemplate, "chat_template.jinja")
                    | (
                        EntryKind::Config,
                        "config.json"
                            | "generation_config.json"
                            | "tokenizer_config.json"
                            | "special_tokens_map.json"
                    )
            );
            if !auxiliary && !self.used.contains(entry.name.as_str()) {
                return Err(unused_entry(&entry.name));
            }
        }
        Ok(())
    }
}

struct LayerPlan {
    norm: Vec<f32>,
    mixer: MixerPlan,
}

enum MixerPlan {
    Mamba {
        conv_w: Vec<f32>,
        conv_b: Option<Vec<f32>>,
        a_neg: Vec<f32>,
        d: Vec<f32>,
        dt_bias: Vec<f32>,
        norm_w: Vec<f32>,
        out_smooth_inv: Option<Vec<f32>>,
    },
    Attention {
        fused_qkv: bool,
        o_smooth_inv: Option<Vec<f32>>,
    },
    Moe(Box<MoeLayerPlan>),
    Mlp {
        down_smooth_inv: Option<Vec<f32>>,
    },
}

enum QkvProj {
    Fused(ShardedProj),
    Separate {
        q: ShardedProj,
        k: ShardedProj,
        v: ShardedProj,
    },
}

struct Mamba2State {
    conv_state: Vec<f32>,
    ssm_state: Vec<f32>,
}

impl Mamba2State {
    fn new(cfg: &NemotronHPackConfig) -> Result<Self> {
        let km1 = cfg.conv_kernel.saturating_sub(1);
        let conv_len = checked_dimension(cfg.conv_dim.checked_mul(km1), "Mamba-2 conv_state")?;
        let ssm_len = checked_dimension(
            cfg.d_inner.checked_mul(cfg.ssm_state_size),
            "Mamba-2 ssm_state",
        )?;
        Ok(Self {
            conv_state: zeroed_f32(conv_len, "Mamba-2 conv_state")?,
            ssm_state: zeroed_f32(ssm_len, "Mamba-2 ssm_state")?,
        })
    }

    fn reset(&mut self) {
        self.conv_state.fill(0.0);
        self.ssm_state.fill(0.0);
    }
}

enum NemotronHMixer {
    Mamba {
        state_idx: usize,
        in_proj: ShardedProj,
        conv_w: Vec<f32>,
        conv_b: Option<Vec<f32>>,
        a_neg: Vec<f32>,
        d: Vec<f32>,
        dt_bias: Vec<f32>,
        norm_w: Vec<f32>,
        out_proj: ShardedProj,
        out_smooth_inv: Option<Vec<f32>>,
    },
    Attention {
        kv_idx: usize,
        qkv: QkvProj,
        o_proj: ShardedProj,
        o_smooth_inv: Option<Vec<f32>>,
    },
    Moe(Box<MoeLayerDispatch>),
    Mlp {
        up_proj: ShardedProj,
        down_proj: ShardedProj,
        down_smooth_inv: Option<Vec<f32>>,
    },
}

struct NemotronHLayer {
    norm: Vec<f32>,
    mixer: NemotronHMixer,
}

struct NemotronHScratch {
    hidden: Vec<f32>,
    xn_raw: Vec<f32>,
    xn_rot: Vec<f32>,
    mamba_in_buf: Vec<f32>,
    mamba_conv_act: Vec<f32>,
    mamba_y_buf: Vec<f32>,
    mamba_yn_buf: Vec<f32>,
    qkv_buf: Vec<f32>,
    attn_buf: Vec<f32>,
    scores_buf: Vec<f32>,
    mlp_buf: Vec<f32>,
    mixer_out: Vec<f32>,
    moe: MoeScratch,
    logits: Vec<f32>,
}

/// Multi-core `.mxqpack` runner for `Nemotron-Labs-Cascade-3-30B-A3B` (`ArchFamily::NemotronH`).
pub struct NemotronHPackRunner {
    cfg: NemotronHPackConfig,
    opts: PackLlmOptions,
    dev: Option<Arc<dyn AriesDevice>>,
    io: Option<SharedIoArena>,
    tokenizer: Option<SimpleTokenizer>,
    pub(crate) chat_template: PackChatTemplate,
    embed_tokens: HostTable,
    hadamard_blk: usize,
    layers: Vec<NemotronHLayer>,
    mamba_states: Vec<Mamba2State>,
    kv_caches: Vec<FlatKvCache>,
    final_norm: Vec<f32>,
    lm_head: ShardedProj,
    scratch: NemotronHScratch,
    ddr_allocated_bytes: u64,
    load_ms: f64,
    pack_compiler: String,
    phase_timing: bool,
    mamba_host: MambaHost,
}

impl Drop for NemotronHPackRunner {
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

impl NemotronHPackRunner {
    #[cfg(test)]
    pub(crate) fn io_mut(&mut self) -> Option<&mut SharedIoArena> {
        self.io.as_mut()
    }

    #[cfg(test)]
    pub(crate) fn io_phys(&self) -> Option<(u64, u64)> {
        self.io.as_ref().map(SharedIoArena::phys)
    }

    pub fn load(pack_path: &Path, opts: PackLlmOptions) -> Result<Self> {
        let trace_file = opts.create_dispatch_trace_file()?;
        let reader = MxqPackArchive::open(pack_path)?;
        check_lm_head_bank_spans(&reader, &opts.backend)?;
        check_pack_relocs(&reader, &opts.backend)?;
        Self::load_checked(pack_path, &reader, opts, trace_file, |_| Ok(()))
    }

    pub(crate) fn load_checked(
        pack_path: &Path,
        reader: &MxqPackArchive,
        opts: PackLlmOptions,
        trace_file: Option<DispatchTraceFile>,
        prepare: impl FnOnce(&PackLlmOptions) -> Result<()>,
    ) -> Result<Self> {
        if opts.max_seq_len == 0 {
            return Err(ExtRuntimeError::Validation(
                "max_seq_len must be positive".into(),
            ));
        }
        let t_load = Instant::now();
        let arch = reader
            .xylo_ext()
            .xylo_arch
            .as_ref()
            .ok_or_else(|| ExtRuntimeError::Validation("mxqpack missing xylo_arch".into()))?;
        if arch.family != ArchFamily::NemotronH {
            return Err(ExtRuntimeError::Validation(format!(
                "expected ArchFamily::NemotronH in {}, got {:?}",
                pack_path.display(),
                arch.family
            )));
        }

        let chat_template = ChatTemplate::for_pack(reader);
        let tokenizer = if reader.manifest().find_entry("tokenizer.json").is_some() {
            let tok_raw = reader.read_entry("tokenizer.json")?;
            Some(
                SimpleTokenizer::from_hf_bytes(&tok_raw)
                    .map_err(|e| ExtRuntimeError::Validation(format!("tokenizer.json: {e}")))?,
            )
        } else {
            None
        };

        let mut cfg = NemotronHPackConfig::from_pack(reader, arch, tokenizer.as_ref())?;
        extend_generation_eos(reader, &mut cfg.eos_token_ids)?;
        let (max_in, max_out) = cfg.arena_requirements(reader)?;
        let h = cfg.hidden_size;
        let q_dim = cfg.q_dim;
        let kv_dim = cfg.kv_dim;
        let d_inner = cfg.d_inner;
        let conv_dim = cfg.conv_dim;
        let inter = cfg.intermediate_size;
        let moe_dims = MoeDims {
            hidden: h,
            num_experts: cfg.n_routed_experts,
            top_k: cfg.num_experts_per_tok,
            inter: cfg.moe_intermediate_size,
            shared_inter: cfg.shared_intermediate_size(),
        };

        let mut entries = PackEntries {
            reader,
            used: BTreeSet::new(),
        };
        if reader.manifest().find_entry("hadamard_max_block").is_some() {
            entries.tensor_meta("hadamard_max_block", &[1])?;
        }
        let hadamard_blk = parse_hadamard_max_block(reader)?;
        let embed_meta = entries.tensor_meta("embed_tokens", &[cfg.vocab_size, h])?;
        if matches!(
            embed_meta.dtype,
            Some(HostTensorDtype::Q8 | HostTensorDtype::Q4)
        ) {
            entries.tensor_meta("embed_tokens_scales", &[cfg.vocab_size])?;
        }
        let embed_tokens = read_host_table(
            reader,
            "embed_tokens",
            "embed_tokens_scales",
            h,
            cfg.vocab_size,
        )?;
        let final_norm = entries.read_tensor("final_norm", &[h])?;

        entries.projection("lm_head", h, cfg.vocab_size)?;
        // Finish the host-side plan before sidecars or the model can open a device.
        let mut plans = Vec::with_capacity(cfg.num_hidden_layers);
        for (l, &kind) in cfg.block_types.iter().enumerate() {
            plans.push(cfg.plan_layer(&mut entries, l, kind, moe_dims, (max_in, max_out))?);
        }
        entries.reject_unused()?;
        prepare(&opts)?;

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
                reader,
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
        let mut mamba_states = Vec::new();
        let mut kv_caches = Vec::new();

        for (l, LayerPlan { norm, mixer }) in plans.into_iter().enumerate() {
            let prefix = format!("layer_{l:02}");
            let name = |suffix: &str| format!("{prefix}_{suffix}");

            let mixer = match mixer {
                MixerPlan::Mamba {
                    conv_w,
                    conv_b,
                    a_neg,
                    d,
                    dt_bias,
                    norm_w,
                    out_smooth_inv,
                } => {
                    let state_idx = mamba_states.len();
                    mamba_states.push(Mamba2State::new(&cfg)?);
                    let in_proj =
                        load_proj(&mut alloc, &name("mamba_in_proj"), h, cfg.mamba_in_proj_dim)?;
                    let out_proj = load_proj(&mut alloc, &name("mamba_out_proj"), d_inner, h)?;
                    NemotronHMixer::Mamba {
                        state_idx,
                        in_proj,
                        conv_w,
                        conv_b,
                        a_neg,
                        d,
                        dt_bias,
                        norm_w,
                        out_proj,
                        out_smooth_inv,
                    }
                }
                MixerPlan::Attention {
                    fused_qkv,
                    o_smooth_inv,
                } => {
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
                    let qkv_name = name("qkv_proj");
                    let qkv = if fused_qkv {
                        QkvProj::Fused(load_proj(&mut alloc, &qkv_name, h, cfg.qkv_proj_dim)?)
                    } else {
                        QkvProj::Separate {
                            q: load_proj(&mut alloc, &name("q_proj"), h, q_dim)?,
                            k: load_proj(&mut alloc, &name("k_proj"), h, kv_dim)?,
                            v: load_proj(&mut alloc, &name("v_proj"), h, kv_dim)?,
                        }
                    };
                    let o_proj = load_proj(&mut alloc, &name("o_proj"), q_dim, h)?;
                    NemotronHMixer::Attention {
                        kv_idx,
                        qkv,
                        o_proj,
                        o_smooth_inv,
                    }
                }
                MixerPlan::Moe(plan) => {
                    let moe = MoeLayerDispatch::load(
                        reader,
                        *plan,
                        &opts.backend,
                        dev.as_ref(),
                        &mut alloc,
                        io.as_ref(),
                        opts.shared_io,
                    )?;
                    NemotronHMixer::Moe(Box::new(moe))
                }
                MixerPlan::Mlp { down_smooth_inv } => {
                    let up_proj = load_proj(&mut alloc, &name("mlp_up_proj"), h, inter)?;
                    let down_proj = load_proj(&mut alloc, &name("mlp_down_proj"), inter, h)?;
                    NemotronHMixer::Mlp {
                        up_proj,
                        down_proj,
                        down_smooth_inv,
                    }
                }
            };

            layers.push(NemotronHLayer { norm, mixer });
        }

        let lm_head = load_proj(&mut alloc, "lm_head", h, cfg.vocab_size)?;

        let has_mamba = !mamba_states.is_empty();
        let has_attn = !kv_caches.is_empty();
        let has_moe = cfg.block_types.contains(&NemotronHBlockKind::Moe);
        let has_mlp = cfg.block_types.contains(&NemotronHBlockKind::Mlp);

        let scratch = NemotronHScratch {
            hidden: zeroed_f32(h, "Nemotron-H hidden")?,
            xn_raw: zeroed_f32(h, "Nemotron-H xn_raw")?,
            xn_rot: zeroed_f32(h, "Nemotron-H xn_rot")?,
            mamba_in_buf: zeroed_f32(
                if has_mamba { cfg.mamba_in_proj_dim } else { 0 },
                "Nemotron-H mamba_in_buf",
            )?,
            mamba_conv_act: zeroed_f32(
                if has_mamba { conv_dim } else { 0 },
                "Nemotron-H mamba_conv_act",
            )?,
            mamba_y_buf: zeroed_f32(
                if has_mamba { d_inner } else { 0 },
                "Nemotron-H mamba_y_buf",
            )?,
            mamba_yn_buf: zeroed_f32(
                if has_mamba { d_inner } else { 0 },
                "Nemotron-H mamba_yn_buf",
            )?,
            qkv_buf: zeroed_f32(
                if has_attn { cfg.qkv_proj_dim } else { 0 },
                "Nemotron-H qkv_buf",
            )?,
            attn_buf: zeroed_f32(if has_attn { q_dim } else { 0 }, "Nemotron-H attn_buf")?,
            scores_buf: zeroed_f32(
                if has_attn { opts.max_seq_len } else { 0 },
                "Nemotron-H scores_buf",
            )?,
            mlp_buf: zeroed_f32(if has_mlp { inter } else { 0 }, "Nemotron-H mlp_buf")?,
            mixer_out: zeroed_f32(h, "Nemotron-H mixer_out")?,
            moe: MoeScratch::new_relu2(if has_moe {
                moe_dims
            } else {
                MoeDims {
                    hidden: 0,
                    num_experts: 0,
                    top_k: 0,
                    inter: 0,
                    shared_inter: 0,
                }
            }),
            logits: zeroed_f32(cfg.vocab_size, "Nemotron-H logits")?,
        };

        let pack_compiler = extract_pack_compiler_info(reader, lm_head.first_header());
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        if let Some(io) = &io {
            io.write_dispatch_trace_header(pack_path);
        }
        if opts.verbose {
            let (rt_ver, rt_sha) = runtime_build_info();
            eprintln!(
                "  [pack-llm] loaded {} (NemotronH, runtime=aries-ext {rt_ver}@{rt_sha}, compiler={pack_compiler}, ddr={:.2} MiB, load={load_ms:.1} ms)",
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
            chat_template,
            embed_tokens,
            hadamard_blk,
            layers,
            mamba_states,
            kv_caches,
            final_norm,
            lm_head,
            scratch,
            ddr_allocated_bytes: alloc.total_allocated,
            load_ms,
            pack_compiler,
            phase_timing: std::env::var_os("ARIES_NEMOTRON_PHASE_TIMING").is_some_and(|v| v == "1"),
            mamba_host: MambaHost::detect(),
        })
    }

    pub fn config(&self) -> &NemotronHPackConfig {
        &self.cfg
    }

    pub fn arch_family(&self) -> ArchFamily {
        ArchFamily::NemotronH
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
        let mut result = self.io.as_mut().map_or(Ok(()), SharedIoArena::shutdown);
        for layer in &mut self.layers {
            if let NemotronHMixer::Moe(moe) = &mut layer.mixer {
                result = result.and(moe.shutdown());
            }
        }
        if let Err(err) = &result
            && let Some(io) = &mut self.io
        {
            io.mark_aborted(err.to_string());
        }
        result
    }

    pub fn format_chat_prompt(&self, user_prompt: &str, thought_stub: Option<bool>) -> String {
        ChatTemplate::or_general(&self.chat_template, ArchFamily::NemotronH).render(
            user_prompt,
            thought_stub,
            None,
        )
    }

    /// Reset all recurrent Mamba-2 states (`conv_state`, `ssm_state`).
    /// Attention `FlatKvCache` overwrites positions `0..seq_len` sequentially.
    pub fn reset(&mut self) {
        for st in &mut self.mamba_states {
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
        timer: Option<&PhaseTimer>,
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
        let eps = self.cfg.layer_norm_epsilon;
        let hblk = self.hadamard_blk;
        let q_dim = self.cfg.q_dim;
        let kv_dim = self.cfg.kv_dim;
        let n_attn_heads = self.cfg.num_attention_heads;
        let attn_scale = if self.cfg.head_dim > 0 {
            (self.cfg.head_dim as f32).sqrt().recip()
        } else {
            1.0
        };
        let d_inner = self.cfg.d_inner;
        let conv_dim = self.cfg.conv_dim;
        let mamba_in_dim = self.cfg.mamba_in_proj_dim;
        let n_groups = self.cfg.n_groups;
        let ds = self.cfg.ssm_state_size;
        let ck = self.cfg.conv_kernel;
        let dt_min = self.cfg.effective_dt_min();
        let dt_max = self.cfg.effective_dt_max();
        let inter = self.cfg.intermediate_size;

        let sc = &mut self.scratch;
        self.embed_tokens
            .decode_row_scaled(token_id, 1.0, &mut sc.hidden);

        for layer in &mut self.layers {
            // Single pre-norm per block (plain one-centered RMSNorm, no post-norm).
            PhaseTimer::measure(timer, Phase::GateNorm, || {
                rms_norm_into(&sc.hidden, &layer.norm, eps, &mut sc.xn_raw);
            });
            sc.xn_rot.copy_from_slice(&sc.xn_raw);
            if hblk > 1 {
                PhaseTimer::measure(timer, Phase::Hadamard, || {
                    fwht_blocks_inplace(&mut sc.xn_rot, hblk);
                });
            }

            match &mut layer.mixer {
                NemotronHMixer::Mamba {
                    state_idx,
                    in_proj,
                    conv_w,
                    conv_b,
                    a_neg,
                    d,
                    dt_bias,
                    norm_w,
                    out_proj,
                    out_smooth_inv,
                } => {
                    run_sharded_proj_timed::<TRACE>(
                        in_proj,
                        &sc.xn_rot,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.mamba_in_buf[..mamba_in_dim],
                        npu_ns,
                        timer,
                    )?;

                    let z = &sc.mamba_in_buf[..d_inner];
                    let xbc = &sc.mamba_in_buf[d_inner..d_inner + conv_dim];
                    let dt_raw = &sc.mamba_in_buf[d_inner + conv_dim..mamba_in_dim];

                    let st = &mut self.mamba_states[*state_idx];
                    // 1. Causal depthwise conv1d + SiLU over [x | B | C].
                    PhaseTimer::measure(timer, Phase::MambaConv, || {
                        self.mamba_host.conv(
                            ck,
                            conv_w,
                            conv_b.as_deref(),
                            xbc,
                            &mut st.conv_state,
                            &mut sc.mamba_conv_act,
                        );
                    });

                    // 2. Selective SSM recurrence.
                    PhaseTimer::measure(timer, Phase::MambaSsm, || {
                        let ng_ds = n_groups * ds;
                        let (x, bc) = sc.mamba_conv_act.split_at(d_inner);
                        let (b, c) = bc.split_at(ng_ds);
                        let input = SsmInput {
                            x,
                            b,
                            c,
                            dt_raw,
                            dt_bias,
                            a_neg,
                            d,
                            dt_min,
                            dt_max,
                        };
                        self.mamba_host.ssm(
                            &input,
                            &mut st.ssm_state,
                            &mut sc.mamba_y_buf[..d_inner],
                        );
                    });

                    // 3. Apply the gate before group RMSNorm.
                    let normalized = PhaseTimer::measure(timer, Phase::GateNorm, || {
                        self.mamba_host.gate_norm(
                            z,
                            &mut sc.mamba_y_buf[..d_inner],
                            &mut sc.mamba_yn_buf[..d_inner],
                            norm_w,
                            n_groups,
                            eps,
                        )
                    });
                    apply_prep_inplace_timed(normalized, hblk, out_smooth_inv.as_deref(), timer);
                    run_sharded_proj_timed::<TRACE>(
                        out_proj,
                        normalized,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.mixer_out[..h],
                        npu_ns,
                        timer,
                    )?;
                }
                NemotronHMixer::Attention {
                    kv_idx,
                    qkv,
                    o_proj,
                    o_smooth_inv,
                } => {
                    match qkv {
                        QkvProj::Fused(proj) => {
                            run_sharded_proj_timed::<TRACE>(
                                proj,
                                &sc.xn_rot,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut sc.qkv_buf[..self.cfg.qkv_proj_dim],
                                npu_ns,
                                timer,
                            )?;
                        }
                        QkvProj::Separate { q, k, v } => {
                            run_sharded_proj_timed::<TRACE>(
                                q,
                                &sc.xn_rot,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut sc.qkv_buf[..q_dim],
                                npu_ns,
                                timer,
                            )?;
                            run_sharded_proj_timed::<TRACE>(
                                k,
                                &sc.xn_rot,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut sc.qkv_buf[q_dim..q_dim + kv_dim],
                                npu_ns,
                                timer,
                            )?;
                            run_sharded_proj_timed::<TRACE>(
                                v,
                                &sc.xn_rot,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut sc.qkv_buf[q_dim + kv_dim..self.cfg.qkv_proj_dim],
                                npu_ns,
                                timer,
                            )?;
                        }
                    }

                    // NoPE attention: no RoPE, no q_norm/k_norm.
                    PhaseTimer::measure(timer, Phase::Attention, || {
                        let (q_part, kv_rest) = sc.qkv_buf.split_at(q_dim);
                        let (k_part, v_rest) = kv_rest.split_at(kv_dim);
                        let v_part = &v_rest[..kv_dim];
                        let kv = &mut self.kv_caches[*kv_idx];
                        kv.write_pos(pos, k_part, v_part);
                        kv.attend_into(
                            q_part,
                            pos + 1,
                            n_attn_heads,
                            attn_scale,
                            None,
                            &mut sc.scores_buf,
                            &mut sc.attn_buf[..q_dim],
                            kv_compact,
                        );
                    });
                    apply_prep_inplace_timed(
                        &mut sc.attn_buf[..q_dim],
                        hblk,
                        o_smooth_inv.as_deref(),
                        timer,
                    );
                    run_sharded_proj_timed::<TRACE>(
                        o_proj,
                        &sc.attn_buf[..q_dim],
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.mixer_out[..h],
                        npu_ns,
                        timer,
                    )?;
                }
                NemotronHMixer::Moe(moe) => {
                    moe.forward_token::<TRACE>(
                        &sc.xn_raw,
                        &sc.xn_rot,
                        hblk,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.moe,
                        &mut sc.mixer_out[..h],
                        npu_ns,
                        timer,
                    )?;
                }
                NemotronHMixer::Mlp {
                    up_proj,
                    down_proj,
                    down_smooth_inv,
                } => {
                    run_sharded_proj_timed::<TRACE>(
                        up_proj,
                        &sc.xn_rot,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.mlp_buf[..inter],
                        npu_ns,
                        timer,
                    )?;
                    for u in &mut sc.mlp_buf[..inter] {
                        let r = u.max(0.0);
                        *u = r * r;
                    }
                    apply_prep_inplace_timed(
                        &mut sc.mlp_buf[..inter],
                        hblk,
                        down_smooth_inv.as_deref(),
                        timer,
                    );
                    run_sharded_proj_timed::<TRACE>(
                        down_proj,
                        &sc.mlp_buf[..inter],
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.mixer_out[..h],
                        npu_ns,
                        timer,
                    )?;
                }
            }

            crate::host_simd::add_inplace(&mut sc.hidden[..h], &sc.mixer_out[..h]);
        }

        PhaseTimer::measure(timer, Phase::GateNorm, || {
            rms_norm_into(&sc.hidden, &self.final_norm, eps, &mut sc.xn_rot);
        });
        if hblk > 1 {
            PhaseTimer::measure(timer, Phase::Hadamard, || {
                fwht_blocks_inplace(&mut sc.xn_rot, hblk);
            });
        }
        Ok(())
    }

    fn compute_logits<const TRACE: bool>(
        &mut self,
        npu_ns: &mut u64,
        timer: Option<&PhaseTimer>,
    ) -> Result<()> {
        run_sharded_proj_timed::<TRACE>(
            &self.lm_head,
            &self.scratch.xn_rot,
            &self.opts.backend,
            self.dev.as_ref(),
            self.io.as_mut(),
            self.opts.timeout_ms,
            &mut self.scratch.logits,
            npu_ns,
            timer,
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
        self.forward_to_final_xn::<TRACE>(token_id, pos, npu_ns, false, None)?;
        if !compute_logits {
            return Ok(None);
        }
        self.compute_logits::<TRACE>(npu_ns, None)?;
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
            self.forward_to_final_xn::<TRACE>(tid as usize, pos, npu_ns, false, None)?;
        }
        if !compute_last_logits {
            return Ok(None);
        }
        self.compute_logits::<TRACE>(npu_ns, None)?;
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
            self.forward_to_final_xn::<TRACE>(tid as usize, pos, &mut npu_ns, false, None)?;
            self.compute_logits::<TRACE>(&mut npu_ns, None)?;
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
            self.forward_to_final_xn::<TRACE>(tid as usize, pos, &mut npu_ns, false, None)?;
        }
        self.compute_logits::<TRACE>(&mut npu_ns, None)?;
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
        self.generate_ids_with(prompt_ids, max_new_tokens, stop_on_eos, &mut |_| {
            ControlFlow::Continue(())
        })
    }

    /// Call `on_token` for each generated token, including an EOS token. A break ends generation.
    pub fn generate_ids_with(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        stop_on_eos: bool,
        on_token: TokenSink<'_>,
    ) -> Result<PackGenReport> {
        run_with_dispatch_trace!(
            self,
            generate_ids_impl(prompt_ids, max_new_tokens, stop_on_eos, on_token)
        )
    }

    fn generate_ids_impl<const TRACE: bool>(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        stop_on_eos: bool,
        on_token: TokenSink<'_>,
    ) -> Result<PackGenReport> {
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
            io.set_dispatch_context(DispatchPhase::Prefill, 0);
        }
        let stats = self.opts.dispatch_stats;
        let collect_dispatch = stats || self.phase_timing;
        let dispatch_start = if collect_dispatch {
            self.dispatch_totals()
        } else {
            crate::pack_llm::DispatchTotals::default()
        };
        let mut prefill_npu_ns = 0u64;
        let t_prefill = Instant::now();
        let prefill_timer = self.phase_timing.then(|| PhaseTimer::new(t_prefill));
        for (pos, &tid) in prompt_ids.iter().enumerate() {
            if TRACE && let Some(io) = &mut self.io {
                io.set_dispatch_token(pos);
            }
            self.forward_to_final_xn::<TRACE>(
                tid as usize,
                pos,
                &mut prefill_npu_ns,
                false,
                prefill_timer.as_ref(),
            )?;
        }
        self.compute_logits::<TRACE>(&mut prefill_npu_ns, prefill_timer.as_ref())?;
        let prefill_end = Instant::now();
        let prefill_ms = prefill_end.duration_since(t_prefill).as_secs_f64() * 1000.0;
        let prefill_npu_ms = prefill_npu_ns as f64 / 1e6;
        let prefill_host_ms = (prefill_ms - prefill_npu_ms).max(0.0);

        let last_logits_top5 = top5_logits(&self.scratch.logits);
        let mut next_tok = last_logits_top5.first().map(|x| x.0 as u32).unwrap_or(0);
        let mut gen_ids = Vec::with_capacity(max_new_tokens);
        let dispatch_prefill = if collect_dispatch {
            self.dispatch_totals()
        } else {
            crate::pack_llm::DispatchTotals::default()
        };
        let mut decode_npu_ns = 0u64;
        let t_decode = Instant::now();
        let decode_timer = self.phase_timing.then(|| PhaseTimer::new(t_decode));
        let mut callback = Duration::ZERO;

        for (step, pos) in (0..max_new_tokens).zip(prompt_ids.len()..) {
            gen_ids.push(next_tok);
            let t_callback = Instant::now();
            let ended = on_token(next_tok).is_break();
            callback += t_callback.elapsed();
            if ended || (stop_on_eos && self.cfg.eos_token_ids.contains(&next_tok)) {
                break;
            }
            if step + 1 == max_new_tokens || pos >= self.opts.max_seq_len {
                break;
            }
            if TRACE && let Some(io) = &mut self.io {
                io.set_dispatch_context(DispatchPhase::Decode, pos);
            }
            self.forward_to_final_xn::<TRACE>(
                next_tok as usize,
                pos,
                &mut decode_npu_ns,
                true,
                decode_timer.as_ref(),
            )?;
            next_tok = PhaseTimer::measure(decode_timer.as_ref(), Phase::Projection, || {
                run_sharded_argmax::<TRACE>(
                    &self.lm_head,
                    &self.scratch.xn_rot,
                    &self.opts.backend,
                    self.dev.as_ref(),
                    self.io.as_mut(),
                    self.opts.timeout_ms,
                    &mut self.scratch.logits,
                    &mut decode_npu_ns,
                )
            })?;
        }
        let decode_end = Instant::now();
        let decode_ms = decode_end
            .duration_since(t_decode)
            .saturating_sub(callback)
            .as_secs_f64()
            * 1000.0;
        let dispatch = collect_dispatch.then(|| DispatchReport {
            prefill: dispatch_prefill.since(dispatch_start),
            decode: self.dispatch_totals().since(dispatch_prefill),
        });
        let phase_timings = prefill_timer.zip(decode_timer).zip(dispatch.as_ref()).map(
            |((prefill, decode), dispatch)| {
                let cpu_sim = matches!(self.opts.backend, PackBackend::CpuSim);
                let prefill =
                    prefill.finish(prefill_end, &dispatch.prefill, prefill_npu_ns, cpu_sim);
                let mut decode =
                    decode.finish(decode_end, &dispatch.decode, decode_npu_ns, cpu_sim);
                // The callback runs in OtherHost. Exclude it from the report and decode_ms.
                decode.other_host_ms =
                    (decode.other_host_ms - callback.as_secs_f64() * 1000.0).max(0.0);
                NemotronHPhaseTimings { prefill, decode }
            },
        );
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
            arch_family: format!("{:?}", ArchFamily::NemotronH),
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
            dispatch: dispatch.filter(|_| stats),
            phase_timings,
        })
    }
}

#[cfg(test)]
mod tests;
