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
//!   dt_max)` honoring `time_step_limit[0]` when present (`0.0` on Cascade-3) else
//!   `time_step_min`) + gated group RMSNorm (`norm_before_gate = false`: `y * silu(z)` then
//!   group-wise RMSNorm across `n_groups` groups) -> NPU `out_proj`.
//! - Block `'*'` (Attention): NoPE GQA (no RoPE, no `q_norm`/`k_norm`, softmax scale
//!   `1 / sqrt(head_dim)`, standard causal KV cache).
//! - Block `'E'` (MoE `ReLU^2`): reuses [`crate::moe_dispatch::MoeLayerDispatch`] directly
//!   (`RouterScoring::SigmoidWithBiasTopK`, `MoeActivation::Relu2`, optional `ReLU^2` shared
//!   expert, 4-bank DDR expert-offset dispatch).

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use aries_ioctl::{AriesDevice, CoreSelection, LockCoreMode};
use aries_rt::{AriesRuntime, SimpleTokenizer};
use serde_json::Value;

use crate::archive::{FEATURE_A16_S8S8_V1, FEATURE_W6_PLANES_V1, MxqPackArchive};
use crate::error::{ExtRuntimeError, Result};
use crate::moe_dispatch::{MoeLayerDispatch, MoeScratch};
use crate::pack_llm::{
    BankAllocator, DispatchPhase, DispatchReport, DispatchTraceFile, FlatKvCache, HostTable,
    PackBackend, PackGenReport, PackLlmOptions, ShardedProj, SharedIoArena, apply_prep_inplace,
    checked_arena_bytes, checked_dimension, extract_pack_compiler_info, fwht_blocks_inplace,
    has_proj_entry, load_sharded_proj, open_mock_device, pack_batched_arena_requirements,
    parse_hadamard_max_block, prompt_logits_buffer, read_host_f32, read_host_table, rms_norm_into,
    run_sharded_argmax, run_sharded_proj, run_with_dispatch_trace, runtime_build_info, top5_logits,
    validate_length, zeroed_f32,
};
use crate::pack_qwen::format_qwen_chat_prompt;
use crate::portable_math::{portable_exp_f32, portable_ln_f32};
use crate::schema::{ArchFamily, XyloArch};

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + portable_exp_f32(-x))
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
    /// Effective `dt` floor: `time_step_limit[0]` when present (`0.0` on Cascade-3), else
    /// `time_step_min` (`0.001` on Nano-30B).
    #[inline]
    pub fn effective_dt_min(&self) -> f32 {
        match self.time_step_limit {
            Some((lo, _)) => lo,
            None => self.time_step_min,
        }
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
        let has_mamba = self
            .block_types
            .contains(&NemotronHBlockKind::Mamba);
        let has_attn = self
            .block_types
            .contains(&NemotronHBlockKind::Attention);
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
                let hi = arr[1].as_f64().and_then(|x| {
                    if x.is_finite() {
                        Some(x as f32)
                    } else {
                        None
                    }
                });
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
        if let Some(tok) = tokenizer {
            for marker in ["<|im_end|>", "<|endoftext|>", "</s>"] {
                if let Some(id) = tok.token_id(marker) {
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
        if arch.family != ArchFamily::NemotronH {
            return Err(ExtRuntimeError::Validation(format!(
                "expected ArchFamily::NemotronH in {}, got {:?}",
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

        let cfg = NemotronHPackConfig::from_pack(&reader, arch, tokenizer.as_ref())?;
        let hadamard_blk = parse_hadamard_max_block(&reader)?;
        let (max_in, max_out) = cfg.arena_requirements(&reader)?;
        let h = cfg.hidden_size;
        let q_dim = cfg.q_dim;
        let kv_dim = cfg.kv_dim;
        let d_inner = cfg.d_inner;
        let conv_dim = cfg.conv_dim;
        let inter = cfg.intermediate_size;
        let shared_inter = cfg.shared_intermediate_size();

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
        let final_norm = tensor("final_norm", h)?;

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
        let mut mamba_states = Vec::new();
        let mut kv_caches = Vec::new();

        for (l, &kind) in cfg.block_types.iter().enumerate() {
            let prefix = format!("layer_{l:02}");
            let name = |suffix: &str| format!("{prefix}_{suffix}");
            let norm = tensor(&name("norm"), h)?;

            let mixer = match kind {
                NemotronHBlockKind::Mamba => {
                    let state_idx = mamba_states.len();
                    mamba_states.push(Mamba2State::new(&cfg)?);
                    let in_proj =
                        load_proj(&mut alloc, &name("mamba_in_proj"), h, cfg.mamba_in_proj_dim)?;
                    let conv_w_len = checked_dimension(
                        conv_dim.checked_mul(cfg.conv_kernel),
                        "Mamba-2 conv_w",
                    )?;
                    let conv_w = tensor(&name("mamba_conv_w"), conv_w_len)?;
                    let conv_b = optional_tensor(&name("mamba_conv_b"), conv_dim)?;
                    let a_log = tensor(&name("mamba_a_log"), cfg.mamba_num_heads)?;
                    let a_neg: Vec<f32> = a_log.into_iter().map(|v| -portable_exp_f32(v)).collect();
                    let d = tensor(&name("mamba_d"), cfg.mamba_num_heads)?;
                    let dt_bias = tensor(&name("mamba_dt_bias"), cfg.mamba_num_heads)?;
                    let norm_w = tensor(&name("mamba_norm"), d_inner)?;
                    let out_proj = load_proj(&mut alloc, &name("mamba_out_proj"), d_inner, h)?;
                    let out_smooth_inv = optional_tensor(&name("mamba_out_in_smooth_inv"), d_inner)?;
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
                NemotronHBlockKind::Attention => {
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
                    let qkv = if has_proj_entry(&reader, &qkv_name) {
                        QkvProj::Fused(load_proj(&mut alloc, &qkv_name, h, cfg.qkv_proj_dim)?)
                    } else {
                        QkvProj::Separate {
                            q: load_proj(&mut alloc, &name("q_proj"), h, q_dim)?,
                            k: load_proj(&mut alloc, &name("k_proj"), h, kv_dim)?,
                            v: load_proj(&mut alloc, &name("v_proj"), h, kv_dim)?,
                        }
                    };
                    let o_proj = load_proj(&mut alloc, &name("o_proj"), q_dim, h)?;
                    let o_smooth_inv = optional_tensor(&name("o_in_smooth_inv"), q_dim)?;
                    NemotronHMixer::Attention {
                        kv_idx,
                        qkv,
                        o_proj,
                        o_smooth_inv,
                    }
                }
                NemotronHBlockKind::Moe => {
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
                    NemotronHMixer::Moe(Box::new(moe))
                }
                NemotronHBlockKind::Mlp => {
                    let up_proj = load_proj(&mut alloc, &name("mlp_up_proj"), h, inter)?;
                    let down_proj = load_proj(&mut alloc, &name("mlp_down_proj"), inter, h)?;
                    let down_smooth_inv = optional_tensor(&name("mlp_down_in_smooth_inv"), inter)?;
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
            moe: if has_moe {
                MoeScratch::new(
                    h,
                    cfg.moe_intermediate_size,
                    shared_inter,
                    cfg.num_experts_per_tok,
                )
            } else {
                MoeScratch::new(0, 0, 0, 0)
            },
            logits: zeroed_f32(cfg.vocab_size, "Nemotron-H logits")?,
        };

        let pack_compiler = extract_pack_compiler_info(&reader, lm_head.first_header());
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
        self.io.as_mut().map_or(Ok(()), SharedIoArena::shutdown)
    }

    pub fn format_chat_prompt(&self, user_prompt: &str, thought_stub: Option<bool>) -> String {
        format_qwen_chat_prompt(user_prompt, thought_stub.unwrap_or(false))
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
        let mamba_n_heads = self.cfg.mamba_num_heads;
        let mamba_hd = self.cfg.mamba_head_dim;
        let n_groups = self.cfg.n_groups;
        let ds = self.cfg.ssm_state_size;
        let ck = self.cfg.conv_kernel;
        let km1 = ck.saturating_sub(1);
        let dt_min = self.cfg.effective_dt_min();
        let dt_max = self.cfg.effective_dt_max();
        let inter = self.cfg.intermediate_size;

        let sc = &mut self.scratch;
        self.embed_tokens
            .decode_row_scaled(token_id, 1.0, &mut sc.hidden);

        for layer in &self.layers {
            // Single pre-norm per block (plain one-centered RMSNorm, no post-norm).
            rms_norm_into(&sc.hidden, &layer.norm, eps, &mut sc.xn_raw);
            sc.xn_rot.copy_from_slice(&sc.xn_raw);
            if hblk > 1 {
                fwht_blocks_inplace(&mut sc.xn_rot, hblk);
            }

            match &layer.mixer {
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
                    run_sharded_proj::<TRACE>(
                        in_proj,
                        &sc.xn_rot,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.mamba_in_buf[..mamba_in_dim],
                        npu_ns,
                    )?;

                    let z = &sc.mamba_in_buf[..d_inner];
                    let xbc = &sc.mamba_in_buf[d_inner..d_inner + conv_dim];
                    let dt_raw = &sc.mamba_in_buf[d_inner + conv_dim..mamba_in_dim];

                    let st = &mut self.mamba_states[*state_idx];
                    // 1. Causal depthwise conv1d + SiLU over [x | B | C].
                    for c in 0..conv_dim {
                        let mut acc = conv_b.as_ref().map_or(0.0, |b| b[c]);
                        let w_row = &conv_w[c * ck..(c + 1) * ck];
                        let cs = &mut st.conv_state[c * km1..(c + 1) * km1];
                        for (&sv, &wv) in cs.iter().zip(&w_row[..km1]) {
                            acc += sv * wv;
                        }
                        acc += xbc[c] * w_row[km1];
                        if km1 > 1 {
                            cs.copy_within(1..km1, 0);
                        }
                        if km1 > 0 {
                            cs[km1 - 1] = xbc[c];
                        }
                        sc.mamba_conv_act[c] = silu_f32(acc);
                    }

                    // 2. Selective SSM recurrence.
                    let ng_ds = n_groups * ds;
                    let x_act = &sc.mamba_conv_act[..d_inner];
                    let b_act = &sc.mamba_conv_act[d_inner..d_inner + ng_ds];
                    let c_act = &sc.mamba_conv_act[d_inner + ng_ds..d_inner + 2 * ng_ds];
                    let heads_per_group = mamba_n_heads / n_groups;

                    for h_idx in 0..mamba_n_heads {
                        let g = h_idx / heads_per_group;
                        let b_g = &b_act[g * ds..(g + 1) * ds];
                        let c_g = &c_act[g * ds..(g + 1) * ds];
                        let mut dt = softplus_f32(dt_raw[h_idx] + dt_bias[h_idx]);
                        if dt < dt_min {
                            dt = dt_min;
                        }
                        if let Some(hi) = dt_max
                            && dt > hi
                        {
                            dt = hi;
                        }
                        let da = portable_exp_f32(a_neg[h_idx] * dt);
                        let d_h = d[h_idx];
                        let h_off = h_idx * mamba_hd;
                        for p in 0..mamba_hd {
                            let xp = x_act[h_off + p];
                            let dt_xp = dt * xp;
                            let s_off = (h_off + p) * ds;
                            let s_row = &mut st.ssm_state[s_off..s_off + ds];
                            let mut y_acc = 0.0f32;
                            for ((sv, &bv), &cv) in s_row.iter_mut().zip(b_g).zip(c_g) {
                                let ns = da * *sv + dt_xp * bv;
                                *sv = ns;
                                y_acc += ns * cv;
                            }
                            sc.mamba_y_buf[h_off + p] = y_acc + d_h * xp;
                        }
                    }

                    // 3. Gated group RMSNorm (`norm_before_gate = false`: gate first, then group RMSNorm).
                    for (yv, &zv) in sc.mamba_y_buf[..d_inner].iter_mut().zip(z) {
                        *yv *= silu_f32(zv);
                    }
                    let group_size = d_inner / n_groups;
                    for g in 0..n_groups {
                        let lo = g * group_size;
                        let hi = lo + group_size;
                        rms_norm_into(
                            &sc.mamba_y_buf[lo..hi],
                            &norm_w[lo..hi],
                            eps,
                            &mut sc.mamba_yn_buf[lo..hi],
                        );
                    }

                    apply_prep_inplace(
                        &mut sc.mamba_yn_buf[..d_inner],
                        hblk,
                        out_smooth_inv.as_deref(),
                    );
                    run_sharded_proj::<TRACE>(
                        out_proj,
                        &sc.mamba_yn_buf[..d_inner],
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.mixer_out[..h],
                        npu_ns,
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
                                &mut sc.qkv_buf[..q_dim],
                                npu_ns,
                            )?;
                            run_sharded_proj::<TRACE>(
                                k,
                                &sc.xn_rot,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut sc.qkv_buf[q_dim..q_dim + kv_dim],
                                npu_ns,
                            )?;
                            run_sharded_proj::<TRACE>(
                                v,
                                &sc.xn_rot,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut sc.qkv_buf[q_dim + kv_dim..self.cfg.qkv_proj_dim],
                                npu_ns,
                            )?;
                        }
                    }

                    // NoPE attention: no RoPE, no q_norm/k_norm.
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
                    apply_prep_inplace(&mut sc.attn_buf[..q_dim], hblk, o_smooth_inv.as_deref());
                    run_sharded_proj::<TRACE>(
                        o_proj,
                        &sc.attn_buf[..q_dim],
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.mixer_out[..h],
                        npu_ns,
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
                    )?;
                }
                NemotronHMixer::Mlp {
                    up_proj,
                    down_proj,
                    down_smooth_inv,
                } => {
                    run_sharded_proj::<TRACE>(
                        up_proj,
                        &sc.xn_rot,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.mlp_buf[..inter],
                        npu_ns,
                    )?;
                    for u in &mut sc.mlp_buf[..inter] {
                        let r = u.max(0.0);
                        *u = r * r;
                    }
                    apply_prep_inplace(&mut sc.mlp_buf[..inter], hblk, down_smooth_inv.as_deref());
                    run_sharded_proj::<TRACE>(
                        down_proj,
                        &sc.mlp_buf[..inter],
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.mixer_out[..h],
                        npu_ns,
                    )?;
                }
            }

            crate::host_simd::add_inplace(&mut sc.hidden[..h], &sc.mixer_out[..h]);
        }

        rms_norm_into(&sc.hidden, &self.final_norm, eps, &mut sc.xn_rot);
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

    #[test]
    fn nemotron_h_pack_runs_cpu_sim_and_mock_mamba_attn_and_relu2_moe() {
        let h = 64usize;
        let vocab = 64usize;
        // Mamba-2 (L0)
        let mamba_heads = 4usize;
        let mamba_hd = 16usize;
        let d_inner = mamba_heads * mamba_hd; // 64
        let n_groups = 2usize;
        let ssm_state_size = 8usize;
        let conv_kernel = 4usize;
        let conv_dim = d_inner + 2 * n_groups * ssm_state_size; // 96
        let in_proj_dim = d_inner + conv_dim + mamba_heads; // 164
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
        let up_tmpl = build_synthetic_i8_mxq(h, moe_inter, &up_w0, &up_p0, &[1.0 / 127.0]);
        let dn_tmpl = build_synthetic_i8_mxq(moe_inter, h, &dn_w0, &dn_p0, &[1.0 / 127.0]);

        let moe_meta = MoeLayerMeta {
            version: 1,
            num_experts: n_experts,
            top_k,
            moe_intermediate_size: moe_inter,
            shared_intermediate_size: shared_inter,
            routed_scaling_factor: 2.5,
            norm_topk_prob: true,
            scoring: RouterScoring::SigmoidWithBiasTopK,
            activation: MoeActivation::Relu2,
            up_bank: MoeBankMeta {
                k: h,
                n: moe_inter,
                groups: vec![MoeGroupMeta {
                    bits: 8,
                    template_mxq: "layer_02_moe_up_g0_tmpl.mxq".into(),
                    expert_ids: vec![0, 1, 2, 3],
                    weg_entries: [Some("layer_02_moe_up_g0_weg_b0".into()), None, None, None],
                    weg_per_expert_bytes: [up_w0.len(), 0, 0, 0],
                    prm_entry: "layer_02_moe_up_g0_prm".into(),
                    prm_per_expert_bytes: up_p0.len(),
                    out_scales_entry: "layer_02_moe_up_g0_out_scales".into(),
                    out_scales_per_expert: 1,
                    max_w_l2_entry: "layer_02_moe_up_g0_max_w_l2".into(),
                }],
            },
            down_bank: MoeBankMeta {
                k: moe_inter,
                n: h,
                groups: vec![MoeGroupMeta {
                    bits: 8,
                    template_mxq: "layer_02_moe_down_g0_tmpl.mxq".into(),
                    expert_ids: vec![0, 1, 2, 3],
                    weg_entries: [Some("layer_02_moe_down_g0_weg_b0".into()), None, None, None],
                    weg_per_expert_bytes: [dn_w0.len(), 0, 0, 0],
                    prm_entry: "layer_02_moe_down_g0_prm".into(),
                    prm_per_expert_bytes: dn_p0.len(),
                    out_scales_entry: "layer_02_moe_down_g0_out_scales".into(),
                    out_scales_per_expert: 1,
                    max_w_l2_entry: "layer_02_moe_down_g0_max_w_l2".into(),
                }],
            },
        };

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
            SynthEntry::config_json(
                "layer_02_moe_meta.json",
                &serde_json::to_value(&moe_meta).unwrap(),
            ),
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

        let pack = write_synthetic_pack(ArchFamily::NemotronH, cfg, 0, &entries);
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
        let logits = runner.eval_prompt_logits(&prompt).unwrap();
        assert_eq!(logits.len(), prompt.len() * vocab);
        for (&a, &b) in logits.iter().zip(step_all.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        let rep = runner.generate_ids(&prompt, 3, false).unwrap();
        assert_eq!(rep.generated_tokens, 3);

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
}
