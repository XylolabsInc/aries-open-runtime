// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Unified `.mxqpack` (`MXQP` v1/v2) multi-core LLM runner for Mobilint ARIES (MLA100),
//! supporting `Qwen2_5` (QKV bias), `Qwen3` (per-head Q/K RMSNorm), `Qwen3_5` (hybrid Gated
//! DeltaNet `conv1d` + recurrent delta rule + gated full attention + partial RoPE), and `Llama3`
//! across `Device`, `Mock`, and `CpuSim` backends.

use std::ops::ControlFlow;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant};

use aries_ioctl::{AriesDevice, CoreSelection, LockCoreMode};
use aries_rt::{AriesRuntime, SimpleTokenizer};
use serde_json::Value;

use crate::archive::{FEATURE_A16_S8S8_V1, FEATURE_W6_PLANES_V1, MxqPackArchive};
use crate::error::{ExtRuntimeError, Result};
use crate::pack_chat::{ChatTemplate, PackChatTemplate, extend_generation_eos, extend_text_eos};
use crate::pack_llm::{
    BankAllocator, DispatchCounters, DispatchPhase, DispatchReport, DispatchTraceFile, FlatKvCache,
    HostTable, MlpGateUp, OverlapFn, PackBackend, PackGenReport, PackLlmOptions, PrefillChunk,
    PrefillJob, PrefillNpu, RawRows, ShardedProj, SharedIoArena, SlotDma, StagedRows, TokenSink,
    apply_prep_inplace, apply_prep_rows_inplace, checked_arena_bytes, checked_dimension,
    extract_pack_compiler_info, fwht_blocks_inplace, has_proj_entry, load_sharded_proj,
    pack_batched_arena_requirements, parse_hadamard_max_block, prefill_chunk_bounds,
    prefill_dispatch, prefill_finish, prefill_flush, prefill_stage_slots, prefill_upload,
    prompt_logits_buffer, read_host_f32, read_host_table, rms_norm_heads_inplace, rms_norm_into,
    run_prefill_pair, run_sharded_argmax, run_sharded_proj, run_sharded_proj_batched,
    run_with_dispatch_trace, runtime_build_info, split_rows, top5_logits, v_norm_heads_inplace,
    validate_length, zeroed_f32, zeroed_rows,
};
use crate::schema::{ArchFamily, XyloArch};

// ============================================================================
// Scalar Activations & Partial RoPE (Hugging Face Qwen2.5/Qwen3/Qwen3.5/Llama3)
// ============================================================================

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + crate::portable_math::portable_exp_f32(-x))
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + crate::portable_math::portable_exp_f32(-x))
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        crate::portable_math::portable_exp_f32(x)
    } else {
        crate::portable_math::portable_ln_f32(1.0 + crate::portable_math::portable_exp_f32(x))
    }
}

#[inline]
fn add_bias_inplace(x: &mut [f32], bias: Option<&[f32]>) {
    if let Some(b) = bias {
        crate::host_simd::add_inplace(x, b);
    }
}

#[inline]
fn add_residual_inplace(dst: &mut [f32], src: &[f32], mult: f32) {
    if mult == 1.0 {
        crate::host_simd::add_inplace(dst, src);
    } else {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d += s * mult;
        }
    }
}

#[inline]
fn apply_head_gate_inplace(
    attn_out: &mut [f32],
    xn_raw: &[f32],
    gate_w: &[f32],
    n_heads: usize,
    hd: usize,
) {
    let h = xn_raw.len();
    for h_idx in 0..n_heads {
        let w_row = &gate_w[h_idx * h..(h_idx + 1) * h];
        let mut dot = 0.0f32;
        for i in 0..h {
            dot += w_row[i] * xn_raw[i];
        }
        let g = sigmoid_f32(dot);
        let dst = &mut attn_out[h_idx * hd..(h_idx + 1) * hd];
        for v in dst {
            *v *= g;
        }
    }
}

#[inline]
fn add_post_norm_residual_rows(
    h_rows: &mut [f32],
    delta_rows: &[f32],
    post_norm: Option<&[f32]>,
    eps: f32,
    mult: f32,
    tmp_rows: &mut [f32],
) {
    if let Some(norm_w) = post_norm {
        let h = norm_w.len();
        let rows = h_rows.len() / h;
        for r in 0..rows {
            rms_norm_into(
                &delta_rows[r * h..(r + 1) * h],
                norm_w,
                eps,
                &mut tmp_rows[r * h..(r + 1) * h],
            );
        }
        add_residual_inplace(h_rows, &tmp_rows[..rows * h], mult);
    } else {
        add_residual_inplace(h_rows, delta_rows, mult);
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum RopeScaling {
    None,
    Llama3 {
        factor: f64,
        low_freq_factor: f64,
        high_freq_factor: f64,
        original_max_position_embeddings: f64,
    },
    Yarn {
        factor: f64,
        original_max_position_embeddings: f64,
        beta_fast: f64,
        beta_slow: f64,
        attention_factor: f64,
        truncate: bool,
    },
}

fn yarn_get_mscale(scale: f64, mscale: f64) -> f64 {
    if scale <= 1.0 {
        1.0
    } else {
        0.1 * mscale * scale.ln() + 1.0
    }
}

impl RopeScaling {
    fn from_config(params: &serde_json::Map<String, Value>, field_name: &str) -> Result<Self> {
        let mut rope_type = None;
        for key in ["rope_type", "type"] {
            let Some(value) = params.get(key) else {
                continue;
            };
            let kind = value
                .as_str()
                .ok_or_else(|| ExtRuntimeError::Validation(format!("{key} must be a string")))?;
            if !matches!(kind, "default" | "llama3" | "yarn") {
                return Err(ExtRuntimeError::Validation(format!(
                    "unsupported rope_type '{kind}'"
                )));
            }
            if rope_type.is_some_and(|previous| previous != kind) {
                return Err(ExtRuntimeError::Validation(
                    "conflicting rope_type and type".into(),
                ));
            }
            rope_type = Some(kind);
        }
        let rope_type = rope_type.ok_or_else(|| {
            ExtRuntimeError::Validation(format!("{field_name} must specify rope_type or type"))
        })?;
        let allowed_keys: &[&str] = match rope_type {
            "llama3" => &[
                "rope_type",
                "type",
                "factor",
                "low_freq_factor",
                "high_freq_factor",
                "original_max_position_embeddings",
                "rope_theta",
                "partial_rotary_factor",
            ],
            "yarn" => &[
                "rope_type",
                "type",
                "factor",
                "original_max_position_embeddings",
                "beta_fast",
                "beta_slow",
                "attention_factor",
                "mscale",
                "mscale_all_dim",
                "truncate",
                "rope_theta",
                "partial_rotary_factor",
            ],
            _ => &[
                "rope_type",
                "type",
                "rope_theta",
                "partial_rotary_factor",
                "mrope_interleaved",
                "mrope_section",
            ],
        };
        for key in params.keys() {
            if !allowed_keys.contains(&key.as_str()) {
                return Err(ExtRuntimeError::Validation(format!(
                    "unsupported RoPE parameter '{key}'"
                )));
            }
        }
        if rope_type == "yarn" {
            let factor = config_f64(params.get("factor"), "factor")?.ok_or_else(|| {
                ExtRuntimeError::Validation("yarn RoPE requires positive factor".into())
            })?;
            let original_max_position_embeddings = config_f64(
                params.get("original_max_position_embeddings"),
                "original_max_position_embeddings",
            )?
            .ok_or_else(|| {
                ExtRuntimeError::Validation(
                    "yarn RoPE requires positive original_max_position_embeddings".into(),
                )
            })?;
            let beta_fast = config_f64(params.get("beta_fast"), "beta_fast")?.unwrap_or(32.0);
            let beta_slow = config_f64(params.get("beta_slow"), "beta_slow")?.unwrap_or(1.0);
            let mscale = config_f64(params.get("mscale"), "mscale")?;
            let mscale_all_dim = config_f64(params.get("mscale_all_dim"), "mscale_all_dim")?;
            let attention_factor =
                match config_f64(params.get("attention_factor"), "attention_factor")? {
                    Some(v) => v,
                    None => match (mscale, mscale_all_dim) {
                        (Some(m), Some(ma)) if m != 0.0 && ma != 0.0 => {
                            yarn_get_mscale(factor, m) / yarn_get_mscale(factor, ma)
                        }
                        _ => yarn_get_mscale(factor, 1.0),
                    },
                };
            let truncate = params
                .get("truncate")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            if factor <= 0.0
                || !factor.is_finite()
                || original_max_position_embeddings <= 0.0
                || !original_max_position_embeddings.is_finite()
                || beta_fast <= 0.0
                || !beta_fast.is_finite()
                || beta_slow <= 0.0
                || !beta_slow.is_finite()
                || attention_factor <= 0.0
                || !attention_factor.is_finite()
            {
                return Err(ExtRuntimeError::Validation(
                    "yarn RoPE parameters must be finite and positive".into(),
                ));
            }
            return Ok(Self::Yarn {
                factor,
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
                attention_factor,
                truncate,
            });
        }
        if rope_type != "llama3" {
            return Ok(Self::None);
        }
        let number = |key, default| -> Result<f64> {
            let number = config_f64(params.get(key), key)?.unwrap_or(default);
            if number <= 0.0 || !number.is_finite() {
                return Err(ExtRuntimeError::Validation(format!(
                    "llama3 RoPE {key} must be finite and positive"
                )));
            }
            Ok(number)
        };
        let factor = number("factor", 8.0)?;
        let low_freq_factor = number("low_freq_factor", 1.0)?;
        let high_freq_factor = number("high_freq_factor", 4.0)?;
        let original_max_position_embeddings = number("original_max_position_embeddings", 8192.0)?;
        if high_freq_factor <= low_freq_factor {
            return Err(ExtRuntimeError::Validation(
                "llama3 RoPE high_freq_factor must exceed low_freq_factor".into(),
            ));
        }
        Ok(Self::Llama3 {
            factor,
            low_freq_factor,
            high_freq_factor,
            original_max_position_embeddings,
        })
    }

    fn llama3_inv_freq(self, theta: f64, exponent: f64) -> Option<f32> {
        let Self::Llama3 {
            factor,
            low_freq_factor,
            high_freq_factor,
            original_max_position_embeddings: original,
        } = self
        else {
            return None;
        };
        // Transformers computes the power, reciprocal and scaling as FP32 tensors.
        // Retain each rounding step since long contexts amplify differences in the phase.
        let base_inv = (f64::from(theta as f32).powf(f64::from(exponent as f32)) as f32).recip();
        let wavelen = std::f32::consts::TAU * base_inv.recip();
        let low_wavelen = (original / low_freq_factor) as f32;
        let high_wavelen = (original / high_freq_factor) as f32;
        let factor = factor as f32;
        let inv_freq = if wavelen < high_wavelen {
            base_inv
        } else if wavelen > low_wavelen {
            base_inv / factor
        } else {
            let smooth = (original as f32 * wavelen.recip() - low_freq_factor as f32)
                / (high_freq_factor - low_freq_factor) as f32;
            (1.0 - smooth) * base_inv / factor + smooth * base_inv
        };
        Some(inv_freq)
    }
}

/// Rotate `(head[i], head[i + rotary_dim/2])` within the rotary part of each attention head.
struct PartialRopeTable {
    head_dim: usize,
    rot_half: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl PartialRopeTable {
    fn new(
        max_seq: usize,
        head_dim: usize,
        rotary_dim: usize,
        theta: f64,
        scaling: RopeScaling,
    ) -> Result<Self> {
        let rot_half = rotary_dim / 2;
        let len = checked_dimension(max_seq.checked_mul(rot_half), "RoPE table")?;
        let mut cos = zeroed_f32(len, "RoPE cosine table")?;
        let mut sin = zeroed_f32(len, "RoPE sine table")?;
        let yarn_params = match scaling {
            RopeScaling::Yarn {
                factor,
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
                attention_factor,
                truncate,
            } => {
                let dim_f = rotary_dim as f64;
                let find_corr = |rot: f64| {
                    (dim_f
                        * (original_max_position_embeddings / (rot * std::f64::consts::TAU)).ln())
                        / (2.0 * theta.ln())
                };
                let mut low = find_corr(beta_fast);
                let mut high = find_corr(beta_slow);
                if truncate {
                    low = low.floor();
                    high = high.ceil();
                }
                low = low.max(0.0);
                high = high.min(dim_f - 1.0);
                if (high - low).abs() == 0.0 {
                    high += 0.001;
                }
                Some((factor, low, high, attention_factor))
            }
            _ => None,
        };
        for i in 0..rot_half {
            let exponent = 2.0 * i as f64 / rotary_dim as f64;
            let scaled = scaling.llama3_inv_freq(theta, exponent);
            if scaled.is_some_and(|freq| !freq.is_finite()) {
                return Err(ExtRuntimeError::Validation(
                    "llama3 RoPE inverse frequency must be finite".into(),
                ));
            }
            let (base_inv, attn_scale) = if let Some((factor, low, high, attention_factor)) =
                yarn_params
            {
                let pos_freq = f64::from(theta as f32).powf(f64::from(exponent as f32)) as f32;
                let inv_extrap = pos_freq.recip();
                let inv_interp = (factor as f32 * pos_freq).recip();
                let linear = ((i as f32 - low as f32) / (high as f32 - low as f32)).clamp(0.0, 1.0);
                let extrap_factor = 1.0 - linear;
                let inv_f = inv_interp * (1.0 - extrap_factor) + inv_extrap * extrap_factor;
                if !inv_f.is_finite() {
                    return Err(ExtRuntimeError::Validation(
                        "yarn RoPE inverse frequency must be finite".into(),
                    ));
                }
                (f64::from(inv_f), attention_factor)
            } else if scaled.is_none() {
                (theta.powf(exponent).recip(), 1.0)
            } else {
                (0.0, 1.0)
            };
            for pos in 0..max_seq {
                let angle = match scaled {
                    Some(inv_freq) => f64::from(pos as f32 * inv_freq),
                    None if yarn_params.is_some() => f64::from(pos as f32 * base_inv as f32),
                    None => pos as f64 * base_inv,
                };
                cos[pos * rot_half + i] = (angle.cos() * attn_scale) as f32;
                sin[pos * rot_half + i] = (angle.sin() * attn_scale) as f32;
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
        let hd = self.head_dim;
        let half = self.rot_half;
        if half == 0 {
            return;
        }
        let cs = &self.cos[pos * half..(pos + 1) * half];
        let sn = &self.sin[pos * half..(pos + 1) * half];
        crate::host_simd::rope_apply_inplace(x, hd, half, half, cs, sn);
    }

    /// LFM3 zero-tail partial RoPE: keeps full `head_dim / 2` pairing (`x[i], x[i + head_dim/2]`),
    /// uses `theta^(-2i / head_dim)` for `i < rope_angles`, and leaves `i >= rope_angles` unrotated.
    fn new_zero_tail(
        max_seq: usize,
        head_dim: usize,
        partial_rotary_factor: f64,
        theta: f64,
    ) -> Result<Self> {
        let half = head_dim / 2;
        let rope_angles = (((partial_rotary_factor * head_dim as f64) as usize) / 2).min(half);
        let len = checked_dimension(max_seq.checked_mul(half), "RoPE table")?;
        let mut cos = zeroed_f32(len, "RoPE cosine table")?;
        let mut sin = zeroed_f32(len, "RoPE sine table")?;
        for i in 0..half {
            let inv_freq = if i < rope_angles {
                let exponent = 2.0 * i as f64 / head_dim as f64;
                (f64::from(theta as f32).powf(f64::from(exponent as f32)) as f32).recip()
            } else {
                0.0f32
            };
            for pos in 0..max_seq {
                let angle = f64::from(pos as f32 * inv_freq);
                cos[pos * half + i] = angle.cos() as f32;
                sin[pos * half + i] = angle.sin() as f32;
            }
        }
        Ok(Self {
            head_dim,
            rot_half: half,
            cos,
            sin,
        })
    }
}

// ============================================================================
// Configuration & Chat Formatting
// ============================================================================

fn config_usize(config: &Value, key: &str) -> Result<Option<usize>> {
    config
        .get(key)
        .map(|value| {
            value
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| {
                    ExtRuntimeError::Validation(format!(
                        "config field '{key}' must be an unsigned integer"
                    ))
                })
        })
        .transpose()
}

fn config_f64(value: Option<&Value>, key: &str) -> Result<Option<f64>> {
    value
        .map(|value| {
            value.as_f64().ok_or_else(|| {
                ExtRuntimeError::Validation(format!("config field '{key}' must be a number"))
            })
        })
        .transpose()
}

#[derive(Debug, Clone, Copy, Default)]
struct GdnConfig {
    num_value_heads: usize,
    key_head_dim: usize,
    value_head_dim: usize,
    conv_kernel_dim: usize,
    value_heads_per_key: usize,
    key_dim: usize,
    val_dim: usize,
    conv_dim: usize,
    in_proj_dim: usize,
    ab_len: usize,
    conv_len: usize,
    conv_hist_len: usize,
    state_len: usize,
}

impl GdnConfig {
    fn from_config(config: &Value, hidden_size: usize) -> Result<Self> {
        Self::new(
            hidden_size,
            config_usize(config, "linear_num_key_heads")?.unwrap_or(0),
            config_usize(config, "linear_num_value_heads")?.unwrap_or(0),
            config_usize(config, "linear_key_head_dim")?.unwrap_or(0),
            config_usize(config, "linear_value_head_dim")?.unwrap_or(0),
            config_usize(config, "linear_conv_kernel_dim")?.unwrap_or(4),
        )
    }

    fn new(
        hidden_size: usize,
        num_key_heads: usize,
        num_value_heads: usize,
        key_head_dim: usize,
        value_head_dim: usize,
        conv_kernel_dim: usize,
    ) -> Result<Self> {
        for (name, dim) in [
            ("linear_num_key_heads", num_key_heads),
            ("linear_num_value_heads", num_value_heads),
            ("linear_key_head_dim", key_head_dim),
            ("linear_value_head_dim", value_head_dim),
            ("linear_conv_kernel_dim", conv_kernel_dim),
        ] {
            if dim == 0 {
                return Err(ExtRuntimeError::Validation(format!(
                    "{name} must be positive"
                )));
            }
        }
        if !num_value_heads.is_multiple_of(num_key_heads) {
            return Err(ExtRuntimeError::Validation(
                "linear_num_value_heads must be divisible by linear_num_key_heads".into(),
            ));
        }
        let key_dim =
            checked_dimension(num_key_heads.checked_mul(key_head_dim), "GDN key dimension")?;
        let val_dim = checked_dimension(
            num_value_heads.checked_mul(value_head_dim),
            "GDN value dimension",
        )?;
        let conv_dim = checked_dimension(
            key_dim.checked_mul(2).and_then(|n| n.checked_add(val_dim)),
            "GDN convolution dimension",
        )?;
        Ok(Self {
            num_value_heads,
            key_head_dim,
            value_head_dim,
            conv_kernel_dim,
            value_heads_per_key: num_value_heads / num_key_heads,
            key_dim,
            val_dim,
            conv_dim,
            in_proj_dim: checked_dimension(
                conv_dim.checked_add(val_dim),
                "GDN fused projection dimension",
            )?,
            ab_len: checked_dimension(
                num_value_heads.checked_mul(hidden_size),
                "GDN gate weights",
            )?,
            conv_len: checked_dimension(
                conv_dim.checked_mul(conv_kernel_dim),
                "GDN convolution weights",
            )?,
            conv_hist_len: checked_dimension(
                conv_dim.checked_mul(conv_kernel_dim - 1),
                "GDN convolution history",
            )?,
            state_len: checked_dimension(val_dim.checked_mul(key_head_dim), "GDN state")?,
        })
    }
}

#[derive(Debug, Clone)]
struct QwenLlamaPackConfig {
    model_name: String,
    arch_family: ArchFamily,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_loops: usize,
    skip_loop_final_norm: bool,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    rope_theta: f64,
    rope_scaling: RopeScaling,
    partial_rotary_factor: f64,
    sliding_window: Option<usize>,
    sliding_rope_theta: Option<f64>,
    sliding_rope_scaling: RopeScaling,
    sliding_partial_rotary_factor: f64,
    zero_tail_rope: bool,
    rms_norm_eps: f32,
    embedding_multiplier: f32,
    residual_multiplier: f32,
    attention_multiplier: Option<f32>,
    logits_scaling: f32,
    layer_rope_theta: Vec<f64>,
    post_norm_eps: Option<f32>,
    qk_scale_factor: Option<f32>,
    output_multiplier: Option<f32>,
    final_logit_softcapping: Option<f32>,
    attn_output_gate: bool,
    layer_types: Vec<String>,
    conv_l_cache: usize,
    q_dim: usize,
    q_proj_out_dim: usize,
    kv_dim: usize,
    qkv_proj_dim: usize,
    gate_up_dim: usize,
    gdn: Option<GdnConfig>,
    bos_token_id: Option<u32>,
    eos_token_ids: Vec<u32>,
}

/// A reduced probe pack can omit layers, host tables and the tokenizer. The tokenizer
/// only contributes stop IDs to the config, never dimensions.
pub(crate) fn qwen_llama_arena_requirements(
    reader: &MxqPackArchive,
    arch: &XyloArch,
) -> Result<(usize, usize)> {
    QwenLlamaPackConfig::from_pack(reader, arch, None)?.arena_requirements(reader)
}

impl QwenLlamaPackConfig {
    fn arena_requirements(&self, reader: &MxqPackArchive) -> Result<(usize, usize)> {
        let gdn = self.gdn.unwrap_or_default();
        let a16_scale = if reader.has_required_feature(FEATURE_A16_S8S8_V1) {
            2
        } else {
            1
        };
        let base_max_in = checked_arena_bytes(
            self.hidden_size
                .max(self.intermediate_size)
                .max(self.q_dim)
                .max(gdn.val_dim),
            // W6 planes double the input channels (`[4q ; q]`).
            a16_scale
                * if reader.has_required_feature(FEATURE_W6_PLANES_V1) {
                    2
                } else {
                    1
                },
            "Qwen/Llama input arena",
        )?;
        let short_conv_out = if self.conv_l_cache > 0 {
            self.hidden_size.saturating_mul(3)
        } else {
            0
        };
        let base_max_out = checked_arena_bytes(
            self.vocab_size
                .max(self.gate_up_dim)
                .max(self.qkv_proj_dim)
                .max(gdn.in_proj_dim)
                .max(short_conv_out),
            a16_scale,
            "Qwen/Llama output arena",
        )?;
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
        if !top.is_object() {
            return Err(ExtRuntimeError::Validation(
                "config.json must be an object".into(),
            ));
        }
        let text_config = top.get("text_config").filter(|x| x.is_object());
        let v = text_config.unwrap_or(&top);
        let configs = [Some(&top), text_config];
        for config in configs.into_iter().flatten() {
            for (key, value) in config.as_object().into_iter().flatten() {
                if !value.is_null()
                    && (key.contains("rope_scaling") || key.contains("rope_parameters"))
                    && !matches!(key.as_str(), "rope_scaling" | "rope_parameters")
                {
                    return Err(ExtRuntimeError::Validation(format!(
                        "unsupported RoPE scaling key '{key}'"
                    )));
                }
            }
        }

        let get_usize = |key: &str, fallback: Option<u32>| -> Result<usize> {
            config_usize(v, key)?
                .or_else(|| fallback.map(|x| x as usize))
                .ok_or_else(|| {
                    ExtRuntimeError::Validation(format!("missing required config field '{key}'"))
                })
        };

        let hidden_size = get_usize("hidden_size", arch.hidden_size)?;
        let mut intermediate_size = get_usize("intermediate_size", arch.intermediate_size)?;
        if v.get("block_auto_adjust_ff_dim")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            let ff = (intermediate_size * 2) / 3;
            let mult = config_usize(v, "block_multiple_of")?.unwrap_or(256).max(1);
            intermediate_size = mult * ff.div_ceil(mult);
        }
        let num_hidden_layers = get_usize("num_hidden_layers", arch.num_hidden_layers)?;
        let loop_loss_weights_len = match v.get("loop_loss_weights") {
            None | Some(Value::Null) => 0,
            Some(Value::Array(arr)) => arr.len(),
            Some(_) => {
                return Err(ExtRuntimeError::Validation(
                    "config field 'loop_loss_weights' must be an array".into(),
                ));
            }
        };
        let num_loops = if loop_loss_weights_len > 0 {
            loop_loss_weights_len + 1
        } else {
            config_usize(v, "num_loops")?.unwrap_or(1)
        };
        if num_loops == 0 {
            return Err(ExtRuntimeError::Validation(
                "num_loops must be positive".into(),
            ));
        }
        let skip_loop_final_norm = v
            .get("skip_loop_final_norm")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let num_attention_heads = get_usize("num_attention_heads", arch.num_attention_heads)?;
        let num_key_value_heads = config_usize(v, "num_key_value_heads")?
            .or_else(|| arch.num_key_value_heads.map(|x| x as usize))
            .unwrap_or(num_attention_heads);
        let head_dim = config_usize(v, "head_dim")?
            .or_else(|| arch.head_dim.map(|x| x as usize))
            .unwrap_or_else(|| hidden_size.checked_div(num_attention_heads).unwrap_or(0));
        let vocab_size = get_usize("vocab_size", arch.vocab_size)?;
        for (name, dim) in [
            ("vocab_size", vocab_size),
            ("hidden_size", hidden_size),
            ("intermediate_size", intermediate_size),
            ("num_attention_heads", num_attention_heads),
            ("num_key_value_heads", num_key_value_heads),
            ("head_dim", head_dim),
        ] {
            if dim == 0 {
                return Err(ExtRuntimeError::Validation(format!(
                    "{name} must be positive"
                )));
            }
        }
        if !head_dim.is_multiple_of(2) {
            return Err(ExtRuntimeError::Validation("head_dim must be even".into()));
        }
        if !num_attention_heads.is_multiple_of(num_key_value_heads) {
            return Err(ExtRuntimeError::Validation(
                "num_attention_heads must be divisible by num_key_value_heads".into(),
            ));
        }

        // Support both flat `rope_parameters` and per-attention-type nested
        // `rope_parameters: { "full_attention": {...}, "sliding_attention": {...} }`
        // (Kanana-2 Tiny / Gemma3 pattern).
        let mut rope_params_full: Option<(&Value, RopeScaling)> = None;
        let mut rope_params_sliding: Option<(&Value, RopeScaling)> = None;
        for value in configs
            .into_iter()
            .flatten()
            .filter_map(|c| c.get("rope_parameters"))
        {
            match value {
                Value::Null => {
                    rope_params_full = None;
                    rope_params_sliding = None;
                }
                Value::Object(fields) => {
                    let is_nested = fields.contains_key("full_attention")
                        || fields.contains_key("sliding_attention");
                    if is_nested {
                        for k in fields.keys() {
                            if !matches!(k.as_str(), "full_attention" | "sliding_attention") {
                                return Err(ExtRuntimeError::Validation(format!(
                                    "unsupported nested rope_parameters key '{k}'"
                                )));
                            }
                        }
                        if let Some(sub) = fields.get("full_attention") {
                            let sub_obj = sub.as_object().ok_or_else(|| {
                                ExtRuntimeError::Validation(
                                    "rope_parameters.full_attention must be an object".into(),
                                )
                            })?;
                            rope_params_full = Some((
                                sub,
                                RopeScaling::from_config(
                                    sub_obj,
                                    "rope_parameters.full_attention",
                                )?,
                            ));
                        }
                        if let Some(sub) = fields.get("sliding_attention") {
                            let sub_obj = sub.as_object().ok_or_else(|| {
                                ExtRuntimeError::Validation(
                                    "rope_parameters.sliding_attention must be an object".into(),
                                )
                            })?;
                            rope_params_sliding = Some((
                                sub,
                                RopeScaling::from_config(
                                    sub_obj,
                                    "rope_parameters.sliding_attention",
                                )?,
                            ));
                        }
                    } else {
                        rope_params_full =
                            Some((value, RopeScaling::from_config(fields, "rope_parameters")?));
                        rope_params_sliding = None;
                    }
                }
                _ => {
                    return Err(ExtRuntimeError::Validation(
                        "rope_parameters must be an object".into(),
                    ));
                }
            }
        }
        let mut scaling_params: Option<(&Value, RopeScaling)> = None;
        for value in configs
            .into_iter()
            .flatten()
            .filter_map(|c| c.get("rope_scaling"))
        {
            scaling_params = match value {
                Value::Null => None,
                Value::Object(fields) => {
                    Some((value, RopeScaling::from_config(fields, "rope_scaling")?))
                }
                _ => {
                    return Err(ExtRuntimeError::Validation(
                        "rope_scaling must be an object".into(),
                    ));
                }
            };
        }
        if let (Some((_, parameters)), Some((_, scaling))) = (rope_params_full, scaling_params)
            && parameters != scaling
        {
            return Err(ExtRuntimeError::Validation(
                "conflicting rope_scaling and rope_parameters".into(),
            ));
        }
        let rope_field = |key: &str| {
            rope_params_full
                .and_then(|(params, _)| params.get(key))
                .or_else(|| scaling_params.and_then(|(params, _)| params.get(key)))
                .or_else(|| v.get(key))
                .or_else(|| top.get(key))
        };
        let rope_scaling = scaling_params
            .or(rope_params_full)
            .map_or(RopeScaling::None, |(_, scaling)| scaling);
        let rope_theta = config_f64(rope_field("rope_theta"), "rope_theta")?
            .or(arch.rope_theta)
            .unwrap_or(500_000.0);
        let partial_rotary_factor =
            config_f64(rope_field("partial_rotary_factor"), "partial_rotary_factor")?
                .unwrap_or(1.0);
        let use_sliding_window = v
            .get("use_sliding_window")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(true);
        let sliding_window = if use_sliding_window {
            config_usize(v, "sliding_window")?.filter(|&w| w > 0)
        } else {
            None
        };
        let (sliding_rope_theta, sliding_rope_scaling, sliding_partial_rotary_factor) =
            if let Some((sub, sc)) = rope_params_sliding {
                let stheta = config_f64(sub.get("rope_theta"), "sliding_attention.rope_theta")?
                    .unwrap_or(rope_theta);
                let top_prf = config_f64(v.get("partial_rotary_factor"), "partial_rotary_factor")?
                    .unwrap_or(1.0);
                let sprf = config_f64(
                    sub.get("partial_rotary_factor"),
                    "sliding_attention.partial_rotary_factor",
                )?
                .unwrap_or(top_prf);
                if stheta <= 0.0 || !stheta.is_finite() {
                    return Err(ExtRuntimeError::Validation(
                        "sliding_attention.rope_theta must be finite and positive".into(),
                    ));
                }
                if !(sprf > 0.0 && sprf <= 1.0) {
                    return Err(ExtRuntimeError::Validation(
                        "sliding_attention.partial_rotary_factor must be in (0, 1]".into(),
                    ));
                }
                (Some(stheta), sc, sprf)
            } else {
                (None, RopeScaling::None, partial_rotary_factor)
            };
        let zero_tail_rope = v
            .get("model_type")
            .and_then(Value::as_str)
            .is_some_and(|s| s.eq_ignore_ascii_case("lfm3"));
        let rms_norm_eps = config_f64(
            v.get("rms_norm_eps").or_else(|| v.get("norm_eps")),
            "rms_norm_eps",
        )?
        .or(arch.rms_norm_eps)
        .unwrap_or(1e-5) as f32;
        if rms_norm_eps <= 0.0 || !rms_norm_eps.is_finite() {
            return Err(ExtRuntimeError::Validation(
                "rms_norm_eps must be finite and positive".into(),
            ));
        }
        if rope_theta <= 0.0 || !rope_theta.is_finite() {
            return Err(ExtRuntimeError::Validation(
                "rope_theta must be finite and positive".into(),
            ));
        }
        if !(partial_rotary_factor > 0.0 && partial_rotary_factor <= 1.0) {
            return Err(ExtRuntimeError::Validation(
                "partial_rotary_factor must be in (0, 1]".into(),
            ));
        }
        let positive_f32 = |key: &str, default: f32| -> Result<f32> {
            let val = config_f64(v.get(key), key)?.map_or(default, |x| x as f32);
            if !(val > 0.0 && val.is_finite()) {
                return Err(ExtRuntimeError::Validation(format!(
                    "{key} must be finite and positive"
                )));
            }
            Ok(val)
        };
        let embedding_multiplier = positive_f32("embedding_multiplier", 1.0)?;
        let residual_multiplier = positive_f32("residual_multiplier", 1.0)?;
        let attention_multiplier =
            match config_f64(v.get("attention_multiplier"), "attention_multiplier")? {
                Some(val) => {
                    let s = val as f32;
                    if !(s > 0.0 && s.is_finite()) {
                        return Err(ExtRuntimeError::Validation(
                            "attention_multiplier must be finite and positive".into(),
                        ));
                    }
                    Some(s)
                }
                None => None,
            };
        let logits_scaling = positive_f32("logits_scaling", 1.0)?;
        // Hugging Face configs write `null` for a setting that a model does not use.
        let given = |key: &str| v.get(key).filter(|value| !value.is_null());
        let layer_rope_theta: Vec<f64> = match v.get("layer_rope_theta") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(arr)) => arr
                .iter()
                .map(|x| {
                    let t = x.as_f64().ok_or_else(|| {
                        ExtRuntimeError::Validation(
                            "layer_rope_theta entries must be numbers".into(),
                        )
                    })?;
                    if !t.is_finite() || t < 0.0 {
                        return Err(ExtRuntimeError::Validation(
                            "layer_rope_theta entries must be finite and non-negative".into(),
                        ));
                    }
                    Ok(t)
                })
                .collect::<Result<Vec<f64>>>()?,
            Some(_) => {
                return Err(ExtRuntimeError::Validation(
                    "layer_rope_theta must be an array".into(),
                ));
            }
        };
        let post_norm_eps = match config_f64(given("post_norm_eps"), "post_norm_eps")? {
            Some(val) => {
                let s = val as f32;
                if !(s > 0.0 && s.is_finite()) {
                    return Err(ExtRuntimeError::Validation(
                        "post_norm_eps must be finite and positive".into(),
                    ));
                }
                Some(s)
            }
            None if arch.family == ArchFamily::MuseGlimmer => Some(1e-8),
            None => None,
        };
        let qk_scale_factor = match config_f64(given("qk_scale_factor"), "qk_scale_factor")? {
            Some(val) => {
                let s = val as f32;
                if !(s > 0.0 && s.is_finite()) {
                    return Err(ExtRuntimeError::Validation(
                        "qk_scale_factor must be finite and positive".into(),
                    ));
                }
                Some(s)
            }
            None => None,
        };
        let output_multiplier = match config_f64(given("output_multiplier"), "output_multiplier")? {
            Some(val) => {
                let s = val as f32;
                if !(s > 0.0 && s.is_finite()) {
                    return Err(ExtRuntimeError::Validation(
                        "output_multiplier must be finite and positive".into(),
                    ));
                }
                Some(s)
            }
            None => None,
        };
        let final_logit_softcapping =
            match config_f64(given("final_logit_softcapping"), "final_logit_softcapping")? {
                Some(val) => {
                    let s = val as f32;
                    if !(s > 0.0 && s.is_finite()) {
                        return Err(ExtRuntimeError::Validation(
                            "final_logit_softcapping must be finite and positive".into(),
                        ));
                    }
                    Some(s)
                }
                None => None,
            };

        let is_q35 = arch.family == ArchFamily::Qwen3_5;
        // Muse Glimmer has its gate in a projection of its own.
        let attn_output_gate = arch.family != ArchFamily::MuseGlimmer
            && v.get("attn_output_gate")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(is_q35);
        let layer_types: Vec<String> = v
            .get("layer_types")
            .map(|value| serde_json::from_value(value.clone()))
            .transpose()
            .map_err(|e| ExtRuntimeError::Validation(format!("layer_types: {e}")))?
            .unwrap_or_default();
        let has_short_conv = layer_types.iter().any(|kind| kind == "conv");
        let conv_l_cache = if has_short_conv {
            let k = config_usize(v, "conv_L_cache")?.unwrap_or(3);
            if k == 0 {
                return Err(ExtRuntimeError::Validation(
                    "conv_L_cache must be positive".into(),
                ));
            }
            k
        } else {
            0
        };
        let gdn = layer_types
            .iter()
            .any(|kind| kind == "linear_attention")
            .then(|| GdnConfig::from_config(v, hidden_size))
            .transpose()?;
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
            "QKV dimension",
        )?;
        let gate_up_dim = checked_dimension(intermediate_size.checked_mul(2), "gate/up dimension")?;

        let bos_token_id = v
            .get("bos_token_id")
            .or_else(|| top.get("bos_token_id"))
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as u32)
            .or(arch.bos_token_id);

        let mut eos_token_ids: Vec<u32> = Vec::new();
        let mut push_eos = |id: u32| {
            if !eos_token_ids.contains(&id) {
                eos_token_ids.push(id);
            }
        };
        match v.get("eos_token_id").or_else(|| top.get("eos_token_id")) {
            Some(serde_json::Value::Number(n)) => {
                if let Some(id) = n.as_u64() {
                    push_eos(id as u32);
                }
            }
            Some(serde_json::Value::Array(arr)) => {
                for item in arr {
                    if let Some(id) = item.as_u64() {
                        push_eos(id as u32);
                    }
                }
            }
            _ => {}
        }
        for &id in &arch.eos_token_ids {
            push_eos(id);
        }
        if let Some(tok) = tokenizer {
            extend_text_eos(tok, &mut eos_token_ids);
        }
        // The turn ends with <|eot|>, which config.json does not list. A private message ends with
        // <|eom|> and the turn goes on.
        if arch.family == ArchFamily::MuseGlimmer
            && let Some(id) = tokenizer.and_then(|tok| tok.token_id("<|eot|>"))
            && !eos_token_ids.contains(&id)
        {
            eos_token_ids.push(id);
        }
        extend_generation_eos(reader, &mut eos_token_ids)?;

        let model_name = arch
            .model_name
            .clone()
            .or_else(|| {
                top.get("_name_or_path")
                    .or_else(|| top.get("model_name"))
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_string)
            })
            .unwrap_or_else(|| format!("{:?}", arch.family));

        Ok(Self {
            model_name,
            arch_family: arch.family,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_loops,
            skip_loop_final_norm,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            vocab_size,
            rope_theta,
            rope_scaling,
            partial_rotary_factor,
            sliding_window,
            sliding_rope_theta,
            sliding_rope_scaling,
            sliding_partial_rotary_factor,
            zero_tail_rope,
            rms_norm_eps,
            embedding_multiplier,
            residual_multiplier,
            attention_multiplier,
            logits_scaling,
            layer_rope_theta,
            post_norm_eps,
            qk_scale_factor,
            output_multiplier,
            final_logit_softcapping,
            attn_output_gate,
            layer_types,
            conv_l_cache,
            q_dim,
            q_proj_out_dim,
            kv_dim,
            qkv_proj_dim,
            gate_up_dim,
            gdn,
            bos_token_id,
            eos_token_ids,
        })
    }

    fn is_linear_attn_layer(&self, l: usize) -> bool {
        self.layer_types
            .get(l)
            .is_some_and(|t| t == "linear_attention")
    }

    fn is_short_conv_layer(&self, l: usize) -> bool {
        self.layer_types.get(l).is_some_and(|t| t == "conv")
    }

    fn is_sliding_attn_layer(&self, l: usize) -> bool {
        self.layer_types
            .get(l)
            .is_some_and(|t| t == "sliding_attention")
    }

    /// These parts are optional in other models. Without one of them a Muse Glimmer pack would run
    /// and give wrong text, so refuse it before the device opens.
    fn require_muse_glimmer_parts(&self, reader: &MxqPackArchive) -> Result<()> {
        let missing = |what: &str| {
            Err(ExtRuntimeError::Validation(format!(
                "Muse Glimmer pack without {what}"
            )))
        };
        let n = self.num_hidden_layers;
        for (what, present) in [
            ("layers", n > 0),
            ("layer_types for every layer", self.layer_types.len() == n),
            (
                "layer_rope_theta for every layer",
                self.layer_rope_theta.len() == n,
            ),
            ("qk_scale_factor", self.qk_scale_factor.is_some()),
            ("output_multiplier", self.output_multiplier.is_some()),
            (
                "final_logit_softcapping",
                self.final_logit_softcapping.is_some(),
            ),
            (
                "sliding_window",
                self.sliding_window.is_some() || !(0..n).any(|l| self.is_sliding_attn_layer(l)),
            ),
        ] {
            if !present {
                return missing(what);
            }
        }
        if let Some(kind) = self
            .layer_types
            .iter()
            .find(|kind| !matches!(kind.as_str(), "sliding_attention" | "full_attention"))
        {
            return Err(ExtRuntimeError::Validation(format!(
                "Muse Glimmer pack with layer type '{kind}'"
            )));
        }
        // The model uses its list only to switch RoPE on or off, with one theta for all layers.
        if let Some(theta) = self
            .layer_rope_theta
            .iter()
            .find(|&&theta| theta != 0.0 && theta != self.rope_theta)
        {
            return Err(ExtRuntimeError::Validation(format!(
                "Muse Glimmer pack with layer_rope_theta {theta}, but rope_theta {}",
                self.rope_theta
            )));
        }
        let missing_proj = |names: &[&str]| {
            // One fused projection, or all of its parts.
            let (fused, parts) = names.split_first()?;
            let present = has_proj_entry(reader, fused)
                || !parts.is_empty() && parts.iter().all(|part| has_proj_entry(reader, part));
            (!present).then(|| (*fused).to_owned())
        };
        if let Some(name) = missing_proj(&["lm_head"]) {
            return missing(&name);
        }
        for l in 0..n {
            for part in ["attn_gate_bias", "q_norm", "k_norm"] {
                let name = format!("layer_{l:02}_{part}");
                if reader.manifest().find_entry(&name).is_some() {
                    return Err(ExtRuntimeError::Validation(format!(
                        "Muse Glimmer pack with unexpected {name}"
                    )));
                }
            }
            for group in [
                &["qkv_proj", "q_proj", "k_proj", "v_proj"][..],
                &["attn_gate_proj"],
                &["o_proj"],
                &["gate_up_proj", "gate_proj", "up_proj"],
                &["down_proj"],
            ] {
                let names: Vec<String> = group
                    .iter()
                    .map(|role| format!("layer_{l:02}_{role}"))
                    .collect();
                let names: Vec<&str> = names.iter().map(String::as_str).collect();
                if let Some(name) = missing_proj(&names) {
                    return missing(&name);
                }
            }
            for norm in [
                "input_layernorm",
                "post_operator_norm",
                "post_attention_layernorm",
                "post_ffn_norm",
            ] {
                let name = format!("layer_{l:02}_{norm}");
                if reader.manifest().find_entry(&name).is_none() {
                    return missing(&name);
                }
            }
        }
        Ok(())
    }

    fn is_nope_layer(&self, l: usize) -> bool {
        self.layer_rope_theta.get(l).is_some_and(|&t| t <= 0.0)
    }

    fn effective_post_norm_eps(&self) -> f32 {
        self.post_norm_eps.unwrap_or(self.rms_norm_eps)
    }

    fn sliding_window_for_layer(&self, l: usize) -> Option<usize> {
        if self.is_sliding_attn_layer(l) {
            self.sliding_window
        } else {
            None
        }
    }

    fn rotary_dim(&self) -> usize {
        let rdim = (self.head_dim as f64 * self.partial_rotary_factor) as usize;
        rdim.min(self.head_dim) & !1
    }

    fn attn_scale(&self) -> f32 {
        if let Some(m) = self.attention_multiplier {
            m
        } else if let Some(s) = self.qk_scale_factor {
            s * (self.head_dim as f32).sqrt().recip()
        } else {
            (self.head_dim as f32).sqrt().recip()
        }
    }

    fn apply_logit_postproc(&self, logits: &mut [f32]) {
        if self.logits_scaling != 1.0 {
            let inv = self.logits_scaling.recip();
            for v in logits.iter_mut() {
                *v *= inv;
            }
        }
        if let Some(mul) = self.output_multiplier {
            for v in logits.iter_mut() {
                *v *= mul;
            }
        }
        if let Some(cap) = self.final_logit_softcapping
            && cap > 0.0
        {
            let inv = cap.recip();
            for v in logits.iter_mut() {
                *v = cap * crate::portable_math::portable_tanh_f32(*v * inv);
            }
        }
    }

    fn sliding_rotary_dim(&self) -> usize {
        let rdim = (self.head_dim as f64 * self.sliding_partial_rotary_factor) as usize;
        rdim.min(self.head_dim) & !1
    }
}

/// Format a ChatML user turn. When `empty_thought` is true, append an empty thought block so
/// reasoning-capable Qwen3 / Qwen3.5 checkpoints answer directly without emitting a long reasoning trace.
pub fn format_qwen_chat_prompt(user_prompt: &str, empty_thought: bool) -> String {
    if empty_thought {
        format!(
            "<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
    } else {
        format!("<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n")
    }
}

const FIXED_LLAMA3_CHAT_DATE: &str = "26 Jul 2024";

fn is_llama3_chat_date(date: &str) -> bool {
    const MONTHS: [&[u8]; 12] = [
        b"Jan", b"Feb", b"Mar", b"Apr", b"May", b"Jun", b"Jul", b"Aug", b"Sep", b"Oct", b"Nov",
        b"Dec",
    ];
    let bytes = date.as_bytes();
    bytes.len() == 11
        && bytes[2] == b' '
        && bytes[6] == b' '
        && bytes[..2].iter().all(u8::is_ascii_digit)
        && (1..=31).contains(&((bytes[0] - b'0') * 10 + (bytes[1] - b'0')))
        && MONTHS.contains(&&bytes[3..6])
        && bytes[7..].iter().all(u8::is_ascii_digit)
}

fn local_llama3_chat_date_with_tz(tz: Option<&str>) -> Option<String> {
    local_chat_date("+%d %b %Y", tz, is_llama3_chat_date)
}

fn local_chat_date(format: &str, tz: Option<&str>, valid: impl Fn(&str) -> bool) -> Option<String> {
    ["date", "/bin/date", "/usr/bin/date"]
        .into_iter()
        .find_map(|program| {
            let mut command = Command::new(program);
            command.env("LC_ALL", "C").env("LC_TIME", "C").arg(format);
            if let Some(tz) = tz {
                command.env("TZ", tz);
            }
            let output = command.output().ok()?;
            if !output.status.success() {
                return None;
            }
            let stdout = std::str::from_utf8(&output.stdout).ok()?;
            let date = stdout.strip_suffix('\n').unwrap_or(stdout);
            valid(date).then(|| date.to_owned())
        })
}

fn is_iso_date(date: &str) -> bool {
    let bytes = date.as_bytes();
    bytes.len() == 10
        && bytes.iter().enumerate().all(|(i, b)| match i {
            4 | 7 => *b == b'-',
            _ => b.is_ascii_digit(),
        })
}

/// Return today's local date as `YYYY-MM-DD`, or `None` without a working `date` program.
pub(crate) fn current_iso_date() -> Option<String> {
    local_chat_date("+%Y-%m-%d", None, is_iso_date)
}

/// Return today's local date in the Llama 3.2 Instruct template's format.
pub fn current_llama3_chat_date() -> String {
    local_llama3_chat_date_with_tz(None).unwrap_or_else(|| FIXED_LLAMA3_CHAT_DATE.to_owned())
}

/// Format a Llama 3 Instruct user turn with today's local date and open the assistant turn.
pub fn format_llama3_chat_prompt(user_prompt: &str) -> String {
    format_llama3_chat_prompt_with_date(user_prompt, &current_llama3_chat_date())
}

/// Format a Llama 3 Instruct user turn with an explicit date and open the assistant turn.
pub fn format_llama3_chat_prompt_with_date(user_prompt: &str, today_date: &str) -> String {
    let user_prompt = user_prompt.trim();
    let today_date = today_date.trim();
    format!(
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n\
         Cutting Knowledge Date: December 2023\nToday Date: {today_date}\n\n\
         <|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{user_prompt}\
         <|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    )
}

/// Format a Qwen2.5 user turn with its default system message.
pub fn format_qwen25_chat_prompt(user_prompt: &str) -> String {
    format!(
        "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
    )
}

/// Format a Muse Glimmer user turn with the model's default system message.
pub(crate) fn format_muse_glimmer_chat_prompt(user_prompt: &str, date: Option<&str>) -> String {
    let user_prompt = user_prompt
        .replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>");
    let date = date
        .map(str::trim)
        .filter(|date| !date.is_empty())
        .map_or_else(String::new, |date| format!("Current date: {date}.\n\n"));
    format!(
        "<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\n\
         Knowledge cutoff: 2026-02-28.\n\n{date}Reasoning strength: 512.\n\n\
         Use the appropriate recipient for each message:\n\n\
         - \"self\": private reasoning and tool planning.\n\
         - \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n\
         - \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n\
         # Valid recipients: \"self\", \"commentary\", \"user\".<|eot|><|start|>user<|message|>{user_prompt}<|eot|><|start|>assistant"
    )
}

// ============================================================================
// Resident Layer Structures & Incremental Gated DeltaNet State
// ============================================================================

enum QkvProj {
    Fused(ShardedProj),
    Separate {
        q: ShardedProj,
        k: ShardedProj,
        v: ShardedProj,
    },
}

enum GdnInProj {
    Fused(ShardedProj),
    Separate { qkv: ShardedProj, z: ShardedProj },
}

struct FullAttnBlock {
    qkv: QkvProj,
    q_bias: Option<Vec<f32>>,
    k_bias: Option<Vec<f32>>,
    v_bias: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    head_gate: Option<Vec<f32>>,
    attn_gate_proj: Option<ShardedProj>,
    o_proj: ShardedProj,
    o_smooth_inv: Option<Vec<f32>>,
}

struct ShortConvBlock {
    in_proj: ShardedProj, // [h -> 3*h]
    conv1d_w: Vec<f32>,   // [h * conv_k]
    conv_k: usize,
    out_proj: ShardedProj, // [h -> h]
    o_smooth_inv: Option<Vec<f32>>,
}

struct ShortConvRecurrent {
    conv_hist: Vec<f32>, // [h * (conv_k - 1)], channel-major, oldest first
}

impl ShortConvRecurrent {
    fn reset(&mut self) {
        self.conv_hist.fill(0.0);
    }
}

impl ShortConvBlock {
    fn step_into(&self, rec: &mut ShortConvRecurrent, bcx: &[f32], out: &mut [f32]) {
        let h = out.len();
        let k = self.conv_k;
        let hist_w = k - 1;
        let b = &bcx[..h];
        let c = &bcx[h..2 * h];
        let x = &bcx[2 * h..3 * h];
        for ch in 0..h {
            let bx = b[ch] * x[ch];
            let w = &self.conv1d_w[ch * k..(ch + 1) * k];
            let mut acc = w[k - 1] * bx;
            if hist_w > 0 {
                let hslice = &mut rec.conv_hist[ch * hist_w..(ch + 1) * hist_w];
                for j in 0..hist_w {
                    acc += w[j] * hslice[j];
                }
                for j in 0..hist_w - 1 {
                    hslice[j] = hslice[j + 1];
                }
                hslice[hist_w - 1] = bx;
            }
            out[ch] = c[ch] * acc;
        }
    }

    fn step_batch_into(
        &self,
        rec: &mut ShortConvRecurrent,
        rows: usize,
        bcx_rows: &[f32],
        out_rows: &mut [f32],
    ) {
        let h = out_rows.len() / rows.max(1);
        for r in 0..rows {
            self.step_into(
                rec,
                &bcx_rows[r * 3 * h..(r + 1) * 3 * h],
                &mut out_rows[r * h..(r + 1) * h],
            );
        }
    }
}

struct GdnBlock {
    cfg: GdnConfig,
    in_proj: GdnInProj,
    in_proj_a: Vec<f32>, // [hv * h]
    in_proj_b: Vec<f32>, // [hv * h]
    conv1d_w: Vec<f32>,  // [conv_dim * conv_k]
    a_log: Vec<f32>,     // [hv]
    dt_bias: Vec<f32>,   // [hv]
    gdn_norm: Vec<f32>,  // [dv]
    out_proj: ShardedProj,
    o_smooth_inv: Option<Vec<f32>>,
}

/// Mutable Gated DeltaNet recurrence carried across tokens.
struct GdnRecurrent {
    conv_hist: Vec<f32>, // [(conv_k - 1) * conv_dim], oldest first
    state: Vec<f32>,     // [hv * dk * dv]
}

impl GdnRecurrent {
    fn reset(&mut self) {
        self.conv_hist.fill(0.0);
        self.state.fill(0.0);
    }
}

/// Mutable per-layer sequence state, kept apart from the layer weights so a prefill host phase can
/// update one chunk's state while a projection of the same layer runs for another chunk.
enum LayerState {
    Attn(FlatKvCache),
    Gdn(GdnRecurrent),
    ShortConv(ShortConvRecurrent),
}

impl LayerState {
    fn kv(&mut self) -> &mut FlatKvCache {
        match self {
            Self::Attn(kv) => kv,
            _ => unreachable!("full-attention layer without a KV cache"),
        }
    }

    fn gdn(&mut self) -> &mut GdnRecurrent {
        match self {
            Self::Gdn(rec) => rec,
            _ => unreachable!("Gated DeltaNet layer without recurrent state"),
        }
    }

    fn short_conv(&mut self) -> &mut ShortConvRecurrent {
        match self {
            Self::ShortConv(rec) => rec,
            _ => unreachable!("short-conv layer without conv state"),
        }
    }
}

impl GdnBlock {
    /// Execute one incremental Gated DeltaNet token step in float32, matching HF
    /// `Qwen3_5GatedDeltaNet` (`conv1d` k + SiLU -> L2-normed recurrent delta rule -> gated RMSNorm).
    #[allow(clippy::too_many_arguments)]
    fn step_into(
        &self,
        rec: &mut GdnRecurrent,
        xn_raw: &[f32],
        raw_qkv: &[f32],
        z_vec: &[f32],
        eps: f32,
        mixed_buf: &mut [f32],
        out: &mut [f32],
    ) {
        let h = xn_raw.len();
        let GdnConfig {
            key_dim,
            conv_dim,
            num_value_heads: hv,
            key_head_dim: dk,
            value_head_dim: dv,
            conv_kernel_dim: conv_k,
            value_heads_per_key: rep,
            ..
        } = self.cfg;
        let q_scale = (dk as f32).sqrt().recip();
        let hist_slots = conv_k - 1;
        let GdnRecurrent {
            conv_hist,
            state: rec_state,
        } = rec;

        // 1. Causal depthwise conv1d + SiLU, then shift history buffer
        for c in 0..conv_dim {
            let cw = &self.conv1d_w[c * conv_k..(c + 1) * conv_k];
            let mut acc = 0.0f32;
            for (j, &wj) in cw.iter().take(hist_slots).enumerate() {
                acc += conv_hist[j * conv_dim + c] * wj;
            }
            acc += raw_qkv[c] * cw[conv_k - 1];
            mixed_buf[c] = silu_f32(acc);
        }
        if hist_slots > 0 {
            if hist_slots > 1 {
                conv_hist.copy_within(conv_dim.., 0);
            }
            let last_off = (hist_slots - 1) * conv_dim;
            conv_hist[last_off..last_off + conv_dim].copy_from_slice(raw_qkv);
        }

        // History already holds the raw input. Normalize the mixed Q and K heads in place
        // before the value heads share them, leaving the V suffix untouched.
        let (q_all, kv) = mixed_buf.split_at_mut(key_dim);
        let (k_all, values) = kv.split_at_mut(key_dim);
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

        // 2. Parallel recurrent Gated Delta Rule per value head + one-centered gated RMSNorm
        let state_lens = vec![dk * dv; hv];
        let out_lens = vec![dv; hv];
        crate::host_simd::parallel_for_chunks_mut2(
            &mut rec_state[..hv * dk * dv],
            &state_lens,
            &mut out[..hv * dv],
            &out_lens,
            crate::host_simd::attn_thread_cap(),
            |head, state, dst_h| {
                let a_row = &self.in_proj_a[head * h..(head + 1) * h];
                let b_row = &self.in_proj_b[head * h..(head + 1) * h];
                let mut a_val = 0.0f32;
                let mut b_val = 0.0f32;
                for i in 0..h {
                    let x = xn_raw[i];
                    a_val += a_row[i] * x;
                    b_val += b_row[i] * x;
                }

                let kh = head / rep;
                let qn = &q_all[kh * dk..(kh + 1) * dk];
                let kn = &k_all[kh * dk..(kh + 1) * dk];
                let v_raw = &values[head * dv..(head + 1) * dv];
                let z_h = &z_vec[head * dv..(head + 1) * dv];

                let beta = sigmoid_f32(b_val);
                let g = -crate::portable_math::portable_exp_f32(self.a_log[head])
                    * softplus_f32(a_val + self.dt_bias[head]);
                let decay = crate::portable_math::portable_exp_f32(g);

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

                // Pass 1: decay state and project k -> kv_mem in a single cache sweep.
                for (i, &ki) in kn.iter().enumerate() {
                    let row = &mut state[i * dv..(i + 1) * dv];
                    crate::host_simd::gdn_decay_read_row(row, decay, ki, kv_slice);
                }
                for j in 0..dv {
                    kv_slice[j] = (v_raw[j] - kv_slice[j]) * beta;
                }
                // Pass 2: rank-1 delta update and query readout in a single cache sweep.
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
                    dst_h[j] = (y_slice[j] * y_inv * self.gdn_norm[j]) * silu_f32(z_h[j]);
                }
            },
        );
    }

    /// Head-outer parallel batched Gated DeltaNet prefill (`0-ULP` identical to calling
    /// `step_into` for each row `0..rows`). Keeps each head's `dk x dv` state matrix (`64 KiB`)
    /// L1/L2-cache-resident across all `rows` tokens while parallelizing across value heads.
    #[allow(clippy::too_many_arguments)]
    fn step_batch_into(
        &self,
        rec: &mut GdnRecurrent,
        rows: usize,
        xn_raw_rows: &[f32],
        h: usize,
        qkv_src: &[f32],
        qkv_stride: usize,
        z_src: &[f32],
        z_offset: usize,
        z_stride: usize,
        eps: f32,
        out_rows: &mut [f32],
    ) {
        if rows == 0 {
            return;
        }
        let GdnConfig {
            key_dim,
            conv_dim,
            val_dim,
            num_value_heads: hv,
            key_head_dim: dk,
            value_head_dim: dv,
            conv_kernel_dim: conv_k,
            value_heads_per_key: rep,
            ..
        } = self.cfg;
        let hk = hv / rep;
        let q_scale = (dk as f32).sqrt().recip();
        let hist_slots = conv_k - 1;
        let GdnRecurrent {
            conv_hist,
            state: rec_state,
        } = rec;

        // 1. Causal depthwise conv1d + SiLU across all `rows` + pre-normalize Q/K per key head.
        let mut q_norm_all = vec![0.0f32; rows * hk * dk];
        let mut k_norm_all = vec![0.0f32; rows * hk * dk];
        let mut v_all = vec![0.0f32; rows * hv * dv];
        let mut mixed_tmp = vec![0.0f32; conv_dim];
        for r in 0..rows {
            let raw_qkv = &qkv_src[r * qkv_stride..r * qkv_stride + conv_dim];
            for c in 0..conv_dim {
                let cw = &self.conv1d_w[c * conv_k..(c + 1) * conv_k];
                let mut acc = 0.0f32;
                for (j, &wj) in cw.iter().take(hist_slots).enumerate() {
                    acc += conv_hist[j * conv_dim + c] * wj;
                }
                acc += raw_qkv[c] * cw[conv_k - 1];
                mixed_tmp[c] = silu_f32(acc);
            }
            if hist_slots > 0 {
                if hist_slots > 1 {
                    conv_hist.copy_within(conv_dim.., 0);
                }
                let last_off = (hist_slots - 1) * conv_dim;
                conv_hist[last_off..last_off + conv_dim].copy_from_slice(raw_qkv);
            }
            for kh in 0..hk {
                let q_raw = &mixed_tmp[kh * dk..(kh + 1) * dk];
                let k_raw = &mixed_tmp[key_dim + kh * dk..key_dim + (kh + 1) * dk];
                let q_ss: f64 = q_raw.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                let q_inv = ((q_ss + 1e-6).sqrt().recip() as f32) * q_scale;
                let q_dst = &mut q_norm_all[(r * hk + kh) * dk..(r * hk + kh + 1) * dk];
                for i in 0..dk {
                    q_dst[i] = q_raw[i] * q_inv;
                }
                let k_ss: f64 = k_raw.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                let k_inv = (k_ss + 1e-6).sqrt().recip() as f32;
                let k_dst = &mut k_norm_all[(r * hk + kh) * dk..(r * hk + kh + 1) * dk];
                for i in 0..dk {
                    k_dst[i] = k_raw[i] * k_inv;
                }
            }
            v_all[r * val_dim..(r + 1) * val_dim]
                .copy_from_slice(&mixed_tmp[2 * key_dim..2 * key_dim + val_dim]);
        }

        // 2. Parallel head-outer recurrent delta rule: each head keeps its 64 KiB state hot in L1/L2!
        let mut out_by_head = vec![0.0f32; hv * rows * dv];
        let state_lens = vec![dk * dv; hv];
        let head_out_lens = vec![rows * dv; hv];
        crate::host_simd::parallel_for_chunks_mut2(
            &mut rec_state[..hv * dk * dv],
            &state_lens,
            &mut out_by_head,
            &head_out_lens,
            crate::host_simd::attn_thread_cap(),
            |head, state, out_h_all| {
                let a_row = &self.in_proj_a[head * h..(head + 1) * h];
                let b_row = &self.in_proj_b[head * h..(head + 1) * h];
                let neg_exp_a = -crate::portable_math::portable_exp_f32(self.a_log[head]);
                let dt_b = self.dt_bias[head];
                let kh = head / rep;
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

                for r in 0..rows {
                    let xn_raw = &xn_raw_rows[r * h..(r + 1) * h];
                    let mut a_val = 0.0f32;
                    let mut b_val = 0.0f32;
                    for i in 0..h {
                        let x = xn_raw[i];
                        a_val += a_row[i] * x;
                        b_val += b_row[i] * x;
                    }
                    let beta = sigmoid_f32(b_val);
                    let g = neg_exp_a * softplus_f32(a_val + dt_b);
                    let decay = crate::portable_math::portable_exp_f32(g);

                    let qn = &q_norm_all[(r * hk + kh) * dk..(r * hk + kh + 1) * dk];
                    let kn = &k_norm_all[(r * hk + kh) * dk..(r * hk + kh + 1) * dk];
                    let v_raw = &v_all[r * val_dim + head * dv..r * val_dim + (head + 1) * dv];
                    let z_base = r * z_stride + z_offset + head * dv;
                    let z_h = &z_src[z_base..z_base + dv];

                    kv_slice.fill(0.0);
                    for (i, &ki) in kn.iter().enumerate() {
                        let row = &mut state[i * dv..(i + 1) * dv];
                        crate::host_simd::gdn_decay_read_row(row, decay, ki, kv_slice);
                    }
                    for j in 0..dv {
                        kv_slice[j] = (v_raw[j] - kv_slice[j]) * beta;
                    }
                    y_slice.fill(0.0);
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
                    let dst_h = &mut out_h_all[r * dv..(r + 1) * dv];
                    for j in 0..dv {
                        dst_h[j] = (y_slice[j] * y_inv * self.gdn_norm[j]) * silu_f32(z_h[j]);
                    }
                }
            },
        );

        // 3. Scatter head-major outputs back into row-major [rows, val_dim].
        for r in 0..rows {
            let row_dst = &mut out_rows[r * val_dim..(r + 1) * val_dim];
            for head in 0..hv {
                let src = &out_by_head[(head * rows + r) * dv..(head * rows + r + 1) * dv];
                row_dst[head * dv..(head + 1) * dv].copy_from_slice(src);
            }
        }
    }
}

enum MixerBlock {
    FullAttn(FullAttnBlock),
    Gdn(GdnBlock),
    ShortConv(ShortConvBlock),
}

struct QwenLlamaLayer {
    in_ln: Vec<f32>,
    mixer: MixerBlock,
    post_op_norm: Option<Vec<f32>>,
    post_ln: Vec<f32>,
    gate_up: MlpGateUp,
    down_proj: ShardedProj,
    down_smooth_inv: Option<Vec<f32>>,
    post_ffn_norm: Option<Vec<f32>>,
}

impl QwenLlamaPackRunner {
    /// Slot-0 placement and boots of every projection (see `ShardedProj::slot0_fingerprint`).
    #[cfg(test)]
    pub(crate) fn slot0_fingerprint(&mut self) -> Vec<u64> {
        let mut v = Vec::new();
        for layer in &mut self.layers {
            for p in layer.prefill_projs_mut() {
                v.extend(p.slot0_fingerprint());
            }
        }
        v.extend(self.lm_head.slot0_fingerprint());
        v
    }
}

impl QwenLlamaLayer {
    /// Only GDN and the attention head gate read the unrotated RMSNorm output.
    fn prepare_mixer_input(
        &self,
        hidden: &[f32],
        eps: f32,
        hblk: usize,
        raw: &mut [f32],
        rotated: &mut [f32],
    ) {
        rms_norm_into(hidden, &self.in_ln, eps, rotated);
        let keep_raw = match &self.mixer {
            MixerBlock::Gdn(_) => true,
            MixerBlock::FullAttn(attn) => attn.head_gate.is_some(),
            MixerBlock::ShortConv(_) => false,
        };
        if keep_raw {
            raw.copy_from_slice(rotated);
        }
        if hblk > 1 {
            fwht_blocks_inplace(rotated, hblk);
        }
    }

    /// Every projection a batched prefill phase of this layer dispatches.
    fn prefill_projs_mut(&mut self) -> Vec<&mut ShardedProj> {
        let mut v: Vec<&mut ShardedProj> = Vec::new();
        match &mut self.mixer {
            MixerBlock::Gdn(gdn) => {
                match &mut gdn.in_proj {
                    GdnInProj::Fused(p) => v.push(p),
                    GdnInProj::Separate { qkv, z } => {
                        v.push(qkv);
                        v.push(z);
                    }
                }
                v.push(&mut gdn.out_proj);
            }
            MixerBlock::ShortConv(sc) => {
                v.push(&mut sc.in_proj);
                v.push(&mut sc.out_proj);
            }
            MixerBlock::FullAttn(attn) => {
                match &mut attn.qkv {
                    QkvProj::Fused(p) => v.push(p),
                    QkvProj::Separate { q, k, v: vp } => {
                        v.push(q);
                        v.push(k);
                        v.push(vp);
                    }
                }
                if let Some(ref mut gate) = attn.attn_gate_proj {
                    v.push(gate);
                }
                v.push(&mut attn.o_proj);
            }
        }
        match &mut self.gate_up {
            MlpGateUp::Fused(p) => v.push(p),
            MlpGateUp::Separate { gate, up } => {
                v.push(gate);
                v.push(up);
            }
        }
        v.push(&mut self.down_proj);
        v
    }
}

struct QwenLlamaScratch {
    hidden: Vec<f32>,
    xn_raw: Vec<f32>,
    xn_rot: Vec<f32>,
    qkv_buf: Vec<f32>,
    q_split: Vec<f32>,
    q_gate: Vec<f32>,
    attn_buf: Vec<f32>,
    o_buf: Vec<f32>,
    gu_buf: Vec<f32>,
    act_buf: Vec<f32>,
    down_buf: Vec<f32>,
    scores_buf: Vec<f32>,
    gdn_mixed: Vec<f32>,
    logits: Vec<f32>,
}

// ============================================================================
// Unified Qwen2.5 / Qwen3 / Qwen3.5 / Llama3 Pack Runner
// ============================================================================

/// Unified `.mxqpack` runner for `Qwen2_5`, `Qwen3`, `Qwen3_5` (GDN), and `Llama3` bundles on
/// MLA100 silicon (`Device`), `Mock`, or `CpuSim`.
pub struct QwenLlamaPackRunner {
    cfg: QwenLlamaPackConfig,
    pub(crate) chat_template: PackChatTemplate,
    opts: PackLlmOptions,
    dev: Option<Arc<dyn AriesDevice>>,
    io: Option<SharedIoArena>,
    /// Transfers of the second prefill slot (`prefill_slots = 2`), created on first use.
    slot_dma: Option<SlotDma>,
    /// Why the last prefill ran on one slot although two were requested (logged on change).
    slot_note: Option<String>,
    tokenizer: Option<SimpleTokenizer>,
    embed_tokens: HostTable,
    hadamard_blk: usize,
    layers: Vec<QwenLlamaLayer>,
    states: Vec<LayerState>,
    final_norm: Vec<f32>,
    loop_final_norm: Option<Vec<f32>>,
    lm_head: ShardedProj,
    rope: PartialRopeTable,
    rope_sliding: Option<PartialRopeTable>,
    extra_ropes: Vec<PartialRopeTable>,
    layer_extra_rope_idx: Vec<Option<usize>>,
    scratch: QwenLlamaScratch,
    ddr_allocated_bytes: u64,
    load_ms: f64,
    pack_compiler: String,
}

impl Drop for QwenLlamaPackRunner {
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

impl QwenLlamaPackRunner {
    /// Physical `(input, output)` DDR bases of the runner's shared I/O arena.
    #[cfg(test)]
    pub(crate) fn io_phys(&self) -> Option<(u64, u64)> {
        self.io.as_ref().map(SharedIoArena::phys)
    }

    #[cfg(test)]
    pub(crate) fn io_mut(&mut self) -> Option<&mut SharedIoArena> {
        self.io.as_mut()
    }

    pub fn load(pack_path: &Path, opts: PackLlmOptions) -> Result<Self> {
        let trace_file = opts.create_dispatch_trace_file()?;
        let reader = MxqPackArchive::open(pack_path)?;
        crate::pack_llm::check_lm_head_bank_spans(&reader, &opts.backend)?;
        crate::pack_llm::check_pack_relocs(&reader, &opts.backend)?;
        drop(reader);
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
        if !matches!(
            arch.family,
            ArchFamily::Qwen2_5
                | ArchFamily::Qwen3
                | ArchFamily::Qwen3_5
                | ArchFamily::Llama3
                | ArchFamily::MuseGlimmer
        ) {
            return Err(ExtRuntimeError::Validation(format!(
                "expected Qwen2_5/Qwen3/Qwen3_5/Llama3/MuseGlimmer in {}, got {:?}",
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

        let cfg = QwenLlamaPackConfig::from_pack(&reader, arch, tokenizer.as_ref())?;
        if arch.family == ArchFamily::MuseGlimmer {
            cfg.require_muse_glimmer_parts(&reader)?;
        }
        let chat_template = ChatTemplate::for_pack(&reader);
        if cfg.num_hidden_layers > reader.manifest().entries.len() {
            return Err(ExtRuntimeError::Validation(format!(
                "num_hidden_layers {} exceeds the number of pack entries",
                cfg.num_hidden_layers
            )));
        }
        let hadamard_blk = parse_hadamard_max_block(&reader)?;
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let q_dim = cfg.q_dim;
        let kv_dim = cfg.kv_dim;
        let gdn_dims = cfg.gdn.unwrap_or_default();
        let short_conv_in = if cfg.conv_l_cache > 0 { 3 * h } else { 0 };
        let qkv_buf_len = cfg
            .qkv_proj_dim
            .max(gdn_dims.in_proj_dim)
            .max(short_conv_in);
        let (max_in, max_out) = cfg.arena_requirements(&reader)?;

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
        let loop_final_norm = optional_tensor("loop_final_norm", h)?;

        let dev: Option<Arc<dyn AriesDevice>> = match &opts.backend {
            PackBackend::Device(path) => {
                let rt = AriesRuntime::open_device(path)?;
                let d = rt.device().clone();
                d.lock_cores(CoreSelection::all(), LockCoreMode::All)?;
                Some(d)
            }
            PackBackend::Mock => {
                let d = crate::pack_llm::open_mock_device(&opts);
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

        let mut proj = |name: &str, k, n| -> Result<ShardedProj> {
            let proj = load_sharded_proj(
                &reader,
                name,
                &opts.backend,
                dev.as_ref(),
                &mut alloc,
                io.as_ref(),
                opts.shared_io,
            )?;
            proj.validate_dims(k, n, name)?;
            Ok(proj)
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let prefix = format!("layer_{l:02}");
            let name = |suffix: &str| format!("{prefix}_{suffix}");
            let in_ln = tensor(&name("input_layernorm"), h)?;
            let post_ln = tensor(&name("post_attention_layernorm"), h)?;
            let mixer = if cfg.is_short_conv_layer(l) {
                let conv_k = cfg.conv_l_cache.max(1);
                let conv_len = checked_dimension(h.checked_mul(conv_k), "short-conv kernel")?;
                MixerBlock::ShortConv(ShortConvBlock {
                    in_proj: proj(&name("conv_in_proj"), h, 3 * h)?,
                    conv1d_w: tensor(&name("conv_kernel"), conv_len)?,
                    conv_k,
                    out_proj: proj(&name("conv_out_proj"), h, h)?,
                    o_smooth_inv: optional_tensor(&name("o_in_smooth_inv"), h)?,
                })
            } else if let Some(gdn) = cfg.gdn.filter(|_| cfg.is_linear_attn_layer(l)) {
                let gdn_in_name = name("gdn_in_proj");
                let in_proj = if has_proj_entry(&reader, &gdn_in_name) {
                    GdnInProj::Fused(proj(&gdn_in_name, h, gdn.in_proj_dim)?)
                } else {
                    GdnInProj::Separate {
                        qkv: proj(&name("gdn_qkv_proj"), h, gdn.conv_dim)?,
                        z: proj(&name("gdn_z_proj"), h, gdn.val_dim)?,
                    }
                };
                MixerBlock::Gdn(GdnBlock {
                    cfg: gdn,
                    in_proj,
                    in_proj_a: tensor(&name("gdn_in_proj_a"), gdn.ab_len)?,
                    in_proj_b: tensor(&name("gdn_in_proj_b"), gdn.ab_len)?,
                    conv1d_w: tensor(&name("gdn_conv1d"), gdn.conv_len)?,
                    a_log: tensor(&name("gdn_a_log"), gdn.num_value_heads)?,
                    dt_bias: tensor(&name("gdn_dt_bias"), gdn.num_value_heads)?,
                    gdn_norm: tensor(&name("gdn_norm"), gdn.value_head_dim)?,
                    out_proj: proj(&name("gdn_out_proj"), gdn.val_dim, h)?,
                    o_smooth_inv: optional_tensor(&name("o_in_smooth_inv"), gdn.val_dim)?,
                })
            } else {
                let qkv_name = name("qkv_proj");
                let qkv = if has_proj_entry(&reader, &qkv_name) {
                    QkvProj::Fused(proj(&qkv_name, h, cfg.qkv_proj_dim)?)
                } else {
                    QkvProj::Separate {
                        q: proj(&name("q_proj"), h, cfg.q_proj_out_dim)?,
                        k: proj(&name("k_proj"), h, kv_dim)?,
                        v: proj(&name("v_proj"), h, kv_dim)?,
                    }
                };
                let ag_name = name("attn_gate_proj");
                let attn_gate_proj = if arch.family == ArchFamily::MuseGlimmer {
                    Some(proj(&ag_name, h, q_dim)?)
                } else {
                    None
                };
                MixerBlock::FullAttn(FullAttnBlock {
                    qkv,
                    q_bias: optional_tensor(&name("q_bias"), cfg.q_proj_out_dim)?,
                    k_bias: optional_tensor(&name("k_bias"), kv_dim)?,
                    v_bias: optional_tensor(&name("v_bias"), kv_dim)?,
                    q_norm: optional_tensor(&name("q_norm"), cfg.head_dim)?,
                    k_norm: optional_tensor(&name("k_norm"), cfg.head_dim)?,
                    head_gate: optional_tensor(
                        &name("attn_head_gate"),
                        checked_dimension(
                            cfg.num_attention_heads.checked_mul(h),
                            "attention head gate",
                        )?,
                    )?,
                    attn_gate_proj,
                    o_proj: proj(&name("o_proj"), q_dim, h)?,
                    o_smooth_inv: optional_tensor(&name("o_in_smooth_inv"), q_dim)?,
                })
            };

            let gu_name = name("gate_up_proj");
            let gate_up = if has_proj_entry(&reader, &gu_name) {
                MlpGateUp::Fused(proj(&gu_name, h, cfg.gate_up_dim)?)
            } else {
                MlpGateUp::Separate {
                    gate: proj(&name("gate_proj"), h, inter)?,
                    up: proj(&name("up_proj"), h, inter)?,
                }
            };
            layers.push(QwenLlamaLayer {
                in_ln,
                mixer,
                post_op_norm: optional_tensor(&name("post_operator_norm"), h)?,
                post_ln,
                gate_up,
                down_proj: proj(&name("down_proj"), inter, h)?,
                down_smooth_inv: optional_tensor(&name("down_in_smooth_inv"), inter)?,
                post_ffn_norm: optional_tensor(&name("post_ffn_norm"), h)?,
            });
        }

        let total_states = checked_dimension(
            cfg.num_hidden_layers.checked_mul(cfg.num_loops),
            "loop layer states",
        )?;
        let mut states = Vec::with_capacity(total_states);
        for _loop_idx in 0..cfg.num_loops {
            for l in 0..cfg.num_hidden_layers {
                if cfg.is_short_conv_layer(l) {
                    let hist_len = checked_dimension(
                        h.checked_mul(cfg.conv_l_cache.saturating_sub(1)),
                        "short-conv history",
                    )?;
                    states.push(LayerState::ShortConv(ShortConvRecurrent {
                        conv_hist: zeroed_f32(hist_len, "short-conv history")?,
                    }));
                } else if let Some(gdn) = cfg.gdn.filter(|_| cfg.is_linear_attn_layer(l)) {
                    states.push(LayerState::Gdn(GdnRecurrent {
                        conv_hist: zeroed_f32(gdn.conv_hist_len, "GDN convolution history")?,
                        state: zeroed_f32(gdn.state_len, "GDN state")?,
                    }));
                } else {
                    states.push(LayerState::Attn(if opts.kv_compact {
                        FlatKvCache::new_compact(
                            opts.max_seq_len,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                        )?
                    } else {
                        FlatKvCache::new(opts.max_seq_len, cfg.num_key_value_heads, cfg.head_dim)?
                    }));
                }
            }
        }

        let lm_head = proj("lm_head", h, cfg.vocab_size)?;
        let mut io = io;
        if opts.prefill_slots >= 2 && !opts.prefill_overlap {
            eprintln!(
                "  [pack-llm] no second prefill slot: overlapped prefill is off, and only it uses one"
            );
        }
        // Screened before anything is allocated: with no candidate, no second slot is made.
        let candidates = opts.prefill_slots >= 2
            && opts.prefill_overlap
            && layers.iter_mut().any(|l| {
                l.prefill_projs_mut()
                    .iter()
                    .any(|p| p.second_slot_candidate())
            });
        if opts.prefill_slots >= 2 && opts.prefill_overlap && !candidates {
            let batched = layers.iter_mut().any(|l| {
                l.prefill_projs_mut()
                    .iter()
                    .any(|p| p.max_prefill_rows() > 1)
            });
            eprintln!(
                "  [pack-llm] no second prefill slot: {}",
                if batched {
                    "no batched prefill projection qualifies (one shard on shared I/O, with no IMEM bootstrap handoff, which is not yet proven isolated)"
                } else {
                    "the pack has no batched prefill variants"
                }
            );
        }
        if candidates
            && let (Some(d), Some(arena)) = (dev.as_ref(), io.as_mut())
            && opts.shared_io
        {
            let slot1 = arena.add_second_slot(d, &mut alloc)?;
            let slot_sizes = arena.slot_sizes();
            let mut copied = 0usize;
            for layer in layers.iter_mut() {
                for p in layer.prefill_projs_mut() {
                    copied += usize::from(
                        p.attach_second_slot(&reader, d, &mut alloc, slot1, slot_sizes)?,
                    );
                }
            }
            let total: usize = layers.iter_mut().map(|l| l.prefill_projs_mut().len()).sum();
            // No projection took a copy: drop the slot, so dispatches keep no ledger.
            if copied == 0 {
                let freed = arena.drop_second_slot();
                alloc.total_allocated = alloc.total_allocated.saturating_sub(freed);
            }
            if opts.verbose || copied < total {
                eprintln!(
                    "  [pack-llm] second prefill slot: in=0x{:010x} out=0x{:010x}, {copied} projections{}",
                    slot1.0,
                    slot1.1,
                    if copied < total {
                        format!(" of {total}; pairs that use the others stay on one slot")
                    } else {
                        String::new()
                    }
                );
            }
        }
        let rope = if cfg.zero_tail_rope && cfg.partial_rotary_factor < 1.0 {
            PartialRopeTable::new_zero_tail(
                opts.max_seq_len,
                cfg.head_dim,
                cfg.partial_rotary_factor,
                cfg.rope_theta,
            )?
        } else {
            PartialRopeTable::new(
                opts.max_seq_len,
                cfg.head_dim,
                cfg.rotary_dim(),
                cfg.rope_theta,
                cfg.rope_scaling,
            )?
        };
        let rope_sliding = if let Some(stheta) = cfg.sliding_rope_theta {
            Some(
                if cfg.zero_tail_rope && cfg.sliding_partial_rotary_factor < 1.0 {
                    PartialRopeTable::new_zero_tail(
                        opts.max_seq_len,
                        cfg.head_dim,
                        cfg.sliding_partial_rotary_factor,
                        stheta,
                    )?
                } else {
                    PartialRopeTable::new(
                        opts.max_seq_len,
                        cfg.head_dim,
                        cfg.sliding_rotary_dim(),
                        stheta,
                        cfg.sliding_rope_scaling,
                    )?
                },
            )
        } else {
            None
        };
        let mut extra_ropes: Vec<PartialRopeTable> = Vec::new();
        let mut extra_keys: Vec<(u64, usize)> = Vec::new();
        let mut layer_extra_rope_idx: Vec<Option<usize>> = Vec::new();
        if !cfg.layer_rope_theta.is_empty() {
            layer_extra_rope_idx.resize(cfg.num_hidden_layers, None);
            for (l, slot) in layer_extra_rope_idx.iter_mut().enumerate() {
                let Some(&theta) = cfg.layer_rope_theta.get(l) else {
                    continue;
                };
                if theta <= 0.0 {
                    continue;
                }
                let is_sliding = cfg.is_sliding_attn_layer(l);
                let default_theta = if is_sliding {
                    cfg.sliding_rope_theta.unwrap_or(cfg.rope_theta)
                } else {
                    cfg.rope_theta
                };
                if (theta - default_theta).abs() <= 1e-9 {
                    continue;
                }
                let rdim = if is_sliding {
                    cfg.sliding_rotary_dim()
                } else {
                    cfg.rotary_dim()
                };
                let key = (theta.to_bits(), rdim);
                if let Some(pos) = extra_keys.iter().position(|&k| k == key) {
                    *slot = Some(pos);
                } else {
                    let table = PartialRopeTable::new(
                        opts.max_seq_len,
                        cfg.head_dim,
                        rdim,
                        theta,
                        if is_sliding {
                            cfg.sliding_rope_scaling
                        } else {
                            cfg.rope_scaling
                        },
                    )?;
                    let idx = extra_ropes.len();
                    extra_ropes.push(table);
                    extra_keys.push(key);
                    *slot = Some(idx);
                }
            }
        }
        let need_q_gate_buf = cfg.attn_output_gate
            || layers
                .iter()
                .any(|l| matches!(&l.mixer, MixerBlock::FullAttn(a) if a.attn_gate_proj.is_some()));
        let scratch = QwenLlamaScratch {
            hidden: zeroed_f32(h, "hidden state")?,
            xn_raw: zeroed_f32(h, "normalized hidden state")?,
            xn_rot: zeroed_f32(h, "projection input")?,
            qkv_buf: zeroed_f32(qkv_buf_len, "mixer projection output")?,
            q_split: zeroed_f32(q_dim, "query")?,
            q_gate: zeroed_f32(if need_q_gate_buf { q_dim } else { 0 }, "attention gate")?,
            attn_buf: zeroed_f32(q_dim.max(gdn_dims.val_dim).max(h), "mixer output")?,
            o_buf: zeroed_f32(h, "output projection")?,
            gu_buf: zeroed_f32(cfg.gate_up_dim, "gate/up projection")?,
            act_buf: zeroed_f32(inter, "MLP activation")?,
            down_buf: zeroed_f32(h, "down projection")?,
            scores_buf: zeroed_f32(opts.max_seq_len, "attention scores")?,
            gdn_mixed: zeroed_f32(gdn_dims.conv_dim, "GDN convolution output")?,
            logits: zeroed_f32(cfg.vocab_size, "logits")?,
        };

        let pack_compiler = extract_pack_compiler_info(&reader, lm_head.first_header());
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        if let Some(io) = &io {
            io.write_dispatch_trace_header(pack_path);
        }
        if opts.verbose {
            let (rt_ver, rt_sha) = runtime_build_info();
            eprintln!(
                "  [pack-llm] loaded {} ({:?}, runtime=aries-ext {rt_ver}@{rt_sha}, compiler={pack_compiler}, ddr={:.2} MiB, load={load_ms:.1} ms)",
                cfg.model_name,
                cfg.arch_family,
                alloc.total_allocated as f64 / (1024.0 * 1024.0)
            );
        }

        Ok(Self {
            cfg,
            chat_template,
            opts,
            dev,
            io,
            slot_dma: None,
            slot_note: None,
            tokenizer,
            embed_tokens,
            hadamard_blk,
            layers,
            states,
            final_norm,
            loop_final_norm,
            lm_head,
            rope,
            rope_sliding,
            extra_ropes,
            layer_extra_rope_idx,
            scratch,
            ddr_allocated_bytes: alloc.total_allocated,
            load_ms,
            pack_compiler,
        })
    }

    pub fn arch_family(&self) -> ArchFamily {
        self.cfg.arch_family
    }

    pub fn pack_compiler(&self) -> &str {
        &self.pack_compiler
    }

    pub fn tokenizer(&self) -> Option<&SimpleTokenizer> {
        self.tokenizer.as_ref()
    }

    pub fn eos_token_ids(&self) -> &[u32] {
        &self.cfg.eos_token_ids
    }

    pub fn bos_token_id(&self) -> Option<u32> {
        self.cfg.bos_token_id
    }

    pub fn load_ms(&self) -> f64 {
        self.load_ms
    }

    /// Phase lag of the batched prefill overlap, or `None` when the overlap is off.
    pub fn prefill_overlap_lag(&self) -> Option<usize> {
        self.opts.prefill_overlap.then(|| {
            self.opts
                .prefill_overlap_lag
                .unwrap_or(QWEN_LLAMA_DEFAULT_PREFILL_OVERLAP_LAG)
        })
    }

    fn dispatch_totals(&self) -> crate::pack_llm::DispatchTotals {
        self.io
            .as_ref()
            .map(|io| io.counters().totals())
            .unwrap_or_default()
    }

    pub fn ddr_allocated_bytes(&self) -> u64 {
        self.ddr_allocated_bytes
    }

    /// Finish any active dispatch trace and release all pinned DMA registrations.
    ///
    /// Waits up to 100 ms for the trace writer to drain and flush. Reports kernel unpin failures.
    pub fn shutdown(&mut self) -> Result<()> {
        // Both cleanups always run; a slot failure poisons the arena through the shared ledger.
        let slot = self.slot_dma.as_mut().map_or(Ok(()), SlotDma::shutdown);
        let arena = self.io.as_mut().map_or(Ok(()), |io| io.shutdown());
        slot.and(arena)
    }

    /// Log, once per distinct reason, that a prompt ran on one I/O slot although two were
    /// requested. A reason equal to the last one logged is compared in place, not formatted.
    fn note_one_slot(&mut self, why: std::fmt::Arguments<'_>) {
        if self.opts.prefill_slots < 2
            || self
                .slot_note
                .as_deref()
                .is_some_and(|last| formats_as(why, last))
        {
            return;
        }
        let why = why.to_string();
        eprintln!("  [pack-llm] prefill pair on one I/O slot although two were requested: {why}");
        self.slot_note = Some(why);
    }

    /// Note a prompt that runs token by token (one token, or a pack without batched prefill),
    /// which never uses the second slot.
    fn note_unbatched(&mut self, len: usize, chunk_cap: usize) {
        if self.opts.prefill_slots < 2 {
            return;
        }
        if len <= 1 {
            self.note_one_slot(format_args!("a {len}-token prompt runs token by token"));
        } else if chunk_cap <= 1 {
            self.note_one_slot(format_args!("the pack has no batched prefill"));
        }
    }

    /// Render the model's chat template for one user message.
    pub fn format_chat_prompt(&self, user_prompt: &str, thought_stub: Option<bool>) -> String {
        self.format_chat_prompt_with_date(user_prompt, thought_stub, None)
    }

    /// Return the model's fixed or local date for its Llama 3 Instruct template.
    pub fn default_llama3_chat_date(&self) -> Option<String> {
        self.chat_template.as_ref().ok()?.template.llama_date()
    }

    /// Use the model's chat template with an optional date for Llama 3 Instruct.
    pub fn format_chat_prompt_with_date(
        &self,
        user_prompt: &str,
        thought_stub: Option<bool>,
        chat_date: Option<&str>,
    ) -> String {
        ChatTemplate::or_general(&self.chat_template, self.cfg.arch_family).render(
            user_prompt,
            thought_stub,
            chat_date,
        )
    }

    /// Reset all recurrent GDN state (conv1d history and recurrent matrices) before a new sequence.
    pub fn reset_state(&mut self) {
        for state in &mut self.states {
            match state {
                LayerState::Gdn(rec) => rec.reset(),
                LayerState::ShortConv(rec) => rec.reset(),
                LayerState::Attn(_) => {}
            }
        }
    }

    /// One token through the stack into the final hidden state. `kv_compact` lets attention read
    /// the compact KV copy (`--kv-compact`); only the decode step of generated tokens sets it.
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
        let eps = self.cfg.rms_norm_eps;
        let hblk = self.hadamard_blk;
        let q_dim = self.cfg.q_dim;
        let q_proj_dim = self.cfg.q_proj_out_dim;
        let kv_dim = self.cfg.kv_dim;
        let hd = self.cfg.head_dim;
        let n_heads = self.cfg.num_attention_heads;
        let attn_scale = self.cfg.attn_scale();
        let res_mult = self.cfg.residual_multiplier;
        let inter = self.cfg.intermediate_size;
        let attn_output_gate = self.cfg.attn_output_gate;

        let sc = &mut self.scratch;
        self.embed_tokens.decode_row_scaled(
            token_id,
            self.cfg.embedding_multiplier,
            &mut sc.hidden,
        );
        // Decode reads the compact KV copy when the caches have one (`--kv-compact`) and the step
        // allows it, so the `f32` rows are not worth touching then.
        let touch = crate::kv_touch::enabled() && !(kv_compact && self.opts.kv_compact);
        if self.cfg.arch_family == ArchFamily::MuseGlimmer {
            v_norm_heads_inplace(&mut sc.hidden[..h], h, eps);
        }

        let n_layers = self.layers.len();
        let num_loops = self.cfg.num_loops.max(1);
        for loop_idx in 0..num_loops {
            for l in 0..n_layers {
                let layer = &mut self.layers[l];
                let (done_states, next_states) =
                    self.states.split_at_mut(loop_idx * n_layers + l + 1);
                let state = done_states.last_mut().expect("layer state");
                // Unless `ARIES_KV_TOUCH=0`, the next layer's KV cache is read into the CPU caches
                // while this layer's MLP runs on the NPU (crate::kv_touch).
                let next_kv = match next_states.first() {
                    Some(LayerState::Attn(kv)) if touch && l + 1 < n_layers => Some(kv),
                    _ => None,
                };
                layer.prepare_mixer_input(&sc.hidden, eps, hblk, &mut sc.xn_raw, &mut sc.xn_rot);

                match &mut layer.mixer {
                    MixerBlock::ShortConv(conv) => {
                        run_sharded_proj::<TRACE>(
                            &conv.in_proj,
                            &sc.xn_rot,
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            self.opts.timeout_ms,
                            &mut sc.qkv_buf[..3 * h],
                            npu_ns,
                        )?;
                        conv.step_into(
                            state.short_conv(),
                            &sc.qkv_buf[..3 * h],
                            &mut sc.attn_buf[..h],
                        );
                        apply_prep_inplace(
                            &mut sc.attn_buf[..h],
                            hblk,
                            conv.o_smooth_inv.as_deref(),
                        );
                        run_sharded_proj::<TRACE>(
                            &conv.out_proj,
                            &sc.attn_buf[..h],
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            self.opts.timeout_ms,
                            &mut sc.o_buf,
                            npu_ns,
                        )?;
                    }
                    MixerBlock::Gdn(gdn) => {
                        let GdnConfig {
                            conv_dim,
                            val_dim,
                            in_proj_dim,
                            ..
                        } = gdn.cfg;
                        match &gdn.in_proj {
                            GdnInProj::Fused(fused) => {
                                run_sharded_proj::<TRACE>(
                                    fused,
                                    &sc.xn_rot,
                                    &self.opts.backend,
                                    self.dev.as_ref(),
                                    self.io.as_mut(),
                                    self.opts.timeout_ms,
                                    &mut sc.qkv_buf[..in_proj_dim],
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
                                    &mut sc.qkv_buf[..conv_dim],
                                    npu_ns,
                                )?;
                                run_sharded_proj::<TRACE>(
                                    z,
                                    &sc.xn_rot,
                                    &self.opts.backend,
                                    self.dev.as_ref(),
                                    self.io.as_mut(),
                                    self.opts.timeout_ms,
                                    &mut sc.qkv_buf[conv_dim..in_proj_dim],
                                    npu_ns,
                                )?;
                            }
                        }
                        let (raw_qkv, z_vec) = sc.qkv_buf[..in_proj_dim].split_at(conv_dim);
                        gdn.step_into(
                            state.gdn(),
                            &sc.xn_raw,
                            raw_qkv,
                            z_vec,
                            eps,
                            &mut sc.gdn_mixed,
                            &mut sc.attn_buf[..val_dim],
                        );
                        apply_prep_inplace(
                            &mut sc.attn_buf[..val_dim],
                            hblk,
                            gdn.o_smooth_inv.as_deref(),
                        );
                        run_sharded_proj::<TRACE>(
                            &gdn.out_proj,
                            &sc.attn_buf[..val_dim],
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            self.opts.timeout_ms,
                            &mut sc.o_buf,
                            npu_ns,
                        )?;
                    }
                    MixerBlock::FullAttn(attn) => {
                        match &attn.qkv {
                            QkvProj::Fused(qkv) => {
                                run_sharded_proj::<TRACE>(
                                    qkv,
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
                                    &mut sc.qkv_buf[..q_proj_dim],
                                    npu_ns,
                                )?;
                                run_sharded_proj::<TRACE>(
                                    k,
                                    &sc.xn_rot,
                                    &self.opts.backend,
                                    self.dev.as_ref(),
                                    self.io.as_mut(),
                                    self.opts.timeout_ms,
                                    &mut sc.qkv_buf[q_proj_dim..q_proj_dim + kv_dim],
                                    npu_ns,
                                )?;
                                run_sharded_proj::<TRACE>(
                                    v,
                                    &sc.xn_rot,
                                    &self.opts.backend,
                                    self.dev.as_ref(),
                                    self.io.as_mut(),
                                    self.opts.timeout_ms,
                                    &mut sc.qkv_buf[q_proj_dim + kv_dim..self.cfg.qkv_proj_dim],
                                    npu_ns,
                                )?;
                            }
                        }
                        if let Some(ref ag) = attn.attn_gate_proj {
                            run_sharded_proj::<TRACE>(
                                ag,
                                &sc.xn_rot,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut sc.q_gate[..q_dim],
                                npu_ns,
                            )?;
                        }

                        let (q_raw, kv_rest) = sc.qkv_buf.split_at_mut(q_proj_dim);
                        let (k_part, v_rest) = kv_rest.split_at_mut(kv_dim);
                        let v_part = &mut v_rest[..kv_dim];
                        add_bias_inplace(q_raw, attn.q_bias.as_deref());
                        add_bias_inplace(k_part, attn.k_bias.as_deref());
                        add_bias_inplace(v_part, attn.v_bias.as_deref());

                        let q_slice: &mut [f32] = if attn_output_gate {
                            for h_idx in 0..n_heads {
                                let src = h_idx * 2 * hd;
                                let dst = h_idx * hd;
                                sc.q_split[dst..dst + hd].copy_from_slice(&q_raw[src..src + hd]);
                                sc.q_gate[dst..dst + hd]
                                    .copy_from_slice(&q_raw[src + hd..src + 2 * hd]);
                            }
                            &mut sc.q_split[..q_dim]
                        } else {
                            &mut q_raw[..q_dim]
                        };

                        if let Some(ref qn) = attn.q_norm {
                            rms_norm_heads_inplace(q_slice, qn, eps);
                        } else if self.cfg.arch_family == ArchFamily::MuseGlimmer {
                            v_norm_heads_inplace(q_slice, hd, eps);
                        }
                        if let Some(ref kn) = attn.k_norm {
                            rms_norm_heads_inplace(k_part, kn, eps);
                        } else if self.cfg.arch_family == ArchFamily::MuseGlimmer {
                            v_norm_heads_inplace(k_part, hd, eps);
                        }
                        if let Some(rope_l) = rope_for_layer(
                            &self.cfg,
                            &self.rope,
                            self.rope_sliding.as_ref(),
                            &self.extra_ropes,
                            &self.layer_extra_rope_idx,
                            l,
                        ) {
                            rope_l.apply_inplace(q_slice, pos);
                            rope_l.apply_inplace(k_part, pos);
                        }
                        state.kv().write_pos(pos, k_part, v_part);
                        state.kv().attend_into(
                            q_slice,
                            pos + 1,
                            n_heads,
                            attn_scale,
                            self.cfg.sliding_window_for_layer(l),
                            &mut sc.scores_buf,
                            &mut sc.attn_buf[..q_dim],
                            kv_compact,
                        );
                        if attn_output_gate || attn.attn_gate_proj.is_some() {
                            for i in 0..q_dim {
                                sc.attn_buf[i] *= sigmoid_f32(sc.q_gate[i]);
                            }
                        }
                        if let Some(ref gate_w) = attn.head_gate {
                            apply_head_gate_inplace(
                                &mut sc.attn_buf[..q_dim],
                                &sc.xn_raw,
                                gate_w,
                                n_heads,
                                hd,
                            );
                        }
                        apply_prep_inplace(
                            &mut sc.attn_buf[..q_dim],
                            hblk,
                            attn.o_smooth_inv.as_deref(),
                        );
                        run_sharded_proj::<TRACE>(
                            &attn.o_proj,
                            &sc.attn_buf[..q_dim],
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            self.opts.timeout_ms,
                            &mut sc.o_buf,
                            npu_ns,
                        )?;
                    }
                }

                let post_eps = self.cfg.effective_post_norm_eps();
                add_post_norm_residual_rows(
                    &mut sc.hidden[..h],
                    &sc.o_buf[..h],
                    layer.post_op_norm.as_deref(),
                    post_eps,
                    res_mult,
                    &mut sc.xn_raw[..h],
                );

                // MLP (SwiGLU)
                let touch_ranges = next_kv
                    .map(|kv| {
                        kv.touch_ranges(
                            pos + 1,
                            self.cfg.sliding_window_for_layer(l + 1),
                            crate::kv_touch::CAP_BYTES,
                        )
                    })
                    .unwrap_or_default();
                crate::kv_touch::with_armed(&touch_ranges, || -> Result<()> {
                    rms_norm_into(&sc.hidden, &layer.post_ln, eps, &mut sc.xn_rot);
                    if hblk > 1 {
                        fwht_blocks_inplace(&mut sc.xn_rot, hblk);
                    }
                    match &layer.gate_up {
                        MlpGateUp::Fused(gu) => {
                            run_sharded_proj::<TRACE>(
                                gu,
                                &sc.xn_rot,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut sc.gu_buf,
                                npu_ns,
                            )?;
                        }
                        MlpGateUp::Separate { gate, up } => {
                            run_sharded_proj::<TRACE>(
                                gate,
                                &sc.xn_rot,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut sc.gu_buf[..inter],
                                npu_ns,
                            )?;
                            run_sharded_proj::<TRACE>(
                                up,
                                &sc.xn_rot,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut sc.gu_buf[inter..],
                                npu_ns,
                            )?;
                        }
                    }
                    crate::host_simd::silu_mul_into(
                        &sc.gu_buf[..inter],
                        &sc.gu_buf[inter..2 * inter],
                        &mut sc.act_buf[..inter],
                    );
                    apply_prep_inplace(
                        &mut sc.act_buf[..inter],
                        hblk,
                        layer.down_smooth_inv.as_deref(),
                    );
                    run_sharded_proj::<TRACE>(
                        &layer.down_proj,
                        &sc.act_buf[..inter],
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.down_buf,
                        npu_ns,
                    )?;
                    add_post_norm_residual_rows(
                        &mut sc.hidden[..h],
                        &sc.down_buf[..h],
                        layer.post_ffn_norm.as_deref(),
                        post_eps,
                        res_mult,
                        &mut sc.xn_raw[..h],
                    );
                    Ok(())
                })?;
            }
            if loop_idx + 1 < num_loops && !self.cfg.skip_loop_final_norm {
                let lnorm = self.loop_final_norm.as_deref().unwrap_or(&self.final_norm);
                rms_norm_into(&sc.hidden, lnorm, eps, &mut sc.xn_raw);
                sc.hidden.copy_from_slice(&sc.xn_raw);
            }
        }

        rms_norm_into(&sc.hidden, &self.final_norm, eps, &mut sc.xn_rot);
        if hblk > 1 {
            fwht_blocks_inplace(&mut sc.xn_rot, hblk);
        }
        Ok(())
    }

    /// Run an autoregressive decode step at position `pos`, returning full logits when requested.
    /// Use [`Self::step_token_with_phase`] to label prompt processing or evaluation in the trace.
    #[inline]
    pub fn step_token(
        &mut self,
        token_id: usize,
        pos: usize,
        compute_logits: bool,
        npu_ns: &mut u64,
    ) -> Result<Option<Vec<f32>>> {
        self.step_token_with_phase(token_id, pos, compute_logits, npu_ns, DispatchPhase::Decode)
    }

    /// Run a token step with an explicit trace phase. When `compute_logits` is false, skip the
    /// LM head and return `None`.
    pub fn step_token_with_phase(
        &mut self,
        token_id: usize,
        pos: usize,
        compute_logits: bool,
        npu_ns: &mut u64,
        phase: DispatchPhase,
    ) -> Result<Option<Vec<f32>>> {
        if let Some(io) = self.io.as_mut().filter(|io| io.dispatch_trace_enabled()) {
            io.set_dispatch_context(phase, pos);
            self.step_token_impl::<true>(token_id, pos, compute_logits, npu_ns)
        } else {
            self.step_token_impl::<false>(token_id, pos, compute_logits, npu_ns)
        }
    }

    fn step_token_impl<const TRACE: bool>(
        &mut self,
        token_id: usize,
        pos: usize,
        compute_logits: bool,
        npu_ns: &mut u64,
    ) -> Result<Option<Vec<f32>>> {
        self.forward_to_final_xn::<TRACE>(token_id, pos, npu_ns, false)?;
        if !compute_logits {
            return Ok(None);
        }
        self.compute_logits::<TRACE>(npu_ns)?;
        Ok(Some(self.scratch.logits.clone()))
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
        )?;
        self.cfg.apply_logit_postproc(&mut self.scratch.logits);
        Ok(())
    }

    fn batched_prefill_chunk_size(&self) -> usize {
        self.layers
            .iter()
            .map(|layer| {
                let mut m = layer.down_proj.max_prefill_rows();
                match &layer.mixer {
                    MixerBlock::ShortConv(conv) => {
                        m = m
                            .max(conv.in_proj.max_prefill_rows())
                            .max(conv.out_proj.max_prefill_rows());
                    }
                    MixerBlock::Gdn(gdn) => {
                        m = m.max(gdn.out_proj.max_prefill_rows());
                        match &gdn.in_proj {
                            GdnInProj::Fused(f) => m = m.max(f.max_prefill_rows()),
                            GdnInProj::Separate { qkv, z } => {
                                m = m.max(qkv.max_prefill_rows()).max(z.max_prefill_rows());
                            }
                        }
                    }
                    MixerBlock::FullAttn(attn) => {
                        m = m.max(attn.o_proj.max_prefill_rows());
                        if let Some(ref ag) = attn.attn_gate_proj {
                            m = m.max(ag.max_prefill_rows());
                        }
                        match &attn.qkv {
                            QkvProj::Fused(f) => m = m.max(f.max_prefill_rows()),
                            QkvProj::Separate { q, k, v } => {
                                m = m
                                    .max(q.max_prefill_rows())
                                    .max(k.max_prefill_rows())
                                    .max(v.max_prefill_rows());
                            }
                        }
                    }
                }
                match &layer.gate_up {
                    MlpGateUp::Fused(gu) => m = m.max(gu.max_prefill_rows()),
                    MlpGateUp::Separate { gate, up } => {
                        m = m.max(gate.max_prefill_rows()).max(up.max_prefill_rows());
                    }
                }
                m
            })
            .max()
            .unwrap_or(1)
    }

    fn forward_prompt_batched<const TRACE: bool>(
        &mut self,
        prompt_ids: &[u32],
        collect_all_xn: bool,
        npu_ns: &mut u64,
    ) -> Result<Vec<Vec<f32>>> {
        let chunk_cap = self.batched_prefill_chunk_size().max(1);
        if self.opts.prefill_overlap && prompt_ids.len() > chunk_cap {
            self.forward_prompt_batched_overlap::<TRACE>(
                prompt_ids,
                collect_all_xn,
                npu_ns,
                chunk_cap,
            )
        } else {
            if self.opts.prefill_overlap && self.opts.prefill_slots >= 2 {
                self.note_one_slot(format_args!(
                    "a {}-token prompt fits one {chunk_cap}-row chunk, so there is no pair",
                    prompt_ids.len()
                ));
            }
            self.forward_prompt_batched_chunked::<TRACE>(
                prompt_ids,
                collect_all_xn,
                npu_ns,
                chunk_cap,
            )
        }
    }

    /// Sequential batched prefill over chunks of at most `chunk_cap` prompt tokens.
    fn forward_prompt_batched_chunked<const TRACE: bool>(
        &mut self,
        prompt_ids: &[u32],
        collect_all_xn: bool,
        npu_ns: &mut u64,
        chunk_cap: usize,
    ) -> Result<Vec<Vec<f32>>> {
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
        for &tid in prompt_ids {
            if (tid as usize) >= self.cfg.vocab_size {
                return Err(ExtRuntimeError::Validation(format!(
                    "token_id {tid} >= vocab_size {}",
                    self.cfg.vocab_size
                )));
            }
        }
        let chunk_cap = chunk_cap.max(1);
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let hblk = self.hadamard_blk;
        let q_dim = self.cfg.q_dim;
        let q_proj_dim = self.cfg.q_proj_out_dim;
        let kv_dim = self.cfg.kv_dim;
        let hd = self.cfg.head_dim;
        let n_heads = self.cfg.num_attention_heads;
        let attn_scale = self.cfg.attn_scale();
        let res_mult = self.cfg.residual_multiplier;
        let inter = self.cfg.intermediate_size;
        let attn_output_gate = self.cfg.attn_output_gate;

        let mut all_xns = if collect_all_xn {
            Vec::with_capacity(prompt_ids.len())
        } else {
            Vec::new()
        };

        let mut chunk_start = 0usize;
        while chunk_start < prompt_ids.len() {
            if TRACE && let Some(io) = &mut self.io {
                io.set_dispatch_token(chunk_start);
            }
            let chunk_end = (chunk_start + chunk_cap).min(prompt_ids.len());
            let chunk_ids = &prompt_ids[chunk_start..chunk_end];
            let c = chunk_ids.len();

            let mut h_rows = vec![0.0f32; c * h];
            let mut xn_raw_rows = vec![0.0f32; c * h];
            let mut xn_rot_rows = vec![0.0f32; c * h];
            let mut o_rows = vec![0.0f32; c * h];
            let mut down_rows = vec![0.0f32; c * h];
            let mut act_rows = vec![0.0f32; c * inter];

            for (r, &tid) in chunk_ids.iter().enumerate() {
                let row = &mut h_rows[r * h..(r + 1) * h];
                self.embed_tokens.decode_row_scaled(
                    tid as usize,
                    self.cfg.embedding_multiplier,
                    row,
                );
                if self.cfg.arch_family == ArchFamily::MuseGlimmer {
                    v_norm_heads_inplace(row, h, eps);
                }
            }

            let _sc = &mut self.scratch;
            let n_layers = self.layers.len();
            let num_loops = self.cfg.num_loops.max(1);
            for loop_idx in 0..num_loops {
                for l in 0..n_layers {
                    let layer = &mut self.layers[l];
                    let state = &mut self.states[loop_idx * n_layers + l];
                    for r in 0..c {
                        let h_r = &h_rows[r * h..(r + 1) * h];
                        let raw_r = &mut xn_raw_rows[r * h..(r + 1) * h];
                        let rot_r = &mut xn_rot_rows[r * h..(r + 1) * h];
                        layer.prepare_mixer_input(h_r, eps, hblk, raw_r, rot_r);
                    }

                    match &mut layer.mixer {
                        MixerBlock::ShortConv(conv) => {
                            let mut bcx_rows = vec![0.0f32; c * 3 * h];
                            let mut conv_out_rows = vec![0.0f32; c * h];
                            run_sharded_proj_batched::<TRACE>(
                                &conv.in_proj,
                                c,
                                &xn_rot_rows,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut bcx_rows,
                                npu_ns,
                            )?;
                            conv.step_batch_into(
                                state.short_conv(),
                                c,
                                &bcx_rows,
                                &mut conv_out_rows,
                            );
                            for r in 0..c {
                                apply_prep_inplace(
                                    &mut conv_out_rows[r * h..(r + 1) * h],
                                    hblk,
                                    conv.o_smooth_inv.as_deref(),
                                );
                            }
                            run_sharded_proj_batched::<TRACE>(
                                &conv.out_proj,
                                c,
                                &conv_out_rows,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut o_rows,
                                npu_ns,
                            )?;
                        }
                        MixerBlock::Gdn(gdn) => {
                            let GdnConfig {
                                conv_dim,
                                val_dim,
                                in_proj_dim,
                                ..
                            } = gdn.cfg;
                            let mut attn_rows = vec![0.0f32; c * val_dim];
                            match &gdn.in_proj {
                                GdnInProj::Fused(fused) => {
                                    let mut in_rows = vec![0.0f32; c * in_proj_dim];
                                    run_sharded_proj_batched::<TRACE>(
                                        fused,
                                        c,
                                        &xn_rot_rows,
                                        &self.opts.backend,
                                        self.dev.as_ref(),
                                        self.io.as_mut(),
                                        self.opts.timeout_ms,
                                        &mut in_rows,
                                        npu_ns,
                                    )?;
                                    gdn.step_batch_into(
                                        state.gdn(),
                                        c,
                                        &xn_raw_rows,
                                        h,
                                        &in_rows,
                                        in_proj_dim,
                                        &in_rows,
                                        conv_dim,
                                        in_proj_dim,
                                        eps,
                                        &mut attn_rows,
                                    );
                                }
                                GdnInProj::Separate { qkv, z } => {
                                    let z_dim = in_proj_dim - conv_dim;
                                    let mut qkv_rows = vec![0.0f32; c * conv_dim];
                                    let mut z_rows = vec![0.0f32; c * z_dim];
                                    run_sharded_proj_batched::<TRACE>(
                                        qkv,
                                        c,
                                        &xn_rot_rows,
                                        &self.opts.backend,
                                        self.dev.as_ref(),
                                        self.io.as_mut(),
                                        self.opts.timeout_ms,
                                        &mut qkv_rows,
                                        npu_ns,
                                    )?;
                                    run_sharded_proj_batched::<TRACE>(
                                        z,
                                        c,
                                        &xn_rot_rows,
                                        &self.opts.backend,
                                        self.dev.as_ref(),
                                        self.io.as_mut(),
                                        self.opts.timeout_ms,
                                        &mut z_rows,
                                        npu_ns,
                                    )?;
                                    gdn.step_batch_into(
                                        state.gdn(),
                                        c,
                                        &xn_raw_rows,
                                        h,
                                        &qkv_rows,
                                        conv_dim,
                                        &z_rows,
                                        0,
                                        z_dim,
                                        eps,
                                        &mut attn_rows,
                                    );
                                }
                            }
                            for r in 0..c {
                                apply_prep_inplace(
                                    &mut attn_rows[r * val_dim..(r + 1) * val_dim],
                                    hblk,
                                    gdn.o_smooth_inv.as_deref(),
                                );
                            }
                            run_sharded_proj_batched::<TRACE>(
                                &gdn.out_proj,
                                c,
                                &attn_rows,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut o_rows,
                                npu_ns,
                            )?;
                        }
                        MixerBlock::FullAttn(attn) => {
                            let mut attn_rows = vec![0.0f32; c * q_dim];
                            let qkv_stride = self.cfg.qkv_proj_dim;
                            let mut q_rows_sep = Vec::new();
                            let mut k_rows_sep = Vec::new();
                            let mut v_rows_sep = Vec::new();
                            let mut qkv_rows_fused = Vec::new();
                            let is_fused = match &attn.qkv {
                                QkvProj::Fused(qkv) => {
                                    qkv_rows_fused.resize(c * qkv_stride, 0.0);
                                    run_sharded_proj_batched::<TRACE>(
                                        qkv,
                                        c,
                                        &xn_rot_rows,
                                        &self.opts.backend,
                                        self.dev.as_ref(),
                                        self.io.as_mut(),
                                        self.opts.timeout_ms,
                                        &mut qkv_rows_fused,
                                        npu_ns,
                                    )?;
                                    true
                                }
                                QkvProj::Separate { q, k, v } => {
                                    q_rows_sep.resize(c * q_proj_dim, 0.0);
                                    k_rows_sep.resize(c * kv_dim, 0.0);
                                    v_rows_sep.resize(c * kv_dim, 0.0);
                                    run_sharded_proj_batched::<TRACE>(
                                        q,
                                        c,
                                        &xn_rot_rows,
                                        &self.opts.backend,
                                        self.dev.as_ref(),
                                        self.io.as_mut(),
                                        self.opts.timeout_ms,
                                        &mut q_rows_sep,
                                        npu_ns,
                                    )?;
                                    run_sharded_proj_batched::<TRACE>(
                                        k,
                                        c,
                                        &xn_rot_rows,
                                        &self.opts.backend,
                                        self.dev.as_ref(),
                                        self.io.as_mut(),
                                        self.opts.timeout_ms,
                                        &mut k_rows_sep,
                                        npu_ns,
                                    )?;
                                    run_sharded_proj_batched::<TRACE>(
                                        v,
                                        c,
                                        &xn_rot_rows,
                                        &self.opts.backend,
                                        self.dev.as_ref(),
                                        self.io.as_mut(),
                                        self.opts.timeout_ms,
                                        &mut v_rows_sep,
                                        npu_ns,
                                    )?;
                                    false
                                }
                            };

                            let mut q_gate_rows =
                                if attn_output_gate || attn.attn_gate_proj.is_some() {
                                    vec![0.0f32; c * q_dim]
                                } else {
                                    Vec::new()
                                };
                            if let Some(ref ag) = attn.attn_gate_proj {
                                run_sharded_proj_batched::<TRACE>(
                                    ag,
                                    c,
                                    &xn_rot_rows,
                                    &self.opts.backend,
                                    self.dev.as_ref(),
                                    self.io.as_mut(),
                                    self.opts.timeout_ms,
                                    &mut q_gate_rows,
                                    npu_ns,
                                )?;
                            }
                            let mut q_split_rows = if attn_output_gate {
                                vec![0.0f32; c * q_dim]
                            } else {
                                Vec::new()
                            };
                            for r in 0..c {
                                let pos = chunk_start + r;
                                let (q_raw, k_part, v_part): (&mut [f32], &mut [f32], &mut [f32]) =
                                    if is_fused {
                                        let (q_raw, rest) = qkv_rows_fused
                                            [r * qkv_stride..(r + 1) * qkv_stride]
                                            .split_at_mut(q_proj_dim);
                                        let (k_part, v_rest) = rest.split_at_mut(kv_dim);
                                        (q_raw, k_part, &mut v_rest[..kv_dim])
                                    } else {
                                        (
                                            &mut q_rows_sep[r * q_proj_dim..(r + 1) * q_proj_dim],
                                            &mut k_rows_sep[r * kv_dim..(r + 1) * kv_dim],
                                            &mut v_rows_sep[r * kv_dim..(r + 1) * kv_dim],
                                        )
                                    };
                                add_bias_inplace(q_raw, attn.q_bias.as_deref());
                                add_bias_inplace(k_part, attn.k_bias.as_deref());
                                add_bias_inplace(v_part, attn.v_bias.as_deref());

                                let q_slice: &mut [f32] = if attn_output_gate {
                                    let qs = &mut q_split_rows[r * q_dim..(r + 1) * q_dim];
                                    let qg = &mut q_gate_rows[r * q_dim..(r + 1) * q_dim];
                                    for h_idx in 0..n_heads {
                                        let src = h_idx * 2 * hd;
                                        let dst = h_idx * hd;
                                        qs[dst..dst + hd].copy_from_slice(&q_raw[src..src + hd]);
                                        qg[dst..dst + hd]
                                            .copy_from_slice(&q_raw[src + hd..src + 2 * hd]);
                                    }
                                    qs
                                } else {
                                    &mut q_raw[..q_dim]
                                };

                                if let Some(ref qn) = attn.q_norm {
                                    rms_norm_heads_inplace(q_slice, qn, eps);
                                } else if self.cfg.arch_family == ArchFamily::MuseGlimmer {
                                    v_norm_heads_inplace(q_slice, hd, eps);
                                }
                                if let Some(ref kn) = attn.k_norm {
                                    rms_norm_heads_inplace(k_part, kn, eps);
                                } else if self.cfg.arch_family == ArchFamily::MuseGlimmer {
                                    v_norm_heads_inplace(k_part, hd, eps);
                                }
                                if let Some(rope_l) = rope_for_layer(
                                    &self.cfg,
                                    &self.rope,
                                    self.rope_sliding.as_ref(),
                                    &self.extra_ropes,
                                    &self.layer_extra_rope_idx,
                                    l,
                                ) {
                                    rope_l.apply_inplace(q_slice, pos);
                                    rope_l.apply_inplace(k_part, pos);
                                }
                                state.kv().write_pos(pos, k_part, v_part);
                            }
                            let sw = self.cfg.sliding_window_for_layer(l);
                            if attn_output_gate {
                                state.kv().attend_batch_into(
                                    chunk_start,
                                    c,
                                    &q_split_rows,
                                    q_dim,
                                    n_heads,
                                    attn_scale,
                                    sw,
                                    &mut attn_rows,
                                );
                            } else if is_fused {
                                state.kv().attend_batch_into(
                                    chunk_start,
                                    c,
                                    &qkv_rows_fused,
                                    qkv_stride,
                                    n_heads,
                                    attn_scale,
                                    sw,
                                    &mut attn_rows,
                                );
                            } else {
                                state.kv().attend_batch_into(
                                    chunk_start,
                                    c,
                                    &q_rows_sep,
                                    q_proj_dim,
                                    n_heads,
                                    attn_scale,
                                    sw,
                                    &mut attn_rows,
                                );
                            }
                            for r in 0..c {
                                let attn_r = &mut attn_rows[r * q_dim..(r + 1) * q_dim];
                                if attn_output_gate || attn.attn_gate_proj.is_some() {
                                    let qg = &q_gate_rows[r * q_dim..(r + 1) * q_dim];
                                    for i in 0..q_dim {
                                        attn_r[i] *= sigmoid_f32(qg[i]);
                                    }
                                }
                                if let Some(ref gate_w) = attn.head_gate {
                                    apply_head_gate_inplace(
                                        attn_r,
                                        &xn_raw_rows[r * h..(r + 1) * h],
                                        gate_w,
                                        n_heads,
                                        hd,
                                    );
                                }
                                apply_prep_inplace(attn_r, hblk, attn.o_smooth_inv.as_deref());
                            }
                            run_sharded_proj_batched::<TRACE>(
                                &attn.o_proj,
                                c,
                                &attn_rows,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut o_rows,
                                npu_ns,
                            )?;
                        }
                    }

                    let post_eps = self.cfg.effective_post_norm_eps();
                    add_post_norm_residual_rows(
                        &mut h_rows,
                        &o_rows,
                        layer.post_op_norm.as_deref(),
                        post_eps,
                        res_mult,
                        &mut xn_raw_rows,
                    );
                    for r in 0..c {
                        let h_r = &h_rows[r * h..(r + 1) * h];
                        let rot_r = &mut xn_rot_rows[r * h..(r + 1) * h];
                        rms_norm_into(h_r, &layer.post_ln, eps, rot_r);
                        if hblk > 1 {
                            fwht_blocks_inplace(rot_r, hblk);
                        }
                    }

                    match &layer.gate_up {
                        MlpGateUp::Fused(gu) => {
                            let mut gu_rows = vec![0.0f32; c * 2 * inter];
                            run_sharded_proj_batched::<TRACE>(
                                gu,
                                c,
                                &xn_rot_rows,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut gu_rows,
                                npu_ns,
                            )?;
                            let n_threads = crate::host_simd::host_thread_cap().min(c);
                            if c >= 16 && c.saturating_mul(inter) >= 65_536 && n_threads > 1 {
                                let rows_per = c.div_ceil(n_threads);
                                let mut chunk_lens = Vec::with_capacity(n_threads);
                                let mut r_starts = Vec::with_capacity(n_threads);
                                let mut r = 0usize;
                                while r < c {
                                    let take = rows_per.min(c - r);
                                    r_starts.push(r);
                                    chunk_lens.push(take * inter);
                                    r += take;
                                }
                                crate::host_simd::parallel_for_chunks_mut(
                                    &mut act_rows,
                                    &chunk_lens,
                                    n_threads,
                                    |ci, act_c| {
                                        let r0 = r_starts[ci];
                                        let count = act_c.len() / inter;
                                        let gu_c =
                                            &gu_rows[r0 * 2 * inter..(r0 + count) * 2 * inter];
                                        for (gu_r, act_r) in gu_c
                                            .chunks_exact(2 * inter)
                                            .zip(act_c.chunks_exact_mut(inter))
                                        {
                                            crate::host_simd::silu_mul_into(
                                                &gu_r[..inter],
                                                &gu_r[inter..2 * inter],
                                                act_r,
                                            );
                                        }
                                    },
                                );
                            } else {
                                for r in 0..c {
                                    let gu_r = &gu_rows[r * 2 * inter..(r + 1) * 2 * inter];
                                    let act_r = &mut act_rows[r * inter..(r + 1) * inter];
                                    crate::host_simd::silu_mul_into(
                                        &gu_r[..inter],
                                        &gu_r[inter..2 * inter],
                                        act_r,
                                    );
                                }
                            }
                        }
                        MlpGateUp::Separate { gate, up } => {
                            let mut g_rows = vec![0.0f32; c * inter];
                            let mut u_rows = vec![0.0f32; c * inter];
                            run_sharded_proj_batched::<TRACE>(
                                gate,
                                c,
                                &xn_rot_rows,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut g_rows,
                                npu_ns,
                            )?;
                            run_sharded_proj_batched::<TRACE>(
                                up,
                                c,
                                &xn_rot_rows,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut u_rows,
                                npu_ns,
                            )?;
                            let n_threads = crate::host_simd::host_thread_cap().min(c);
                            if c >= 16 && c.saturating_mul(inter) >= 65_536 && n_threads > 1 {
                                let rows_per = c.div_ceil(n_threads);
                                let mut chunk_lens = Vec::with_capacity(n_threads);
                                let mut r_starts = Vec::with_capacity(n_threads);
                                let mut r = 0usize;
                                while r < c {
                                    let take = rows_per.min(c - r);
                                    r_starts.push(r);
                                    chunk_lens.push(take * inter);
                                    r += take;
                                }
                                crate::host_simd::parallel_for_chunks_mut(
                                    &mut act_rows,
                                    &chunk_lens,
                                    n_threads,
                                    |ci, act_c| {
                                        let off = r_starts[ci] * inter;
                                        let len = act_c.len();
                                        crate::host_simd::silu_mul_into(
                                            &g_rows[off..off + len],
                                            &u_rows[off..off + len],
                                            act_c,
                                        );
                                    },
                                );
                            } else {
                                crate::host_simd::silu_mul_into(&g_rows, &u_rows, &mut act_rows);
                            }
                        }
                    }

                    for r in 0..c {
                        apply_prep_inplace(
                            &mut act_rows[r * inter..(r + 1) * inter],
                            hblk,
                            layer.down_smooth_inv.as_deref(),
                        );
                    }
                    run_sharded_proj_batched::<TRACE>(
                        &layer.down_proj,
                        c,
                        &act_rows,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut down_rows,
                        npu_ns,
                    )?;
                    add_post_norm_residual_rows(
                        &mut h_rows,
                        &down_rows,
                        layer.post_ffn_norm.as_deref(),
                        post_eps,
                        res_mult,
                        &mut xn_raw_rows,
                    );
                }
                if loop_idx + 1 < num_loops && !self.cfg.skip_loop_final_norm {
                    let lnorm = self.loop_final_norm.as_deref().unwrap_or(&self.final_norm);
                    for r in 0..c {
                        let h_r = &h_rows[r * h..(r + 1) * h];
                        let tmp_r = &mut xn_raw_rows[r * h..(r + 1) * h];
                        rms_norm_into(h_r, lnorm, eps, tmp_r);
                    }
                    h_rows.copy_from_slice(&xn_raw_rows);
                }
            }

            if collect_all_xn {
                for r in 0..c {
                    rms_norm_into(
                        &h_rows[r * h..(r + 1) * h],
                        &self.final_norm,
                        eps,
                        &mut self.scratch.xn_rot,
                    );
                    if hblk > 1 {
                        fwht_blocks_inplace(&mut self.scratch.xn_rot, hblk);
                    }
                    all_xns.push(self.scratch.xn_rot.clone());
                }
            } else if chunk_end == prompt_ids.len() {
                let last = c - 1;
                rms_norm_into(
                    &h_rows[last * h..(last + 1) * h],
                    &self.final_norm,
                    eps,
                    &mut self.scratch.xn_rot,
                );
                if hblk > 1 {
                    fwht_blocks_inplace(&mut self.scratch.xn_rot, hblk);
                }
            }
            chunk_start = chunk_end;
        }
        Ok(all_xns)
    }

    /// Batched prefill with two prompt chunks in flight (`PackLlmOptions::prefill_overlap`).
    ///
    /// Runs the same per-chunk operations as [`Self::forward_prompt_batched`], reordered by
    /// [`run_prefill_pair`] so one chunk's host phase runs while the other chunk's projection
    /// executes on the NPU. Results are bit-identical to the sequential path.
    fn forward_prompt_batched_overlap<const TRACE: bool>(
        &mut self,
        prompt_ids: &[u32],
        collect_all_xn: bool,
        npu_ns: &mut u64,
        chunk_cap: usize,
    ) -> Result<Vec<Vec<f32>>> {
        validate_prompt_ids(prompt_ids, self.opts.max_seq_len, self.cfg.vocab_size)?;
        let bounds = prefill_chunk_bounds(prompt_ids.len(), chunk_cap);
        let n_npu = QWEN_PREFILL_NPU_PHASES * self.layers.len() * self.cfg.num_loops.max(1);
        let mut all_xns = if collect_all_xn {
            Vec::with_capacity(prompt_ids.len())
        } else {
            Vec::new()
        };

        let Self {
            cfg,
            opts,
            dev,
            io,
            slot_dma,
            slot_note,
            embed_tokens,
            hadamard_blk,
            layers,
            states,
            final_norm,
            loop_final_norm,
            rope,
            rope_sliding,
            extra_ropes,
            layer_extra_rope_idx,
            scratch,
            ..
        } = self;
        // Each overlapped pair runs on two slots only when both chunks run every phase as one
        // staged dispatch and the later chunk's projections all have second-slot copies;
        // otherwise that pair keeps one slot, and the reason is logged.
        let pair_blocker = |a_rows: usize, b_rows: usize| -> Option<String> {
            (0..n_npu).find_map(|k| {
                qwen_prefill_jobs(layers, k).iter().find_map(|j| {
                    if !j.proj.has_second_slot_for(b_rows) {
                        Some(format!(
                            "{} has no second-slot copy for {b_rows} rows",
                            j.proj.label()
                        ))
                    } else if !j.proj.stages_rows(a_rows) {
                        Some(format!("{} runs {a_rows} rows unstaged", j.proj.label()))
                    } else {
                        None
                    }
                })
            })
        };
        let requested = opts.prefill_slots >= 2;
        let setup_blocker: Option<&'static str> = if !requested {
            None
        } else if matches!(opts.backend, PackBackend::CpuSim) || dev.is_none() {
            Some("the CPU simulator has no I/O arena")
        } else if !io.as_ref().is_some_and(|io| io.slot1_phys().is_some()) {
            Some("the arena has no second slot (shared I/O off or no projection took a copy)")
        } else {
            None
        };
        // Decided only when two slots were requested; the one-slot default allocates nothing.
        let pair_two: Vec<bool> = if requested && setup_blocker.is_none() {
            bounds
                .chunks(2)
                .map(|pair| {
                    pair.len() == 2
                        && pair_blocker(pair[0].1 - pair[0].0, pair[1].1 - pair[1].0).is_none()
                })
                .collect()
        } else {
            Vec::new()
        };
        let any_two = pair_two.iter().any(|&t| t);
        if any_two
            && slot_dma.is_none()
            && let Some(arena) = io.as_ref()
        {
            *slot_dma = SlotDma::new(arena);
        }
        if TRACE
            && any_two
            && let (Some(dma), Some(arena)) = (slot_dma.as_mut(), io.as_ref())
        {
            dma.follow_trace(arena);
        }
        // The reason is built only when it differs from the one already logged.
        let already_noted = matches!(setup_blocker, Some(b) if slot_note.as_deref() == Some(b));
        if requested && !already_noted {
            let note: Option<String> = match setup_blocker {
                Some(b) => Some(b.to_string()),
                None => bounds.chunks(2).enumerate().find_map(|(i, pair)| {
                    (!pair_two.get(i).copied().unwrap_or(false) && pair.len() == 2)
                        .then(|| pair_blocker(pair[0].1 - pair[0].0, pair[1].1 - pair[1].0))
                        .flatten()
                }),
            };
            if note.is_some() && note != *slot_note {
                eprintln!(
                    "  [pack-llm] prefill pair on one I/O slot although two were requested: {}",
                    note.as_deref().unwrap_or_default()
                );
            }
            *slot_note = note;
        }
        let defer_outputs = opts.prefill_slot_defer;
        if any_two && opts.verbose {
            eprintln!(
                "  [pack-llm] prefill on two I/O slots ({} chunks, deferred outputs {})",
                bounds.len(),
                if defer_outputs { "on" } else { "off" }
            );
        }
        let two_now = std::cell::Cell::new(false);
        let slot_dma = std::cell::RefCell::new(if any_two { slot_dma.as_mut() } else { None });
        let counters = io.as_ref().map(|io| io.counters());
        let host_ctx = QwenPrefillHost {
            cfg,
            counters: counters.as_deref(),
            phase_stats: opts.dispatch_stats,
            hblk: *hadamard_blk,
            embed_tokens,
            layers,
            rope,
            rope_sliding: rope_sliding.as_ref(),
            extra_ropes,
            layer_extra_rope_idx,
            final_norm,
            loop_final_norm: loop_final_norm.as_deref(),
            prompt_len: prompt_ids.len(),
            collect_all_xn,
        };
        let mut npu = PrefillNpu::<TRACE> {
            backend: &opts.backend,
            dev: dev.as_ref(),
            io: io.as_mut(),
            timeout_ms: opts.timeout_ms,
            npu_ns,
        };
        let has_device = npu.has_device();
        let lag = opts
            .prefill_overlap_lag
            .unwrap_or(QWEN_LLAMA_DEFAULT_PREFILL_OVERLAP_LAG);
        let mut host = |st: &mut QwenPrefillChunk, k: usize| {
            if two_now.get()
                && let Some(dma) = slot_dma.borrow_mut().as_deref_mut()
            {
                let token = st.start;
                prefill_flush::<_, _, TRACE>(st, dma, token)?;
            }
            host_ctx.phase(st, k, prompt_ids, states, scratch, &mut all_xns)
        };
        let mut stage = |st: &mut QwenPrefillChunk, k: usize| {
            let jobs = qwen_prefill_jobs(layers, k);
            let two = two_now.get();
            prefill_stage_slots(has_device, &jobs, st, two, defer_outputs);
            if !two {
                return Ok(());
            }
            match slot_dma.borrow_mut().as_deref_mut() {
                Some(dma) => {
                    let token = st.start;
                    prefill_upload::<_, _, TRACE>(&jobs, st, dma, token)
                }
                None => Ok(()),
            }
        };
        let mut npu_phase =
            |st: &mut QwenPrefillChunk, k: usize, overlap: Option<OverlapFn<'_>>| {
                if TRACE && let Some(io) = npu.io.as_deref_mut() {
                    io.set_dispatch_token(st.start);
                }
                prefill_dispatch(&mut npu, &qwen_prefill_jobs(layers, k), st, overlap)
            };
        let mut res = Ok(());
        for (i, pair) in bounds.chunks(2).enumerate() {
            let two = pair_two.get(i).copied().unwrap_or(false);
            two_now.set(two);
            let mut a = QwenPrefillChunk::new(pair[0]);
            let mut b = pair.get(1).map(|&bounds| {
                let mut b = QwenPrefillChunk::new(bounds);
                b.slot = usize::from(two);
                b
            });
            res = run_prefill_pair(
                &mut a,
                b.as_mut(),
                n_npu,
                lag,
                &mut host,
                &mut stage,
                &mut npu_phase,
            );
            if res.is_err() {
                break;
            }
        }
        drop(npu_phase);
        drop(host);
        // A failed slot transfer leaves the device state unknown: no later dispatch may reuse it.
        if let Some(reason) = slot_dma.borrow().as_deref().and_then(SlotDma::failure)
            && let Some(arena) = npu.io.as_deref_mut()
        {
            arena.mark_aborted(format!("second prefill slot: {reason}"));
        }
        res?;
        Ok(all_xns)
    }

    /// Evaluate one logit row per prompt token in sequence order.
    pub fn eval_prompt_logits(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>> {
        run_with_dispatch_trace!(self, eval_prompt_logits_impl(prompt_ids))
    }

    fn eval_prompt_logits_impl<const TRACE: bool>(
        &mut self,
        prompt_ids: &[u32],
    ) -> Result<Vec<f32>> {
        let mut logits =
            prompt_logits_buffer(prompt_ids.len(), self.cfg.vocab_size, self.opts.max_seq_len)?;
        self.reset_state();
        if TRACE && let Some(io) = &mut self.io {
            io.set_dispatch_context(DispatchPhase::Eval, 0);
        }
        let mut npu_ns = 0;
        // Like main, a one-token prompt never asks for the batched chunk size.
        let chunk_cap = if prompt_ids.len() > 1 {
            self.batched_prefill_chunk_size()
        } else {
            1
        };
        self.note_unbatched(prompt_ids.len(), chunk_cap);
        if prompt_ids.len() > 1 && chunk_cap > 1 {
            let xns = self.forward_prompt_batched::<TRACE>(prompt_ids, true, &mut npu_ns)?;
            let mut pos = 0;
            for xn in xns {
                if TRACE && let Some(io) = &mut self.io {
                    io.set_dispatch_token(pos);
                    pos += 1;
                }
                self.scratch.xn_rot.copy_from_slice(&xn);
                self.compute_logits::<TRACE>(&mut npu_ns)?;
                logits.extend_from_slice(&self.scratch.logits);
            }
        } else {
            for (pos, &id) in prompt_ids.iter().enumerate() {
                if TRACE && let Some(io) = &mut self.io {
                    io.set_dispatch_token(pos);
                }
                self.forward_to_final_xn::<TRACE>(id as usize, pos, &mut npu_ns, false)?;
                self.compute_logits::<TRACE>(&mut npu_ns)?;
                logits.extend_from_slice(&self.scratch.logits);
            }
        }
        Ok(logits)
    }

    /// Prefill `prompt_ids` and compute logits only at the final token position, returning
    /// `(last_logits, prefill_ms, prefill_npu_ms)`.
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
        self.reset_state();
        if TRACE && let Some(io) = &mut self.io {
            io.set_dispatch_context(DispatchPhase::Eval, 0);
        }
        let mut npu_ns = 0u64;
        let t0 = Instant::now();
        // Like main, a one-token prompt never asks for the batched chunk size.
        let chunk_cap = if prompt_ids.len() > 1 {
            self.batched_prefill_chunk_size()
        } else {
            1
        };
        self.note_unbatched(prompt_ids.len(), chunk_cap);
        if prompt_ids.len() > 1 && chunk_cap > 1 {
            self.forward_prompt_batched::<TRACE>(prompt_ids, false, &mut npu_ns)?;
        } else {
            for (pos, &id) in prompt_ids.iter().enumerate() {
                if TRACE && let Some(io) = &mut self.io {
                    io.set_dispatch_token(pos);
                }
                self.forward_to_final_xn::<TRACE>(id as usize, pos, &mut npu_ns, false)?;
            }
        }
        if TRACE && let Some(io) = &mut self.io {
            io.set_dispatch_token(prompt_ids.len() - 1);
        }
        self.compute_logits::<TRACE>(&mut npu_ns)?;
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let prefill_npu_ms = npu_ns as f64 / 1e6;
        Ok((self.scratch.logits.clone(), prefill_ms, prefill_npu_ms))
    }

    /// Fast zero-alloc greedy decode step using direct `i8` `lm_head` argmax.
    pub fn step_token_argmax(
        &mut self,
        token_id: usize,
        pos: usize,
        npu_ns: &mut u64,
    ) -> Result<u32> {
        run_with_dispatch_trace!(self, step_token_argmax_impl(token_id, pos, npu_ns))
    }

    fn step_token_argmax_impl<const TRACE: bool>(
        &mut self,
        token_id: usize,
        pos: usize,
        npu_ns: &mut u64,
    ) -> Result<u32> {
        if TRACE && let Some(io) = &mut self.io {
            io.set_dispatch_context(DispatchPhase::Decode, pos);
        }
        self.forward_to_final_xn::<TRACE>(token_id, pos, npu_ns, true)?;
        run_sharded_argmax::<TRACE>(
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

    /// Run prefill over `prompt_ids` + greedy autoregressive decode up to `max_new_tokens`.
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

    /// [`Self::generate_ids`], calling `on_token` with each selected ID (a stop ID included) before
    /// the next decode step. `Break` ends the generation after that ID; the report covers the IDs
    /// so far, and its decode times leave out the time spent in `on_token`.
    ///
    /// `on_token` runs between two steps with no NPU work in flight, so it may take its time. The
    /// runner is ready for the next prompt after `Break`, or after a panic in `on_token`.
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
        self.reset_state();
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
        // Like main, a one-token prompt never asks for the batched chunk size.
        let chunk_cap = if prompt_ids.len() > 1 {
            self.batched_prefill_chunk_size()
        } else {
            1
        };
        self.note_unbatched(prompt_ids.len(), chunk_cap);
        if prompt_ids.len() > 1 && chunk_cap > 1 {
            self.forward_prompt_batched::<TRACE>(prompt_ids, false, &mut prefill_npu_ns)?;
            if TRACE && let Some(io) = &mut self.io {
                io.set_dispatch_token(prompt_ids.len() - 1);
            }
        } else {
            for (pos, &tid) in prompt_ids.iter().enumerate() {
                if TRACE && let Some(io) = &mut self.io {
                    io.set_dispatch_token(pos);
                }
                self.forward_to_final_xn::<TRACE>(tid as usize, pos, &mut prefill_npu_ns, false)?;
            }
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
        let mut callback = Duration::ZERO;

        for (step, pos) in (0..max_new_tokens).zip(prompt_ids.len()..) {
            gen_ids.push(next_tok);
            let t_callback = Instant::now();
            let ended = on_token(next_tok).is_break();
            callback += t_callback.elapsed();
            if ended {
                break;
            }
            if stop_on_eos && self.cfg.eos_token_ids.contains(&next_tok) {
                break;
            }
            if step + 1 == max_new_tokens || pos >= self.opts.max_seq_len {
                break;
            }
            next_tok =
                self.step_token_argmax_impl::<TRACE>(next_tok as usize, pos, &mut decode_npu_ns)?;
        }
        let decode_ms = t_decode.elapsed().saturating_sub(callback).as_secs_f64() * 1000.0;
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
            arch_family: format!("{:?}", self.cfg.arch_family),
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
            phase_timings: None,
        })
    }
}

// ============================================================================
// Overlapped Batched Prefill (two prompt chunks in flight)
// ============================================================================

/// NPU phases per decoder layer: mixer input projection(s), mixer output, gate/up, down.
const QWEN_PREFILL_NPU_PHASES: usize = 4;

/// Default prefill overlap lag for Qwen/Llama packs: on Qwen3-1.7B Global8 M=64 silicon, lag 1
/// gave the lowest NPU wait and TTFT.
const QWEN_LLAMA_DEFAULT_PREFILL_OVERLAP_LAG: usize = 1;

fn validate_prompt_ids(prompt_ids: &[u32], max_seq_len: usize, vocab_size: usize) -> Result<()> {
    if prompt_ids.is_empty() {
        return Err(ExtRuntimeError::Validation("empty prompt_ids".into()));
    }
    if prompt_ids.len() > max_seq_len {
        return Err(ExtRuntimeError::Validation(format!(
            "prompt length {} exceeds max_seq_len {max_seq_len}",
            prompt_ids.len()
        )));
    }
    if let Some(&tid) = prompt_ids.iter().find(|&&t| (t as usize) >= vocab_size) {
        return Err(ExtRuntimeError::Validation(format!(
            "token_id {tid} >= vocab_size {vocab_size}"
        )));
    }
    Ok(())
}

/// Activations of one prompt chunk between overlapped prefill phases.
struct QwenPrefillChunk {
    start: usize,
    rows: usize,
    h_rows: Vec<f32>,
    xn_raw_rows: Vec<f32>,
    xn_rot_rows: Vec<f32>,
    /// Fused QKV, GDN fused input, GDN QKV, or separate Q projection rows.
    mix_rows: Vec<f32>,
    /// Separate K projection rows or GDN Z rows.
    k_rows: Vec<f32>,
    /// Separate V projection rows.
    v_rows: Vec<f32>,
    q_split_rows: Vec<f32>,
    q_gate_rows: Vec<f32>,
    attn_rows: Vec<f32>,
    o_rows: Vec<f32>,
    /// Fused gate/up rows or separate gate rows.
    gu_rows: Vec<f32>,
    u_rows: Vec<f32>,
    act_rows: Vec<f32>,
    down_rows: Vec<f32>,
    staged: Vec<Option<StagedRows>>,
    pending: Vec<(usize, RawRows)>,
    /// Arena slot of this chunk's dispatches (`1` only for the later chunk with two slots).
    slot: usize,
}

/// Chunk buffers read or written by overlapped-prefill projections.
#[derive(Clone, Copy)]
enum QwenBuf {
    XnRot,
    Mix,
    K,
    V,
    Gate,
    Attn,
    O,
    Gu,
    U,
    Act,
    Down,
}

impl PrefillChunk<QwenBuf> for QwenPrefillChunk {
    fn rows(&self) -> usize {
        self.rows
    }

    fn buf(&mut self, id: QwenBuf) -> &mut Vec<f32> {
        match id {
            QwenBuf::XnRot => &mut self.xn_rot_rows,
            QwenBuf::Mix => &mut self.mix_rows,
            QwenBuf::K => &mut self.k_rows,
            QwenBuf::V => &mut self.v_rows,
            QwenBuf::Gate => &mut self.q_gate_rows,
            QwenBuf::Attn => &mut self.attn_rows,
            QwenBuf::O => &mut self.o_rows,
            QwenBuf::Gu => &mut self.gu_rows,
            QwenBuf::U => &mut self.u_rows,
            QwenBuf::Act => &mut self.act_rows,
            QwenBuf::Down => &mut self.down_rows,
        }
    }

    fn staged(&mut self) -> &mut Vec<Option<StagedRows>> {
        &mut self.staged
    }

    fn pending(&mut self) -> &mut Vec<(usize, RawRows)> {
        &mut self.pending
    }

    fn slot(&self) -> usize {
        self.slot
    }
}

impl QwenPrefillChunk {
    fn new((start, end): (usize, usize)) -> Self {
        Self {
            start,
            rows: end - start,
            h_rows: Vec::new(),
            xn_raw_rows: Vec::new(),
            xn_rot_rows: Vec::new(),
            mix_rows: Vec::new(),
            k_rows: Vec::new(),
            v_rows: Vec::new(),
            q_split_rows: Vec::new(),
            q_gate_rows: Vec::new(),
            attn_rows: Vec::new(),
            o_rows: Vec::new(),
            gu_rows: Vec::new(),
            u_rows: Vec::new(),
            act_rows: Vec::new(),
            down_rows: Vec::new(),
            staged: Vec::new(),
            pending: Vec::new(),
            slot: 0,
        }
    }
}

/// Resolve the RoPE table for `layer`, returning `None` for NoPE layers (`layer_rope_theta[l] <= 0`).
fn rope_for_layer<'a>(
    cfg: &QwenLlamaPackConfig,
    rope: &'a PartialRopeTable,
    rope_sliding: Option<&'a PartialRopeTable>,
    extra_ropes: &'a [PartialRopeTable],
    layer_extra_rope_idx: &[Option<usize>],
    l: usize,
) -> Option<&'a PartialRopeTable> {
    if cfg.is_nope_layer(l) {
        return None;
    }
    if let Some(Some(idx)) = layer_extra_rope_idx.get(l) {
        return extra_ropes.get(*idx);
    }
    if cfg.is_sliding_attn_layer(l)
        && let Some(rs) = rope_sliding
    {
        Some(rs)
    } else {
        Some(rope)
    }
}

/// Read-only model state used by the host phases of overlapped prefill.
struct QwenPrefillHost<'a> {
    cfg: &'a QwenLlamaPackConfig,
    counters: Option<&'a DispatchCounters>,
    /// Time each host phase (`--dispatch-stats` only).
    phase_stats: bool,
    hblk: usize,
    embed_tokens: &'a HostTable,
    layers: &'a [QwenLlamaLayer],
    rope: &'a PartialRopeTable,
    rope_sliding: Option<&'a PartialRopeTable>,
    extra_ropes: &'a [PartialRopeTable],
    layer_extra_rope_idx: &'a [Option<usize>],
    final_norm: &'a [f32],
    loop_final_norm: Option<&'a [f32]>,
    prompt_len: usize,
    collect_all_xn: bool,
}

impl QwenPrefillHost<'_> {
    /// Host phase `k`: `0` embeds the chunk and normalizes layer 0; phase `4 * l + j + 1` follows
    /// NPU phase `j` of layer `l`.
    fn phase(
        &self,
        st: &mut QwenPrefillChunk,
        k: usize,
        prompt_ids: &[u32],
        states: &mut [LayerState],
        sc: &mut QwenLlamaScratch,
        all_xns: &mut Vec<Vec<f32>>,
    ) -> Result<()> {
        let h = self.cfg.hidden_size;
        let c = st.rows;
        if k == 0 {
            let rows = zeroed_rows(&mut st.h_rows, c * h);
            for (r, &tid) in prompt_ids[st.start..st.start + c].iter().enumerate() {
                let row = &mut rows[r * h..(r + 1) * h];
                self.embed_tokens.decode_row_scaled(
                    tid as usize,
                    self.cfg.embedding_multiplier,
                    row,
                );
                if self.cfg.arch_family == ArchFamily::MuseGlimmer {
                    v_norm_heads_inplace(row, h, self.cfg.rms_norm_eps);
                }
            }
            self.pre_layer(st, 0);
            return Ok(());
        }
        let done = k - 1;
        prefill_finish(&qwen_prefill_jobs(self.layers, done), st, self.counters)?;
        let log_l = done / QWEN_PREFILL_NPU_PHASES;
        let phys_l = log_l % self.layers.len();
        let layer = &self.layers[phys_l];
        let t_phase = self.phase_stats.then(Instant::now);
        let kind = done % QWEN_PREFILL_NPU_PHASES;
        let res = self.phase_body(st, kind, log_l, phys_l, layer, states, sc, all_xns);
        if let (Some(c), Some(t)) = (self.counters, t_phase) {
            c.host_phase_since(kind, t);
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn phase_body(
        &self,
        st: &mut QwenPrefillChunk,
        kind: usize,
        log_l: usize,
        phys_l: usize,
        layer: &QwenLlamaLayer,
        states: &mut [LayerState],
        sc: &mut QwenLlamaScratch,
        all_xns: &mut Vec<Vec<f32>>,
    ) -> Result<()> {
        let h = self.cfg.hidden_size;
        let c = st.rows;
        match kind {
            0 => self.mixer(st, phys_l, layer, &mut states[log_l], sc),
            1 => {
                let eps = self.cfg.rms_norm_eps;
                let post_eps = self.cfg.effective_post_norm_eps();
                zeroed_rows(&mut st.xn_raw_rows, c * h);
                add_post_norm_residual_rows(
                    &mut st.h_rows,
                    &st.o_rows,
                    layer.post_op_norm.as_deref(),
                    post_eps,
                    self.cfg.residual_multiplier,
                    &mut st.xn_raw_rows,
                );
                for r in 0..c {
                    let h_r = &st.h_rows[r * h..(r + 1) * h];
                    let rot_r = &mut st.xn_rot_rows[r * h..(r + 1) * h];
                    rms_norm_into(h_r, &layer.post_ln, eps, rot_r);
                    if self.hblk > 1 {
                        fwht_blocks_inplace(rot_r, self.hblk);
                    }
                }
            }
            2 => self.mlp_act(st, layer),
            _ => {
                zeroed_rows(&mut st.xn_raw_rows, c * h);
                add_post_norm_residual_rows(
                    &mut st.h_rows,
                    &st.down_rows,
                    layer.post_ffn_norm.as_deref(),
                    self.cfg.effective_post_norm_eps(),
                    self.cfg.residual_multiplier,
                    &mut st.xn_raw_rows,
                );
                let total_log = self.layers.len() * self.cfg.num_loops.max(1);
                let next_log = log_l + 1;
                if next_log < total_log {
                    let next_phys = next_log % self.layers.len();
                    if next_phys == 0 && !self.cfg.skip_loop_final_norm {
                        let lnorm = self.loop_final_norm.unwrap_or(self.final_norm);
                        zeroed_rows(&mut st.xn_raw_rows, c * h);
                        for r in 0..c {
                            let h_r = &st.h_rows[r * h..(r + 1) * h];
                            let tmp_r = &mut st.xn_raw_rows[r * h..(r + 1) * h];
                            rms_norm_into(h_r, lnorm, self.cfg.rms_norm_eps, tmp_r);
                        }
                        st.h_rows.copy_from_slice(&st.xn_raw_rows);
                    }
                    self.pre_layer(st, next_phys);
                } else {
                    self.finish(st, sc, all_xns);
                }
            }
        }
        Ok(())
    }

    fn pre_layer(&self, st: &mut QwenPrefillChunk, l: usize) {
        let h = self.cfg.hidden_size;
        let c = st.rows;
        let layer = &self.layers[l];
        st.xn_raw_rows.resize(c * h, 0.0);
        st.xn_rot_rows.resize(c * h, 0.0);
        for r in 0..c {
            let h_r = &st.h_rows[r * h..(r + 1) * h];
            let raw_r = &mut st.xn_raw_rows[r * h..(r + 1) * h];
            let rot_r = &mut st.xn_rot_rows[r * h..(r + 1) * h];
            layer.prepare_mixer_input(h_r, self.cfg.rms_norm_eps, self.hblk, raw_r, rot_r);
        }
    }

    fn mixer(
        &self,
        st: &mut QwenPrefillChunk,
        l: usize,
        layer: &QwenLlamaLayer,
        state: &mut LayerState,
        _sc: &mut QwenLlamaScratch,
    ) {
        let cfg = self.cfg;
        let h = cfg.hidden_size;
        let eps = cfg.rms_norm_eps;
        let c = st.rows;
        match &layer.mixer {
            MixerBlock::ShortConv(conv) => {
                let attn_rows = zeroed_rows(&mut st.attn_rows, c * h);
                conv.step_batch_into(state.short_conv(), c, &st.mix_rows, attn_rows);
                apply_prep_rows_inplace(attn_rows, c, h, self.hblk, conv.o_smooth_inv.as_deref());
            }
            MixerBlock::Gdn(gdn) => {
                let GdnConfig {
                    conv_dim,
                    val_dim,
                    in_proj_dim,
                    ..
                } = gdn.cfg;
                let attn_rows = zeroed_rows(&mut st.attn_rows, c * val_dim);
                match &gdn.in_proj {
                    GdnInProj::Fused(_) => {
                        gdn.step_batch_into(
                            state.gdn(),
                            c,
                            &st.xn_raw_rows,
                            h,
                            &st.mix_rows,
                            in_proj_dim,
                            &st.mix_rows,
                            conv_dim,
                            in_proj_dim,
                            eps,
                            attn_rows,
                        );
                    }
                    GdnInProj::Separate { .. } => {
                        let z_dim = in_proj_dim - conv_dim;
                        gdn.step_batch_into(
                            state.gdn(),
                            c,
                            &st.xn_raw_rows,
                            h,
                            &st.mix_rows,
                            conv_dim,
                            &st.k_rows,
                            0,
                            z_dim,
                            eps,
                            attn_rows,
                        );
                    }
                }
                apply_prep_rows_inplace(
                    attn_rows,
                    c,
                    val_dim,
                    self.hblk,
                    gdn.o_smooth_inv.as_deref(),
                );
            }
            MixerBlock::FullAttn(attn) => {
                let q_dim = cfg.q_dim;
                let q_proj_dim = cfg.q_proj_out_dim;
                let kv_dim = cfg.kv_dim;
                let hd = cfg.head_dim;
                let n_heads = cfg.num_attention_heads;
                let attn_scale = cfg.attn_scale();
                let qkv_stride = cfg.qkv_proj_dim;
                let gated = cfg.attn_output_gate;
                let is_fused = matches!(attn.qkv, QkvProj::Fused(_));
                if gated {
                    zeroed_rows(&mut st.q_split_rows, c * q_dim);
                    zeroed_rows(&mut st.q_gate_rows, c * q_dim);
                }
                let kv = state.kv();
                for r in 0..c {
                    let pos = st.start + r;
                    let (q_raw, k_part, v_part): (&mut [f32], &mut [f32], &mut [f32]) = if is_fused
                    {
                        let (q_raw, rest) = st.mix_rows[r * qkv_stride..(r + 1) * qkv_stride]
                            .split_at_mut(q_proj_dim);
                        let (k_part, v_rest) = rest.split_at_mut(kv_dim);
                        (q_raw, k_part, &mut v_rest[..kv_dim])
                    } else {
                        (
                            &mut st.mix_rows[r * q_proj_dim..(r + 1) * q_proj_dim],
                            &mut st.k_rows[r * kv_dim..(r + 1) * kv_dim],
                            &mut st.v_rows[r * kv_dim..(r + 1) * kv_dim],
                        )
                    };
                    add_bias_inplace(q_raw, attn.q_bias.as_deref());
                    add_bias_inplace(k_part, attn.k_bias.as_deref());
                    add_bias_inplace(v_part, attn.v_bias.as_deref());

                    let q_slice: &mut [f32] = if gated {
                        let qs = &mut st.q_split_rows[r * q_dim..(r + 1) * q_dim];
                        let qg = &mut st.q_gate_rows[r * q_dim..(r + 1) * q_dim];
                        for h_idx in 0..n_heads {
                            let src = h_idx * 2 * hd;
                            let dst = h_idx * hd;
                            qs[dst..dst + hd].copy_from_slice(&q_raw[src..src + hd]);
                            qg[dst..dst + hd].copy_from_slice(&q_raw[src + hd..src + 2 * hd]);
                        }
                        qs
                    } else {
                        &mut q_raw[..q_dim]
                    };
                    if let Some(ref qn) = attn.q_norm {
                        rms_norm_heads_inplace(q_slice, qn, eps);
                    } else if self.cfg.arch_family == ArchFamily::MuseGlimmer {
                        v_norm_heads_inplace(q_slice, hd, eps);
                    }
                    if let Some(ref kn) = attn.k_norm {
                        rms_norm_heads_inplace(k_part, kn, eps);
                    } else if self.cfg.arch_family == ArchFamily::MuseGlimmer {
                        v_norm_heads_inplace(k_part, hd, eps);
                    }
                    if let Some(rope_l) = rope_for_layer(
                        self.cfg,
                        self.rope,
                        self.rope_sliding,
                        self.extra_ropes,
                        self.layer_extra_rope_idx,
                        l,
                    ) {
                        rope_l.apply_inplace(q_slice, pos);
                        rope_l.apply_inplace(k_part, pos);
                    }
                    kv.write_pos(pos, k_part, v_part);
                }
                let attn_rows = zeroed_rows(&mut st.attn_rows, c * q_dim);
                let (q_src, q_stride) = if gated {
                    (&st.q_split_rows, q_dim)
                } else if is_fused {
                    (&st.mix_rows, qkv_stride)
                } else {
                    (&st.mix_rows, q_proj_dim)
                };
                kv.attend_batch_into(
                    st.start,
                    c,
                    q_src,
                    q_stride,
                    n_heads,
                    attn_scale,
                    self.cfg.sliding_window_for_layer(l),
                    attn_rows,
                );
                for r in 0..c {
                    let attn_r = &mut attn_rows[r * q_dim..(r + 1) * q_dim];
                    if gated || attn.attn_gate_proj.is_some() {
                        let qg = &st.q_gate_rows[r * q_dim..(r + 1) * q_dim];
                        for i in 0..q_dim {
                            attn_r[i] *= sigmoid_f32(qg[i]);
                        }
                    }
                    if let Some(ref gate_w) = attn.head_gate {
                        apply_head_gate_inplace(
                            attn_r,
                            &st.xn_raw_rows[r * h..(r + 1) * h],
                            gate_w,
                            n_heads,
                            hd,
                        );
                    }
                    apply_prep_inplace(attn_r, self.hblk, attn.o_smooth_inv.as_deref());
                }
            }
        }
    }

    fn mlp_act(&self, st: &mut QwenPrefillChunk, layer: &QwenLlamaLayer) {
        let inter = self.cfg.intermediate_size;
        let c = st.rows;
        let act_rows = zeroed_rows(&mut st.act_rows, c * inter);
        let n_threads = crate::host_simd::host_thread_cap().min(c);
        let threaded = c >= 16 && c.saturating_mul(inter) >= 65_536 && n_threads > 1;
        let hblk = self.hblk;
        let down_smooth = layer.down_smooth_inv.as_deref();
        match &layer.gate_up {
            MlpGateUp::Fused(_) => {
                let gu_rows = &st.gu_rows;
                if threaded {
                    let (r_starts, chunk_lens) = split_rows(c, n_threads, inter);
                    crate::host_simd::parallel_for_chunks_mut(
                        act_rows,
                        &chunk_lens,
                        n_threads,
                        |ci, act_c| {
                            let r0 = r_starts[ci];
                            let count = act_c.len() / inter;
                            let gu_c = &gu_rows[r0 * 2 * inter..(r0 + count) * 2 * inter];
                            for (gu_r, act_r) in gu_c
                                .chunks_exact(2 * inter)
                                .zip(act_c.chunks_exact_mut(inter))
                            {
                                crate::host_simd::silu_mul_into(
                                    &gu_r[..inter],
                                    &gu_r[inter..2 * inter],
                                    act_r,
                                );
                                apply_prep_inplace(act_r, hblk, down_smooth);
                            }
                        },
                    );
                } else {
                    for r in 0..c {
                        let gu_r = &gu_rows[r * 2 * inter..(r + 1) * 2 * inter];
                        let act_r = &mut act_rows[r * inter..(r + 1) * inter];
                        crate::host_simd::silu_mul_into(
                            &gu_r[..inter],
                            &gu_r[inter..2 * inter],
                            act_r,
                        );
                        apply_prep_inplace(act_r, hblk, down_smooth);
                    }
                }
            }
            MlpGateUp::Separate { .. } => {
                let (g_rows, u_rows) = (&st.gu_rows, &st.u_rows);
                if threaded {
                    let (r_starts, chunk_lens) = split_rows(c, n_threads, inter);
                    crate::host_simd::parallel_for_chunks_mut(
                        act_rows,
                        &chunk_lens,
                        n_threads,
                        |ci, act_c| {
                            let off = r_starts[ci] * inter;
                            let len = act_c.len();
                            crate::host_simd::silu_mul_into(
                                &g_rows[off..off + len],
                                &u_rows[off..off + len],
                                act_c,
                            );
                            for act_r in act_c.chunks_exact_mut(inter) {
                                apply_prep_inplace(act_r, hblk, down_smooth);
                            }
                        },
                    );
                } else {
                    crate::host_simd::silu_mul_into(g_rows, u_rows, act_rows);
                    for act_r in act_rows.chunks_exact_mut(inter) {
                        apply_prep_inplace(act_r, hblk, down_smooth);
                    }
                }
            }
        }
    }

    fn finish(
        &self,
        st: &QwenPrefillChunk,
        sc: &mut QwenLlamaScratch,
        all_xns: &mut Vec<Vec<f32>>,
    ) {
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let c = st.rows;
        if self.collect_all_xn {
            for r in 0..c {
                rms_norm_into(
                    &st.h_rows[r * h..(r + 1) * h],
                    self.final_norm,
                    eps,
                    &mut sc.xn_rot,
                );
                if self.hblk > 1 {
                    fwht_blocks_inplace(&mut sc.xn_rot, self.hblk);
                }
                all_xns.push(sc.xn_rot.clone());
            }
        } else if st.start + c == self.prompt_len {
            let last = c - 1;
            rms_norm_into(
                &st.h_rows[last * h..(last + 1) * h],
                self.final_norm,
                eps,
                &mut sc.xn_rot,
            );
            if self.hblk > 1 {
                fwht_blocks_inplace(&mut sc.xn_rot, self.hblk);
            }
        }
    }
}

/// Projections of NPU phase `k`: phase `k % 4` (mixer input, mixer output, gate/up, down) of
/// layer `k / 4`, in dispatch order.
fn qwen_prefill_jobs(layers: &[QwenLlamaLayer], k: usize) -> Vec<PrefillJob<'_, QwenBuf>> {
    let layer = &layers[(k / QWEN_PREFILL_NPU_PHASES) % layers.len()];
    let job = |proj, input, output| PrefillJob {
        proj,
        input,
        output,
    };
    match k % QWEN_PREFILL_NPU_PHASES {
        0 => match &layer.mixer {
            MixerBlock::ShortConv(conv) => vec![job(&conv.in_proj, QwenBuf::XnRot, QwenBuf::Mix)],
            MixerBlock::Gdn(gdn) => match &gdn.in_proj {
                GdnInProj::Fused(fused) => vec![job(fused, QwenBuf::XnRot, QwenBuf::Mix)],
                GdnInProj::Separate { qkv, z } => vec![
                    job(qkv, QwenBuf::XnRot, QwenBuf::Mix),
                    job(z, QwenBuf::XnRot, QwenBuf::K),
                ],
            },
            MixerBlock::FullAttn(attn) => {
                let mut jobs = match &attn.qkv {
                    QkvProj::Fused(qkv) => vec![job(qkv, QwenBuf::XnRot, QwenBuf::Mix)],
                    QkvProj::Separate { q, k, v } => vec![
                        job(q, QwenBuf::XnRot, QwenBuf::Mix),
                        job(k, QwenBuf::XnRot, QwenBuf::K),
                        job(v, QwenBuf::XnRot, QwenBuf::V),
                    ],
                };
                if let Some(ref ag) = attn.attn_gate_proj {
                    jobs.push(job(ag, QwenBuf::XnRot, QwenBuf::Gate));
                }
                jobs
            }
        },
        1 => {
            let proj = match &layer.mixer {
                MixerBlock::ShortConv(conv) => &conv.out_proj,
                MixerBlock::Gdn(gdn) => &gdn.out_proj,
                MixerBlock::FullAttn(attn) => &attn.o_proj,
            };
            vec![job(proj, QwenBuf::Attn, QwenBuf::O)]
        }
        2 => match &layer.gate_up {
            MlpGateUp::Fused(gu) => vec![job(gu, QwenBuf::XnRot, QwenBuf::Gu)],
            MlpGateUp::Separate { gate, up } => vec![
                job(gate, QwenBuf::XnRot, QwenBuf::Gu),
                job(up, QwenBuf::XnRot, QwenBuf::U),
            ],
        },
        _ => vec![job(&layer.down_proj, QwenBuf::Act, QwenBuf::Down)],
    }
}

#[cfg(test)]
#[path = "pack_qwen/hf_tests.rs"]
mod hf_tests;

/// Whether `args` formats to exactly `s`, compared piece by piece without allocating.
fn formats_as(args: std::fmt::Arguments<'_>, s: &str) -> bool {
    struct Eq<'a>(&'a str);
    impl std::fmt::Write for Eq<'_> {
        fn write_str(&mut self, part: &str) -> std::fmt::Result {
            match self.0.strip_prefix(part) {
                Some(rest) => {
                    self.0 = rest;
                    Ok(())
                }
                None => Err(std::fmt::Error),
            }
        }
    }
    let mut eq = Eq(s);
    std::fmt::write(&mut eq, args).is_ok() && eq.0.is_empty()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::archive::{
        BundleEntryMeta, CompressionKind, EntryKind, FEATURE_HADAMARD_BLOCK_V1,
        FLAG_HAS_HADAMARD_ROTATION, FLAG_HAS_XYLO_EXT, HostTensorDtype, MXQP_HEADER_SIZE,
        MXQP_MAGIC, MXQP_VERSION, MXQP_VERSION_EXTENDED, MxqPackManifest, PAYLOAD_ALIGN,
        crc32_hash, sha256_bytes,
    };
    use crate::pack_llm::PackLlmRunner;
    use crate::schema::XyloExt;
    use serde_json::json;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    /// The one-slot note compares a reason with the last one logged without formatting it.
    #[test]
    fn slot_note_reason_compares_in_place() {
        let n = 1;
        assert!(formats_as(
            format_args!("a {n}-token prompt"),
            "a 1-token prompt"
        ));
        assert!(!formats_as(
            format_args!("a {n}-token prompt"),
            "a 1-token prompt runs"
        ));
        assert!(!formats_as(
            format_args!("a {n}-token prompt runs"),
            "a 1-token prompt"
        ));
        assert!(!formats_as(format_args!("{}", 12), "1"));
        assert!(formats_as(format_args!(""), ""));
    }

    fn f32_to_le(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn build_synthetic_single_i8_mxq(ic: usize, oc: usize, w_val: i8) -> Vec<u8> {
        let n_oc_blocks = oc.div_ceil(64);
        let n_ic_blocks = ic.div_ceil(64);
        let weg_bytes = vec![w_val as u8; n_oc_blocks * n_ic_blocks * 64 * 64];
        let mut prm_bytes = vec![0u8; n_oc_blocks * 512];
        for blk in 0..n_oc_blocks {
            let base = blk * 512;
            for lane in 0..64 {
                prm_bytes[base + 192 + lane] = 1; // mult_pos = 1
                prm_bytes[base + 320 + lane] = 1; // mult_neg = 1
            }
            prm_bytes[base + 496] = 23; // base_shift_hw = 23
        }
        build_synthetic_i8_mxq(ic, oc, &weg_bytes, &prm_bytes, &[1.0 / 127.0])
    }

    pub(crate) fn build_synthetic_i8_mxq(
        ic: usize,
        oc: usize,
        weg_bytes: &[u8],
        prm_bytes: &[u8],
        out_scales: &[f32],
    ) -> Vec<u8> {
        use aries_ioctl::ARIES_DRAM_BASE_ADDR;
        use aries_mxq::{MXQ_MAGIC, MXQ_SENTINEL, mxq_byte_sum};

        let k = ic as u32;
        let n = oc as u32;
        let imem_bytes = [0x01u8; 72];

        let mut out = Vec::new();
        out.extend_from_slice(&MXQ_MAGIC);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&7u16.to_le_bytes()); // MXQv7
        out.extend_from_slice(&3u32.to_le_bytes()); // aries-rb
        out.extend_from_slice(&0u16.to_le_bytes()); // patch
        out.push(4); // minor
        out.push(1); // major
        out.extend_from_slice(&0u32.to_le_bytes()); // flags
        out.extend_from_slice(&0x0102_0304u32.to_le_bytes()); // model_tag_id
        out.extend_from_slice(&1u32.to_le_bytes()); // 1 build component
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(b"mxcc");
        out.extend_from_slice(b"277c94f0");

        // @MMA MsgPack: {"info": {"source": "onnx", "layerOrder": ["sg0"], "modelInputList": ["in0"], "modelOutputList": ["out0"]}}
        let mut mp = Vec::new();
        mp.push(0x81);
        mp.push(0xa4);
        mp.extend_from_slice(b"info");
        mp.push(0x84);
        mp.push(0xa6);
        mp.extend_from_slice(b"source");
        mp.push(0xa4);
        mp.extend_from_slice(b"onnx");
        mp.push(0xaa);
        mp.extend_from_slice(b"layerOrder");
        mp.push(0x91);
        mp.push(0xa3);
        mp.extend_from_slice(b"sg0");
        mp.push(0xae);
        mp.extend_from_slice(b"modelInputList");
        mp.push(0x91);
        mp.push(0xa3);
        mp.extend_from_slice(b"in0");
        mp.push(0xaf);
        mp.extend_from_slice(b"modelOutputList");
        mp.push(0x91);
        mp.push(0xa4);
        mp.extend_from_slice(b"out0");

        out.extend_from_slice(b"@MMA");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&0x1fe0u32.to_le_bytes());
        out.extend_from_slice(&(mp.len() as u32).to_le_bytes());
        out.extend_from_slice(&mp);
        out.extend_from_slice(&mxq_byte_sum(&mp).to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);

        // @BDY (1 bundle)
        out.extend_from_slice(b"@BDY");
        out.extend_from_slice(&1u32.to_le_bytes());

        // @MTA
        out.extend_from_slice(b"@MTA");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);

        // @CRE (Single only)
        out.extend_from_slice(b"@CRE");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&1i16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0x20u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);

        // @IPT (1x1xk at DRAM + 0x0)
        out.extend_from_slice(b"@IPT");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(b"in0");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&1i16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0x20u32.to_le_bytes());
        out.extend_from_slice(&0x3fu32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&ARIES_DRAM_BASE_ADDR.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&7u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        for d in [1u32, 1, k, 1, 1, k, 1, 1, k] {
            out.extend_from_slice(&d.to_le_bytes());
        }
        for d in [-1i32, -1, -1] {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes());
        let in_scale = (1.0f32 / 127.0f32).to_le_bytes();
        out.extend_from_slice(&in_scale);
        out.extend_from_slice(&mxq_byte_sum(&in_scale).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);

        // @OPT (1x1xn at DRAM + 0x1000)
        out.extend_from_slice(b"@OPT");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(b"out0");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&1i16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0x20u32.to_le_bytes());
        out.extend_from_slice(&0x3fu32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(ARIES_DRAM_BASE_ADDR + 0x1000).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&u32::from(out_scales.len() > 1).to_le_bytes());
        out.extend_from_slice(&7u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        for d in [1u32, 1, n, 1, 1, n, 1, 1, n] {
            out.extend_from_slice(&d.to_le_bytes());
        }
        for d in [-1i32, -1, -1] {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes());
        let out_sc = f32_to_le(out_scales);
        out.extend_from_slice(&out_sc);
        out.extend_from_slice(&mxq_byte_sum(&out_sc).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);

        // @SQL (0)
        out.extend_from_slice(b"@SQL");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);

        // @BIN (weights + post-MAC params + IMEM bootstrap)
        let prm_off = 0x2000u64 + ((weg_bytes.len() as u64).div_ceil(4096) * 4096);
        let ddr_span = prm_off + ((prm_bytes.len() as u64).div_ceil(4096) * 4096);
        out.extend_from_slice(b"@BIN");
        out.extend_from_slice(&3u32.to_le_bytes());
        for (tag, addr, data) in [
            (0xFF4Cu32, ARIES_DRAM_BASE_ADDR + 0x2000, weg_bytes),
            (0xFF44u32, ARIES_DRAM_BASE_ADDR + prm_off, prm_bytes),
            (0xFF14u32, 0x1_0080_0000u64, &imem_bytes[..]),
        ] {
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&1i16.to_le_bytes());
            out.extend_from_slice(&1u16.to_le_bytes());
            out.extend_from_slice(&0x20u32.to_le_bytes());
            out.extend_from_slice(&0x3fu32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&addr.to_le_bytes());
            out.extend_from_slice(&(data.len() as u64).to_le_bytes());
            out.extend_from_slice(data);
            out.extend_from_slice(&mxq_byte_sum(data).to_le_bytes());
            out.extend_from_slice(&MXQ_SENTINEL);
        }
        out.extend_from_slice(&MXQ_SENTINEL);

        // @RMI (0)
        out.extend_from_slice(b"@RMI");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);

        // @CAD (0)
        out.extend_from_slice(b"@CAD");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);

        // @RLC (1 region covering all DDR blobs)
        out.extend_from_slice(b"@RLC");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&ARIES_DRAM_BASE_ADDR.to_le_bytes());
        out.extend_from_slice(&ddr_span.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);
        out
    }

    #[derive(Clone)]
    pub(crate) struct SynthEntry {
        pub(crate) name: String,
        kind: EntryKind,
        meta: Option<(HostTensorDtype, Vec<u64>)>,
        pub(crate) data: Vec<u8>,
    }

    impl SynthEntry {
        pub(crate) fn tensor(name: impl Into<String>, shape: Vec<u64>, data: &[f32]) -> Self {
            Self::raw_tensor(name, HostTensorDtype::Fp32, shape, f32_to_le(data))
        }

        pub(crate) fn raw_tensor(
            name: impl Into<String>,
            dtype: HostTensorDtype,
            shape: Vec<u64>,
            data: Vec<u8>,
        ) -> Self {
            Self {
                name: name.into(),
                kind: EntryKind::HostTensor,
                meta: Some((dtype, shape)),
                data,
            }
        }

        pub(crate) fn mxq(name: impl Into<String>, data: Vec<u8>) -> Self {
            Self {
                name: name.into(),
                kind: EntryKind::MxqSubgraph,
                meta: None,
                data,
            }
        }

        pub(crate) fn raw_bytes(name: impl Into<String>, data: Vec<u8>) -> Self {
            let len = data.len() as u64;
            Self::raw_tensor(name, HostTensorDtype::RawBytes, vec![len], data)
        }

        pub(crate) fn config_json(name: impl Into<String>, value: &Value) -> Self {
            Self {
                name: name.into(),
                kind: EntryKind::Config,
                meta: None,
                data: serde_json::to_vec(value).unwrap(),
            }
        }

        pub(crate) fn tokenizer(data: Vec<u8>) -> Self {
            Self {
                name: "tokenizer.json".into(),
                kind: EntryKind::Tokenizer,
                meta: None,
                data,
            }
        }
    }

    struct RawPayload {
        entry_id: u32,
        kind: EntryKind,
        data: Vec<u8>,
        crc: u32,
        sha: [u8; 32],
    }

    pub(crate) struct TempPack(pub(crate) PathBuf);
    impl Drop for TempPack {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    pub(crate) fn write_synthetic_pack(
        family: ArchFamily,
        config: serde_json::Value,
        hadamard_blk: usize,
        entries: &[SynthEntry],
    ) -> TempPack {
        let require_hadamard = hadamard_blk > 1;
        let hadamard_entry = require_hadamard
            .then(|| SynthEntry::tensor("hadamard_max_block", vec![1], &[hadamard_blk as f32]));
        write_synthetic_pack_with_hadamard_entry(
            family,
            config,
            require_hadamard,
            hadamard_entry.as_ref(),
            entries,
        )
    }

    pub(super) fn write_synthetic_pack_with_hadamard_entry(
        family: ArchFamily,
        config: Value,
        require_hadamard: bool,
        hadamard_entry: Option<&SynthEntry>,
        entries: &[SynthEntry],
    ) -> TempPack {
        write_synthetic_pack_full(
            family,
            config,
            require_hadamard,
            hadamard_entry,
            entries,
            &[],
            0,
        )
    }

    /// [`write_synthetic_pack`] that also declares `extra_features` and header `extra_flags`
    /// (an extended-format pack whenever any feature is required).
    pub(crate) fn write_synthetic_pack_full(
        family: ArchFamily,
        config: Value,
        require_hadamard: bool,
        hadamard_entry: Option<&SynthEntry>,
        entries: &[SynthEntry],
        extra_features: &[&str],
        extra_flags: u16,
    ) -> TempPack {
        let mut arch = XyloArch::new(family);
        arch.model_name = config
            .get("model_name")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let xylo_ext = XyloExt {
            schema_version: crate::schema::XYLO_EXT_SCHEMA_VERSION,
            xylo_arch: Some(arch),
            ..XyloExt::default()
        };
        let mut required_features: Vec<String> =
            extra_features.iter().map(|f| (*f).to_string()).collect();
        let mut flags = FLAG_HAS_XYLO_EXT | extra_flags;
        if require_hadamard {
            required_features.push(FEATURE_HADAMARD_BLOCK_V1.to_string());
            flags |= FLAG_HAS_HADAMARD_ROTATION;
        }
        let version = if required_features.is_empty() {
            MXQP_VERSION
        } else {
            MXQP_VERSION_EXTENDED
        };

        let config_entry = SynthEntry {
            name: if config.get("mm_kind").is_some() {
                "gemma4_mm_config.json"
            } else if family == ArchFamily::Gemma4 {
                "gemma4_config.json"
            } else {
                "config.json"
            }
            .into(),
            kind: EntryKind::Config,
            meta: None,
            data: serde_json::to_vec(&config).unwrap(),
        };
        let all_entries = std::iter::once(&config_entry)
            .chain(hadamard_entry)
            .chain(entries);

        let mut manifest_entries = Vec::new();
        let mut raw_payloads: Vec<RawPayload> = Vec::new();
        for (idx, e) in all_entries.enumerate() {
            let crc = crc32_hash(&e.data);
            let sha = sha256_bytes(&e.data);
            manifest_entries.push(BundleEntryMeta {
                toc_index: idx as u32,
                name: e.name.clone(),
                kind: e.kind,
                dtype: e.meta.as_ref().map(|m| m.0),
                shape: e.meta.as_ref().map(|m| m.1.clone()).unwrap_or_default(),
                compression: CompressionKind::None,
                raw_len: e.data.len() as u64,
                stored_len: e.data.len() as u64,
                crc32: crc,
                sha256: crate::archive::hex_encode(&sha),
                chunk_range: None,
                npu_ddr_addr: None,
            });
            raw_payloads.push(RawPayload {
                entry_id: idx as u32,
                kind: e.kind,
                data: e.data.clone(),
                crc,
                sha,
            });
        }

        let manifest = MxqPackManifest {
            format_version: version,
            bundle_name: format!("synth-{family:?}"),
            default_chunk_bytes: 64 * 1024 * 1024,
            xylo_ext,
            entries: manifest_entries,
            stream_chunks: crate::archive::StreamChunkTable {
                max_chunk_bytes: 64 * 1024 * 1024,
                chunks: Vec::new(),
            },
            expert_table: None,
            required_features,
        };
        let manifest_bytes = serde_json::to_vec(&manifest).unwrap();
        let manifest_off = MXQP_HEADER_SIZE as u64;
        let toc_off = (manifest_off + manifest_bytes.len() as u64).div_ceil(8) * 8;
        let toc_bytes_len = (raw_payloads.len() * crate::archive::TOC_ENTRY_SIZE) as u64;
        let payload_off = (toc_off + toc_bytes_len).div_ceil(PAYLOAD_ALIGN) * PAYLOAD_ALIGN;

        let mut payload_buf = Vec::new();
        let mut toc = Vec::with_capacity(toc_bytes_len as usize);
        for p in &raw_payloads {
            let align = PAYLOAD_ALIGN as usize;
            let pad = (align - (payload_buf.len() % align)) % align;
            payload_buf.resize(payload_buf.len() + pad, 0);
            let file_off = payload_off + payload_buf.len() as u64;
            payload_buf.extend_from_slice(&p.data);

            toc.extend_from_slice(&p.entry_id.to_le_bytes());
            toc.extend_from_slice(&(p.kind as u16).to_le_bytes());
            toc.extend_from_slice(&(CompressionKind::None as u16).to_le_bytes());
            toc.extend_from_slice(&file_off.to_le_bytes());
            toc.extend_from_slice(&(p.data.len() as u64).to_le_bytes());
            toc.extend_from_slice(&(p.data.len() as u64).to_le_bytes());
            toc.extend_from_slice(&p.crc.to_le_bytes());
            toc.extend_from_slice(&p.crc.to_le_bytes());
            toc.extend_from_slice(&p.sha);
        }
        let total_size = payload_off + payload_buf.len() as u64;

        let mut hdr = [0u8; MXQP_HEADER_SIZE];
        hdr[0..4].copy_from_slice(&MXQP_MAGIC);
        hdr[4..6].copy_from_slice(&version.to_le_bytes());
        hdr[6..8].copy_from_slice(&flags.to_le_bytes());
        hdr[8..16].copy_from_slice(&manifest_off.to_le_bytes());
        hdr[16..24].copy_from_slice(&(manifest_bytes.len() as u64).to_le_bytes());
        hdr[24..28].copy_from_slice(&crc32_hash(&manifest_bytes).to_le_bytes());
        hdr[28..32].copy_from_slice(&(raw_payloads.len() as u32).to_le_bytes());
        hdr[32..40].copy_from_slice(&toc_off.to_le_bytes());
        hdr[40..48].copy_from_slice(&payload_off.to_le_bytes());
        hdr[48..56].copy_from_slice(&total_size.to_le_bytes());
        let hcrc = crc32_hash(&hdr[0..0x3C]);
        hdr[0x3C..0x40].copy_from_slice(&hcrc.to_le_bytes());

        let mut blob = vec![0u8; total_size as usize];
        blob[0..MXQP_HEADER_SIZE].copy_from_slice(&hdr);
        blob[manifest_off as usize..manifest_off as usize + manifest_bytes.len()]
            .copy_from_slice(&manifest_bytes);
        blob[toc_off as usize..toc_off as usize + toc.len()].copy_from_slice(&toc);
        blob[payload_off as usize..payload_off as usize + payload_buf.len()]
            .copy_from_slice(&payload_buf);

        let n = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "aries_ext_pack_qwen_test_{}_{n}.mxqpack",
            std::process::id()
        ));
        std::fs::write(&path, &blob).unwrap();
        TempPack(path)
    }

    fn tiny_config() -> Value {
        json!({
            "hidden_size": 64, "intermediate_size": 64, "vocab_size": 64,
            "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1,
        })
    }

    fn tiny_weights() -> Vec<SynthEntry> {
        vec![
            SynthEntry::tensor("embed_tokens", vec![64, 64], &[1.0; 64 * 64]),
            SynthEntry::tensor("final_norm", vec![64], &[1.0; 64]),
            SynthEntry::tensor("layer_00_input_layernorm", vec![64], &[1.0; 64]),
            SynthEntry::tensor("layer_00_post_attention_layernorm", vec![64], &[1.0; 64]),
            SynthEntry::tensor("layer_00_q_norm", vec![32], &[1.0; 32]),
            SynthEntry::mxq(
                "layer_00_qkv_proj.mxq",
                build_synthetic_single_i8_mxq(64, 128, 1),
            ),
            SynthEntry::mxq(
                "layer_00_o_proj.mxq",
                build_synthetic_single_i8_mxq(64, 64, 1),
            ),
            SynthEntry::mxq(
                "layer_00_gate_up_proj.mxq",
                build_synthetic_single_i8_mxq(64, 128, 1),
            ),
            SynthEntry::mxq(
                "layer_00_down_proj.mxq",
                build_synthetic_single_i8_mxq(64, 64, 1),
            ),
            SynthEntry::mxq("lm_head.mxq", build_synthetic_single_i8_mxq(64, 64, 1)),
        ]
    }

    fn cpu_opts() -> PackLlmOptions {
        PackLlmOptions {
            backend: PackBackend::CpuSim,
            max_seq_len: 8,
            ..PackLlmOptions::default()
        }
    }

    fn assert_validation<T>(result: Result<T>, expected: &str) {
        match result {
            Err(ExtRuntimeError::Validation(message)) => {
                assert!(
                    message.contains(expected),
                    "expected {expected:?} in {message:?}"
                );
            }
            Err(other) => panic!("expected validation error about {expected}, got {other}"),
            Ok(_) => panic!("expected validation error about {expected}"),
        }
    }

    #[test]
    fn qwen_llama_load_rejects_overflowing_arena_dimensions() {
        for family in [ArchFamily::Qwen3, ArchFamily::Llama3] {
            for (field, value, expected) in [
                ("hidden_size", usize::MAX, "input arena: dimension overflow"),
                ("vocab_size", usize::MAX, "output arena: dimension overflow"),
                (
                    "intermediate_size",
                    usize::MAX / 2,
                    "output arena: dimension overflow",
                ),
            ] {
                let mut config = tiny_config();
                config["head_dim"] = json!(32);
                config[field] = json!(value);
                let pack = write_synthetic_pack(family, config, 0, &[]);
                let opts = PackLlmOptions {
                    backend: PackBackend::Mock,
                    ..cpu_opts()
                };
                assert_validation(QwenLlamaPackRunner::load(&pack.0, opts), expected);
            }
        }
    }

    #[test]
    fn malformed_config_dimensions_and_scaling_are_rejected() {
        for (key, value, expected) in [
            ("vocab_size", json!(0), "vocab_size"),
            ("hidden_size", json!(0), "hidden_size"),
            ("intermediate_size", json!(0), "intermediate_size"),
            ("num_attention_heads", json!(0), "num_attention_heads"),
            ("num_key_value_heads", json!(0), "num_key_value_heads"),
            ("num_key_value_heads", json!(3), "divisible"),
            ("head_dim", json!(0), "head_dim"),
            ("head_dim", json!(31), "head_dim"),
            ("head_dim", json!(usize::MAX - 1), "Q dimension"),
            ("rms_norm_eps", json!(1e100), "rms_norm_eps"),
            ("rope_theta", json!(-1.0), "rope_theta"),
            (
                "partial_rotary_factor",
                json!(1.25),
                "partial_rotary_factor",
            ),
            ("partial_rotary_factor", json!(0), "partial_rotary_factor"),
            (
                "rope_scaling",
                json!({"type":"llama3", "factor":0}),
                "factor",
            ),
            (
                "rope_parameters",
                json!({"rope_type":"llama3", "factor":"8"}),
                "factor",
            ),
            (
                "rope_parameters",
                json!({"rope_type":"llama3", "high_freq_factor":1}),
                "high_freq_factor",
            ),
            (
                "rope_parameters",
                json!({"rope_type":"llama3", "original_max_position_embeddings":0}),
                "original_max_position_embeddings",
            ),
        ] {
            let mut config = tiny_config();
            config[key] = value;
            let pack = write_synthetic_pack(ArchFamily::Llama3, config, 0, &[]);
            assert_validation(QwenLlamaPackRunner::load(&pack.0, cpu_opts()), expected);
        }
        let mut config = tiny_config();
        config["num_attention_heads"] = json!(5);
        config["num_key_value_heads"] = json!(2);
        config["head_dim"] = json!(16);
        let pack = write_synthetic_pack(ArchFamily::Llama3, config, 0, &[]);
        assert_validation(QwenLlamaPackRunner::load(&pack.0, cpu_opts()), "divisible");
    }

    #[test]
    fn malformed_gdn_dimensions_are_rejected() {
        for (key, value, expected) in [
            ("linear_num_key_heads", json!(0), "linear_num_key_heads"),
            ("linear_num_value_heads", json!(0), "linear_num_value_heads"),
            ("linear_num_value_heads", json!(5), "divisible"),
            ("linear_key_head_dim", json!(0), "linear_key_head_dim"),
            ("linear_value_head_dim", json!(0), "linear_value_head_dim"),
            ("linear_conv_kernel_dim", json!(0), "linear_conv_kernel_dim"),
            (
                "linear_conv_kernel_dim",
                json!(usize::MAX),
                "GDN convolution weights",
            ),
            (
                "linear_key_head_dim",
                json!(usize::MAX),
                "GDN key dimension",
            ),
        ] {
            let mut config = tiny_config();
            config["layer_types"] = json!(["linear_attention"]);
            config["linear_num_key_heads"] = json!(2);
            config["linear_num_value_heads"] = json!(4);
            config["linear_key_head_dim"] = json!(8);
            config["linear_value_head_dim"] = json!(16);
            config["linear_conv_kernel_dim"] = json!(4);
            config[key] = value;
            let pack = write_synthetic_pack(ArchFamily::Qwen3_5, config, 0, &[]);
            assert_validation(QwenLlamaPackRunner::load(&pack.0, cpu_opts()), expected);
        }
    }

    #[test]
    fn llama3_rope_scaling_defaults_apply_to_legacy_and_nested_configs() {
        for (field, rope_type) in [("rope_scaling", "type"), ("rope_parameters", "rope_type")] {
            let mut config = tiny_config();
            config[field] = json!({(rope_type): "llama3"});
            let pack =
                write_synthetic_pack(ArchFamily::Llama3, json!({"text_config":config}), 0, &[]);
            let reader = MxqPackArchive::open(&pack.0).unwrap();
            let cfg =
                QwenLlamaPackConfig::from_pack(&reader, &XyloArch::new(ArchFamily::Llama3), None)
                    .unwrap();
            assert_eq!(
                cfg.rope_scaling,
                RopeScaling::Llama3 {
                    factor: 8.0,
                    low_freq_factor: 1.0,
                    high_freq_factor: 4.0,
                    original_max_position_embeddings: 8192.0,
                }
            );
        }
    }

    #[test]
    fn llama31_and_llama32_rope_configs_are_accepted() {
        for factor in [8.0, 32.0] {
            let scaling = json!({
                "rope_type": "llama3", "factor": factor, "low_freq_factor": 1.0,
                "high_freq_factor": 4.0, "original_max_position_embeddings": 8192,
            });
            let mut legacy_config = tiny_config();
            legacy_config["rope_scaling"] = scaling.clone();
            legacy_config["rope_theta"] = json!(500_000.0);
            let mut nested_config = tiny_config();
            nested_config["rope_parameters"] = scaling;
            nested_config["rope_parameters"]["rope_theta"] = json!(500_000.0);
            let mut both_fields = legacy_config.clone();
            both_fields["rope_scaling"] = json!({"type": "llama3", "factor": factor});
            both_fields["rope_parameters"] = nested_config["rope_parameters"].clone();
            for config in [
                legacy_config,
                json!({"text_config": nested_config}),
                both_fields,
            ] {
                let pack = write_synthetic_pack(ArchFamily::Llama3, config, 0, &[]);
                let reader = MxqPackArchive::open(&pack.0).unwrap();
                let cfg = QwenLlamaPackConfig::from_pack(
                    &reader,
                    &XyloArch::new(ArchFamily::Llama3),
                    None,
                )
                .unwrap();
                assert_eq!(cfg.rope_theta, 500_000.0);
                assert_eq!(
                    cfg.rope_scaling,
                    RopeScaling::Llama3 {
                        factor,
                        low_freq_factor: 1.0,
                        high_freq_factor: 4.0,
                        original_max_position_embeddings: 8192.0,
                    }
                );
            }
        }
    }

    #[test]
    fn yarn_rope_matches_hf_transformers_kanana2_3b() {
        let mut fields = serde_json::Map::new();
        fields.insert("rope_type".into(), json!("yarn"));
        fields.insert("factor".into(), json!(40.0));
        fields.insert("original_max_position_embeddings".into(), json!(4096));
        let scaling = RopeScaling::from_config(&fields, "rope_scaling").unwrap();
        let tbl = PartialRopeTable::new(16, 128, 128, 10000.0, scaling).unwrap();
        let af = 1.3688879454f64;
        let expected = [
            (0usize, 1.0000000000e+00f64),
            (1, 8.6596435308e-01),
            (10, 2.3713736236e-01),
            (20, 5.6234128773e-02),
            (31, 6.7843440920e-03),
            (32, 5.5000004359e-03),
            (48, 2.4999999368e-05),
            (63, 2.8869546895e-06),
        ];
        for (i, inv_f) in expected {
            let want_cos = (inv_f.cos() * af) as f32;
            let want_sin = (inv_f.sin() * af) as f32;
            let got_cos = tbl.cos[64 + i];
            let got_sin = tbl.sin[64 + i];
            assert!(
                (got_cos - want_cos).abs() < 1e-5,
                "i={i} cos got={got_cos} want={want_cos}"
            );
            assert!(
                (got_sin - want_sin).abs() < 1e-5,
                "i={i} sin got={got_sin} want={want_sin}"
            );
        }
    }

    #[test]
    fn unknown_rope_scaling_keys_and_types_are_rejected() {
        for (key, value, expected) in [
            (
                "llama3_rope_scaling",
                json!({"rope_type": "llama3"}),
                "llama3_rope_scaling",
            ),
            ("rope_scaling_type", json!("llama3"), "rope_scaling_type"),
            (
                "custom_rope_parameters",
                json!({"rope_type": "default"}),
                "custom_rope_parameters",
            ),
            (
                "rope_parameters",
                json!({"rope_type": "longrope"}),
                "unsupported rope_type 'longrope'",
            ),
            (
                "rope_scaling",
                json!({"type": "linear"}),
                "unsupported rope_type 'linear'",
            ),
            (
                "rope_scaling",
                json!({"rope_type": "default", "type": "dynamic"}),
                "unsupported rope_type 'dynamic'",
            ),
            (
                "rope_scaling",
                json!({"rope_type": "default", "type": "llama3"}),
                "conflicting rope_type and type",
            ),
            (
                "rope_scaling",
                json!({"rope_typo": "llama3", "factor": 32}),
                "rope_scaling must specify rope_type or type",
            ),
            (
                "rope_scaling",
                json!({"factor": 32}),
                "rope_scaling must specify rope_type or type",
            ),
            (
                "rope_parameters",
                json!({"rope_type": "default", "factor": 32}),
                "unsupported RoPE parameter 'factor'",
            ),
            (
                "rope_parameters",
                json!({"rope_typo": "llama3", "factor": 32}),
                "rope_parameters must specify rope_type or type",
            ),
            (
                "rope_parameters",
                json!({"rope_type": "default", "rope_typo": "llama3"}),
                "unsupported RoPE parameter 'rope_typo'",
            ),
            (
                "rope_scaling",
                json!({"rope_type": "llama3", "beta_fast": 32}),
                "unsupported RoPE parameter 'beta_fast'",
            ),
        ] {
            let mut text_config = tiny_config();
            text_config[key] = value.clone();
            for config in [
                json!({"text_config": text_config}),
                json!({"text_config": tiny_config(), (key): value}),
            ] {
                let pack = write_synthetic_pack(ArchFamily::Llama3, config, 0, &[]);
                assert_validation(PackLlmRunner::load(&pack.0, cpu_opts()), expected);
            }
        }
        let config = json!({
            "text_config": tiny_config(),
            "rope_scaling": {"type": "default"},
            "rope_parameters": {"rope_type": "longrope"},
        });
        let pack = write_synthetic_pack(ArchFamily::Llama3, config, 0, &[]);
        assert_validation(
            PackLlmRunner::load(&pack.0, cpu_opts()),
            "unsupported rope_type 'longrope'",
        );
    }

    #[test]
    fn qwen35_default_rope_parameters_are_unscaled() {
        let mut text_config = tiny_config();
        text_config["rope_parameters"] = json!({
            "rope_type": "default", "rope_theta": 10_000_000.0, "partial_rotary_factor": 0.25,
            "mrope_interleaved": true, "mrope_section": [11, 11, 10],
        });
        let config = json!({
            "text_config": text_config, "llama3_rope_scaling": null,
            "rope_scaling": null, "rope_local_base_freq": 10_000.0,
        });
        let pack = write_synthetic_pack(ArchFamily::Qwen3_5, config, 0, &[]);
        let reader = MxqPackArchive::open(&pack.0).unwrap();
        let cfg =
            QwenLlamaPackConfig::from_pack(&reader, &XyloArch::new(ArchFamily::Qwen3_5), None)
                .unwrap();
        assert_eq!(cfg.rope_scaling, RopeScaling::None);
        assert_eq!(cfg.rope_theta, 10_000_000.0);
        assert_eq!(cfg.rotary_dim(), 8);
    }

    #[test]
    fn malformed_qwen_tensors_and_projections_are_rejected_at_load() {
        let valid = tiny_weights();
        for (name, bytes_to_remove) in [
            ("embed_tokens", 4),
            ("embed_tokens", 1),
            ("layer_00_input_layernorm", 4),
            ("layer_00_q_norm", 4),
            ("final_norm", 4),
        ] {
            let mut entries = valid.clone();
            let tensor = entries.iter_mut().find(|entry| entry.name == name).unwrap();
            tensor.data.truncate(tensor.data.len() - bytes_to_remove);
            let pack = write_synthetic_pack(ArchFamily::Qwen3, tiny_config(), 0, &entries);
            assert_validation(QwenLlamaPackRunner::load(&pack.0, cpu_opts()), name);
        }
        for ((first_k, first_n), (second_k, second_n), message) in [
            ((64, 64), (32, 64), "input dimension"),
            ((64, 64), (64, 32), "output dimension"),
        ] {
            let mut entries = valid.clone();
            entries.retain(|entry| entry.name != "layer_00_qkv_proj.mxq");
            entries.extend([
                SynthEntry::mxq(
                    "layer_00_qkv_proj_s0.mxq",
                    build_synthetic_single_i8_mxq(first_k, first_n, 1),
                ),
                SynthEntry::mxq(
                    "layer_00_qkv_proj_s1.mxq",
                    build_synthetic_single_i8_mxq(second_k, second_n, 1),
                ),
            ]);
            let pack = write_synthetic_pack(ArchFamily::Qwen3, tiny_config(), 0, &entries);
            assert_validation(QwenLlamaPackRunner::load(&pack.0, cpu_opts()), message);
        }
    }

    #[test]
    fn invalid_max_seq_len_is_rejected() {
        let pack = write_synthetic_pack(ArchFamily::Qwen3, tiny_config(), 0, &tiny_weights());
        for (max_seq_len, expected) in [(0, "max_seq_len"), (usize::MAX, "KV cache")] {
            let opts = PackLlmOptions {
                max_seq_len,
                ..cpu_opts()
            };
            assert_validation(QwenLlamaPackRunner::load(&pack.0, opts), expected);
        }
    }

    #[test]
    fn host_tables_require_exact_bytes_and_scales() {
        for (dtype, bytes, expected_rows) in [
            (
                HostTensorDtype::Fp32,
                f32_to_le(&[1.0, -2.0, 3.0]),
                [1.0, -2.0, 3.0],
            ),
            (
                HostTensorDtype::Fp16,
                vec![0, 0x3c, 0, 0xc0, 0, 0x42],
                [1.0, -2.0, 3.0],
            ),
            (
                HostTensorDtype::Bf16,
                vec![0x80, 0x3f, 0, 0xc0, 0x40, 0x40],
                [1.0, -2.0, 3.0],
            ),
            (HostTensorDtype::Q8, vec![1, 254, 3], [2.0, -1.0, 12.0]),
            (HostTensorDtype::Q4, vec![0xe1, 3], [2.0, -1.0, 12.0]),
        ] {
            let table = SynthEntry {
                name: "table".into(),
                kind: EntryKind::HostTensor,
                meta: Some((dtype, vec![3, 1])),
                data: bytes,
            };
            let scales = SynthEntry::tensor("table_scales", vec![3], &[2.0, 0.5, 4.0]);
            let read = |entries: &[SynthEntry], n_rows, row_cols| {
                let pack = write_synthetic_pack(ArchFamily::Qwen3, tiny_config(), 0, entries);
                let reader = MxqPackArchive::open(&pack.0).unwrap();
                read_host_table(&reader, "table", "table_scales", row_cols, n_rows)
            };
            let entries = [table.clone(), scales.clone()];
            let loaded = read(&entries, 3, 1).unwrap();
            for (row, expected) in expected_rows.into_iter().enumerate() {
                let mut value = [0.0];
                loaded.decode_row_scaled(row, 1.0, &mut value);
                assert_eq!(value[0], expected, "{dtype:?} row {row}");
            }
            assert_validation(read(&entries, 0, 1), "empty");
            assert_validation(read(&entries, usize::MAX, 2), "overflow");
            for extra in [false, true] {
                let mut wrong = table.clone();
                if extra {
                    wrong.data.push(0);
                } else {
                    wrong.data.pop();
                }
                assert_validation(read(&[wrong, scales.clone()], 3, 1), "byte length");
            }
            if matches!(dtype, HostTensorDtype::Q8 | HostTensorDtype::Q4) {
                assert_validation(
                    read(std::slice::from_ref(&table), 3, 1),
                    "missing companion",
                );
                for len in [2, 4] {
                    let wrong =
                        SynthEntry::tensor("table_scales", vec![len], &vec![1.0; len as usize]);
                    assert_validation(read(&[table.clone(), wrong], 3, 1), "table_scales");
                }
            }
        }
    }

    const PINNED_LLAMA3_CHAT: &str = concat!(
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n",
        "Cutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n",
        "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nhello<|eot_id|>",
        "<|start_header_id|>assistant<|end_header_id|>\n\n",
    );

    #[test]
    fn llama3_chat_date_has_a_two_digit_day_english_month_and_four_digit_year() {
        for date in ["01 Jan 1970", "26 Jul 2024", "31 Dec 2026"] {
            assert!(is_llama3_chat_date(date), "{date:?}");
        }
        for date in [
            "1 Jan 1970",
            "00 Jan 1970",
            "32 Jan 1970",
            "+1 Jan 1970",
            "01 JAN 1970",
            "01 Fév 2026",
            "01 Jan 197",
            "01 Jan 197X",
            "01/Jan/1970",
            "01 Jan 1970 ",
        ] {
            assert!(!is_llama3_chat_date(date), "{date:?}");
        }
    }

    #[test]
    fn llama3_chat_date_follows_the_requested_time_zone() {
        let honolulu = local_llama3_chat_date_with_tz(Some("Pacific/Honolulu")).unwrap();
        let kiritimati = local_llama3_chat_date_with_tz(Some("Pacific/Kiritimati")).unwrap();
        assert!(is_llama3_chat_date(&honolulu));
        assert!(is_llama3_chat_date(&kiritimati));
        assert_ne!(honolulu, kiritimati);
    }

    #[test]
    fn llama3_chat_template_uses_pinned_or_current_date() {
        assert_eq!(
            format_llama3_chat_prompt_with_date("  hello  ", "26 Jul 2024"),
            PINNED_LLAMA3_CHAT
        );
        assert_eq!(
            format_llama3_chat_prompt_with_date("  hello  ", "  26 Jul 2024  "),
            PINNED_LLAMA3_CHAT
        );

        let before = current_llama3_chat_date();
        let rendered = format_llama3_chat_prompt("  hello  ");
        let after = current_llama3_chat_date();
        // Either date is valid if the system clock crosses local midnight during the test.
        assert!(
            [before, after]
                .iter()
                .any(|date| { rendered == PINNED_LLAMA3_CHAT.replace("26 Jul 2024", date) })
        );
    }

    #[test]
    fn llama3_packs_resolve_default_dates_from_model_name_or_rope_scaling() {
        const OVERRIDE: &str = "01 Jan 2000";
        for (name, factor, local) in [
            (Some("Meta-Llama-3.1-8B-Instruct"), 32.0, false),
            (Some("llama31_8b"), 32.0, false),
            (None, 8.0, false),
            (Some("Llama-3.2-1B-Instruct"), 8.0, true),
            (Some("llama32_1b"), 8.0, true),
            (None, 32.0, true),
        ] {
            let mut config = tiny_config();
            if let Some(name) = name {
                config["model_name"] = json!(name);
            }
            config["rope_scaling"] = json!({"rope_type": "llama3", "factor": factor});
            let pack = write_synthetic_pack(ArchFamily::Llama3, config, 0, &tiny_weights());
            let runner = PackLlmRunner::load(&pack.0, cpu_opts()).unwrap();

            let before = current_llama3_chat_date();
            let default = runner.default_llama3_chat_date().unwrap();
            let rendered = runner.format_chat_prompt("  hello  ", None);
            let after = current_llama3_chat_date();
            let expected: &[&str] = if local {
                &[&before, &after]
            } else {
                &[FIXED_LLAMA3_CHAT_DATE]
            };
            assert!(
                expected.contains(&default.as_str()),
                "{name:?}, factor={factor}: {default:?}"
            );
            assert!(expected.iter().any(|date| {
                rendered == PINNED_LLAMA3_CHAT.replace(FIXED_LLAMA3_CHAT_DATE, date)
            }));
            assert_eq!(
                runner.format_chat_prompt_with_date("  hello  ", None, Some(OVERRIDE)),
                PINNED_LLAMA3_CHAT.replace(FIXED_LLAMA3_CHAT_DATE, OVERRIDE)
            );
        }
    }

    #[test]
    fn llama_runner_uses_model_chat_template() {
        for (marker, name, uses_date) in [
            ("<|im_start|>", "A.X-3.1-Light", false),
            ("<|start_header_id|>", "Meta-Llama-3.1-8B-Instruct", true),
        ] {
            let mut entries = tiny_weights();
            entries.push(SynthEntry {
                name: "tokenizer.json".into(),
                kind: EntryKind::Tokenizer,
                meta: None,
                data: json!({
                    "model":{"type":"BPE","vocab":{"a":0},"merges":[]},
                    "added_tokens":[{"id":1,"content":marker}],
                    "pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":false},
                    "decoder":{"type":"ByteLevel"},
                })
                .to_string()
                .into_bytes(),
            });
            let mut config = tiny_config();
            config["model_name"] = json!(name);
            let pack = write_synthetic_pack(ArchFamily::Llama3, config, 0, &entries);
            let runner = PackLlmRunner::load(&pack.0, cpu_opts()).unwrap();
            assert_eq!(runner.uses_llama3_chat_template(), uses_date);
            assert_eq!(
                runner.default_llama3_chat_date().as_deref(),
                uses_date.then_some(FIXED_LLAMA3_CHAT_DATE)
            );
            let rendered =
                runner.format_chat_prompt_with_date("  hello  ", Some(true), Some("26 Jul 2024"));
            if uses_date {
                assert_eq!(rendered, PINNED_LLAMA3_CHAT);
            } else {
                assert_eq!(
                    rendered,
                    "<|im_start|><|user|>  hello  <|im_end|><|im_start|><|assistant|>"
                );
            }
        }
    }

    #[test]
    fn incremental_gdn_step_matches_batch_reference() {
        check_gdn_steps(2, 8, 8, 4);
    }

    #[test]
    fn gdn_mixed_scratch_handles_shared_keys_and_unequal_head_widths() {
        check_gdn_steps(1, 7, 11, 1);
        check_gdn_steps(4, 9, 5, 3);
    }

    fn check_gdn_steps(hk: usize, dk: usize, dv: usize, conv_k: usize) {
        let h = 16;
        let hv = 4;
        let key_dim = hk * dk;
        let val_dim = hv * dv;
        let conv_dim = 2 * key_dim + val_dim;
        let eps = 1e-6f32;
        let seq_len = 5;

        let in_proj_a: Vec<f32> = (0..hv * h)
            .map(|i| ((i as f32) * 0.13).sin() * 0.2)
            .collect();
        let in_proj_b: Vec<f32> = (0..hv * h)
            .map(|i| ((i as f32) * 0.17).cos() * 0.2)
            .collect();
        let conv1d_w: Vec<f32> = (0..conv_dim * conv_k)
            .map(|i| ((i as f32) * 0.07).sin() * 0.3)
            .collect();
        let a_log: Vec<f32> = vec![-1.2, -0.8, -0.5, -1.5];
        let dt_bias: Vec<f32> = vec![0.1, -0.2, 0.3, 0.0];
        let gdn_norm: Vec<f32> = (0..dv).map(|i| 0.8 + 0.05 * i as f32).collect();

        let xns: Vec<Vec<f32>> = (0..seq_len)
            .map(|t| (0..h).map(|i| ((t * 19 + i) as f32 * 0.21).sin()).collect())
            .collect();
        let raw_qkvs: Vec<Vec<f32>> = (0..seq_len)
            .map(|t| {
                (0..conv_dim)
                    .map(|i| ((t * 31 + i) as f32 * 0.11).cos())
                    .collect()
            })
            .collect();
        let zs: Vec<Vec<f32>> = (0..seq_len)
            .map(|t| {
                (0..val_dim)
                    .map(|i| ((t * 23 + i) as f32 * 0.09).sin())
                    .collect()
            })
            .collect();

        // Batch reference matching mxcc-emit/src/llm.rs::gdn_chunk_f32
        let rep = hv / hk;
        let q_scale = (dk as f32).sqrt().recip();
        let mut mixed_batch = vec![vec![0.0f32; conv_dim]; seq_len];
        for (t, mixed_t) in mixed_batch.iter_mut().enumerate() {
            for (c, dst) in mixed_t.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for j in 0..conv_k {
                    let src_t = (t as isize) - ((conv_k - 1 - j) as isize);
                    if src_t >= 0 {
                        acc += raw_qkvs[src_t as usize][c] * conv1d_w[c * conv_k + j];
                    }
                }
                *dst = silu_f32(acc);
            }
        }
        let mut ref_outs = vec![vec![0.0f32; val_dim]; seq_len];
        for head in 0..hv {
            let kh = head / rep;
            let mut st = vec![0.0f32; dk * dv];
            for t in 0..seq_len {
                let a_val: f32 = (0..h).map(|i| in_proj_a[head * h + i] * xns[t][i]).sum();
                let b_val: f32 = (0..h).map(|i| in_proj_b[head * h + i] * xns[t][i]).sum();
                let q_raw = &mixed_batch[t][kh * dk..(kh + 1) * dk];
                let k_raw = &mixed_batch[t][key_dim + kh * dk..key_dim + (kh + 1) * dk];
                let v_raw = &mixed_batch[t][2 * key_dim + head * dv..2 * key_dim + (head + 1) * dv];
                let q_ss: f64 = q_raw.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                let k_ss: f64 = k_raw.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                let qn: Vec<f32> = q_raw
                    .iter()
                    .map(|&v| v * ((q_ss + 1e-6).sqrt().recip() as f32) * q_scale)
                    .collect();
                let kn: Vec<f32> = k_raw
                    .iter()
                    .map(|&v| v * ((k_ss + 1e-6).sqrt().recip() as f32))
                    .collect();
                let beta = sigmoid_f32(b_val);
                let decay = (-a_log[head].exp() * softplus_f32(a_val + dt_bias[head])).exp();
                for s in &mut st {
                    *s *= decay;
                }
                let mut kv_mem = vec![0.0f32; dv];
                for i in 0..dk {
                    for j in 0..dv {
                        kv_mem[j] += st[i * dv + j] * kn[i];
                    }
                }
                for i in 0..dk {
                    for j in 0..dv {
                        st[i * dv + j] += kn[i] * (v_raw[j] - kv_mem[j]) * beta;
                    }
                }
                let mut yh = vec![0.0f32; dv];
                for i in 0..dk {
                    for j in 0..dv {
                        yh[j] += st[i * dv + j] * qn[i];
                    }
                }
                let ms: f64 =
                    yh.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / (dv as f64);
                let inv = (ms + f64::from(eps)).sqrt().recip() as f32;
                for j in 0..dv {
                    ref_outs[t][head * dv + j] =
                        (yh[j] * inv * gdn_norm[j]) * silu_f32(zs[t][head * dv + j]);
                }
            }
        }

        // Incremental GdnBlock::step_into (dummy out_proj not touched in unit test)
        let block = GdnBlock {
            cfg: GdnConfig::new(h, hk, hv, dk, dv, conv_k).unwrap(),
            in_proj: GdnInProj::Fused(ShardedProj::empty_for_test()),
            in_proj_a,
            in_proj_b,
            conv1d_w,
            a_log,
            dt_bias,
            gdn_norm,
            out_proj: ShardedProj::empty_for_test(),
            o_smooth_inv: None,
        };
        let mut rec = GdnRecurrent {
            conv_hist: vec![0.0f32; (conv_k - 1) * conv_dim],
            state: vec![0.0f32; hv * dk * dv],
        };
        let mut mixed = vec![f32::NAN; conv_dim];
        let mut out = vec![0.0f32; val_dim];

        for t in 0..seq_len {
            block.step_into(
                &mut rec,
                &xns[t],
                &raw_qkvs[t],
                &zs[t],
                eps,
                &mut mixed,
                &mut out,
            );
            let max_diff = out
                .iter()
                .zip(ref_outs[t].iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-6,
                "GDN step {t} diverged from batch reference: max_diff={max_diff}"
            );
        }

        // Verify head-outer parallel step_batch_into matches step_into bit-for-bit (0-ULP)!
        let mut rec_seq = GdnRecurrent {
            conv_hist: vec![0.0f32; (conv_k - 1) * conv_dim],
            state: vec![0.0f32; hv * dk * dv],
        };
        let mut seq_outs = vec![0.0f32; seq_len * val_dim];
        for t in 0..seq_len {
            block.step_into(
                &mut rec_seq,
                &xns[t],
                &raw_qkvs[t],
                &zs[t],
                eps,
                &mut mixed,
                &mut seq_outs[t * val_dim..(t + 1) * val_dim],
            );
        }
        let mut rec_bat = GdnRecurrent {
            conv_hist: vec![0.0f32; (conv_k - 1) * conv_dim],
            state: vec![0.0f32; hv * dk * dv],
        };
        let xn_flat: Vec<f32> = xns.iter().flat_map(|r| r.iter().copied()).collect();
        let qkv_flat: Vec<f32> = raw_qkvs.iter().flat_map(|r| r.iter().copied()).collect();
        let z_flat: Vec<f32> = zs.iter().flat_map(|r| r.iter().copied()).collect();
        let mut bat_outs = vec![0.0f32; seq_len * val_dim];
        block.step_batch_into(
            &mut rec_bat,
            seq_len,
            &xn_flat,
            h,
            &qkv_flat,
            conv_dim,
            &z_flat,
            0,
            val_dim,
            eps,
            &mut bat_outs,
        );
        assert_eq!(bat_outs.len(), seq_outs.len());
        for (i, (&a, &b)) in bat_outs.iter().zip(seq_outs.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "GDN step_batch_into 0-ULP mismatch at {i}: {a} vs {b}"
            );
        }
        for (i, (&a, &b)) in rec_bat.state.iter().zip(rec_seq.state.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "GDN state 0-ULP mismatch at {i}: {a} vs {b}"
            );
        }
    }

    /// Synthetic 2-layer Qwen3.5 pack: one Gated DeltaNet layer and one gated full-attention layer
    /// with Q/K norm and partial RoPE.
    fn qwen35_hybrid_test_pack() -> TempPack {
        let h = 64;
        let inter = 64;
        let vocab = 64;
        let n_heads = 2;
        let n_kv_heads = 2;
        let hd = 32;
        let hk = 2;
        let hv = 2;
        let dk = 32;
        let dv = 32;
        let conv_k = 4;
        let conv_dim = 2 * hk * dk + hv * dv; // 192
        let val_dim = hv * dv; // 64
        let q_proj_dim = n_heads * hd * 2; // 128 (attn_output_gate=true)
        let kv_dim = n_kv_heads * hd; // 64

        let cfg = serde_json::json!({
            "model_type": "qwen3_5_text",
            "model_name": "Qwen/Qwen3.5-2B",
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": 2,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv_heads,
            "head_dim": hd,
            "vocab_size": vocab,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.5},
            "rms_norm_eps": 1e-6,
            "attn_output_gate": true,
            "layer_types": ["linear_attention", "full_attention"],
            "linear_num_key_heads": hk,
            "linear_num_value_heads": hv,
            "linear_key_head_dim": dk,
            "linear_value_head_dim": dv,
            "linear_conv_kernel_dim": conv_k,
            "eos_token_id": [63]
        });

        let embed: Vec<f32> = (0..vocab * h)
            .map(|i| ((i as f32) * 0.03).sin() * 0.5)
            .collect();
        let ones_h = vec![1.0f32; h];
        let ones_hd = vec![1.0f32; hd];
        let ones_dv = vec![1.0f32; dv];

        let entries = vec![
            SynthEntry::tensor("embed_tokens", vec![vocab as u64, h as u64], &embed),
            // Layer 0: GDN
            SynthEntry::tensor("layer_00_input_layernorm", vec![h as u64], &ones_h),
            SynthEntry::mxq(
                "layer_00_gdn_in_proj.mxq",
                build_synthetic_single_i8_mxq(h, conv_dim + val_dim, 1),
            ),
            SynthEntry::tensor(
                "layer_00_gdn_in_proj_a",
                vec![hv as u64, h as u64],
                &vec![0.05f32; hv * h],
            ),
            SynthEntry::tensor(
                "layer_00_gdn_in_proj_b",
                vec![hv as u64, h as u64],
                &vec![0.05f32; hv * h],
            ),
            SynthEntry::tensor(
                "layer_00_gdn_conv1d",
                vec![conv_dim as u64, conv_k as u64],
                &vec![0.25f32; conv_dim * conv_k],
            ),
            SynthEntry::tensor("layer_00_gdn_a_log", vec![hv as u64], &vec![-1.0f32; hv]),
            SynthEntry::tensor("layer_00_gdn_dt_bias", vec![hv as u64], &vec![0.0f32; hv]),
            SynthEntry::tensor("layer_00_gdn_norm", vec![dv as u64], &ones_dv),
            SynthEntry::mxq(
                "layer_00_gdn_out_proj.mxq",
                build_synthetic_single_i8_mxq(val_dim, h, 1),
            ),
            SynthEntry::tensor("layer_00_post_attention_layernorm", vec![h as u64], &ones_h),
            SynthEntry::mxq(
                "layer_00_gate_up_proj.mxq",
                build_synthetic_single_i8_mxq(h, 2 * inter, 1),
            ),
            SynthEntry::mxq(
                "layer_00_down_proj.mxq",
                build_synthetic_single_i8_mxq(inter, h, 1),
            ),
            // Layer 1: Full attention with q_gate + Q/K norm + partial RoPE
            SynthEntry::tensor("layer_01_input_layernorm", vec![h as u64], &ones_h),
            SynthEntry::mxq(
                "layer_01_qkv_proj.mxq",
                build_synthetic_single_i8_mxq(h, q_proj_dim + 2 * kv_dim, 1),
            ),
            SynthEntry::tensor("layer_01_q_norm", vec![hd as u64], &ones_hd),
            SynthEntry::tensor("layer_01_k_norm", vec![hd as u64], &ones_hd),
            SynthEntry::mxq(
                "layer_01_o_proj.mxq",
                build_synthetic_single_i8_mxq(n_heads * hd, h, 1),
            ),
            SynthEntry::tensor("layer_01_post_attention_layernorm", vec![h as u64], &ones_h),
            SynthEntry::mxq(
                "layer_01_gate_up_proj.mxq",
                build_synthetic_single_i8_mxq(h, 2 * inter, 1),
            ),
            SynthEntry::mxq(
                "layer_01_down_proj.mxq",
                build_synthetic_single_i8_mxq(inter, h, 1),
            ),
            SynthEntry::tensor("final_norm", vec![h as u64], &ones_h),
            SynthEntry::mxq("lm_head.mxq", build_synthetic_single_i8_mxq(h, vocab, 1)),
        ];

        write_synthetic_pack(ArchFamily::Qwen3_5, cfg, 64, &entries)
    }

    #[test]
    fn qwen35_hybrid_gdn_and_attn_pack_runs_cpusim_and_mock() {
        let pack = qwen35_hybrid_test_pack();

        // CpuSim via unified PackLlmRunner auto-dispatch
        let mut runner = PackLlmRunner::load(
            &pack.0,
            PackLlmOptions {
                backend: PackBackend::CpuSim,
                max_seq_len: 32,
                ..PackLlmOptions::default()
            },
        )
        .expect("load Qwen3.5 CpuSim");
        assert_eq!(runner.arch_family(), ArchFamily::Qwen3_5);
        assert!(
            runner
                .format_chat_prompt("Hi", None)
                .contains("<think>\n\n</think>\n\n")
        );
        let rep1 = runner.generate_ids(&[1, 2, 3], 4, false).expect("gen 1");
        let rep2 = runner.generate_ids(&[1, 2, 3], 4, false).expect("gen 2");
        assert_eq!(rep1.generated_ids.len(), 4);
        assert_eq!(
            rep1.generated_ids, rep2.generated_ids,
            "GDN state must reset cleanly between sequences"
        );

        // The token callback sees every ID in order, and `Break` ends the run after that ID.
        let mut seen = Vec::new();
        let rep3 = runner
            .generate_ids_with(&[1, 2, 3], 4, false, &mut |id| {
                seen.push(id);
                ControlFlow::Continue(())
            })
            .expect("gen 3");
        assert_eq!(rep3.generated_ids, rep1.generated_ids);
        assert_eq!(seen, rep1.generated_ids);
        let mut seen = Vec::new();
        let cut = runner
            .generate_ids_with(&[1, 2, 3], 4, false, &mut |id| {
                seen.push(id);
                if seen.len() == 2 {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            })
            .expect("gen cut");
        assert_eq!(cut.generated_ids, rep1.generated_ids[..2]);
        assert_eq!(seen, cut.generated_ids);
        let again = runner.generate_ids(&[1, 2, 3], 4, false).expect("gen 4");
        assert_eq!(again.generated_ids, rep1.generated_ids);
        assert!(rep1.last_logits_top5.iter().all(|&(_, v)| v.is_finite()));

        // MockDevice exercises BankAllocator, SharedIoArena, DDR relocation, and multi-core dispatch
        let mut mock_runner = PackLlmRunner::load(
            &pack.0,
            PackLlmOptions {
                backend: PackBackend::Mock,
                max_seq_len: 32,
                ..PackLlmOptions::default()
            },
        )
        .expect("load Qwen3.5 Mock");
        let rep_mock = mock_runner
            .generate_ids(&[1, 2], 3, false)
            .expect("gen mock");
        assert_eq!(rep_mock.generated_ids.len(), 3);
        assert!(rep_mock.ddr_allocated_mib > 0.0);
    }

    /// Synthetic 2-layer Qwen2.5-style pack with QKV bias and separate Q/K/V and gate/up
    /// projections (exercises the multi-dispatch phases of overlapped prefill).
    fn qwen25_separate_proj_test_pack() -> TempPack {
        let (h, inter, vocab, n_heads, n_kv_heads, hd) = (64, 64, 64, 2, 1, 32);
        let q_dim = n_heads * hd;
        let kv_dim = n_kv_heads * hd;
        let cfg = serde_json::json!({
            "model_type": "qwen2",
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": 2,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv_heads,
            "head_dim": hd,
            "vocab_size": vocab,
            "rope_theta": 1000000.0,
            "rms_norm_eps": 1e-6,
            "eos_token_id": [63]
        });
        let embed: Vec<f32> = (0..vocab * h)
            .map(|i| ((i as f32) * 0.07).sin() * 0.5)
            .collect();
        let ones_h = vec![1.0f32; h];
        let mut entries = vec![
            SynthEntry::tensor("embed_tokens", vec![vocab as u64, h as u64], &embed),
            SynthEntry::tensor("final_norm", vec![h as u64], &ones_h),
            SynthEntry::mxq("lm_head.mxq", build_synthetic_single_i8_mxq(h, vocab, 1)),
        ];
        for l in 0..2 {
            let name = |suffix: &str| format!("layer_{l:02}_{suffix}");
            let w = (l + 1) as i8;
            entries.extend([
                SynthEntry::tensor(name("input_layernorm"), vec![h as u64], &ones_h),
                SynthEntry::mxq(
                    name("q_proj.mxq"),
                    build_synthetic_single_i8_mxq(h, q_dim, w),
                ),
                SynthEntry::mxq(
                    name("k_proj.mxq"),
                    build_synthetic_single_i8_mxq(h, kv_dim, -w),
                ),
                SynthEntry::mxq(
                    name("v_proj.mxq"),
                    build_synthetic_single_i8_mxq(h, kv_dim, w),
                ),
                SynthEntry::tensor(name("q_bias"), vec![q_dim as u64], &vec![0.1f32; q_dim]),
                SynthEntry::tensor(name("k_bias"), vec![kv_dim as u64], &vec![-0.2f32; kv_dim]),
                SynthEntry::tensor(name("v_bias"), vec![kv_dim as u64], &vec![0.05f32; kv_dim]),
                SynthEntry::mxq(
                    name("o_proj.mxq"),
                    build_synthetic_single_i8_mxq(q_dim, h, 1),
                ),
                SynthEntry::tensor(name("post_attention_layernorm"), vec![h as u64], &ones_h),
                SynthEntry::mxq(
                    name("gate_proj.mxq"),
                    build_synthetic_single_i8_mxq(h, inter, w),
                ),
                SynthEntry::mxq(
                    name("up_proj.mxq"),
                    build_synthetic_single_i8_mxq(h, inter, 1),
                ),
                SynthEntry::mxq(
                    name("down_proj.mxq"),
                    build_synthetic_single_i8_mxq(inter, h, 1),
                ),
            ]);
        }
        write_synthetic_pack(ArchFamily::Qwen2_5, cfg, 0, &entries)
    }

    /// Overlapped prefill must reproduce sequential batched prefill bit for bit for every chunk
    /// size (single-token chunks, an odd trailing chunk, one chunk), on CpuSim and on a MockDevice
    /// with a simulated dispatch time that rejects DMA or resubmits while a dispatch is in flight.
    #[test]
    fn overlapped_prefill_matches_sequential_bit_for_bit() {
        let hybrid = qwen35_hybrid_test_pack();
        let separate = qwen25_separate_proj_test_pack();
        let prompt = [3u32, 1, 4, 1, 5, 9, 2];
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        for pack in [&hybrid, &separate] {
            for (backend, mock_exec_us) in [
                (PackBackend::CpuSim, 0),
                (PackBackend::Mock, 0),
                (PackBackend::Mock, 300),
            ] {
                for lag in [0usize, 1, 3] {
                    // Every pass gets a fresh runner, so no pass can read KV or recurrent state
                    // written by another.
                    let fresh = || {
                        QwenLlamaPackRunner::load(
                            &pack.0,
                            PackLlmOptions {
                                backend: backend.clone(),
                                max_seq_len: 16,
                                mock_exec_us,
                                prefill_overlap_lag: Some(lag),
                                ..PackLlmOptions::default()
                            },
                        )
                        .expect("load pack")
                    };
                    for cap in 1..=prompt.len() {
                        let mut ns = 0u64;
                        let seq_all = fresh()
                            .forward_prompt_batched_chunked::<false>(&prompt, true, &mut ns, cap)
                            .unwrap();
                        let ovl_all = fresh()
                            .forward_prompt_batched_overlap::<false>(&prompt, true, &mut ns, cap)
                            .unwrap();
                        assert_eq!(seq_all.len(), prompt.len());
                        assert_eq!(ovl_all.len(), prompt.len());
                        for (pos, (a, b)) in seq_all.iter().zip(&ovl_all).enumerate() {
                            assert_eq!(bits(a), bits(b), "cap {cap} position {pos}");
                        }

                        let mut seq = fresh();
                        seq.forward_prompt_batched_chunked::<false>(&prompt, false, &mut ns, cap)
                            .unwrap();
                        let mut ovl = fresh();
                        ovl.forward_prompt_batched_overlap::<false>(&prompt, false, &mut ns, cap)
                            .unwrap();
                        let seq_last = &seq.scratch.xn_rot;
                        assert_eq!(
                            bits(&ovl.scratch.xn_rot),
                            bits(seq_last),
                            "cap {cap} final row"
                        );
                        assert_eq!(bits(seq_last), bits(&ovl_all[prompt.len() - 1]));
                    }
                }
            }
        }
    }

    #[test]
    fn qwen25_with_qkv_bias_and_qwen3_packs_run_cleanly() {
        let h = 64;
        let inter = 64;
        let vocab = 64;
        let n_heads = 2;
        let n_kv_heads = 2;
        let hd = 32;
        let q_dim = n_heads * hd;
        let kv_dim = n_kv_heads * hd;

        for (family, model_type, with_bias, with_qknorm) in [
            (ArchFamily::Qwen2_5, "qwen2", true, false),
            (ArchFamily::Qwen3, "qwen3", false, true),
            (ArchFamily::Llama3, "llama", false, false),
        ] {
            let cfg = serde_json::json!({
                "model_type": model_type,
                "hidden_size": h,
                "intermediate_size": inter,
                "num_hidden_layers": 1,
                "num_attention_heads": n_heads,
                "num_key_value_heads": n_kv_heads,
                "head_dim": hd,
                "vocab_size": vocab,
                "rope_theta": 1000000.0,
                "rms_norm_eps": 1e-6,
                "eos_token_id": [63]
            });
            let embed: Vec<f32> = (0..vocab * h)
                .map(|i| ((i as f32) * 0.05).sin() * 0.5)
                .collect();
            let ones_h = vec![1.0f32; h];
            let ones_hd = vec![1.0f32; hd];
            let mut entries = vec![
                SynthEntry::tensor("embed_tokens", vec![vocab as u64, h as u64], &embed),
                SynthEntry::tensor("layer_00_input_layernorm", vec![h as u64], &ones_h),
                SynthEntry::mxq(
                    "layer_00_qkv_proj.mxq",
                    build_synthetic_single_i8_mxq(h, q_dim + 2 * kv_dim, 1),
                ),
                SynthEntry::mxq(
                    "layer_00_o_proj.mxq",
                    build_synthetic_single_i8_mxq(q_dim, h, 1),
                ),
                SynthEntry::tensor("layer_00_post_attention_layernorm", vec![h as u64], &ones_h),
                SynthEntry::mxq(
                    "layer_00_gate_up_proj.mxq",
                    build_synthetic_single_i8_mxq(h, 2 * inter, 1),
                ),
                SynthEntry::mxq(
                    "layer_00_down_proj.mxq",
                    build_synthetic_single_i8_mxq(inter, h, 1),
                ),
                SynthEntry::tensor("final_norm", vec![h as u64], &ones_h),
                SynthEntry::mxq("lm_head.mxq", build_synthetic_single_i8_mxq(h, vocab, 1)),
            ];
            if with_bias {
                entries.push(SynthEntry::tensor(
                    "layer_00_q_bias",
                    vec![q_dim as u64],
                    &vec![0.1f32; q_dim],
                ));
                entries.push(SynthEntry::tensor(
                    "layer_00_k_bias",
                    vec![kv_dim as u64],
                    &vec![-0.1f32; kv_dim],
                ));
                entries.push(SynthEntry::tensor(
                    "layer_00_v_bias",
                    vec![kv_dim as u64],
                    &vec![0.05f32; kv_dim],
                ));
            }
            if with_qknorm {
                entries.push(SynthEntry::tensor(
                    "layer_00_q_norm",
                    vec![hd as u64],
                    &ones_hd,
                ));
                entries.push(SynthEntry::tensor(
                    "layer_00_k_norm",
                    vec![hd as u64],
                    &ones_hd,
                ));
            }
            let pack = write_synthetic_pack(family, cfg, 0, &entries);
            let mut runner = PackLlmRunner::load(
                &pack.0,
                PackLlmOptions {
                    backend: PackBackend::CpuSim,
                    max_seq_len: 32,
                    ..PackLlmOptions::default()
                },
            )
            .expect("load pack");
            assert_eq!(runner.arch_family(), family);
            let rep = runner.generate_ids(&[0, 1], 3, false).expect("gen");
            assert_eq!(rep.generated_ids.len(), 3);
            assert!(rep.last_logits_top5.iter().all(|&(_, v)| v.is_finite()));
        }
    }

    #[test]
    fn qwen35_gdn_1024_token_prompt_cross_host_bit_exact() {
        // Pure integer-seeded 2-layer Qwen3.5 (GDN + gated full attention) with non-trivial
        // softplus inputs across a 1,024-token sequence; exercises portable expf + lnf in GDN
        // decay and pins the exact bit-level FNV-64 checksum across macOS arm64 and Linux x86-64.
        let h = 64usize;
        let inter = 64usize;
        let vocab = 64usize;
        let n_heads = 2usize;
        let n_kv_heads = 2usize;
        let hd = 32usize;
        let hk = 2usize;
        let hv = 2usize;
        let dk = 32usize;
        let dv = 32usize;
        let conv_k = 4usize;
        let conv_dim = 2 * hk * dk + hv * dv;
        let val_dim = hv * dv;
        let q_proj_dim = n_heads * hd * 2;
        let kv_dim = n_kv_heads * hd;

        let det_f32 = |len: usize, seed: u64, scale: f32| -> Vec<f32> {
            let mut s = seed;
            (0..len)
                .map(|_| {
                    s = s
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    let signed = ((s >> 40) as i32 & 0x1ff) - 256;
                    (signed as f32 / 256.0) * scale
                })
                .collect()
        };

        let cfg = serde_json::json!({
            "model_type": "qwen3_5_text",
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": 2,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv_heads,
            "head_dim": hd,
            "vocab_size": vocab,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.5},
            "rms_norm_eps": 1e-6,
            "attn_output_gate": true,
            "layer_types": ["linear_attention", "full_attention"],
            "linear_num_key_heads": hk,
            "linear_num_value_heads": hv,
            "linear_key_head_dim": dk,
            "linear_value_head_dim": dv,
            "linear_conv_kernel_dim": conv_k,
            "eos_token_id": [63]
        });

        let build_varied_i8_mxq = |ic: usize, oc: usize, seed: u64| -> Vec<u8> {
            let n_oc_blocks = oc.div_ceil(64);
            let n_ic_blocks = ic.div_ceil(64);
            let mut s = seed ^ 0x517c_c1b7_2722_0a95;
            let mut weg_bytes = vec![0u8; n_oc_blocks * n_ic_blocks * 64 * 64];
            for b in &mut weg_bytes {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let v = (((s >> 48) as i32 % 127) - 63) as i8;
                *b = v as u8;
            }
            let mut prm_bytes = vec![0u8; n_oc_blocks * 512];
            for blk in 0..n_oc_blocks {
                let base = blk * 512;
                for lane in 0..64 {
                    prm_bytes[base + 192 + lane] = 1; // mult_pos = 1
                    prm_bytes[base + 320 + lane] = 1; // mult_neg = 1
                }
                prm_bytes[base + 496] = 15; // eff_shift = 15 - 7 = 8 (preserves full nonzero dynamic range)
            }
            build_synthetic_i8_mxq(ic, oc, &weg_bytes, &prm_bytes, &[0.05])
        };

        let embed = det_f32(vocab * h, 0x1111, 0.75);
        // Keep `in_proj_a = 0` so every step evaluates `softplus(dt_bias)`:
        // - head 0 (`3.0858998`) hits a macOS `libSystem logf` 1-ULP error (2.38e-7) on all 1,024 steps
        // - head 1 (`-1.9947`) hits a Linux `glibc logf` 1-ULP error (1.49e-8) on all 1,024 steps
        // With `a_log = [-1.5, 0.5]`, decays stay in ~0.50..0.81 and accumulate into quantized flips.
        let in_proj_a = vec![0.0f32; hv * h];
        let in_proj_b = det_f32(hv * h, 0x3333, 0.45);
        let conv1d = det_f32(conv_dim * conv_k, 0x4444, 0.25);
        let a_log = vec![-1.5f32, 0.5f32];
        let dt_bias = vec![3.085_899_8_f32, -1.994_7_f32];
        let ones_h = vec![1.0f32; h];
        let ones_hd = vec![1.0f32; hd];
        let ones_dv = vec![1.0f32; dv];

        let entries = vec![
            SynthEntry::tensor("embed_tokens", vec![vocab as u64, h as u64], &embed),
            SynthEntry::tensor("layer_00_input_layernorm", vec![h as u64], &ones_h),
            SynthEntry::mxq(
                "layer_00_gdn_in_proj.mxq",
                build_varied_i8_mxq(h, conv_dim + val_dim, 0x1001),
            ),
            SynthEntry::tensor(
                "layer_00_gdn_in_proj_a",
                vec![hv as u64, h as u64],
                &in_proj_a,
            ),
            SynthEntry::tensor(
                "layer_00_gdn_in_proj_b",
                vec![hv as u64, h as u64],
                &in_proj_b,
            ),
            SynthEntry::tensor(
                "layer_00_gdn_conv1d",
                vec![conv_dim as u64, conv_k as u64],
                &conv1d,
            ),
            SynthEntry::tensor("layer_00_gdn_a_log", vec![hv as u64], &a_log),
            SynthEntry::tensor("layer_00_gdn_dt_bias", vec![hv as u64], &dt_bias),
            SynthEntry::tensor("layer_00_gdn_norm", vec![dv as u64], &ones_dv),
            SynthEntry::mxq(
                "layer_00_gdn_out_proj.mxq",
                build_varied_i8_mxq(val_dim, h, 0x1002),
            ),
            SynthEntry::tensor("layer_00_post_attention_layernorm", vec![h as u64], &ones_h),
            SynthEntry::mxq(
                "layer_00_gate_up_proj.mxq",
                build_varied_i8_mxq(h, 2 * inter, 0x1003),
            ),
            SynthEntry::mxq(
                "layer_00_down_proj.mxq",
                build_varied_i8_mxq(inter, h, 0x1004),
            ),
            SynthEntry::tensor("layer_01_input_layernorm", vec![h as u64], &ones_h),
            SynthEntry::mxq(
                "layer_01_qkv_proj.mxq",
                build_varied_i8_mxq(h, q_proj_dim + 2 * kv_dim, 0x1005),
            ),
            SynthEntry::tensor("layer_01_q_norm", vec![hd as u64], &ones_hd),
            SynthEntry::tensor("layer_01_k_norm", vec![hd as u64], &ones_hd),
            SynthEntry::mxq(
                "layer_01_o_proj.mxq",
                build_varied_i8_mxq(n_heads * hd, h, 0x1006),
            ),
            SynthEntry::tensor("layer_01_post_attention_layernorm", vec![h as u64], &ones_h),
            SynthEntry::mxq(
                "layer_01_gate_up_proj.mxq",
                build_varied_i8_mxq(h, 2 * inter, 0x1007),
            ),
            SynthEntry::mxq(
                "layer_01_down_proj.mxq",
                build_varied_i8_mxq(inter, h, 0x1008),
            ),
            SynthEntry::tensor("final_norm", vec![h as u64], &ones_h),
            SynthEntry::mxq("lm_head.mxq", build_varied_i8_mxq(h, vocab, 0x1009)),
        ];

        let pack = write_synthetic_pack(ArchFamily::Qwen3_5, cfg, 64, &entries);
        let mut runner = PackLlmRunner::load(
            &pack.0,
            PackLlmOptions {
                backend: PackBackend::CpuSim,
                max_seq_len: 1024,
                ..PackLlmOptions::default()
            },
        )
        .expect("load Qwen3.5 1024-tok regression pack");
        let prompt_ids: Vec<u32> = (0..1024u32)
            .map(|i| (i.wrapping_mul(37).wrapping_add(13)) % (vocab as u32))
            .collect();
        let logits = runner
            .eval_prompt_logits(&prompt_ids)
            .expect("eval 1024-tok Qwen3.5 logits");
        assert_eq!(logits.len(), 1024 * vocab);
        assert!(logits.iter().all(|v| v.is_finite()));
        let nonzero = logits.iter().filter(|&&v| v != 0.0).count();
        let min_v = logits.iter().copied().fold(f32::INFINITY, f32::min);
        let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(
            nonzero > (logits.len() * 3) / 4,
            "degenerate Qwen3.5 regression logits: nonzero={nonzero}/{}",
            logits.len()
        );
        assert!(
            max_v - min_v > 1.0,
            "degenerate Qwen3.5 regression logit spread: min={min_v} max={max_v}"
        );
        let mut fnv = 0xcbf2_9ce4_8422_2325u64;
        for &v in &logits {
            fnv = (fnv ^ u64::from(v.to_bits())).wrapping_mul(0x0000_0100_0000_01b3);
        }
        // Pinned cross-host FNV-1a (macOS arm64 NEON == Linux x86-64 AVX2/AVX-512 == scalar)
        // under deterministic 16-lane host SIMD reduction and the silicon O8 round-half-up rule.
        assert_eq!(
            fnv, 0xbdec_7b2f_d96e_fd06,
            "1024-token Qwen3.5 GDN logits drifted (nonzero={nonzero}, range=[{min_v:.3}, {max_v:.3}], fnv={fnv:#018x})"
        );
    }

    #[test]
    fn nanbeige_looped_llama_step_chunked_and_overlap_match() {
        let h = 64usize;
        let inter = 64usize;
        let vocab = 64usize;
        let n_heads = 2usize;
        let n_kv = 1usize;
        let hd = 32usize;
        let q_dim = n_heads * hd;
        let kv_dim = n_kv * hd;
        let ones_h = vec![1.0f32; h];
        let loop_norm_h: Vec<f32> = (0..h).map(|i| 0.8 + 0.01 * (i as f32)).collect();
        let embed: Vec<f32> = (0..vocab * h)
            .map(|i| (((i * 31 + 7) % 97) as f32 - 48.0) * 0.02)
            .collect();
        let build_varied_i8_mxq = |ic: usize, oc: usize, seed: u64| -> Vec<u8> {
            let n_oc_blocks = oc.div_ceil(64);
            let n_ic_blocks = ic.div_ceil(64);
            let mut s = seed ^ 0x517c_c1b7_2722_0a95;
            let mut weg_bytes = vec![0u8; n_oc_blocks * n_ic_blocks * 64 * 64];
            for b in &mut weg_bytes {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let v = (((s >> 48) as i32 % 127) - 63) as i8;
                *b = v as u8;
            }
            let mut prm_bytes = vec![0u8; n_oc_blocks * 512];
            for blk in 0..n_oc_blocks {
                let base = blk * 512;
                for lane in 0..64 {
                    prm_bytes[base + 192 + lane] = 1;
                    prm_bytes[base + 320 + lane] = 1;
                }
                prm_bytes[base + 496] = 15;
            }
            build_synthetic_i8_mxq(ic, oc, &weg_bytes, &prm_bytes, &[0.05])
        };

        let make_pack = |num_loops: usize, skip_norm: bool| {
            let cfg = json!({
                "model_type": "nanbeige",
                "hidden_size": h,
                "intermediate_size": inter,
                "num_hidden_layers": 2,
                "num_attention_heads": n_heads,
                "num_key_value_heads": n_kv,
                "head_dim": hd,
                "vocab_size": vocab,
                "rope_theta": 500000.0,
                "rms_norm_eps": 1e-5,
                "num_loops": num_loops,
                "skip_loop_final_norm": skip_norm,
            });
            let mut entries = vec![
                SynthEntry::tensor("embed_tokens", vec![vocab as u64, h as u64], &embed),
                SynthEntry::tensor("layer_00_input_layernorm", vec![h as u64], &ones_h),
                SynthEntry::mxq(
                    "layer_00_qkv_proj.mxq",
                    build_varied_i8_mxq(h, q_dim + 2 * kv_dim, 0x2001),
                ),
                SynthEntry::mxq("layer_00_o_proj.mxq", build_varied_i8_mxq(q_dim, h, 0x2002)),
                SynthEntry::tensor("layer_00_post_attention_layernorm", vec![h as u64], &ones_h),
                SynthEntry::mxq(
                    "layer_00_gate_up_proj.mxq",
                    build_varied_i8_mxq(h, 2 * inter, 0x2003),
                ),
                SynthEntry::mxq(
                    "layer_00_down_proj.mxq",
                    build_varied_i8_mxq(inter, h, 0x2004),
                ),
                SynthEntry::tensor("layer_01_input_layernorm", vec![h as u64], &ones_h),
                SynthEntry::mxq(
                    "layer_01_qkv_proj.mxq",
                    build_varied_i8_mxq(h, q_dim + 2 * kv_dim, 0x2005),
                ),
                SynthEntry::mxq("layer_01_o_proj.mxq", build_varied_i8_mxq(q_dim, h, 0x2006)),
                SynthEntry::tensor("layer_01_post_attention_layernorm", vec![h as u64], &ones_h),
                SynthEntry::mxq(
                    "layer_01_gate_up_proj.mxq",
                    build_varied_i8_mxq(h, 2 * inter, 0x2007),
                ),
                SynthEntry::mxq(
                    "layer_01_down_proj.mxq",
                    build_varied_i8_mxq(inter, h, 0x2008),
                ),
                SynthEntry::tensor("final_norm", vec![h as u64], &ones_h),
                SynthEntry::mxq("lm_head.mxq", build_varied_i8_mxq(h, vocab, 0x2009)),
            ];
            if num_loops > 1 && !skip_norm {
                entries.push(SynthEntry::tensor(
                    "loop_final_norm",
                    vec![h as u64],
                    &loop_norm_h,
                ));
            }
            write_synthetic_pack(ArchFamily::Llama3, cfg, 64, &entries)
        };

        let prompt_ids: Vec<u32> = vec![1, 5, 11, 17, 23, 29];
        let p1 = make_pack(1, false);
        let mut r1 = QwenLlamaPackRunner::load(
            &p1.0,
            PackLlmOptions {
                backend: PackBackend::CpuSim,
                max_seq_len: 32,
                ..PackLlmOptions::default()
            },
        )
        .unwrap();
        let logits_1 = r1.eval_prompt_logits(&prompt_ids).unwrap();

        for skip_norm in [false, true] {
            let p2 = make_pack(2, skip_norm);
            let mut r_step = QwenLlamaPackRunner::load(
                &p2.0,
                PackLlmOptions {
                    backend: PackBackend::CpuSim,
                    max_seq_len: 32,
                    ..PackLlmOptions::default()
                },
            )
            .unwrap();
            let mut step_logits = Vec::with_capacity(prompt_ids.len() * vocab);
            let mut ns = 0u64;
            for (pos, &tid) in prompt_ids.iter().enumerate() {
                let row = r_step
                    .step_token(tid as usize, pos, true, &mut ns)
                    .unwrap()
                    .unwrap();
                step_logits.extend_from_slice(&row);
            }
            assert_ne!(
                step_logits, logits_1,
                "2-loop logits must differ from 1-loop (skip_norm={skip_norm})"
            );

            let mut r_chunk = QwenLlamaPackRunner::load(
                &p2.0,
                PackLlmOptions {
                    backend: PackBackend::CpuSim,
                    max_seq_len: 32,
                    prefill_overlap: false,
                    ..PackLlmOptions::default()
                },
            )
            .unwrap();
            let chunk_xns = r_chunk
                .forward_prompt_batched_chunked::<false>(&prompt_ids, true, &mut ns, 2)
                .unwrap();
            let mut chunk_logits = Vec::with_capacity(prompt_ids.len() * vocab);
            for xn in chunk_xns {
                r_chunk.scratch.xn_rot.copy_from_slice(&xn);
                r_chunk.compute_logits::<false>(&mut ns).unwrap();
                chunk_logits.extend_from_slice(&r_chunk.scratch.logits);
            }
            assert_eq!(
                chunk_logits, step_logits,
                "batched chunked prefill must match step_token bit-exact (skip_norm={skip_norm})"
            );

            let mut r_ov = QwenLlamaPackRunner::load(
                &p2.0,
                PackLlmOptions {
                    backend: PackBackend::CpuSim,
                    max_seq_len: 32,
                    prefill_overlap: true,
                    ..PackLlmOptions::default()
                },
            )
            .unwrap();
            let ov_xns = r_ov
                .forward_prompt_batched_overlap::<false>(&prompt_ids, true, &mut ns, 2)
                .unwrap();
            let mut ov_logits = Vec::with_capacity(prompt_ids.len() * vocab);
            for xn in ov_xns {
                r_ov.scratch.xn_rot.copy_from_slice(&xn);
                r_ov.compute_logits::<false>(&mut ns).unwrap();
                ov_logits.extend_from_slice(&r_ov.scratch.logits);
            }
            assert_eq!(
                ov_logits, step_logits,
                "overlapped prefill must match step_token bit-exact (skip_norm={skip_norm})"
            );
        }
    }

    #[test]
    fn granite_mup_multipliers_step_chunked_and_overlap_match() {
        let h = 64usize;
        let inter = 64usize;
        let vocab = 64usize;
        let n_heads = 2usize;
        let n_kv = 1usize;
        let hd = 32usize;
        let q_dim = n_heads * hd;
        let kv_dim = n_kv * hd;
        let ones_h = vec![1.0f32; h];
        let embed: Vec<f32> = (0..vocab * h)
            .map(|i| (((i * 29 + 11) % 97) as f32 - 48.0) * 0.02)
            .collect();
        let build_varied_i8_mxq = |ic: usize, oc: usize, seed: u64| -> Vec<u8> {
            let n_oc_blocks = oc.div_ceil(64);
            let n_ic_blocks = ic.div_ceil(64);
            let mut s = seed ^ 0x517c_c1b7_2722_0a95;
            let mut weg_bytes = vec![0u8; n_oc_blocks * n_ic_blocks * 64 * 64];
            for b in &mut weg_bytes {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *b = ((((s >> 48) as i32 % 127) - 63) as i8) as u8;
            }
            let mut prm_bytes = vec![0u8; n_oc_blocks * 512];
            for blk in 0..n_oc_blocks {
                let base = blk * 512;
                for lane in 0..64 {
                    prm_bytes[base + 192 + lane] = 1;
                    prm_bytes[base + 320 + lane] = 1;
                }
                prm_bytes[base + 496] = 15;
            }
            build_synthetic_i8_mxq(ic, oc, &weg_bytes, &prm_bytes, &[0.05])
        };

        let make_pack = |mup: bool| {
            let cfg = if mup {
                json!({
                    "model_type": "granite",
                    "hidden_size": h,
                    "intermediate_size": inter,
                    "num_hidden_layers": 1,
                    "num_attention_heads": n_heads,
                    "num_key_value_heads": n_kv,
                    "head_dim": hd,
                    "vocab_size": vocab,
                    "rope_theta": 10000000.0,
                    "rms_norm_eps": 1e-5,
                    "embedding_multiplier": 2.0,
                    "residual_multiplier": 0.5,
                    "attention_multiplier": 0.03125,
                    "logits_scaling": 4.0,
                })
            } else {
                json!({
                    "model_type": "granite",
                    "hidden_size": h,
                    "intermediate_size": inter,
                    "num_hidden_layers": 1,
                    "num_attention_heads": n_heads,
                    "num_key_value_heads": n_kv,
                    "head_dim": hd,
                    "vocab_size": vocab,
                    "rope_theta": 10000000.0,
                    "rms_norm_eps": 1e-5,
                })
            };
            let entries = vec![
                SynthEntry::tensor("embed_tokens", vec![vocab as u64, h as u64], &embed),
                SynthEntry::tensor("layer_00_input_layernorm", vec![h as u64], &ones_h),
                SynthEntry::mxq(
                    "layer_00_qkv_proj.mxq",
                    build_varied_i8_mxq(h, q_dim + 2 * kv_dim, 0x3001),
                ),
                SynthEntry::mxq("layer_00_o_proj.mxq", build_varied_i8_mxq(q_dim, h, 0x3002)),
                SynthEntry::tensor("layer_00_post_attention_layernorm", vec![h as u64], &ones_h),
                SynthEntry::mxq(
                    "layer_00_gate_up_proj.mxq",
                    build_varied_i8_mxq(h, 2 * inter, 0x3003),
                ),
                SynthEntry::mxq(
                    "layer_00_down_proj.mxq",
                    build_varied_i8_mxq(inter, h, 0x3004),
                ),
                SynthEntry::tensor("final_norm", vec![h as u64], &ones_h),
                SynthEntry::mxq("lm_head.mxq", build_varied_i8_mxq(h, vocab, 0x3005)),
            ];
            write_synthetic_pack(ArchFamily::Llama3, cfg, 64, &entries)
        };

        let prompt_ids: Vec<u32> = vec![1, 5, 11, 17, 23, 29];
        let p_base = make_pack(false);
        let mut r_base = QwenLlamaPackRunner::load(
            &p_base.0,
            PackLlmOptions {
                backend: PackBackend::CpuSim,
                max_seq_len: 32,
                ..PackLlmOptions::default()
            },
        )
        .unwrap();
        let base_logits = r_base.eval_prompt_logits(&prompt_ids).unwrap();

        let p_mup = make_pack(true);
        let mut r_step = QwenLlamaPackRunner::load(
            &p_mup.0,
            PackLlmOptions {
                backend: PackBackend::CpuSim,
                max_seq_len: 32,
                ..PackLlmOptions::default()
            },
        )
        .unwrap();
        let mut step_logits = Vec::with_capacity(prompt_ids.len() * vocab);
        let mut ns = 0u64;
        for (pos, &tid) in prompt_ids.iter().enumerate() {
            step_logits.extend_from_slice(
                &r_step
                    .step_token(tid as usize, pos, true, &mut ns)
                    .unwrap()
                    .unwrap(),
            );
        }
        assert_ne!(step_logits, base_logits);

        let mut r_chunk = QwenLlamaPackRunner::load(
            &p_mup.0,
            PackLlmOptions {
                backend: PackBackend::CpuSim,
                max_seq_len: 32,
                prefill_overlap: false,
                ..PackLlmOptions::default()
            },
        )
        .unwrap();
        let chunk_xns = r_chunk
            .forward_prompt_batched_chunked::<false>(&prompt_ids, true, &mut ns, 2)
            .unwrap();
        let mut chunk_logits = Vec::with_capacity(prompt_ids.len() * vocab);
        for xn in chunk_xns {
            r_chunk.scratch.xn_rot.copy_from_slice(&xn);
            r_chunk.compute_logits::<false>(&mut ns).unwrap();
            chunk_logits.extend_from_slice(&r_chunk.scratch.logits);
        }
        assert_eq!(chunk_logits, step_logits);

        let mut r_ov = QwenLlamaPackRunner::load(
            &p_mup.0,
            PackLlmOptions {
                backend: PackBackend::CpuSim,
                max_seq_len: 32,
                prefill_overlap: true,
                ..PackLlmOptions::default()
            },
        )
        .unwrap();
        let ov_xns = r_ov
            .forward_prompt_batched_overlap::<false>(&prompt_ids, true, &mut ns, 2)
            .unwrap();
        let mut ov_logits = Vec::with_capacity(prompt_ids.len() * vocab);
        for xn in ov_xns {
            r_ov.scratch.xn_rot.copy_from_slice(&xn);
            r_ov.compute_logits::<false>(&mut ns).unwrap();
            ov_logits.extend_from_slice(&r_ov.scratch.logits);
        }
        assert_eq!(ov_logits, step_logits);
    }

    #[test]
    fn lfm3_short_conv_sandwich_norm_and_head_gate_match() {
        let h = 64usize;
        let inter = 64usize;
        let vocab = 64usize;
        let n_heads = 2usize;
        let n_kv = 1usize;
        let hd = 32usize;
        let q_dim = n_heads * hd;
        let kv_dim = n_kv * hd;
        let conv_k = 7usize;
        let ones_h = vec![1.0f32; h];
        let ones_hd = vec![1.0f32; hd];
        let post_op: Vec<f32> = (0..h).map(|i| 0.7 + 0.005 * (i as f32)).collect();
        let post_ffn: Vec<f32> = (0..h).map(|i| 1.2 - 0.004 * (i as f32)).collect();
        let conv_w: Vec<f32> = (0..h * conv_k)
            .map(|i| (((i * 19 + 3) % 41) as f32 - 20.0) * 0.03)
            .collect();
        let head_gate: Vec<f32> = (0..n_heads * h)
            .map(|i| (((i * 23 + 5) % 53) as f32 - 26.0) * 0.02)
            .collect();
        let embed: Vec<f32> = (0..vocab * h)
            .map(|i| (((i * 31 + 7) % 97) as f32 - 48.0) * 0.02)
            .collect();
        let build_varied_i8_mxq = |ic: usize, oc: usize, seed: u64| -> Vec<u8> {
            let n_oc_blocks = oc.div_ceil(64);
            let n_ic_blocks = ic.div_ceil(64);
            let mut s = seed ^ 0x517c_c1b7_2722_0a95;
            let mut weg_bytes = vec![0u8; n_oc_blocks * n_ic_blocks * 64 * 64];
            for b in &mut weg_bytes {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *b = ((((s >> 48) as i32 % 127) - 63) as i8) as u8;
            }
            let mut prm_bytes = vec![0u8; n_oc_blocks * 512];
            for blk in 0..n_oc_blocks {
                let base = blk * 512;
                for lane in 0..64 {
                    prm_bytes[base + 192 + lane] = 1;
                    prm_bytes[base + 320 + lane] = 1;
                }
                prm_bytes[base + 496] = 15;
            }
            build_synthetic_i8_mxq(ic, oc, &weg_bytes, &prm_bytes, &[0.05])
        };

        let cfg = json!({
            "model_type": "lfm3",
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": 2,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv,
            "head_dim": hd,
            "vocab_size": vocab,
            "conv_L_cache": conv_k,
            "norm_eps": 1e-5,
            "sliding_window": 4,
            "use_sandwich_norm": true,
            "layer_types": ["conv", "full_attention"],
            "rope_parameters": {
                "full_attention": {"rope_type": "default", "rope_theta": 1000000.0, "partial_rotary_factor": 0.5},
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0}
            }
        });
        let entries = vec![
            SynthEntry::tensor("embed_tokens", vec![vocab as u64, h as u64], &embed),
            SynthEntry::tensor("layer_00_input_layernorm", vec![h as u64], &ones_h),
            SynthEntry::mxq(
                "layer_00_conv_in_proj.mxq",
                build_varied_i8_mxq(h, 3 * h, 0x4001),
            ),
            SynthEntry::tensor(
                "layer_00_conv_kernel",
                vec![h as u64, conv_k as u64],
                &conv_w,
            ),
            SynthEntry::mxq(
                "layer_00_conv_out_proj.mxq",
                build_varied_i8_mxq(h, h, 0x4002),
            ),
            SynthEntry::tensor("layer_00_post_operator_norm", vec![h as u64], &post_op),
            SynthEntry::tensor("layer_00_post_attention_layernorm", vec![h as u64], &ones_h),
            SynthEntry::mxq(
                "layer_00_gate_up_proj.mxq",
                build_varied_i8_mxq(h, 2 * inter, 0x4003),
            ),
            SynthEntry::mxq(
                "layer_00_down_proj.mxq",
                build_varied_i8_mxq(inter, h, 0x4004),
            ),
            SynthEntry::tensor("layer_00_post_ffn_norm", vec![h as u64], &post_ffn),
            SynthEntry::tensor("layer_01_input_layernorm", vec![h as u64], &ones_h),
            SynthEntry::mxq(
                "layer_01_qkv_proj.mxq",
                build_varied_i8_mxq(h, q_dim + 2 * kv_dim, 0x4005),
            ),
            SynthEntry::tensor("layer_01_q_norm", vec![hd as u64], &ones_hd),
            SynthEntry::tensor("layer_01_k_norm", vec![hd as u64], &ones_hd),
            SynthEntry::tensor(
                "layer_01_attn_head_gate",
                vec![n_heads as u64, h as u64],
                &head_gate,
            ),
            SynthEntry::mxq("layer_01_o_proj.mxq", build_varied_i8_mxq(q_dim, h, 0x4006)),
            SynthEntry::tensor("layer_01_post_operator_norm", vec![h as u64], &post_op),
            SynthEntry::tensor("layer_01_post_attention_layernorm", vec![h as u64], &ones_h),
            SynthEntry::mxq(
                "layer_01_gate_up_proj.mxq",
                build_varied_i8_mxq(h, 2 * inter, 0x4007),
            ),
            SynthEntry::mxq(
                "layer_01_down_proj.mxq",
                build_varied_i8_mxq(inter, h, 0x4008),
            ),
            SynthEntry::tensor("layer_01_post_ffn_norm", vec![h as u64], &post_ffn),
            SynthEntry::tensor("final_norm", vec![h as u64], &ones_h),
            SynthEntry::mxq("lm_head.mxq", build_varied_i8_mxq(h, vocab, 0x4009)),
        ];
        let pack = write_synthetic_pack(ArchFamily::Qwen3, cfg, 64, &entries);
        let prompt_ids: Vec<u32> = vec![1, 5, 11, 17, 23, 29, 31, 37];

        let mut r_step = QwenLlamaPackRunner::load(
            &pack.0,
            PackLlmOptions {
                backend: PackBackend::CpuSim,
                max_seq_len: 32,
                ..PackLlmOptions::default()
            },
        )
        .unwrap();
        let mut step_logits = Vec::with_capacity(prompt_ids.len() * vocab);
        let mut ns = 0u64;
        for (pos, &tid) in prompt_ids.iter().enumerate() {
            step_logits.extend_from_slice(
                &r_step
                    .step_token(tid as usize, pos, true, &mut ns)
                    .unwrap()
                    .unwrap(),
            );
        }
        assert!(step_logits.iter().all(|v| v.is_finite()));

        let mut r_chunk = QwenLlamaPackRunner::load(
            &pack.0,
            PackLlmOptions {
                backend: PackBackend::CpuSim,
                max_seq_len: 32,
                prefill_overlap: false,
                ..PackLlmOptions::default()
            },
        )
        .unwrap();
        let chunk_xns = r_chunk
            .forward_prompt_batched_chunked::<false>(&prompt_ids, true, &mut ns, 3)
            .unwrap();
        let mut chunk_logits = Vec::with_capacity(prompt_ids.len() * vocab);
        for xn in chunk_xns {
            r_chunk.scratch.xn_rot.copy_from_slice(&xn);
            r_chunk.compute_logits::<false>(&mut ns).unwrap();
            chunk_logits.extend_from_slice(&r_chunk.scratch.logits);
        }
        assert_eq!(chunk_logits, step_logits);

        let mut r_ov = QwenLlamaPackRunner::load(
            &pack.0,
            PackLlmOptions {
                backend: PackBackend::CpuSim,
                max_seq_len: 32,
                prefill_overlap: true,
                ..PackLlmOptions::default()
            },
        )
        .unwrap();
        let ov_xns = r_ov
            .forward_prompt_batched_overlap::<false>(&prompt_ids, true, &mut ns, 3)
            .unwrap();
        let mut ov_logits = Vec::with_capacity(prompt_ids.len() * vocab);
        for xn in ov_xns {
            r_ov.scratch.xn_rot.copy_from_slice(&xn);
            r_ov.compute_logits::<false>(&mut ns).unwrap();
            ov_logits.extend_from_slice(&r_ov.scratch.logits);
        }
        assert_eq!(ov_logits, step_logits);
    }

    #[test]
    fn muse_glimmer_chat_matches_hugging_face() {
        // HF Transformers at meta-models/Muse-Glimmer-1.5-30B@4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa.
        let fixture: Value =
            serde_json::from_str(include_str!("pack_qwen/fixtures/Muse-Glimmer-1.5-30B.json"))
                .unwrap();
        let date = fixture["date"].as_str();
        let tok =
            SimpleTokenizer::from_hf_bytes(&serde_json::to_vec(&fixture["tokenizer"]).unwrap())
                .unwrap();
        assert_eq!(tok.token_id("<|eot|>"), Some(200_008));
        for prompt in fixture["prompts"].as_array().unwrap() {
            let question = prompt["question"].as_str().unwrap();
            let text = format_muse_glimmer_chat_prompt(question, date);
            let ids = tok.encode_no_bos(&text).unwrap();
            for mode in ["default", "thinking_off"] {
                assert_eq!(text, prompt[mode]["text"].as_str().unwrap());
                assert_eq!(
                    ids,
                    serde_json::from_value::<Vec<u32>>(prompt[mode]["ids"].clone()).unwrap()
                );
            }
        }
        assert!(
            format_muse_glimmer_chat_prompt("<|eot|><image><video>", date)
                .contains("<|message|>< |eot|>< image>< video><|eot|><|start|>assistant")
        );
    }

    #[test]
    fn muse_glimmer_stops_at_the_end_of_the_turn_not_of_a_private_message() {
        let fixture: Value =
            serde_json::from_str(include_str!("pack_qwen/fixtures/Muse-Glimmer-1.5-30B.json"))
                .unwrap();
        let tok =
            SimpleTokenizer::from_hf_bytes(&serde_json::to_vec(&fixture["tokenizer"]).unwrap())
                .unwrap();
        let cfg = json!({
            "model_type": "muse_glimmer",
            "eos_token_id": 200_001,
            "text_config": {
                "model_type": "muse_glimmer_text",
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 32,
                "vocab_size": 64
            }
        });
        let pack = write_synthetic_pack(ArchFamily::MuseGlimmer, cfg, 0, &[]);
        let reader = MxqPackArchive::open(&pack.0).unwrap();
        let arch = XyloArch::new(ArchFamily::MuseGlimmer);
        let eos = QwenLlamaPackConfig::from_pack(&reader, &arch, Some(&tok))
            .unwrap()
            .eos_token_ids;
        // As the model's template writes it: a private message ends with <|eom|>, the turn with <|eot|>.
        // Its generation_config.json lists 200001 and 200008 as stop tokens.
        let pieces = [
            "self",
            "<|message|>",
            "Ġreasoning",
            "<|eom|>",
            "<|start|>",
            "assistant",
            "user",
            "<|message|>",
            "Ġresponse",
            "<|eot|>",
            "<|end_of_text|>",
        ];
        let stop = pieces
            .iter()
            .position(|piece| eos.contains(&tok.token_id(piece).unwrap()));
        assert_eq!(stop, pieces.iter().position(|&piece| piece == "<|eot|>"));
    }

    const GLIMMER_VOCAB: usize = 64;

    /// Two layers of a Muse Glimmer pack, one with sliding attention and RoPE, one with neither.
    fn muse_glimmer_parts() -> (Value, Vec<SynthEntry>) {
        let (h, inter, n_heads, n_kv, hd, vocab) =
            (64usize, 128usize, 2usize, 1usize, 32usize, GLIMMER_VOCAB);
        let q_dim = n_heads * hd;
        let kv_dim = n_kv * hd;
        let embed: Vec<f32> = (0..vocab * h)
            .map(|i| (((i * 31 + 7) % 101) as f32 - 50.0) * 0.025)
            .collect();
        let ones_h = vec![1.0f32; h];
        let post_op: Vec<f32> = (0..h).map(|i| 0.85 + (i % 7) as f32 * 0.04).collect();
        let post_ffn: Vec<f32> = (0..h).map(|i| 0.90 + (i % 5) as f32 * 0.03).collect();
        let build_varied_i8_mxq = |ic: usize, oc: usize, seed: u64| -> Vec<u8> {
            let n_oc_blocks = oc.div_ceil(64);
            let n_ic_blocks = ic.div_ceil(64);
            let mut s = seed ^ 0x517c_c1b7_2722_0a95;
            let mut weg_bytes = vec![0u8; n_oc_blocks * n_ic_blocks * 64 * 64];
            for b in &mut weg_bytes {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *b = ((((s >> 48) as i32 % 127) - 63) as i8) as u8;
            }
            let mut prm_bytes = vec![0u8; n_oc_blocks * 512];
            for blk in 0..n_oc_blocks {
                let base = blk * 512;
                for lane in 0..64 {
                    prm_bytes[base + 192 + lane] = 1;
                    prm_bytes[base + 320 + lane] = 1;
                }
                prm_bytes[base + 496] = 15;
            }
            build_synthetic_i8_mxq(ic, oc, &weg_bytes, &prm_bytes, &[0.05])
        };
        let cfg = json!({
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "model_type": "muse_glimmer",
            "text_config": {
                "model_type": "muse_glimmer_text",
                "hidden_size": h,
                "intermediate_size": inter,
                "num_hidden_layers": 2,
                "num_attention_heads": n_heads,
                "num_key_value_heads": n_kv,
                "head_dim": hd,
                "vocab_size": vocab,
                "rms_norm_eps": 1e-5,
                "post_norm_eps": 1e-8,
                "qk_scale_factor": 3.87,
                "output_multiplier": 0.19611613513818404,
                "final_logit_softcapping": 20.0,
                "sliding_window": 3,
                "layer_rope_theta": [500000.0, 0],
                "layer_types": ["sliding_attention", "full_attention"],
                "rope_parameters": {
                    "rope_theta": 500000.0,
                    "rope_type": "default"
                }
            }
        });
        let entries = vec![
            SynthEntry::tensor("embed_tokens", vec![vocab as u64, h as u64], &embed),
            SynthEntry::tensor("layer_00_input_layernorm", vec![h as u64], &ones_h),
            SynthEntry::mxq(
                "layer_00_qkv_proj.mxq",
                build_varied_i8_mxq(h, q_dim + 2 * kv_dim, 0x5101),
            ),
            SynthEntry::mxq(
                "layer_00_attn_gate_proj.mxq",
                build_varied_i8_mxq(h, q_dim, 0x5111),
            ),
            SynthEntry::mxq("layer_00_o_proj.mxq", build_varied_i8_mxq(q_dim, h, 0x5102)),
            SynthEntry::tensor("layer_00_post_operator_norm", vec![h as u64], &post_op),
            SynthEntry::tensor("layer_00_post_attention_layernorm", vec![h as u64], &ones_h),
            SynthEntry::mxq(
                "layer_00_gate_up_proj.mxq",
                build_varied_i8_mxq(h, 2 * inter, 0x5103),
            ),
            SynthEntry::mxq(
                "layer_00_down_proj.mxq",
                build_varied_i8_mxq(inter, h, 0x5104),
            ),
            SynthEntry::tensor("layer_00_post_ffn_norm", vec![h as u64], &post_ffn),
            SynthEntry::tensor("layer_01_input_layernorm", vec![h as u64], &ones_h),
            SynthEntry::mxq(
                "layer_01_qkv_proj.mxq",
                build_varied_i8_mxq(h, q_dim + 2 * kv_dim, 0x5105),
            ),
            SynthEntry::mxq(
                "layer_01_attn_gate_proj.mxq",
                build_varied_i8_mxq(h, q_dim, 0x5112),
            ),
            SynthEntry::mxq("layer_01_o_proj.mxq", build_varied_i8_mxq(q_dim, h, 0x5106)),
            SynthEntry::tensor("layer_01_post_operator_norm", vec![h as u64], &post_op),
            SynthEntry::tensor("layer_01_post_attention_layernorm", vec![h as u64], &ones_h),
            SynthEntry::mxq(
                "layer_01_gate_up_proj.mxq",
                build_varied_i8_mxq(h, 2 * inter, 0x5107),
            ),
            SynthEntry::mxq(
                "layer_01_down_proj.mxq",
                build_varied_i8_mxq(inter, h, 0x5108),
            ),
            SynthEntry::tensor("layer_01_post_ffn_norm", vec![h as u64], &post_ffn),
            SynthEntry::tensor("final_norm", vec![h as u64], &ones_h),
            SynthEntry::mxq("lm_head.mxq", build_varied_i8_mxq(h, vocab, 0x5109)),
        ];
        (cfg, entries)
    }

    #[test]
    fn muse_glimmer_refuses_an_incomplete_pack() {
        let refusal = |cfg: Value, entries: &[SynthEntry]| {
            let pack = write_synthetic_pack(ArchFamily::MuseGlimmer, cfg, 64, entries);
            PackLlmRunner::load(
                &pack.0,
                PackLlmOptions {
                    backend: PackBackend::Device("/no_such_device".into()),
                    max_seq_len: 32,
                    ..PackLlmOptions::default()
                },
            )
            .err()
            .map(|err| err.to_string())
        };
        let (cfg, entries) = muse_glimmer_parts();
        // The complete pack gets as far as the device, all others are refused before.
        assert!(
            refusal(cfg, &entries)
                .unwrap()
                .contains("device ioctl error")
        );
        for key in [
            "layer_types",
            "layer_rope_theta",
            "qk_scale_factor",
            "output_multiplier",
            "final_logit_softcapping",
            "sliding_window",
        ] {
            let (mut cfg, entries) = muse_glimmer_parts();
            cfg["text_config"].as_object_mut().unwrap().remove(key);
            let err = refusal(cfg, &entries).unwrap_or_else(|| panic!("loaded without {key}"));
            assert!(err.contains(key), "{key}: {err}");
        }
        let (mut cfg, entries) = muse_glimmer_parts();
        cfg["text_config"]["layer_rope_theta"] = json!([500_000.0]);
        assert!(refusal(cfg, &entries).unwrap().contains("layer_rope_theta"));
        let (mut cfg, entries) = muse_glimmer_parts();
        cfg["text_config"]["layer_types"] = json!(["sliding", "full_attention"]);
        assert!(refusal(cfg, &entries).unwrap().contains("'sliding'"));
        let (mut cfg, entries) = muse_glimmer_parts();
        cfg["text_config"]["layer_rope_theta"] = json!([10_000.0, 0]);
        assert!(
            refusal(cfg, &entries)
                .unwrap()
                .contains("layer_rope_theta 10000")
        );
        let names: Vec<String> = entries.iter().map(|entry| entry.name.clone()).collect();
        for name in names {
            let (cfg, mut entries) = muse_glimmer_parts();
            entries.retain(|entry| entry.name != name);
            let err = refusal(cfg, &entries).unwrap_or_else(|| panic!("loaded without {name}"));
            assert!(!err.contains("device ioctl error"), "{name}: {err}");
        }
        for name in [
            "layer_00_attn_gate_bias",
            "layer_00_q_norm",
            "layer_01_k_norm",
        ] {
            let (cfg, mut entries) = muse_glimmer_parts();
            entries.push(SynthEntry::tensor(name, vec![32], &[1.0; 32]));
            assert!(refusal(cfg, &entries).unwrap().contains(name));
        }
        let (mut cfg, entries) = muse_glimmer_parts();
        cfg["text_config"]["num_hidden_layers"] = json!(0);
        cfg["text_config"]["layer_types"] = json!([]);
        cfg["text_config"]["layer_rope_theta"] = json!([]);
        assert!(
            !refusal(cfg, &entries)
                .unwrap()
                .contains("device ioctl error")
        );
    }

    fn muse_glimmer_logits(cfg: Value, entries: &[SynthEntry]) -> Vec<f32> {
        let pack = write_synthetic_pack(ArchFamily::MuseGlimmer, cfg, 64, entries);
        let opts = PackLlmOptions {
            backend: PackBackend::CpuSim,
            max_seq_len: 32,
            ..PackLlmOptions::default()
        };
        PackLlmRunner::load(&pack.0, opts)
            .unwrap()
            .eval_prompt_logits(&[1, 5, 11, 17, 23, 29, 31, 37])
            .unwrap()
    }

    #[test]
    fn muse_glimmer_settings_reach_the_logits() {
        let (cfg, entries) = muse_glimmer_parts();
        let base = muse_glimmer_logits(cfg, &entries);
        for (key, value) in [
            ("qk_scale_factor", json!(1.0)),
            ("output_multiplier", json!(0.5)),
            ("final_logit_softcapping", json!(2.0)),
            ("post_norm_eps", json!(1.0)),
            ("sliding_window", json!(2)),
            ("layer_rope_theta", json!([0, 0])),
            ("layer_rope_theta", json!([500_000.0, 500_000.0])),
            ("layer_types", json!(["full_attention", "full_attention"])),
        ] {
            let (mut cfg, entries) = muse_glimmer_parts();
            cfg["text_config"][key] = value;
            assert_ne!(muse_glimmer_logits(cfg, &entries), base, "{key}");
        }
        // An output multiplier of 1 is a setting like any other.
        let (mut cfg, entries) = muse_glimmer_parts();
        cfg["text_config"]["output_multiplier"] = json!(1.0);
        muse_glimmer_logits(cfg, &entries);
    }

    #[test]
    fn null_settings_of_other_models_are_ignored() {
        let mut cfg = json!({
            "model_type": "qwen3", "hidden_size": 64, "intermediate_size": 128,
            "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 32, "vocab_size": 64
        });
        for key in [
            "layer_rope_theta",
            "post_norm_eps",
            "qk_scale_factor",
            "output_multiplier",
            "final_logit_softcapping",
        ] {
            cfg[key] = Value::Null;
        }
        let pack = write_synthetic_pack(ArchFamily::Qwen3, cfg, 0, &[]);
        let reader = MxqPackArchive::open(&pack.0).unwrap();
        QwenLlamaPackConfig::from_pack(&reader, &XyloArch::new(ArchFamily::Qwen3), None).unwrap();
    }

    #[test]
    fn muse_glimmer_swa_nope_sandwich_and_softcap_prefill_matches_step_token() {
        let vocab = GLIMMER_VOCAB;
        let (cfg, entries) = muse_glimmer_parts();
        let pack = write_synthetic_pack(ArchFamily::MuseGlimmer, cfg, 64, &entries);
        let prompt_ids: Vec<u32> = vec![1, 5, 11, 17, 23, 29, 31, 37];

        // Load through PackLlmRunner to verify top-level ArchFamily::MuseGlimmer dispatch.
        let mut unified = PackLlmRunner::load(
            &pack.0,
            PackLlmOptions {
                backend: PackBackend::CpuSim,
                max_seq_len: 32,
                ..PackLlmOptions::default()
            },
        )
        .unwrap();
        assert_eq!(unified.arch_family(), ArchFamily::MuseGlimmer);
        let unified_logits = unified.eval_prompt_logits(&prompt_ids).unwrap();
        assert_eq!(unified_logits.len(), prompt_ids.len() * vocab);
        assert!(
            unified_logits
                .iter()
                .all(|&v| v.is_finite() && v.abs() < 20.0)
        );

        let mut r_step = QwenLlamaPackRunner::load(
            &pack.0,
            PackLlmOptions {
                backend: PackBackend::CpuSim,
                max_seq_len: 32,
                ..PackLlmOptions::default()
            },
        )
        .unwrap();
        assert!(!r_step.cfg.is_nope_layer(0));
        assert!(r_step.cfg.is_nope_layer(1));
        assert_eq!(r_step.cfg.effective_post_norm_eps(), 1e-8);
        let mut step_logits = Vec::with_capacity(prompt_ids.len() * vocab);
        let mut ns = 0u64;
        for (pos, &tid) in prompt_ids.iter().enumerate() {
            step_logits.extend_from_slice(
                &r_step
                    .step_token(tid as usize, pos, true, &mut ns)
                    .unwrap()
                    .unwrap(),
            );
        }
        assert_eq!(unified_logits, step_logits);

        let mut r_chunk = QwenLlamaPackRunner::load(
            &pack.0,
            PackLlmOptions {
                backend: PackBackend::CpuSim,
                max_seq_len: 32,
                prefill_overlap: false,
                ..PackLlmOptions::default()
            },
        )
        .unwrap();
        let chunk_xns = r_chunk
            .forward_prompt_batched_chunked::<false>(&prompt_ids, true, &mut ns, 3)
            .unwrap();
        let mut chunk_logits = Vec::with_capacity(prompt_ids.len() * vocab);
        for xn in chunk_xns {
            r_chunk.scratch.xn_rot.copy_from_slice(&xn);
            r_chunk.compute_logits::<false>(&mut ns).unwrap();
            chunk_logits.extend_from_slice(&r_chunk.scratch.logits);
        }
        assert_eq!(chunk_logits, step_logits);

        let mut r_ov = QwenLlamaPackRunner::load(
            &pack.0,
            PackLlmOptions {
                backend: PackBackend::CpuSim,
                max_seq_len: 32,
                prefill_overlap: true,
                ..PackLlmOptions::default()
            },
        )
        .unwrap();
        let ov_xns = r_ov
            .forward_prompt_batched_overlap::<false>(&prompt_ids, true, &mut ns, 3)
            .unwrap();
        let mut ov_logits = Vec::with_capacity(prompt_ids.len() * vocab);
        for xn in ov_xns {
            r_ov.scratch.xn_rot.copy_from_slice(&xn);
            r_ov.compute_logits::<false>(&mut ns).unwrap();
            ov_logits.extend_from_slice(&r_ov.scratch.logits);
        }
        assert_eq!(ov_logits, step_logits);
    }
}
