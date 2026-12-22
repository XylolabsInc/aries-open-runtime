// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! `.mxqpack` multi-core runner for `Inkling-2-Mini` (`ArchFamily::Inkling2Loop`) on Mobilint
//! ARIES (MLA100) across `Device`, `Mock`, and `CpuSim` backends.
//!
//! Architecture summary (`Inkling-2-Mini`):
//! - 24 physical layers (`H = 2304`, `n_heads = 24`, `n_kv = 8`, `head_dim = 128`,
//!   `vocab_size = 201024`, `unpadded_vocab_size = 200058`, `final_logit_softcapping = 30.0`),
//!   loaded ONCE into NPU DDR and executed across 48 logical layer applications via middle-loop
//!   unrolling (`0..6`, `6..18` x 3 passes with low-rank `gate_rank = 64` cross-pass messages,
//!   `18..24`), while maintaining 48 separate per-application KV caches and short-conv states.
//! - Hybrid sliding/global attention with L2-clipped Q/K/rel, parameter-free RMS-normed V,
//!   relative-position bias table (`d_rel = 16`, `rel_extent = 1024`), per-head attention sink,
//!   global log scaling (`n_floor = 8192`, `alpha = 0.1`), output sigmoid gate, static 4-tap
//!   `Conv4` on sliding K/V + post-attn + post-MLP, and dynamic `DynConv4` on global K/V.
//! - Block Attention Residuals (`n_layers_per_attn_res_block = 6`, divisor `sqrt(H)`).
//! - Softcapped SwiGLU MoE (`128` routed experts, `top_k = 8`, `I = 1152`, `route_scale = 8.0`)
//!   dispatched via [`crate::moe_dispatch::MoeLayerDispatch`] using 4-bank DDR expert slabs.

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
    BankAllocator, DispatchPhase, DispatchReport, DispatchTraceFile, HostTable, PackBackend,
    PackGenReport, PackLlmOptions, ShardedProj, SharedIoArena, apply_prep_inplace,
    checked_arena_bytes, checked_dimension, extract_pack_compiler_info, fwht_blocks_inplace,
    has_proj_entry, load_sharded_proj, open_mock_device, pack_batched_arena_requirements,
    parse_hadamard_max_block, prompt_logits_buffer, read_host_f32, read_host_table, rms_norm_into,
    run_sharded_argmax, run_sharded_proj, run_with_dispatch_trace, runtime_build_info, top5_logits,
    validate_length, zeroed_f32,
};
use crate::pack_qwen::format_qwen_chat_prompt;
use crate::portable_math::{
    portable_exp_f32, portable_exp_f64, portable_ln_f32, portable_tanh_f32,
};
use crate::schema::{ArchFamily, XyloArch};

const CTRL_NAMES: [&str; 4] = ["attn", "k", "v", "mlp"];

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + portable_exp_f32(-x))
}

#[inline]
fn softcap_f32(x: f32, cap: f32) -> f32 {
    if cap > 0.0 {
        portable_tanh_f32(x / cap) * cap
    } else {
        x
    }
}

fn matvec_f32(x: &[f32], w: &[f32], oc: usize, ic: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(oc);
    for r in 0..oc {
        let row = &w[r * ic..(r + 1) * ic];
        out.push(crate::host_simd::dot_f32(x, row));
    }
    out
}

fn rms_no_gamma_f32(x: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let mean_sq: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / (n as f64);
    let inv = (mean_sq + f64::from(eps)).sqrt().recip() as f32;
    x.iter().map(|&v| v * inv).collect()
}

fn rms_heads_no_gamma_inplace(x: &mut [f32], head_dim: usize, eps: f32) {
    if head_dim == 0 {
        return;
    }
    for head in x.chunks_exact_mut(head_dim) {
        let mean_sq: f64 = head
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            / (head_dim as f64);
        let inv = (mean_sq + f64::from(eps)).sqrt().recip() as f32;
        for v in head.iter_mut() {
            *v *= inv;
        }
    }
}

fn l2clip_heads_inplace(x: &mut [f32], head_dim: usize, threshold: f32) {
    if head_dim == 0 || threshold <= 0.0 {
        return;
    }
    for head in x.chunks_exact_mut(head_dim) {
        let sq: f64 = head.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let norm = sq.sqrt() as f32;
        let scale = (threshold / (norm + 1e-6)).min(1.0);
        if scale < 1.0 {
            for v in head.iter_mut() {
                *v *= scale;
            }
        }
    }
}

fn fold_conv4_weights(raw_w: &[f32], channels: usize, kernel_size: usize) -> Vec<f32> {
    let inv = ((kernel_size + 1) as f64).sqrt().recip() as f32;
    let mut folded = vec![0.0f32; channels * kernel_size];
    for c in 0..channels {
        for j in 0..kernel_size {
            let raw = raw_w[c * kernel_size + j];
            let res = if j + 1 == kernel_size { 1.0 } else { 0.0 };
            folded[c * kernel_size + j] = (raw + res) * inv;
        }
    }
    folded
}

fn step_conv4(
    w_folded: &[f32],
    state: &mut [Vec<f32>],
    x: &[f32],
    channels: usize,
    kernel_size: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; channels];
    for (c, out_c) in out.iter_mut().enumerate() {
        let base = c * kernel_size;
        let mut acc = 0.0f32;
        for (j, st) in state.iter().enumerate() {
            acc += st[c] * w_folded[base + j];
        }
        acc += x[c] * w_folded[base + kernel_size - 1];
        *out_c = acc;
    }
    if !state.is_empty() {
        state.rotate_left(1);
        if let Some(last) = state.last_mut() {
            last.copy_from_slice(x);
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn step_dyn_conv4(
    static_w: &[f32],
    weight_proj: &[f32],
    state: &mut [Vec<f32>],
    x: &[f32],
    h_in: &[f32],
    channels: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kernel_size: usize,
) -> Vec<f32> {
    let dyn_taps = matvec_f32(h_in, weight_proj, n_kv_heads * kernel_size, h_in.len());
    let mut out = vec![0.0f32; channels];
    for kv_h in 0..n_kv_heads {
        for d in 0..head_dim {
            let ch = kv_h * head_dim + d;
            let mut acc = 0.0f32;
            for lag in 0..kernel_size {
                let s_w = static_w[lag * channels + ch];
                let d_w = dyn_taps[kv_h * kernel_size + lag];
                let res = if lag == 0 { 1.0 } else { 0.0 };
                let tap = (s_w + d_w + res) / 3.0;
                let src = if lag == 0 {
                    x[ch]
                } else {
                    state[kernel_size - 1 - lag][ch]
                };
                acc += tap * src;
            }
            out[ch] = acc;
        }
    }
    if !state.is_empty() {
        state.rotate_left(1);
        if let Some(last) = state.last_mut() {
            last.copy_from_slice(x);
        }
    }
    out
}

fn attn_res_f32(
    qs: &[f32],
    n_q: usize,
    h: usize,
    blocks: &[Vec<f32>],
    partial: &[f32],
    eps: f32,
) -> Vec<Vec<f32>> {
    let p_norm = rms_no_gamma_f32(partial, eps);
    let n_src = blocks.len() + 1;
    let inv_sqrt_h = (h as f64).sqrt().recip();
    let mut outs = Vec::with_capacity(n_q);
    let mut scores = vec![0.0f64; n_src];

    for qi in 0..n_q {
        let q = &qs[qi * h..(qi + 1) * h];
        let mut max_s = f64::NEG_INFINITY;
        for (si, b) in blocks.iter().enumerate() {
            let dot: f64 = q
                .iter()
                .zip(b.iter())
                .map(|(&a, &c)| f64::from(a) * f64::from(c))
                .sum();
            let s = dot * inv_sqrt_h;
            scores[si] = s;
            max_s = max_s.max(s);
        }
        let last_dot: f64 = q
            .iter()
            .zip(p_norm.iter())
            .map(|(&a, &c)| f64::from(a) * f64::from(c))
            .sum();
        let last_s = last_dot * inv_sqrt_h;
        scores[blocks.len()] = last_s;
        max_s = max_s.max(last_s);

        let mut sum_e = 0.0f64;
        for sc in &mut scores {
            *sc = portable_exp_f64(*sc - max_s);
            sum_e += *sc;
        }
        let inv = 1.0 / sum_e.max(1e-30);
        let mut out = vec![0.0f32; h];
        for (si, b) in blocks.iter().enumerate() {
            let p = (scores[si] * inv) as f32;
            for (dst, &bv) in out.iter_mut().zip(b.iter()) {
                *dst += p * bv;
            }
        }
        let p_last = (scores[blocks.len()] * inv) as f32;
        for (dst, &pv) in out.iter_mut().zip(p_norm.iter()) {
            *dst += p_last * pv;
        }
        outs.push(out);
    }
    outs
}

fn loop_gate_f32(
    h_vec: &[f32],
    m_vec: &[f32],
    ctrl: &LoopController,
    gate_rank: usize,
    eps: f32,
) -> Vec<f32> {
    let h = h_vec.len();
    let mut cat = Vec::with_capacity(2 * h);
    cat.extend_from_slice(&rms_no_gamma_f32(h_vec, eps));
    cat.extend_from_slice(&rms_no_gamma_f32(m_vec, eps));
    let z = matvec_f32(&cat, &ctrl.down, gate_rank, 2 * h);
    let fg = matvec_f32(&z, &ctrl.forget, h, gate_rank);
    let gn = matvec_f32(&z, &ctrl.gain, h, gate_rank);
    (0..h)
        .map(|i| {
            (1.0 - portable_tanh_f32(fg[i])) * h_vec[i] + portable_tanh_f32(gn[i]) * m_vec[i]
        })
        .collect()
}

fn compute_cross_pass_msgs(
    msg_q: &[f32],
    core_len: usize,
    h: usize,
    prev_block: &[f32],
    prev_x: &[f32],
    eps: f32,
) -> Vec<[Vec<f32>; 4]> {
    let prev_x_norm = rms_no_gamma_f32(prev_x, eps);
    let inv_sqrt_h = (h as f64).sqrt().recip();
    let mut out = Vec::with_capacity(core_len);
    for j in 0..core_len {
        let mut slot_msgs: [Vec<f32>; 4] = Default::default();
        for (k, slot) in slot_msgs.iter_mut().enumerate() {
            let q = &msg_q[(j * 4 + k) * h..(j * 4 + k + 1) * h];
            let s0: f64 = q
                .iter()
                .zip(prev_block.iter())
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum::<f64>()
                * inv_sqrt_h;
            let s1: f64 = q
                .iter()
                .zip(prev_x_norm.iter())
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum::<f64>()
                * inv_sqrt_h;
            let m = s0.max(s1);
            let e0 = portable_exp_f64(s0 - m);
            let e1 = portable_exp_f64(s1 - m);
            let inv = 1.0 / (e0 + e1).max(1e-30);
            let p0 = (e0 * inv) as f32;
            let p1 = (e1 * inv) as f32;
            *slot = (0..h)
                .map(|d| p0 * prev_block[d] + p1 * prev_x_norm[d])
                .collect();
        }
        out.push(slot_msgs);
    }
    out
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

/// Parsed configuration for an `Inkling-2-Mini` (`ArchFamily::Inkling2Loop`) `.mxqpack` bundle.
#[derive(Debug, Clone)]
pub struct Inkling2LoopPackConfig {
    pub model_name: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub rms_norm_eps: f32,
    pub final_logit_softcapping: f32,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub q_dim: usize,
    pub kv_dim: usize,
    pub qkv_proj_dim: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub sliding_window_size: usize,
    pub sconv_kernel_size: usize,
    pub local_layer_ids: Vec<usize>,
    pub qk_l2_clip_threshold: f32,
    pub rel_l2_clip_threshold: f32,
    pub use_value_norm_no_gamma: bool,
    pub log_scaling_n_floor: usize,
    pub log_scaling_alpha: f32,
    pub n_layers_per_attn_res_block: usize,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub intermediate_size: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub gate_rank: usize,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
}

/// Arena sizing helper for `pack-probe --m1-stages` and `Inkling2LoopPackRunner::load`.
pub(crate) fn inkling2_loop_arena_requirements(
    reader: &MxqPackArchive,
    arch: &XyloArch,
) -> Result<(usize, usize)> {
    Inkling2LoopPackConfig::from_pack(reader, arch, None)?.arena_requirements(reader)
}

impl Inkling2LoopPackConfig {
    pub fn is_local(&self, l: usize) -> bool {
        self.local_layer_ids.contains(&l)
    }

    pub fn is_global(&self, l: usize) -> bool {
        !self.is_local(l)
    }

    pub fn is_in_loop(&self, l: usize) -> bool {
        l >= self.core_start && l < self.core_end
    }

    pub fn logical_layer_schedule(&self) -> Vec<(usize, usize)> {
        let lo = self.core_start.min(self.num_hidden_layers);
        let hi = self.core_end.min(self.num_hidden_layers);
        let mut out = Vec::new();
        if lo < hi {
            for i in 0..lo {
                out.push((i, 0));
            }
            for p in 0..self.num_passes.max(1) {
                for i in lo..hi {
                    out.push((i, p));
                }
            }
            for i in hi..self.num_hidden_layers {
                out.push((i, 0));
            }
        } else {
            for i in 0..self.num_hidden_layers {
                out.push((i, 0));
            }
        }
        out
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
            .max(self.intermediate_size)
            .max(self.q_dim);
        let max_out_elems = self
            .unpadded_vocab_size
            .max(self.intermediate_size.saturating_mul(2))
            .max(self.qkv_proj_dim);
        let base_max_in = checked_arena_bytes(
            max_in_elems,
            a16_scale * w6_scale,
            "Inkling2Loop input arena",
        )?;
        let base_max_out =
            checked_arena_bytes(max_out_elems, a16_scale, "Inkling2Loop output arena")?;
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
        let unpadded_vocab_size = config_usize(v, "unpadded_vocab_size")?
            .or_else(|| arch.vocab_size.map(|x| x as usize))
            .unwrap_or(vocab_size)
            .min(vocab_size);
        let num_attention_heads = get_usize("num_attention_heads", arch.num_attention_heads)?;
        let num_key_value_heads = config_usize(v, "num_key_value_heads")?
            .or_else(|| arch.num_key_value_heads.map(|x| x as usize))
            .unwrap_or(num_attention_heads);
        let head_dim = config_usize(v, "head_dim")?
            .or_else(|| arch.head_dim.map(|x| x as usize))
            .unwrap_or_else(|| hidden_size.checked_div(num_attention_heads).unwrap_or(0));
        let intermediate_size = get_usize("intermediate_size", arch.intermediate_size)?;
        let n_routed_experts = config_usize(v, "n_routed_experts")?
            .or(config_usize(v, "num_experts")?)
            .or_else(|| arch.num_experts.map(|x| x as usize))
            .unwrap_or(128);
        let num_experts_per_tok = config_usize(v, "num_experts_per_tok")?
            .or_else(|| arch.num_experts_per_tok.map(|x| x as usize))
            .unwrap_or(8);

        let d_rel = config_usize(v, "d_rel")?.unwrap_or(16);
        let rel_extent = config_usize(v, "rel_extent")?.unwrap_or(1024);
        let sliding_window_size = config_usize(v, "sliding_window_size")?.unwrap_or(1024);
        let sconv_kernel_size = config_usize(v, "sconv_kernel_size")?.unwrap_or(4);
        let local_layer_ids: Vec<usize> = v
            .get("local_layer_ids")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_u64().map(|u| u as usize))
                    .collect()
            })
            .unwrap_or_else(|| (0..num_hidden_layers).filter(|&i| i % 6 != 5).collect());

        let rms_norm_eps = config_f64(v, "rms_norm_eps")?
            .or(arch.rms_norm_eps)
            .unwrap_or(1e-6) as f32;
        let final_logit_softcapping =
            config_f64(v, "final_logit_softcapping")?.unwrap_or(30.0) as f32;
        let qk_l2_clip_threshold =
            config_f64(v, "qk_l2_clip_threshold")?.unwrap_or(22.627_416_997_969_522) as f32;
        let rel_l2_clip_threshold = config_f64(v, "rel_l2_clip_threshold")?.unwrap_or(8.0) as f32;
        let use_value_norm_no_gamma = v
            .get("use_value_norm_no_gamma")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let log_scaling_n_floor = config_usize(v, "log_scaling_n_floor")?.unwrap_or(8192);
        let log_scaling_alpha = config_f64(v, "log_scaling_alpha")?.unwrap_or(0.1) as f32;
        let n_layers_per_attn_res_block =
            config_usize(v, "n_layers_per_attn_res_block")?.unwrap_or(6).max(1);

        let loop_obj = v.get("loop_config").filter(|x| x.is_object());
        let raw_core_start = loop_obj
            .and_then(|lo| lo.get("core_start"))
            .or_else(|| v.get("core_start"))
            .and_then(Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(0);
        let raw_core_end = loop_obj
            .and_then(|lo| lo.get("core_end"))
            .or_else(|| v.get("core_end"))
            .and_then(Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(0);
        let raw_num_passes = loop_obj
            .and_then(|lo| lo.get("num_passes"))
            .or_else(|| v.get("num_passes"))
            .and_then(Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(1)
            .max(1);
        let (core_start, core_end, num_passes) =
            if raw_core_end > raw_core_start && raw_core_end <= num_hidden_layers {
                (raw_core_start, raw_core_end, raw_num_passes)
            } else {
                (0, 0, 1)
            };
        let gate_rank = loop_obj
            .and_then(|lo| lo.get("gate_rank"))
            .or_else(|| v.get("gate_rank"))
            .and_then(Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(64);

        for (name, dim) in [
            ("hidden_size", hidden_size),
            ("num_hidden_layers", num_hidden_layers),
            ("vocab_size", vocab_size),
            ("unpadded_vocab_size", unpadded_vocab_size),
            ("num_attention_heads", num_attention_heads),
            ("num_key_value_heads", num_key_value_heads),
            ("head_dim", head_dim),
            ("intermediate_size", intermediate_size),
            ("d_rel", d_rel),
            ("rel_extent", rel_extent),
            ("sliding_window_size", sliding_window_size),
            ("sconv_kernel_size", sconv_kernel_size),
        ] {
            if dim == 0 {
                return Err(ExtRuntimeError::Validation(format!(
                    "{name} must be positive"
                )));
            }
        }
        if !num_attention_heads.is_multiple_of(num_key_value_heads) {
            return Err(ExtRuntimeError::Validation(
                "num_attention_heads must be divisible by num_key_value_heads".into(),
            ));
        }

        let q_dim = checked_dimension(num_attention_heads.checked_mul(head_dim), "Q dimension")?;
        let kv_dim = checked_dimension(num_key_value_heads.checked_mul(head_dim), "KV dimension")?;
        let qkv_proj_dim = checked_dimension(
            kv_dim.checked_mul(2).and_then(|n| q_dim.checked_add(n)),
            "QKV dimension",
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
        match v.get("eos_token_id").or_else(|| top.get("eos_token_id")) {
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
            .unwrap_or_else(|| "Inkling-2-Mini".to_string());

        Ok(Self {
            model_name,
            hidden_size,
            num_hidden_layers,
            vocab_size,
            unpadded_vocab_size,
            rms_norm_eps,
            final_logit_softcapping,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            q_dim,
            kv_dim,
            qkv_proj_dim,
            d_rel,
            rel_extent,
            sliding_window_size,
            sconv_kernel_size,
            local_layer_ids,
            qk_l2_clip_threshold,
            rel_l2_clip_threshold,
            use_value_norm_no_gamma,
            log_scaling_n_floor,
            log_scaling_alpha,
            n_layers_per_attn_res_block,
            n_routed_experts,
            num_experts_per_tok,
            intermediate_size,
            core_start,
            core_end,
            num_passes,
            gate_rank,
            bos_token_id,
            eos_token_ids,
        })
    }
}

// ============================================================================
// Physical Layer Weights & Per-Logical-Pass Mutable State
// ============================================================================

enum QkvProj {
    Fused(ShardedProj),
    Separate {
        q: ShardedProj,
        k: ShardedProj,
        v: ShardedProj,
    },
}

struct LoopController {
    down: Vec<f32>,
    forget: Vec<f32>,
    gain: Vec<f32>,
}

enum KvConvWeights {
    Static {
        k_folded: Vec<f32>,
        v_folded: Vec<f32>,
    },
    Dynamic {
        k_static: Vec<f32>,
        k_proj: Vec<f32>,
        v_static: Vec<f32>,
        v_proj: Vec<f32>,
    },
}

enum PreAttnNorm {
    Local(Vec<f32>),
    Global([Vec<f32>; 3]),
}

struct InklingPhysicalLayer {
    is_global: bool,
    attn_q: Option<Vec<f32>>,
    mlp_q: Vec<f32>,
    controllers: Option<[LoopController; 4]>,
    pre_attn_norm: PreAttnNorm,
    qkv: QkvProj,
    q_l2_clip_scale: Vec<f32>,
    rel_l2_clip_scale: Vec<f32>,
    wr_du: Vec<f32>,
    rel_logits_proj: Vec<f32>,
    attn_sink_proj: Vec<f32>,
    gate_attn: Vec<f32>,
    kv_conv: KvConvWeights,
    o_proj: ShardedProj,
    attn_sconv_folded: Vec<f32>,
    mlp_norm: Vec<f32>,
    moe: Box<MoeLayerDispatch>,
    mlp_sconv_folded: Vec<f32>,
}

/// Per-logical-application KV cache (sliding ring or global linear) with relative-position bias
/// and sink slot.
struct InklingAttnCache {
    is_global: bool,
    slots: usize,
    kv_dim: usize,
    k: Vec<f32>,
    v: Vec<f32>,
}

impl InklingAttnCache {
    fn new(is_global: bool, slots: usize, kv_dim: usize) -> Result<Self> {
        let total = checked_dimension(slots.checked_mul(kv_dim), "Inkling2Loop KV cache")?;
        Ok(Self {
            is_global,
            slots,
            kv_dim,
            k: zeroed_f32(total, "Inkling2Loop K cache")?,
            v: zeroed_f32(total, "Inkling2Loop V cache")?,
        })
    }

    fn reset(&mut self) {
        self.k.fill(0.0);
        self.v.fill(0.0);
    }

    #[allow(clippy::too_many_arguments)]
    fn step_into(
        &mut self,
        q: &[f32],
        k_cur: &[f32],
        v_cur: &[f32],
        rel: &[f32],
        sink: &[f32],
        pos: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rel_extent: usize,
        scores_buf: &mut Vec<f64>,
        out: &mut [f32],
    ) {
        let slot = if self.is_global {
            pos
        } else {
            pos % self.slots
        };
        let off = slot * self.kv_dim;
        self.k[off..off + self.kv_dim].copy_from_slice(k_cur);
        self.v[off..off + self.kv_dim].copy_from_slice(v_cur);

        let active = if self.is_global {
            pos + 1
        } else {
            (pos + 1).min(self.slots)
        };
        let scale = (head_dim as f64).sqrt().recip();
        let gqa = (n_heads / n_kv_heads.max(1)).max(1);
        out[..n_heads * head_dim].fill(0.0);
        scores_buf.resize(active + 1, 0.0);

        for h in 0..n_heads {
            let kv_h = h / gqa;
            let qh = &q[h * head_dim..(h + 1) * head_dim];
            let rel_h = &rel[h * rel_extent..(h + 1) * rel_extent];
            let mut max_s = f64::from(sink[h]);

            for (s, sc_dst) in scores_buf[..active].iter_mut().enumerate() {
                let d = if self.is_global {
                    pos - s
                } else {
                    ((pos % self.slots) + self.slots - s) % self.slots
                };
                let k_off = s * self.kv_dim + kv_h * head_dim;
                let kh = &self.k[k_off..k_off + head_dim];
                let dot: f64 = qh
                    .iter()
                    .zip(kh.iter())
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum();
                let bias = if d < rel_extent {
                    f64::from(rel_h[d])
                } else {
                    0.0
                };
                let sc = dot * scale + bias;
                max_s = max_s.max(sc);
                *sc_dst = sc;
            }
            scores_buf[active] = f64::from(sink[h]);

            let mut sum_e = 0.0f64;
            for sc in &mut scores_buf[..=active] {
                *sc = portable_exp_f64(*sc - max_s);
                sum_e += *sc;
            }
            let inv = 1.0 / sum_e.max(1e-30);
            let oh = &mut out[h * head_dim..(h + 1) * head_dim];
            for (s, &w) in scores_buf[..active].iter().enumerate() {
                let p = (w * inv) as f32;
                let v_off = s * self.kv_dim + kv_h * head_dim;
                let vh = &self.v[v_off..v_off + head_dim];
                for (dst, &vv) in oh.iter_mut().zip(vh.iter()) {
                    *dst += p * vv;
                }
            }
        }
    }
}

struct InklingAppState {
    attn: InklingAttnCache,
    k_conv: Vec<Vec<f32>>,
    v_conv: Vec<Vec<f32>>,
    attn_conv: Vec<Vec<f32>>,
    mlp_conv: Vec<Vec<f32>>,
}

impl InklingAppState {
    fn new(
        is_global: bool,
        max_seq_len: usize,
        sliding_window: usize,
        h: usize,
        kv_dim: usize,
        taps: usize,
    ) -> Result<Self> {
        let slots = if is_global {
            max_seq_len
        } else {
            sliding_window
        };
        let hist = taps.saturating_sub(1);
        Ok(Self {
            attn: InklingAttnCache::new(is_global, slots, kv_dim)?,
            k_conv: vec![vec![0.0f32; kv_dim]; hist],
            v_conv: vec![vec![0.0f32; kv_dim]; hist],
            attn_conv: vec![vec![0.0f32; h]; hist],
            mlp_conv: vec![vec![0.0f32; h]; hist],
        })
    }

    fn reset(&mut self) {
        self.attn.reset();
        for v in &mut self.k_conv {
            v.fill(0.0);
        }
        for v in &mut self.v_conv {
            v.fill(0.0);
        }
        for v in &mut self.attn_conv {
            v.fill(0.0);
        }
        for v in &mut self.mlp_conv {
            v.fill(0.0);
        }
    }
}

struct InklingScratch {
    embed_row: Vec<f32>,
    hq_raw: Vec<f32>,
    hk_raw: Vec<f32>,
    hv_raw: Vec<f32>,
    hq_rot: Vec<f32>,
    hk_rot: Vec<f32>,
    hv_rot: Vec<f32>,
    qkv_buf: Vec<f32>,
    attn_buf: Vec<f32>,
    o_buf: Vec<f32>,
    mlp_in_raw: Vec<f32>,
    mlp_in_rot: Vec<f32>,
    moe_out: Vec<f32>,
    scores_buf: Vec<f64>,
    moe: MoeScratch,
    xn_rot: Vec<f32>,
    logits: Vec<f32>,
}

/// Multi-core `.mxqpack` runner for `Inkling-2-Mini` (`ArchFamily::Inkling2Loop`).
pub struct Inkling2LoopPackRunner {
    cfg: Inkling2LoopPackConfig,
    opts: PackLlmOptions,
    dev: Option<Arc<dyn AriesDevice>>,
    io: Option<SharedIoArena>,
    tokenizer: Option<SimpleTokenizer>,
    embed_tokens: HostTable,
    embed_norm: Vec<f32>,
    final_q: Vec<f32>,
    msg_q: Vec<f32>,
    hadamard_blk: usize,
    layers: Vec<InklingPhysicalLayer>,
    app_states: Vec<InklingAppState>,
    final_norm: Vec<f32>,
    lm_head: ShardedProj,
    scratch: InklingScratch,
    ddr_allocated_bytes: u64,
    load_ms: f64,
    pack_compiler: String,
}

impl Drop for Inkling2LoopPackRunner {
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

impl Inkling2LoopPackRunner {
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
        if arch.family != ArchFamily::Inkling2Loop {
            return Err(ExtRuntimeError::Validation(format!(
                "expected ArchFamily::Inkling2Loop in {}, got {:?}",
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

        let cfg = Inkling2LoopPackConfig::from_pack(&reader, arch, tokenizer.as_ref())?;
        let hadamard_blk = parse_hadamard_max_block(&reader)?;
        let (max_in, max_out) = cfg.arena_requirements(&reader)?;
        let h = cfg.hidden_size;
        let q_dim = cfg.q_dim;
        let kv_dim = cfg.kv_dim;
        let n_heads = cfg.num_attention_heads;
        let n_kv = cfg.num_key_value_heads;
        let d_rel = cfg.d_rel;
        let rel_ext = cfg.rel_extent;
        let taps = cfg.sconv_kernel_size;
        let rank = cfg.gate_rank;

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
        let embed_norm = tensor("embed_norm", h)?;
        let final_q = tensor("attn_res_output_query", h)?;
        let final_norm = tensor("final_norm", h)?;
        let core_len = cfg.core_end.saturating_sub(cfg.core_start);
        let msg_q = if core_len > 0 && cfg.num_passes > 1 {
            tensor(
                "middle_cycle_msg_q",
                checked_dimension(
                    core_len.checked_mul(4).and_then(|n| n.checked_mul(h)),
                    "middle_cycle_msg_q",
                )?,
            )?
        } else if reader.manifest().find_entry("middle_cycle_msg_q").is_some() {
            read_host_f32(&reader, "middle_cycle_msg_q")?
        } else {
            Vec::new()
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
        let io = if let Some(d) = &dev {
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
        for l in 0..cfg.num_hidden_layers {
            let is_glob = cfg.is_global(l);
            let prefix = format!("layer_{l:02}");
            let name = |suffix: &str| format!("{prefix}_{suffix}");

            let attn_q = if l > 0 {
                let nq = if is_glob { 3 } else { 1 };
                Some(tensor(&name("attn_res_attn_q"), nq * h)?)
            } else {
                None
            };
            let mlp_q = tensor(&name("attn_res_mlp_q"), h)?;

            let controllers = if cfg.is_in_loop(l) {
                let mut arr: Vec<LoopController> = Vec::with_capacity(4);
                for cname in CTRL_NAMES {
                    arr.push(LoopController {
                        down: tensor(&name(&format!("ctrl_{cname}_down")), rank * 2 * h)?,
                        forget: tensor(&name(&format!("ctrl_{cname}_forget")), h * rank)?,
                        gain: tensor(&name(&format!("ctrl_{cname}_gain")), h * rank)?,
                    });
                }
                let [c0, c1, c2, c3] = arr.try_into().ok().expect("4 controllers");
                Some([c0, c1, c2, c3])
            } else {
                None
            };

            let pre_attn_norm = if is_glob {
                PreAttnNorm::Global([
                    tensor(&name("q_input_norm"), h)?,
                    tensor(&name("k_input_norm"), h)?,
                    tensor(&name("v_input_norm"), h)?,
                ])
            } else {
                PreAttnNorm::Local(tensor(&name("attn_norm"), h)?)
            };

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

            let q_l2_clip_scale = tensor(&name("q_l2_clip_scale"), q_dim)?;
            let rel_l2_clip_scale = tensor(&name("rel_l2_clip_scale"), n_heads * d_rel)?;
            let wr_du = tensor(&name("wr_du"), n_heads * d_rel * h)?;
            let rel_logits_proj = tensor(&name("rel_logits_proj"), d_rel * rel_ext)?;
            let attn_sink_proj = tensor(&name("attn_sink_proj"), n_heads * h)?;
            let gate_attn = tensor(&name("gate_attn"), q_dim * h)?;

            let kv_conv = if is_glob {
                KvConvWeights::Dynamic {
                    k_static: tensor(&name("k_sconv_static"), taps * kv_dim)?,
                    k_proj: tensor(&name("k_sconv_proj"), n_kv * taps * h)?,
                    v_static: tensor(&name("v_sconv_static"), taps * kv_dim)?,
                    v_proj: tensor(&name("v_sconv_proj"), n_kv * taps * h)?,
                }
            } else {
                let k_raw = tensor(&name("k_sconv"), kv_dim * taps)?;
                let v_raw = tensor(&name("v_sconv"), kv_dim * taps)?;
                KvConvWeights::Static {
                    k_folded: fold_conv4_weights(&k_raw, kv_dim, taps),
                    v_folded: fold_conv4_weights(&v_raw, kv_dim, taps),
                }
            };

            let o_proj = load_proj(&mut alloc, &name("o_proj"), q_dim, h)?;
            let ac_raw = tensor(&name("attn_sconv"), h * taps)?;
            let attn_sconv_folded = fold_conv4_weights(&ac_raw, h, taps);
            let mlp_norm = tensor(&name("mlp_norm"), h)?;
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
            let mc_raw = tensor(&name("mlp_sconv"), h * taps)?;
            let mlp_sconv_folded = fold_conv4_weights(&mc_raw, h, taps);

            layers.push(InklingPhysicalLayer {
                is_global: is_glob,
                attn_q,
                mlp_q,
                controllers,
                pre_attn_norm,
                qkv,
                q_l2_clip_scale,
                rel_l2_clip_scale,
                wr_du,
                rel_logits_proj,
                attn_sink_proj,
                gate_attn,
                kv_conv,
                o_proj,
                attn_sconv_folded,
                mlp_norm,
                moe: Box::new(moe),
                mlp_sconv_folded,
            });
        }

        let lm_head = load_proj(&mut alloc, "lm_head", h, cfg.unpadded_vocab_size)?;

        // Allocate one independent mutable state per logical layer application (e.g. 48 on 24L).
        let schedule = cfg.logical_layer_schedule();
        let mut app_states = Vec::with_capacity(schedule.len());
        for &(phys_l, _pass) in &schedule {
            app_states.push(InklingAppState::new(
                cfg.is_global(phys_l),
                opts.max_seq_len,
                cfg.sliding_window_size,
                h,
                kv_dim,
                taps,
            )?);
        }

        let scratch = InklingScratch {
            embed_row: zeroed_f32(h, "Inkling2Loop embed_row")?,
            hq_raw: zeroed_f32(h, "Inkling2Loop hq_raw")?,
            hk_raw: zeroed_f32(h, "Inkling2Loop hk_raw")?,
            hv_raw: zeroed_f32(h, "Inkling2Loop hv_raw")?,
            hq_rot: zeroed_f32(h, "Inkling2Loop hq_rot")?,
            hk_rot: zeroed_f32(h, "Inkling2Loop hk_rot")?,
            hv_rot: zeroed_f32(h, "Inkling2Loop hv_rot")?,
            qkv_buf: zeroed_f32(cfg.qkv_proj_dim, "Inkling2Loop qkv_buf")?,
            attn_buf: zeroed_f32(q_dim, "Inkling2Loop attn_buf")?,
            o_buf: zeroed_f32(h, "Inkling2Loop o_buf")?,
            mlp_in_raw: zeroed_f32(h, "Inkling2Loop mlp_in_raw")?,
            mlp_in_rot: zeroed_f32(h, "Inkling2Loop mlp_in_rot")?,
            moe_out: zeroed_f32(h, "Inkling2Loop moe_out")?,
            scores_buf: Vec::with_capacity(opts.max_seq_len.max(cfg.sliding_window_size) + 1),
            moe: MoeScratch::new(h, cfg.intermediate_size, 0, cfg.num_experts_per_tok),
            xn_rot: zeroed_f32(h, "Inkling2Loop xn_rot")?,
            logits: zeroed_f32(cfg.unpadded_vocab_size, "Inkling2Loop logits")?,
        };

        let pack_compiler = extract_pack_compiler_info(&reader, lm_head.first_header());
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        if let Some(io) = &io {
            io.write_dispatch_trace_header(pack_path);
        }
        if opts.verbose {
            let (rt_ver, rt_sha) = runtime_build_info();
            eprintln!(
                "  [pack-llm] loaded {} (Inkling2Loop, phys={}L, logical={} passes, runtime=aries-ext {rt_ver}@{rt_sha}, compiler={pack_compiler}, ddr={:.2} MiB, load={load_ms:.1} ms)",
                cfg.model_name,
                cfg.num_hidden_layers,
                app_states.len(),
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
            embed_norm,
            final_q,
            msg_q,
            hadamard_blk,
            layers,
            app_states,
            final_norm,
            lm_head,
            scratch,
            ddr_allocated_bytes: alloc.total_allocated,
            load_ms,
            pack_compiler,
        })
    }

    pub fn config(&self) -> &Inkling2LoopPackConfig {
        &self.cfg
    }

    pub fn arch_family(&self) -> ArchFamily {
        ArchFamily::Inkling2Loop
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

    /// Clear all per-application KV caches and short-conv states across all logical passes.
    pub fn reset(&mut self) {
        for st in &mut self.app_states {
            st.reset();
        }
    }

    fn dispatch_totals(&self) -> crate::pack_llm::DispatchTotals {
        self.io
            .as_ref()
            .map(|io| io.counters().totals())
            .unwrap_or_default()
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer_app<const TRACE: bool>(
        &mut self,
        phys_l: usize,
        app_idx: usize,
        pos: usize,
        msgs: Option<&[Vec<f32>; 4]>,
        x: &mut [f32],
        blocks: &mut Vec<Vec<f32>>,
        npu_ns: &mut u64,
    ) -> Result<()> {
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let hblk = self.hadamard_blk;
        let q_dim = self.cfg.q_dim;
        let kv_dim = self.cfg.kv_dim;
        let n_heads = self.cfg.num_attention_heads;
        let n_kv = self.cfg.num_key_value_heads;
        let head_dim = self.cfg.head_dim;
        let d_rel = self.cfg.d_rel;
        let rel_ext = self.cfg.rel_extent;
        let taps = self.cfg.sconv_kernel_size;

        let layer = &self.layers[phys_l];
        let is_glob = layer.is_global;
        let sc = &mut self.scratch;

        let mut ins: [Vec<f32>; 3] = match &layer.attn_q {
            None => [x.to_vec(), x.to_vec(), x.to_vec()],
            Some(aq) => {
                if is_glob {
                    let mut r = attn_res_f32(aq, 3, h, blocks, x, eps);
                    let v_in = r.remove(2);
                    let k_in = r.remove(1);
                    let q_in = r.remove(0);
                    [q_in, k_in, v_in]
                } else {
                    let r0 = attn_res_f32(aq, 1, h, blocks, x, eps).remove(0);
                    [r0.clone(), r0.clone(), r0]
                }
            }
        };

        if let (Some(m), Some(ctrls)) = (msgs, &layer.controllers) {
            for (slot, (msg, ctrl)) in ins.iter_mut().zip(m.iter().zip(ctrls.iter())) {
                *slot = loop_gate_f32(slot, msg, ctrl, self.cfg.gate_rank, eps);
            }
        }

        match &layer.pre_attn_norm {
            PreAttnNorm::Local(an) => {
                rms_norm_into(&ins[0], an, eps, &mut sc.hq_raw);
                rms_norm_into(&ins[1], an, eps, &mut sc.hk_raw);
                rms_norm_into(&ins[2], an, eps, &mut sc.hv_raw);
            }
            PreAttnNorm::Global([qn, kn, vn]) => {
                rms_norm_into(&ins[0], qn, eps, &mut sc.hq_raw);
                rms_norm_into(&ins[1], kn, eps, &mut sc.hk_raw);
                rms_norm_into(&ins[2], vn, eps, &mut sc.hv_raw);
            }
        }

        sc.hq_rot.copy_from_slice(&sc.hq_raw);
        sc.hk_rot.copy_from_slice(&sc.hk_raw);
        sc.hv_rot.copy_from_slice(&sc.hv_raw);
        if hblk > 1 {
            fwht_blocks_inplace(&mut sc.hq_rot, hblk);
            fwht_blocks_inplace(&mut sc.hk_rot, hblk);
            fwht_blocks_inplace(&mut sc.hv_rot, hblk);
        }

        match &layer.qkv {
            QkvProj::Fused(qkv) => {
                run_sharded_proj::<TRACE>(
                    qkv,
                    &sc.hq_rot,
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
                    &sc.hq_rot,
                    &self.opts.backend,
                    self.dev.as_ref(),
                    self.io.as_mut(),
                    self.opts.timeout_ms,
                    &mut sc.qkv_buf[..q_dim],
                    npu_ns,
                )?;
                run_sharded_proj::<TRACE>(
                    k,
                    &sc.hk_rot,
                    &self.opts.backend,
                    self.dev.as_ref(),
                    self.io.as_mut(),
                    self.opts.timeout_ms,
                    &mut sc.qkv_buf[q_dim..q_dim + kv_dim],
                    npu_ns,
                )?;
                run_sharded_proj::<TRACE>(
                    v,
                    &sc.hv_rot,
                    &self.opts.backend,
                    self.dev.as_ref(),
                    self.io.as_mut(),
                    self.opts.timeout_ms,
                    &mut sc.qkv_buf[q_dim + kv_dim..self.cfg.qkv_proj_dim],
                    npu_ns,
                )?;
            }
        }

        let tau = if is_glob {
            let ratio = ((pos + 1) as f32 / (self.cfg.log_scaling_n_floor.max(1) as f32)).max(1.0);
            1.0 + self.cfg.log_scaling_alpha * portable_ln_f32(ratio)
        } else {
            1.0
        };

        let q_raw = &sc.qkv_buf[..q_dim];
        let k_raw = &sc.qkv_buf[q_dim..q_dim + kv_dim];
        let v_raw = &sc.qkv_buf[q_dim + kv_dim..self.cfg.qkv_proj_dim];

        let mut q_vec: Vec<f32> = q_raw
            .iter()
            .zip(layer.q_l2_clip_scale.iter())
            .map(|(&a, &s)| a * s)
            .collect();
        l2clip_heads_inplace(&mut q_vec, head_dim, self.cfg.qk_l2_clip_threshold);
        if tau != 1.0 {
            for v in &mut q_vec {
                *v *= tau;
            }
        }

        let st = &mut self.app_states[app_idx];
        let (mut k_vec, mut v_vec) = match &layer.kv_conv {
            KvConvWeights::Static { k_folded, v_folded } => (
                step_conv4(k_folded, &mut st.k_conv, k_raw, kv_dim, taps),
                step_conv4(v_folded, &mut st.v_conv, v_raw, kv_dim, taps),
            ),
            KvConvWeights::Dynamic {
                k_static,
                k_proj,
                v_static,
                v_proj,
            } => (
                step_dyn_conv4(
                    k_static,
                    k_proj,
                    &mut st.k_conv,
                    k_raw,
                    &sc.hk_raw,
                    kv_dim,
                    n_kv,
                    head_dim,
                    taps,
                ),
                step_dyn_conv4(
                    v_static,
                    v_proj,
                    &mut st.v_conv,
                    v_raw,
                    &sc.hv_raw,
                    kv_dim,
                    n_kv,
                    head_dim,
                    taps,
                ),
            ),
        };
        l2clip_heads_inplace(&mut k_vec, head_dim, self.cfg.qk_l2_clip_threshold);
        if self.cfg.use_value_norm_no_gamma {
            rms_heads_no_gamma_inplace(&mut v_vec, head_dim, eps);
        }

        let mut rs: Vec<f32> = matvec_f32(&sc.hq_raw, &layer.wr_du, n_heads * d_rel, h)
            .iter()
            .zip(layer.rel_l2_clip_scale.iter())
            .map(|(&a, &s)| a * s)
            .collect();
        l2clip_heads_inplace(&mut rs, d_rel, self.cfg.rel_l2_clip_threshold);
        if tau != 1.0 {
            for rv in &mut rs {
                *rv *= tau;
            }
        }
        let mut rel = vec![0.0f32; n_heads * rel_ext];
        for hi in 0..n_heads {
            let rsh = &rs[hi * d_rel..(hi + 1) * d_rel];
            let dst = &mut rel[hi * rel_ext..(hi + 1) * rel_ext];
            for (di, &rv) in rsh.iter().enumerate() {
                let row = &layer.rel_logits_proj[di * rel_ext..(di + 1) * rel_ext];
                for (d, &pv) in dst.iter_mut().zip(row.iter()) {
                    *d += rv * pv;
                }
            }
        }
        let sink = matvec_f32(&sc.hq_raw, &layer.attn_sink_proj, n_heads, h);

        st.attn.step_into(
            &q_vec,
            &k_vec,
            &v_vec,
            &rel,
            &sink,
            pos,
            n_heads,
            n_kv,
            head_dim,
            rel_ext,
            &mut sc.scores_buf,
            &mut sc.attn_buf[..q_dim],
        );

        let gate_logits = matvec_f32(&sc.hq_raw, &layer.gate_attn, q_dim, h);
        for (a, &g) in sc.attn_buf[..q_dim].iter_mut().zip(gate_logits.iter()) {
            *a *= sigmoid_f32(g);
        }
        apply_prep_inplace(&mut sc.attn_buf[..q_dim], hblk, None);
        run_sharded_proj::<TRACE>(
            &layer.o_proj,
            &sc.attn_buf[..q_dim],
            &self.opts.backend,
            self.dev.as_ref(),
            self.io.as_mut(),
            self.opts.timeout_ms,
            &mut sc.o_buf[..h],
            npu_ns,
        )?;

        let c_out = step_conv4(&layer.attn_sconv_folded, &mut st.attn_conv, &sc.o_buf, h, taps);
        let boundary = phys_l.is_multiple_of(self.cfg.n_layers_per_attn_res_block);
        if boundary {
            blocks.push(rms_no_gamma_f32(x, eps));
        }
        let res: Vec<f32> = if boundary {
            c_out
        } else {
            x.iter().zip(c_out.iter()).map(|(&a, &b)| a + b).collect()
        };

        let mut mi_in = attn_res_f32(&layer.mlp_q, 1, h, blocks, &res, eps).remove(0);
        if let (Some(m), Some(ctrls)) = (msgs, &layer.controllers) {
            mi_in = loop_gate_f32(&mi_in, &m[3], &ctrls[3], self.cfg.gate_rank, eps);
        }

        rms_norm_into(&mi_in, &layer.mlp_norm, eps, &mut sc.mlp_in_raw);
        sc.mlp_in_rot.copy_from_slice(&sc.mlp_in_raw);
        if hblk > 1 {
            fwht_blocks_inplace(&mut sc.mlp_in_rot, hblk);
        }
        layer.moe.forward_token::<TRACE>(
            &sc.mlp_in_raw,
            &sc.mlp_in_rot,
            hblk,
            &self.opts.backend,
            self.dev.as_ref(),
            self.io.as_mut(),
            self.opts.timeout_ms,
            &mut sc.moe,
            &mut sc.moe_out[..h],
            npu_ns,
        )?;

        let mc_out = step_conv4(&layer.mlp_sconv_folded, &mut st.mlp_conv, &sc.moe_out, h, taps);
        for (dst, (&rv, &mv)) in x.iter_mut().zip(res.iter().zip(mc_out.iter())) {
            *dst = rv + mv;
        }
        Ok(())
    }

    fn forward_to_final_xn<const TRACE: bool>(
        &mut self,
        token_id: usize,
        pos: usize,
        npu_ns: &mut u64,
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
        let n_layers = self.cfg.num_hidden_layers;
        let lo = self.cfg.core_start.min(n_layers);
        let hi = self.cfg.core_end.min(n_layers);

        self.embed_tokens
            .decode_row_scaled(token_id, 1.0, &mut self.scratch.embed_row);
        let mut x = vec![0.0f32; h];
        rms_norm_into(&self.scratch.embed_row, &self.embed_norm, eps, &mut x);
        let mut blocks: Vec<Vec<f32>> = Vec::new();

        let mut app_idx = 0usize;
        if lo < hi {
            for l in 0..lo {
                self.run_layer_app::<TRACE>(l, app_idx, pos, None, &mut x, &mut blocks, npu_ns)?;
                app_idx += 1;
            }
            let pre_x = x.clone();
            let pre_b = blocks.clone();
            let core_len = hi - lo;
            let mut prev: Option<(Vec<f32>, Vec<f32>)> = None;
            for p in 0..self.cfg.num_passes.max(1) {
                x.clone_from(&pre_x);
                blocks.clone_from(&pre_b);
                let msgs_opt = if p > 0 {
                    let (pb, px) = prev.as_ref().expect("previous pass state");
                    Some(compute_cross_pass_msgs(
                        &self.msg_q,
                        core_len,
                        h,
                        pb,
                        px,
                        eps,
                    ))
                } else {
                    None
                };
                for (slot, l) in (lo..hi).enumerate() {
                    let m = msgs_opt.as_ref().map(|v| &v[slot]);
                    self.run_layer_app::<TRACE>(l, app_idx, pos, m, &mut x, &mut blocks, npu_ns)?;
                    app_idx += 1;
                }
                let mid_b = blocks
                    .get(pre_b.len() + 1)
                    .or_else(|| blocks.last())
                    .cloned()
                    .unwrap_or_else(|| rms_no_gamma_f32(&pre_x, eps));
                prev = Some((mid_b, x.clone()));
            }
            for l in hi..n_layers {
                self.run_layer_app::<TRACE>(l, app_idx, pos, None, &mut x, &mut blocks, npu_ns)?;
                app_idx += 1;
            }
        } else {
            for l in 0..n_layers {
                self.run_layer_app::<TRACE>(l, app_idx, pos, None, &mut x, &mut blocks, npu_ns)?;
                app_idx += 1;
            }
        }

        let x_ar = attn_res_f32(&self.final_q, 1, h, &blocks, &x, eps).remove(0);
        rms_norm_into(&x_ar, &self.final_norm, eps, &mut self.scratch.xn_rot);
        if hblk > 1 {
            fwht_blocks_inplace(&mut self.scratch.xn_rot, hblk);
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
        )?;
        let cap = self.cfg.final_logit_softcapping;
        if cap > 0.0 {
            for v in &mut self.scratch.logits {
                *v = softcap_f32(*v, cap);
            }
        }
        Ok(())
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
        self.forward_to_final_xn::<TRACE>(token_id, pos, npu_ns)?;
        if !compute_logits {
            return Ok(None);
        }
        self.compute_logits::<TRACE>(npu_ns)?;
        Ok(Some(self.scratch.logits.clone()))
    }

    /// Reset all per-application states and prefill `token_ids` sequentially, optionally returning
    /// the final token's softcapped logits.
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
            self.forward_to_final_xn::<TRACE>(tid as usize, pos, npu_ns)?;
        }
        if !compute_last_logits {
            return Ok(None);
        }
        self.compute_logits::<TRACE>(npu_ns)?;
        Ok(Some(self.scratch.logits.clone()))
    }

    /// Evaluate one softcapped logit row per prompt token in sequence order.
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
        let mut logits = prompt_logits_buffer(
            prompt_ids.len(),
            self.cfg.unpadded_vocab_size,
            self.opts.max_seq_len,
        )?;
        self.reset();
        if TRACE && let Some(io) = &mut self.io {
            io.set_dispatch_context(DispatchPhase::Eval, 0);
        }
        let mut npu_ns = 0u64;
        for (pos, &tid) in prompt_ids.iter().enumerate() {
            if TRACE && let Some(io) = &mut self.io {
                io.set_dispatch_token(pos);
            }
            self.forward_to_final_xn::<TRACE>(tid as usize, pos, &mut npu_ns)?;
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
            self.forward_to_final_xn::<TRACE>(tid as usize, pos, &mut npu_ns)?;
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
            self.forward_to_final_xn::<TRACE>(tid as usize, pos, &mut prefill_npu_ns)?;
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
            self.forward_to_final_xn::<TRACE>(next_tok as usize, pos, &mut decode_npu_ns)?;
            // `softcap(x, c)` with `c > 0` is strictly increasing, so argmax is invariant.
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

        let generated_text = if let Some(tok) = &self.tokenizer {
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
            arch_family: format!("{:?}", ArchFamily::Inkling2Loop),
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
            // Shift = 14 prevents small dot products from underflowing to zero.
            prm[base + 496] = 14;
        }
        (weg, prm)
    }

    fn det_vec(len: usize, seed: usize, bias: f32, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let raw = (((i.wrapping_mul(29).wrapping_add(seed * 17)) % 89) as f32) - 44.0;
                bias + raw * scale
            })
            .collect()
    }

    #[test]
    fn inkling2_loop_pack_runs_cpu_sim_and_mock_looped_passes_attn_res_and_moe() {
        let h = 64usize;
        let mi = 64usize;
        let n_heads = 2usize;
        let n_kv = 1usize;
        let hd = 32usize;
        let q_dim = n_heads * hd;
        let kv_dim = n_kv * hd;
        let d_rel = 8usize;
        let rel_ext = 8usize;
        let window = 8usize;
        let taps = 4usize;
        let rank = 8usize;
        let vocab = 64usize;
        let n_layers = 4usize;
        let core_start = 1usize;
        let core_end = 3usize;
        let num_passes = 2usize;
        let n_experts = 4usize;
        let local_ids = [0usize, 2usize];

        let embed = det_vec(vocab * h, 1, 0.0, 0.02);
        let ones_h = vec![1.0f32; h];
        let final_q = det_vec(h, 2, 0.0, 0.01);
        let msg_q = det_vec((core_end - core_start) * 4 * h, 3, 0.0, 0.01);

        let mk_mxq = |ic: usize, oc: usize, seed: u8| {
            let (w, p) = make_weg_prm(ic, oc, seed);
            build_synthetic_i8_mxq(ic, oc, &w, &p, &[1.0 / 64.0])
        };

        let mut entries = vec![
            SynthEntry::tensor("embed_tokens", vec![vocab as u64, h as u64], &embed),
            SynthEntry::tensor("embed_norm", vec![h as u64], &ones_h),
            SynthEntry::tensor("attn_res_output_query", vec![h as u64], &final_q),
            SynthEntry::tensor(
                "middle_cycle_msg_q",
                vec![(core_end - core_start) as u64, 4, h as u64],
                &msg_q,
            ),
        ];

        for l in 0..n_layers {
            let is_glob = !local_ids.contains(&l);
            let is_loop = (core_start..core_end).contains(&l);
            let seed_base = (l * 17 + 5) as u8;

            if l > 0 {
                let nq = if is_glob { 3 } else { 1 };
                let shape = if is_glob {
                    vec![3, h as u64]
                } else {
                    vec![h as u64]
                };
                entries.push(SynthEntry::tensor(
                    format!("layer_{l:02}_attn_res_attn_q"),
                    shape,
                    &det_vec(nq * h, 10 + l, 0.0, 0.01),
                ));
            }
            entries.push(SynthEntry::tensor(
                format!("layer_{l:02}_attn_res_mlp_q"),
                vec![h as u64],
                &det_vec(h, 20 + l, 0.0, 0.01),
            ));

            if is_loop {
                for (ci, cname) in CTRL_NAMES.iter().enumerate() {
                    entries.push(SynthEntry::tensor(
                        format!("layer_{l:02}_ctrl_{cname}_down"),
                        vec![rank as u64, (2 * h) as u64],
                        &det_vec(rank * 2 * h, 30 + l * 4 + ci, 0.0, 0.01),
                    ));
                    entries.push(SynthEntry::tensor(
                        format!("layer_{l:02}_ctrl_{cname}_forget"),
                        vec![h as u64, rank as u64],
                        &det_vec(h * rank, 40 + l * 4 + ci, 0.0, 0.01),
                    ));
                    entries.push(SynthEntry::tensor(
                        format!("layer_{l:02}_ctrl_{cname}_gain"),
                        vec![h as u64, rank as u64],
                        &det_vec(h * rank, 50 + l * 4 + ci, 0.0, 0.01),
                    ));
                }
            }

            if is_glob {
                for ch in ["q", "k", "v"] {
                    entries.push(SynthEntry::tensor(
                        format!("layer_{l:02}_{ch}_input_norm"),
                        vec![h as u64],
                        &ones_h,
                    ));
                }
                for (ci, ch) in ["k", "v"].iter().enumerate() {
                    entries.push(SynthEntry::tensor(
                        format!("layer_{l:02}_{ch}_sconv_static"),
                        vec![taps as u64, kv_dim as u64],
                        &det_vec(taps * kv_dim, 60 + l * 2 + ci, 0.0, 0.01),
                    ));
                    entries.push(SynthEntry::tensor(
                        format!("layer_{l:02}_{ch}_sconv_proj"),
                        vec![(n_kv * taps) as u64, h as u64],
                        &det_vec(n_kv * taps * h, 70 + l * 2 + ci, 0.0, 0.01),
                    ));
                }
            } else {
                entries.push(SynthEntry::tensor(
                    format!("layer_{l:02}_attn_norm"),
                    vec![h as u64],
                    &ones_h,
                ));
                for (ci, ch) in ["k", "v"].iter().enumerate() {
                    entries.push(SynthEntry::tensor(
                        format!("layer_{l:02}_{ch}_sconv"),
                        vec![kv_dim as u64, taps as u64],
                        &det_vec(kv_dim * taps, 80 + l * 2 + ci, 0.0, 0.01),
                    ));
                }
            }

            if !is_glob && !is_loop {
                entries.push(SynthEntry::mxq(
                    format!("layer_{l:02}_qkv_proj.mxq"),
                    mk_mxq(h, q_dim + 2 * kv_dim, seed_base),
                ));
            } else {
                entries.push(SynthEntry::mxq(
                    format!("layer_{l:02}_q_proj.mxq"),
                    mk_mxq(h, q_dim, seed_base),
                ));
                entries.push(SynthEntry::mxq(
                    format!("layer_{l:02}_k_proj.mxq"),
                    mk_mxq(h, kv_dim, seed_base.wrapping_add(1)),
                ));
                entries.push(SynthEntry::mxq(
                    format!("layer_{l:02}_v_proj.mxq"),
                    mk_mxq(h, kv_dim, seed_base.wrapping_add(2)),
                ));
            }

            entries.push(SynthEntry::tensor(
                format!("layer_{l:02}_q_l2_clip_scale"),
                vec![n_heads as u64, hd as u64],
                &vec![1.0f32; q_dim],
            ));
            entries.push(SynthEntry::tensor(
                format!("layer_{l:02}_rel_l2_clip_scale"),
                vec![n_heads as u64, d_rel as u64],
                &vec![1.0f32; n_heads * d_rel],
            ));
            entries.push(SynthEntry::tensor(
                format!("layer_{l:02}_wr_du"),
                vec![(n_heads * d_rel) as u64, h as u64],
                &det_vec(n_heads * d_rel * h, 90 + l, 0.0, 0.01),
            ));
            entries.push(SynthEntry::tensor(
                format!("layer_{l:02}_rel_logits_proj"),
                vec![d_rel as u64, rel_ext as u64],
                &det_vec(d_rel * rel_ext, 100 + l, 0.0, 0.01),
            ));
            entries.push(SynthEntry::tensor(
                format!("layer_{l:02}_attn_sink_proj"),
                vec![n_heads as u64, h as u64],
                &det_vec(n_heads * h, 110 + l, 0.0, 0.01),
            ));
            entries.push(SynthEntry::tensor(
                format!("layer_{l:02}_gate_attn"),
                vec![q_dim as u64, h as u64],
                &det_vec(q_dim * h, 120 + l, 0.0, 0.01),
            ));
            entries.push(SynthEntry::mxq(
                format!("layer_{l:02}_o_proj.mxq"),
                mk_mxq(q_dim, h, seed_base.wrapping_add(3)),
            ));
            entries.push(SynthEntry::tensor(
                format!("layer_{l:02}_attn_sconv"),
                vec![h as u64, taps as u64],
                &det_vec(h * taps, 130 + l, 0.0, 0.01),
            ));
            entries.push(SynthEntry::tensor(
                format!("layer_{l:02}_mlp_norm"),
                vec![h as u64],
                &ones_h,
            ));
            entries.push(SynthEntry::tensor(
                format!("layer_{l:02}_mlp_sconv"),
                vec![h as u64, taps as u64],
                &det_vec(h * taps, 140 + l, 0.0, 0.01),
            ));
            entries.push(SynthEntry::tensor(
                format!("layer_{l:02}_moe_router_w"),
                vec![n_experts as u64, h as u64],
                &det_vec(n_experts * h, 150 + l, 0.0, 0.02),
            ));
            entries.push(SynthEntry::tensor(
                format!("layer_{l:02}_moe_router_bias"),
                vec![n_experts as u64],
                &det_vec(n_experts, 160 + l, 0.0, 0.01),
            ));

            // 4-expert contiguous slabs with SwiGluSoftcap activation.
            let mut up_weg = Vec::new();
            let mut up_prm = Vec::new();
            let mut dn_weg = Vec::new();
            let mut dn_prm = Vec::new();
            for e in 0..n_experts {
                let (uw, up) = make_weg_prm(h, 2 * mi, seed_base.wrapping_add(20 + e as u8));
                up_weg.extend_from_slice(&uw);
                up_prm.extend_from_slice(&up);
                let (dw, dp) = make_weg_prm(mi, h, seed_base.wrapping_add(40 + e as u8));
                dn_weg.extend_from_slice(&dw);
                dn_prm.extend_from_slice(&dp);
            }
            let (up_w0, up_p0) = make_weg_prm(h, 2 * mi, seed_base.wrapping_add(20));
            let (dn_w0, dn_p0) = make_weg_prm(mi, h, seed_base.wrapping_add(40));
            let up_tmpl = build_synthetic_i8_mxq(h, 2 * mi, &up_w0, &up_p0, &[1.0 / 64.0]);
            let dn_tmpl = build_synthetic_i8_mxq(mi, h, &dn_w0, &dn_p0, &[1.0 / 64.0]);

            let moe_meta = MoeLayerMeta {
                version: 1,
                num_experts: n_experts,
                top_k: 2,
                moe_intermediate_size: mi,
                shared_intermediate_size: 0,
                routed_scaling_factor: 8.0,
                norm_topk_prob: true,
                scoring: RouterScoring::SigmoidWithBiasTopK,
                activation: MoeActivation::SwiGluSoftcap {
                    gate_softcap: 4.0,
                    up_softcap: 25.0,
                },
                up_bank: MoeBankMeta {
                    k: h,
                    n: 2 * mi,
                    groups: vec![MoeGroupMeta {
                        bits: 8,
                        template_mxq: format!("layer_{l:02}_moe_gate_up_g0_tmpl.mxq"),
                        expert_ids: vec![0, 1, 2, 3],
                        weg_entries: [
                            Some(format!("layer_{l:02}_moe_gate_up_g0_weg_b0")),
                            None,
                            None,
                            None,
                        ],
                        weg_per_expert_bytes: [up_w0.len(), 0, 0, 0],
                        prm_entry: format!("layer_{l:02}_moe_gate_up_g0_prm"),
                        prm_per_expert_bytes: up_p0.len(),
                        out_scales_entry: format!("layer_{l:02}_moe_gate_up_g0_out_scales"),
                        out_scales_per_expert: 1,
                        max_w_l2_entry: format!("layer_{l:02}_moe_gate_up_g0_max_w_l2"),
                    }],
                },
                down_bank: MoeBankMeta {
                    k: mi,
                    n: h,
                    groups: vec![MoeGroupMeta {
                        bits: 8,
                        template_mxq: format!("layer_{l:02}_moe_down_g0_tmpl.mxq"),
                        expert_ids: vec![0, 1, 2, 3],
                        weg_entries: [
                            Some(format!("layer_{l:02}_moe_down_g0_weg_b0")),
                            None,
                            None,
                            None,
                        ],
                        weg_per_expert_bytes: [dn_w0.len(), 0, 0, 0],
                        prm_entry: format!("layer_{l:02}_moe_down_g0_prm"),
                        prm_per_expert_bytes: dn_p0.len(),
                        out_scales_entry: format!("layer_{l:02}_moe_down_g0_out_scales"),
                        out_scales_per_expert: 1,
                        max_w_l2_entry: format!("layer_{l:02}_moe_down_g0_max_w_l2"),
                    }],
                },
            };

            entries.push(SynthEntry::config_json(
                format!("layer_{l:02}_moe_meta.json"),
                &serde_json::to_value(&moe_meta).unwrap(),
            ));
            entries.push(SynthEntry::mxq(
                format!("layer_{l:02}_moe_gate_up_g0_tmpl.mxq"),
                up_tmpl,
            ));
            entries.push(SynthEntry::raw_bytes(
                format!("layer_{l:02}_moe_gate_up_g0_weg_b0"),
                up_weg,
            ));
            entries.push(SynthEntry::raw_bytes(
                format!("layer_{l:02}_moe_gate_up_g0_prm"),
                up_prm,
            ));
            entries.push(SynthEntry::tensor(
                format!("layer_{l:02}_moe_gate_up_g0_out_scales"),
                vec![n_experts as u64],
                &vec![1.0 / 64.0; n_experts],
            ));
            entries.push(SynthEntry::tensor(
                format!("layer_{l:02}_moe_gate_up_g0_max_w_l2"),
                vec![n_experts as u64],
                &vec![8.0; n_experts],
            ));
            entries.push(SynthEntry::mxq(
                format!("layer_{l:02}_moe_down_g0_tmpl.mxq"),
                dn_tmpl,
            ));
            entries.push(SynthEntry::raw_bytes(
                format!("layer_{l:02}_moe_down_g0_weg_b0"),
                dn_weg,
            ));
            entries.push(SynthEntry::raw_bytes(
                format!("layer_{l:02}_moe_down_g0_prm"),
                dn_prm,
            ));
            entries.push(SynthEntry::tensor(
                format!("layer_{l:02}_moe_down_g0_out_scales"),
                vec![n_experts as u64],
                &vec![1.0 / 64.0; n_experts],
            ));
            entries.push(SynthEntry::tensor(
                format!("layer_{l:02}_moe_down_g0_max_w_l2"),
                vec![n_experts as u64],
                &vec![8.0; n_experts],
            ));
        }

        entries.push(SynthEntry::tensor("final_norm", vec![h as u64], &ones_h));
        entries.push(SynthEntry::mxq("lm_head.mxq", mk_mxq(h, vocab, 99)));

        let cfg = json!({
            "architectures": ["Inkling2LoopForConditionalGeneration"],
            "model_type": "inkling2_loop",
            "eos_token_id": 1,
            "text_config": {
                "model_type": "inkling2_loop_text",
                "hidden_size": h,
                "num_hidden_layers": n_layers,
                "vocab_size": vocab,
                "unpadded_vocab_size": vocab,
                "rms_norm_eps": 1e-6,
                "final_logit_softcapping": 30.0,
                "num_attention_heads": n_heads,
                "num_key_value_heads": n_kv,
                "head_dim": hd,
                "d_rel": d_rel,
                "rel_extent": rel_ext,
                "sliding_window_size": window,
                "sconv_kernel_size": taps,
                "local_layer_ids": local_ids,
                "qk_l2_clip_threshold": 22.627416997969522,
                "rel_l2_clip_threshold": 8.0,
                "use_value_norm_no_gamma": true,
                "log_scaling_n_floor": 8192,
                "log_scaling_alpha": 0.1,
                "n_layers_per_attn_res_block": 2,
                "attn_res_normalize_values": true,
                "n_routed_experts": n_experts,
                "num_experts_per_tok": 2,
                "n_shared_experts": 0,
                "intermediate_size": mi,
                "mlp_gate_softcap": 4.0,
                "mlp_up_softcap": 25.0,
                "route_scale": 8.0,
                "use_gate_bias": true,
                "loop_config": {
                    "core_start": core_start,
                    "core_end": core_end,
                    "num_passes": num_passes,
                    "gate_rank": rank,
                    "is_varloop": false
                }
            }
        });

        let pack = write_synthetic_pack(ArchFamily::Inkling2Loop, cfg, 0, &entries);
        let prompt = [2u32, 7, 13, 21];

        // 1. Direct Inkling2LoopPackRunner on CpuSim: verify bit-exact equivalence between
        // eval_prompt, prefill_tokens, and manual step_token across 6 unrolled logical passes.
        let mut direct = Inkling2LoopPackRunner::load(
            &pack.0,
            PackLlmOptions {
                backend: PackBackend::CpuSim,
                max_seq_len: 16,
                ..PackLlmOptions::default()
            },
        )
        .unwrap();
        assert_eq!(direct.config().logical_layer_schedule().len(), 6);
        assert_eq!(direct.app_states.len(), 6);

        let eval_logits = direct.eval_prompt(&prompt).unwrap();
        assert_eq!(eval_logits.len(), prompt.len() * vocab);
        assert!(eval_logits.iter().all(|v| v.is_finite() && v.abs() <= 30.0));

        direct.reset();
        let mut step_logits = Vec::with_capacity(prompt.len() * vocab);
        let mut ns = 0u64;
        for (pos, &tid) in prompt.iter().enumerate() {
            let row = direct
                .step_token(tid as usize, pos, true, &mut ns)
                .unwrap()
                .unwrap();
            step_logits.extend_from_slice(&row);
        }
        assert_eq!(
            eval_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            step_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "eval_prompt must match step_token bit-for-bit"
        );

        let prefill_last = direct
            .prefill_tokens(&prompt, true, &mut ns)
            .unwrap()
            .unwrap();
        let eval_last = &eval_logits[(prompt.len() - 1) * vocab..];
        assert_eq!(
            prefill_last.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            eval_last.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "prefill_tokens must match eval_prompt last row bit-for-bit"
        );

        // Repeated identical tokens must yield distinct logits as KV + Conv4/DynConv4 evolve.
        let rep_logits = direct.eval_prompt(&[5u32, 5, 5]).unwrap();
        let r0 = &rep_logits[..vocab];
        let r1 = &rep_logits[vocab..2 * vocab];
        let r2 = &rep_logits[2 * vocab..3 * vocab];
        assert_ne!(r0, r1, "stateful Conv4/DynConv4/KV must evolve on step 1");
        assert_ne!(r1, r2, "stateful Conv4/DynConv4/KV must evolve on step 2");

        // 2. Unified PackLlmRunner on CpuSim.
        let mut unified_sim = PackLlmRunner::load(
            &pack.0,
            PackLlmOptions {
                backend: PackBackend::CpuSim,
                max_seq_len: 16,
                ..PackLlmOptions::default()
            },
        )
        .unwrap();
        assert_eq!(unified_sim.arch_family(), ArchFamily::Inkling2Loop);
        let gen_out = unified_sim.generate_ids(&prompt, 3, false).unwrap();
        assert_eq!(gen_out.generated_tokens, 3);

        // 3. Unified PackLlmRunner on MockDevice (verifies 4-bank DDR allocation & dispatch).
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
        assert_eq!(mock_runner.arch_family(), ArchFamily::Inkling2Loop);
        assert!(mock_runner.ddr_allocated_bytes() > 0);
        let (mock_last, _, _) = mock_runner.eval_last_logits(&prompt).unwrap();
        assert_eq!(mock_last.len(), vocab);
        assert!(mock_last.iter().all(|v| v.is_finite() && v.abs() <= 30.0));
        mock_runner.shutdown().unwrap();
    }
}
