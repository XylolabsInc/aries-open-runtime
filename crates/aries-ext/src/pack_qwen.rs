// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Unified `.mxqpack` (`MXQP` v1/v2) multi-core LLM runner for Mobilint ARIES (MLA100),
//! supporting `Qwen2_5` (QKV bias), `Qwen3` (per-head Q/K RMSNorm), `Qwen3_5` (hybrid Gated
//! DeltaNet `conv1d` + recurrent delta rule + gated full attention + partial RoPE), and `Llama3`
//! across `Device`, `Mock`, and `CpuSim` backends.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use aries_ioctl::{AriesDevice, CoreSelection, LockCoreMode, MockDevice};
use aries_rt::{AriesRuntime, SimpleTokenizer};

use crate::archive::{FEATURE_HADAMARD_BLOCK_V1, MxqPackArchive};
use crate::error::{ExtRuntimeError, Result};
use crate::pack_llm::{
    BankAllocator, FlatKvCache, HostTable, MlpGateUp, PackBackend, PackGenReport, PackLlmOptions,
    ShardedProj, SharedIoArena, apply_prep_inplace, extract_pack_compiler_info,
    fwht_blocks_inplace, load_sharded_proj, read_host_f32, read_host_f32_opt, read_host_table,
    rms_norm_heads_inplace, rms_norm_into, run_sharded_argmax, run_sharded_proj,
    runtime_build_info,
};
use crate::schema::{ArchFamily, XyloArch};

// ============================================================================
// Scalar Activations & Partial RoPE (Hugging Face Qwen2.5/Qwen3/Qwen3.5/Llama3)
// ============================================================================

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[inline]
fn add_bias_inplace(x: &mut [f32], bias: Option<&[f32]>) {
    if let Some(b) = bias {
        for (xi, &bi) in x.iter_mut().zip(b.iter()) {
            *xi += bi;
        }
    }
}

/// Standard Hugging Face partial/full RoPE table matching `Qwen3_5TextRotaryEmbedding` and
/// `LlamaRotaryEmbedding`: rotates `(head[i], head[i + rdim/2])` for `i in 0..rdim/2` using
/// `inv_freq = theta^(-2*i / rdim)` and leaves `head[rdim..head_dim]` unchanged.
struct PartialRopeTable {
    head_dim: usize,
    rot_half: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl PartialRopeTable {
    fn new(max_seq: usize, head_dim: usize, rotary_dim: usize, theta: f64) -> Self {
        let rdim = rotary_dim.min(head_dim) & !1;
        let rot_half = rdim / 2;
        let mut cos = vec![0.0f32; max_seq * rot_half];
        let mut sin = vec![0.0f32; max_seq * rot_half];
        for i in 0..rot_half {
            let inv_freq = theta.powf(-(2.0 * i as f64) / (rdim as f64));
            for pos in 0..max_seq {
                let angle = (pos as f64) * inv_freq;
                cos[pos * rot_half + i] = angle.cos() as f32;
                sin[pos * rot_half + i] = angle.sin() as f32;
            }
        }
        Self {
            head_dim,
            rot_half,
            cos,
            sin,
        }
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
        for head in x.chunks_exact_mut(hd) {
            for i in 0..half {
                let x1 = head[i];
                let x2 = head[i + half];
                head[i] = x1 * cs[i] - x2 * sn[i];
                head[i + half] = x2 * cs[i] + x1 * sn[i];
            }
        }
    }
}

// ============================================================================
// Configuration & Chat Formatting
// ============================================================================

#[derive(Debug, Clone)]
struct QwenLlamaPackConfig {
    model_name: String,
    arch_family: ArchFamily,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    rope_theta: f64,
    partial_rotary_factor: f64,
    rms_norm_eps: f32,
    attn_output_gate: bool,
    layer_types: Vec<String>,
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    linear_key_head_dim: usize,
    linear_value_head_dim: usize,
    linear_conv_kernel_dim: usize,
    bos_token_id: Option<u32>,
    eos_token_ids: Vec<u32>,
}

impl QwenLlamaPackConfig {
    fn from_pack(
        reader: &MxqPackArchive,
        arch: &XyloArch,
        tokenizer: Option<&SimpleTokenizer>,
    ) -> Result<Self> {
        let top: serde_json::Value = if reader.manifest().find_entry("config.json").is_some() {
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
            v.get(key)
                .and_then(serde_json::Value::as_u64)
                .map(|x| x as usize)
                .or_else(|| fallback.map(|x| x as usize))
                .ok_or_else(|| {
                    ExtRuntimeError::Validation(format!("missing required config field '{key}'"))
                })
        };

        let hidden_size = get_usize("hidden_size", arch.hidden_size)?;
        let intermediate_size = get_usize("intermediate_size", arch.intermediate_size)?;
        let num_hidden_layers = get_usize("num_hidden_layers", arch.num_hidden_layers)?;
        let num_attention_heads = get_usize("num_attention_heads", arch.num_attention_heads)?;
        let num_key_value_heads = v
            .get("num_key_value_heads")
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .or_else(|| arch.num_key_value_heads.map(|x| x as usize))
            .unwrap_or(num_attention_heads);
        let head_dim = v
            .get("head_dim")
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .or_else(|| arch.head_dim.map(|x| x as usize))
            .unwrap_or(hidden_size / num_attention_heads.max(1));
        let vocab_size = get_usize("vocab_size", arch.vocab_size)?;

        let rope_params = v.get("rope_parameters").filter(|x| x.is_object());
        let rope_theta = rope_params
            .and_then(|rp| rp.get("rope_theta"))
            .and_then(serde_json::Value::as_f64)
            .or_else(|| v.get("rope_theta").and_then(serde_json::Value::as_f64))
            .or(arch.rope_theta)
            .unwrap_or(500_000.0);
        let partial_rotary_factor = rope_params
            .and_then(|rp| rp.get("partial_rotary_factor"))
            .and_then(serde_json::Value::as_f64)
            .or_else(|| {
                v.get("partial_rotary_factor")
                    .and_then(serde_json::Value::as_f64)
            })
            .unwrap_or(1.0);
        let rms_norm_eps = v
            .get("rms_norm_eps")
            .and_then(serde_json::Value::as_f64)
            .or(arch.rms_norm_eps)
            .map(|x| x as f32)
            .unwrap_or(1e-5);

        let is_q35 = arch.family == ArchFamily::Qwen3_5;
        let attn_output_gate = v
            .get("attn_output_gate")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(is_q35);
        let layer_types: Vec<String> = v
            .get("layer_types")
            .and_then(serde_json::Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        let linear_num_key_heads = v
            .get("linear_num_key_heads")
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(0);
        let linear_num_value_heads = v
            .get("linear_num_value_heads")
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(0);
        let linear_key_head_dim = v
            .get("linear_key_head_dim")
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(0);
        let linear_value_head_dim = v
            .get("linear_value_head_dim")
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(0);
        let linear_conv_kernel_dim = v
            .get("linear_conv_kernel_dim")
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(4);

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
        // Ensure ChatML turn-end and endoftext markers stop greedy decoding cleanly (e.g., Qwen3.5
        // config.json sets eos_token_id=248044 <|endoftext|> while chat turns end at 248046 <|im_end|>).
        if let Some(tok) = tokenizer {
            for marker in ["<|im_end|>", "<|endoftext|>", "<|eot_id|>"] {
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
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            vocab_size,
            rope_theta,
            partial_rotary_factor,
            rms_norm_eps,
            attn_output_gate,
            layer_types,
            linear_num_key_heads,
            linear_num_value_heads,
            linear_key_head_dim,
            linear_value_head_dim,
            linear_conv_kernel_dim,
            bos_token_id,
            eos_token_ids,
        })
    }

    fn is_linear_attn_layer(&self, l: usize) -> bool {
        self.layer_types
            .get(l)
            .is_some_and(|t| t == "linear_attention")
    }

    fn rotary_dim(&self) -> usize {
        let r = ((self.head_dim as f64) * self.partial_rotary_factor).round() as usize;
        r.clamp(2, self.head_dim) & !1
    }

    fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    fn q_proj_out_dim(&self) -> usize {
        let q = self.q_dim();
        if self.attn_output_gate { q * 2 } else { q }
    }

    fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    fn gdn_key_dim(&self) -> usize {
        self.linear_num_key_heads * self.linear_key_head_dim
    }

    fn gdn_val_dim(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    fn gdn_conv_dim(&self) -> usize {
        2 * self.gdn_key_dim() + self.gdn_val_dim()
    }
}

/// Format a user turn with the standard ChatML template used by Qwen2.5, Qwen3, Qwen3.5, and
/// A.X-3.1-Light. When `empty_thought` is true, appends an empty `<think>\n\n</think>\n\n` stub so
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
    o_proj: ShardedProj,
    o_smooth_inv: Option<Vec<f32>>,
    kv_cache: FlatKvCache,
}

struct GdnBlock {
    in_proj: GdnInProj,
    in_proj_a: Vec<f32>, // [hv * h]
    in_proj_b: Vec<f32>, // [hv * h]
    conv1d_w: Vec<f32>,  // [conv_dim * conv_k]
    a_log: Vec<f32>,     // [hv]
    dt_bias: Vec<f32>,   // [hv]
    gdn_norm: Vec<f32>,  // [dv]
    out_proj: ShardedProj,
    o_smooth_inv: Option<Vec<f32>>,
    conv_hist: Vec<f32>, // [(conv_k - 1) * conv_dim], oldest first
    state: Vec<f32>,     // [hv * dk * dv]
}

impl GdnBlock {
    fn reset(&mut self) {
        self.conv_hist.fill(0.0);
        self.state.fill(0.0);
    }

    /// Execute one incremental Gated DeltaNet token step in float32, matching HF
    /// `Qwen3_5GatedDeltaNet` (`conv1d` k + SiLU -> L2-normed recurrent delta rule -> gated RMSNorm).
    #[allow(clippy::too_many_arguments)]
    fn step_into(
        &mut self,
        xn_raw: &[f32],
        raw_qkv: &[f32],
        z_vec: &[f32],
        hk: usize,
        hv: usize,
        dk: usize,
        dv: usize,
        conv_k: usize,
        eps: f32,
        mixed_buf: &mut [f32],
        q_normed: &mut [f32],
        k_normed: &mut [f32],
        kv_mem: &mut [f32],
        y_head: &mut [f32],
        out: &mut [f32],
    ) {
        let h = xn_raw.len();
        let key_dim = hk * dk;
        let conv_dim = 2 * key_dim + hv * dv;
        let rep = (hv / hk.max(1)).max(1);
        let q_scale = (dk as f32).sqrt().recip();
        let hist_slots = conv_k.saturating_sub(1);

        // 1. Causal depthwise conv1d + SiLU, then shift history buffer
        for c in 0..conv_dim {
            let cw = &self.conv1d_w[c * conv_k..(c + 1) * conv_k];
            let mut acc = 0.0f32;
            for (j, &wj) in cw.iter().take(hist_slots).enumerate() {
                acc += self.conv_hist[j * conv_dim + c] * wj;
            }
            if conv_k > 0 {
                acc += raw_qkv[c] * cw[conv_k - 1];
            }
            mixed_buf[c] = silu_f32(acc);
        }
        if hist_slots > 0 {
            if hist_slots > 1 {
                self.conv_hist.copy_within(conv_dim.., 0);
            }
            let last_off = (hist_slots - 1) * conv_dim;
            self.conv_hist[last_off..last_off + conv_dim].copy_from_slice(raw_qkv);
        }

        // 2. Recurrent Gated Delta Rule per value head + one-centered gated RMSNorm
        for head in 0..hv {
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
            let q_raw = &mixed_buf[kh * dk..(kh + 1) * dk];
            let k_raw = &mixed_buf[key_dim + kh * dk..key_dim + (kh + 1) * dk];
            let v_raw = &mixed_buf[2 * key_dim + head * dv..2 * key_dim + (head + 1) * dv];
            let z_h = &z_vec[head * dv..(head + 1) * dv];

            let q_ss: f64 = q_raw.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let q_inv = ((q_ss + 1e-6).sqrt().recip() as f32) * q_scale;
            for i in 0..dk {
                q_normed[i] = q_raw[i] * q_inv;
            }
            let k_ss: f64 = k_raw.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let k_inv = (k_ss + 1e-6).sqrt().recip() as f32;
            for i in 0..dk {
                k_normed[i] = k_raw[i] * k_inv;
            }

            let beta = sigmoid_f32(b_val);
            let g = -self.a_log[head].exp() * softplus_f32(a_val + self.dt_bias[head]);
            let decay = g.exp();

            let s_off = head * dk * dv;
            let state = &mut self.state[s_off..s_off + dk * dv];
            // Pass 1: decay state and project k -> kv_mem in a single cache sweep.
            kv_mem[..dv].fill(0.0);
            for (i, &ki) in k_normed[..dk].iter().enumerate() {
                let row = &mut state[i * dv..(i + 1) * dv];
                for j in 0..dv {
                    let s = row[j] * decay;
                    row[j] = s;
                    kv_mem[j] += s * ki;
                }
            }
            for j in 0..dv {
                kv_mem[j] = (v_raw[j] - kv_mem[j]) * beta;
            }
            // Pass 2: rank-1 delta update and query readout in a single cache sweep.
            y_head[..dv].fill(0.0);
            for (i, (&ki, &qi)) in k_normed[..dk].iter().zip(q_normed[..dk].iter()).enumerate() {
                let row = &mut state[i * dv..(i + 1) * dv];
                for j in 0..dv {
                    let s = row[j] + ki * kv_mem[j];
                    row[j] = s;
                    y_head[j] += s * qi;
                }
            }

            let y_ms: f64 = y_head[..dv]
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                / (dv as f64);
            let y_inv = (y_ms + f64::from(eps)).sqrt().recip() as f32;
            let dst_h = &mut out[head * dv..(head + 1) * dv];
            for j in 0..dv {
                dst_h[j] = (y_head[j] * y_inv * self.gdn_norm[j]) * silu_f32(z_h[j]);
            }
        }
    }
}

enum MixerBlock {
    FullAttn(FullAttnBlock),
    Gdn(GdnBlock),
}

struct QwenLlamaLayer {
    in_ln: Vec<f32>,
    mixer: MixerBlock,
    post_ln: Vec<f32>,
    gate_up: MlpGateUp,
    down_proj: ShardedProj,
    down_smooth_inv: Option<Vec<f32>>,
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
    gdn_q_norm: Vec<f32>,
    gdn_k_norm: Vec<f32>,
    gdn_kv_mem: Vec<f32>,
    gdn_y_head: Vec<f32>,
    logits: Vec<f32>,
}

// ============================================================================
// Unified Qwen2.5 / Qwen3 / Qwen3.5 / Llama3 Pack Runner
// ============================================================================

/// Unified `.mxqpack` runner for `Qwen2_5`, `Qwen3`, `Qwen3_5` (GDN), and `Llama3` bundles on
/// MLA100 silicon (`Device`), `Mock`, or `CpuSim`.
pub struct QwenLlamaPackRunner {
    cfg: QwenLlamaPackConfig,
    opts: PackLlmOptions,
    dev: Option<Arc<dyn AriesDevice>>,
    io: Option<SharedIoArena>,
    tokenizer: Option<SimpleTokenizer>,
    embed_tokens: HostTable,
    hadamard_blk: usize,
    layers: Vec<QwenLlamaLayer>,
    final_norm: Vec<f32>,
    lm_head: ShardedProj,
    rope: PartialRopeTable,
    scratch: QwenLlamaScratch,
    ddr_allocated_bytes: u64,
    load_ms: f64,
    pack_compiler: String,
}

impl Drop for QwenLlamaPackRunner {
    fn drop(&mut self) {
        if let Some(ref d) = self.dev {
            let _ = d.unlock_cores(CoreSelection::all());
        }
    }
}

fn has_proj_entry(reader: &MxqPackArchive, base_name: &str) -> bool {
    reader
        .manifest()
        .find_entry(&format!("{base_name}.mxq"))
        .is_some()
        || reader
            .manifest()
            .find_entry(&format!("{base_name}_s0.mxq"))
            .is_some()
}

impl QwenLlamaPackRunner {
    pub fn load(pack_path: &Path, opts: PackLlmOptions) -> Result<Self> {
        let t_load = Instant::now();
        let reader = MxqPackArchive::open(pack_path)?;
        let arch = reader
            .xylo_ext()
            .xylo_arch
            .as_ref()
            .ok_or_else(|| ExtRuntimeError::Validation("mxqpack missing xylo_arch".into()))?;
        if !matches!(
            arch.family,
            ArchFamily::Qwen2_5 | ArchFamily::Qwen3 | ArchFamily::Qwen3_5 | ArchFamily::Llama3
        ) {
            return Err(ExtRuntimeError::Validation(format!(
                "expected Qwen2_5/Qwen3/Qwen3_5/Llama3 in {}, got {:?}",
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

        let dev: Option<Arc<dyn AriesDevice>> = match &opts.backend {
            PackBackend::Device(path) => {
                let rt = AriesRuntime::open_device(path)?;
                let d = rt.device().clone();
                d.lock_cores(CoreSelection::all(), LockCoreMode::All)?;
                Some(d)
            }
            PackBackend::Mock => {
                let d: Arc<dyn AriesDevice> = Arc::new(MockDevice::new());
                d.lock_cores(CoreSelection::all(), LockCoreMode::All)?;
                Some(d)
            }
            PackBackend::CpuSim => None,
        };

        let h = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let q_proj_dim = cfg.q_proj_out_dim();
        let kv_dim = cfg.kv_dim();
        let gdn_conv_dim = cfg.gdn_conv_dim();
        let gdn_val_dim = cfg.gdn_val_dim();

        let mut alloc = BankAllocator::new(opts.num_banks);
        let max_in = h.max(cfg.intermediate_size).max(q_dim).max(gdn_val_dim);
        let max_out = cfg
            .vocab_size
            .max(2 * cfg.intermediate_size)
            .max(q_proj_dim + 2 * kv_dim)
            .max(gdn_conv_dim + gdn_val_dim);

        let io = if let Some(ref d) = dev {
            Some(SharedIoArena::new(
                d,
                &mut alloc,
                max_in,
                max_out,
                opts.use_mmap_imem,
                opts.shared_io,
            )?)
        } else {
            None
        };

        let embed_tokens = read_host_table(
            &reader,
            "embed_tokens",
            "embed_tokens_scales",
            h,
            h,
            cfg.vocab_size,
        )?;
        let hadamard_blk = read_host_f32_opt(&reader, "hadamard_max_block")?
            .and_then(|v| v.first().copied())
            .map(|v| v.round() as usize)
            .unwrap_or(0);
        if reader.has_required_feature(FEATURE_HADAMARD_BLOCK_V1) && hadamard_blk <= 1 {
            return Err(ExtRuntimeError::Validation(
                "MXQP v2 bundle declares hadamard_block_v1 without valid hadamard_max_block > 1"
                    .into(),
            ));
        }

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let in_ln = read_host_f32(&reader, &format!("layer_{l:02}_input_layernorm"))?;
            let mixer = if cfg.is_linear_attn_layer(l) {
                let gdn_in_name = format!("layer_{l:02}_gdn_in_proj");
                let in_proj = if has_proj_entry(&reader, &gdn_in_name) {
                    GdnInProj::Fused(load_sharded_proj(
                        &reader,
                        &gdn_in_name,
                        &opts.backend,
                        dev.as_ref(),
                        &mut alloc,
                        io.as_ref(),
                    )?)
                } else {
                    let qkv = load_sharded_proj(
                        &reader,
                        &format!("layer_{l:02}_gdn_qkv_proj"),
                        &opts.backend,
                        dev.as_ref(),
                        &mut alloc,
                        io.as_ref(),
                    )?;
                    let z = load_sharded_proj(
                        &reader,
                        &format!("layer_{l:02}_gdn_z_proj"),
                        &opts.backend,
                        dev.as_ref(),
                        &mut alloc,
                        io.as_ref(),
                    )?;
                    GdnInProj::Separate { qkv, z }
                };
                let in_proj_a = read_host_f32(&reader, &format!("layer_{l:02}_gdn_in_proj_a"))?;
                let in_proj_b = read_host_f32(&reader, &format!("layer_{l:02}_gdn_in_proj_b"))?;
                let conv1d_w = read_host_f32(&reader, &format!("layer_{l:02}_gdn_conv1d"))?;
                let a_log = read_host_f32(&reader, &format!("layer_{l:02}_gdn_a_log"))?;
                let dt_bias = read_host_f32(&reader, &format!("layer_{l:02}_gdn_dt_bias"))?;
                let gdn_norm = read_host_f32(&reader, &format!("layer_{l:02}_gdn_norm"))?;
                let out_proj = load_sharded_proj(
                    &reader,
                    &format!("layer_{l:02}_gdn_out_proj"),
                    &opts.backend,
                    dev.as_ref(),
                    &mut alloc,
                    io.as_ref(),
                )?;
                let o_smooth_inv =
                    read_host_f32_opt(&reader, &format!("layer_{l:02}_o_in_smooth_inv"))?;

                let hv = cfg.linear_num_value_heads;
                let dk = cfg.linear_key_head_dim;
                let dv = cfg.linear_value_head_dim;
                let conv_k = cfg.linear_conv_kernel_dim;
                let expected_hist = conv_k.saturating_sub(1) * gdn_conv_dim;
                if in_proj_a.len() != hv * h || in_proj_b.len() != hv * h {
                    return Err(ExtRuntimeError::Validation(format!(
                        "layer {l} GDN in_proj_a/b length mismatch (got {}/{}, expected {})",
                        in_proj_a.len(),
                        in_proj_b.len(),
                        hv * h
                    )));
                }
                if conv1d_w.len() != gdn_conv_dim * conv_k {
                    return Err(ExtRuntimeError::Validation(format!(
                        "layer {l} GDN conv1d length mismatch (got {}, expected {})",
                        conv1d_w.len(),
                        gdn_conv_dim * conv_k
                    )));
                }
                if a_log.len() != hv || dt_bias.len() != hv || gdn_norm.len() != dv {
                    return Err(ExtRuntimeError::Validation(format!(
                        "layer {l} GDN scalar/norm vector length mismatch"
                    )));
                }
                MixerBlock::Gdn(GdnBlock {
                    in_proj,
                    in_proj_a,
                    in_proj_b,
                    conv1d_w,
                    a_log,
                    dt_bias,
                    gdn_norm,
                    out_proj,
                    o_smooth_inv,
                    conv_hist: vec![0.0f32; expected_hist],
                    state: vec![0.0f32; hv * dk * dv],
                })
            } else {
                let qkv_name = format!("layer_{l:02}_qkv_proj");
                let qkv = if has_proj_entry(&reader, &qkv_name) {
                    QkvProj::Fused(load_sharded_proj(
                        &reader,
                        &qkv_name,
                        &opts.backend,
                        dev.as_ref(),
                        &mut alloc,
                        io.as_ref(),
                    )?)
                } else {
                    let q = load_sharded_proj(
                        &reader,
                        &format!("layer_{l:02}_q_proj"),
                        &opts.backend,
                        dev.as_ref(),
                        &mut alloc,
                        io.as_ref(),
                    )?;
                    let k = load_sharded_proj(
                        &reader,
                        &format!("layer_{l:02}_k_proj"),
                        &opts.backend,
                        dev.as_ref(),
                        &mut alloc,
                        io.as_ref(),
                    )?;
                    let v = load_sharded_proj(
                        &reader,
                        &format!("layer_{l:02}_v_proj"),
                        &opts.backend,
                        dev.as_ref(),
                        &mut alloc,
                        io.as_ref(),
                    )?;
                    QkvProj::Separate { q, k, v }
                };
                let q_bias = read_host_f32_opt(&reader, &format!("layer_{l:02}_q_bias"))?;
                let k_bias = read_host_f32_opt(&reader, &format!("layer_{l:02}_k_bias"))?;
                let v_bias = read_host_f32_opt(&reader, &format!("layer_{l:02}_v_bias"))?;
                let q_norm = read_host_f32_opt(&reader, &format!("layer_{l:02}_q_norm"))?;
                let k_norm = read_host_f32_opt(&reader, &format!("layer_{l:02}_k_norm"))?;
                let o_proj = load_sharded_proj(
                    &reader,
                    &format!("layer_{l:02}_o_proj"),
                    &opts.backend,
                    dev.as_ref(),
                    &mut alloc,
                    io.as_ref(),
                )?;
                let o_smooth_inv =
                    read_host_f32_opt(&reader, &format!("layer_{l:02}_o_in_smooth_inv"))?;
                let kv_cache =
                    FlatKvCache::new(opts.max_seq_len, cfg.num_key_value_heads, cfg.head_dim);
                MixerBlock::FullAttn(FullAttnBlock {
                    qkv,
                    q_bias,
                    k_bias,
                    v_bias,
                    q_norm,
                    k_norm,
                    o_proj,
                    o_smooth_inv,
                    kv_cache,
                })
            };

            let post_ln =
                read_host_f32(&reader, &format!("layer_{l:02}_post_attention_layernorm"))?;
            let gu_name = format!("layer_{l:02}_gate_up_proj");
            let gate_up = if has_proj_entry(&reader, &gu_name) {
                MlpGateUp::Fused(load_sharded_proj(
                    &reader,
                    &gu_name,
                    &opts.backend,
                    dev.as_ref(),
                    &mut alloc,
                    io.as_ref(),
                )?)
            } else {
                let gate = load_sharded_proj(
                    &reader,
                    &format!("layer_{l:02}_gate_proj"),
                    &opts.backend,
                    dev.as_ref(),
                    &mut alloc,
                    io.as_ref(),
                )?;
                let up = load_sharded_proj(
                    &reader,
                    &format!("layer_{l:02}_up_proj"),
                    &opts.backend,
                    dev.as_ref(),
                    &mut alloc,
                    io.as_ref(),
                )?;
                MlpGateUp::Separate { gate, up }
            };
            let down_proj = load_sharded_proj(
                &reader,
                &format!("layer_{l:02}_down_proj"),
                &opts.backend,
                dev.as_ref(),
                &mut alloc,
                io.as_ref(),
            )?;
            let down_smooth_inv =
                read_host_f32_opt(&reader, &format!("layer_{l:02}_down_in_smooth_inv"))?;

            layers.push(QwenLlamaLayer {
                in_ln,
                mixer,
                post_ln,
                gate_up,
                down_proj,
                down_smooth_inv,
            });
        }

        let final_norm = read_host_f32(&reader, "final_norm")?;
        let lm_head = load_sharded_proj(
            &reader,
            "lm_head",
            &opts.backend,
            dev.as_ref(),
            &mut alloc,
            io.as_ref(),
        )?;

        let rope = PartialRopeTable::new(
            opts.max_seq_len,
            cfg.head_dim,
            cfg.rotary_dim(),
            cfg.rope_theta,
        );

        let qkv_buf_len = (q_proj_dim + 2 * kv_dim).max(gdn_conv_dim + gdn_val_dim);
        let scratch = QwenLlamaScratch {
            hidden: vec![0.0f32; h],
            xn_raw: vec![0.0f32; h],
            xn_rot: vec![0.0f32; h],
            qkv_buf: vec![0.0f32; qkv_buf_len],
            q_split: vec![0.0f32; q_dim],
            q_gate: vec![0.0f32; if cfg.attn_output_gate { q_dim } else { 0 }],
            attn_buf: vec![0.0f32; q_dim.max(gdn_val_dim)],
            o_buf: vec![0.0f32; h],
            gu_buf: vec![0.0f32; 2 * cfg.intermediate_size],
            act_buf: vec![0.0f32; cfg.intermediate_size],
            down_buf: vec![0.0f32; h],
            scores_buf: vec![0.0f32; opts.max_seq_len],
            gdn_mixed: vec![0.0f32; gdn_conv_dim],
            gdn_q_norm: vec![0.0f32; cfg.linear_key_head_dim],
            gdn_k_norm: vec![0.0f32; cfg.linear_key_head_dim],
            gdn_kv_mem: vec![0.0f32; cfg.linear_value_head_dim],
            gdn_y_head: vec![0.0f32; cfg.linear_value_head_dim],
            logits: vec![0.0f32; cfg.vocab_size],
        };

        let pack_compiler = extract_pack_compiler_info(&reader, lm_head.first_header());
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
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
            opts,
            dev,
            io,
            tokenizer,
            embed_tokens,
            hadamard_blk,
            layers,
            final_norm,
            lm_head,
            rope,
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

    pub fn ddr_allocated_bytes(&self) -> u64 {
        self.ddr_allocated_bytes
    }

    /// Format a user prompt with ChatML. For `Qwen3` and `Qwen3_5`, defaults `empty_thought` to
    /// `true` (`<think>\n\n</think>\n\n`) so greedy chat answers directly; `Qwen2_5` and `Llama3`
    /// default to `false`.
    pub fn format_chat_prompt(&self, user_prompt: &str, empty_thought: Option<bool>) -> String {
        let default_stub = matches!(
            self.cfg.arch_family,
            ArchFamily::Qwen3 | ArchFamily::Qwen3_5
        );
        format_qwen_chat_prompt(user_prompt, empty_thought.unwrap_or(default_stub))
    }

    /// Reset all recurrent GDN state (conv1d history and recurrent matrices) before a new sequence.
    pub fn reset_state(&mut self) {
        for layer in &mut self.layers {
            if let MixerBlock::Gdn(ref mut gdn) = layer.mixer {
                gdn.reset();
            }
        }
    }

    fn forward_to_final_xn(&mut self, token_id: usize, pos: usize, npu_ns: &mut u64) -> Result<()> {
        if pos >= self.opts.max_seq_len {
            return Err(ExtRuntimeError::Validation(format!(
                "position {pos} exceeds max_seq_len {}",
                self.opts.max_seq_len
            )));
        }
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let hblk = self.hadamard_blk;
        let q_dim = self.cfg.q_dim();
        let q_proj_dim = self.cfg.q_proj_out_dim();
        let kv_dim = self.cfg.kv_dim();
        let hd = self.cfg.head_dim;
        let n_heads = self.cfg.num_attention_heads;
        let attn_scale = (hd as f32).sqrt().recip();
        let inter = self.cfg.intermediate_size;
        let hk = self.cfg.linear_num_key_heads;
        let hv = self.cfg.linear_num_value_heads;
        let dk = self.cfg.linear_key_head_dim;
        let dv = self.cfg.linear_value_head_dim;
        let conv_k = self.cfg.linear_conv_kernel_dim;
        let gdn_conv_dim = self.cfg.gdn_conv_dim();
        let gdn_val_dim = self.cfg.gdn_val_dim();
        let attn_output_gate = self.cfg.attn_output_gate;

        let sc = &mut self.scratch;
        let tid = token_id % self.cfg.vocab_size;
        self.embed_tokens
            .decode_row_scaled(tid, 1.0, &mut sc.hidden);

        for layer in &mut self.layers {
            rms_norm_into(&sc.hidden, &layer.in_ln, eps, &mut sc.xn_raw);
            sc.xn_rot.copy_from_slice(&sc.xn_raw);
            if hblk > 1 {
                fwht_blocks_inplace(&mut sc.xn_rot, hblk);
            }

            match &mut layer.mixer {
                MixerBlock::Gdn(gdn) => {
                    match &gdn.in_proj {
                        GdnInProj::Fused(fused) => {
                            run_sharded_proj(
                                fused,
                                &sc.xn_rot,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut sc.qkv_buf[..gdn_conv_dim + gdn_val_dim],
                                npu_ns,
                            )?;
                        }
                        GdnInProj::Separate { qkv, z } => {
                            run_sharded_proj(
                                qkv,
                                &sc.xn_rot,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut sc.qkv_buf[..gdn_conv_dim],
                                npu_ns,
                            )?;
                            run_sharded_proj(
                                z,
                                &sc.xn_rot,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut sc.qkv_buf[gdn_conv_dim..gdn_conv_dim + gdn_val_dim],
                                npu_ns,
                            )?;
                        }
                    }
                    let (raw_qkv, rest) = sc.qkv_buf.split_at(gdn_conv_dim);
                    let z_vec = &rest[..gdn_val_dim];
                    gdn.step_into(
                        &sc.xn_raw,
                        raw_qkv,
                        z_vec,
                        hk,
                        hv,
                        dk,
                        dv,
                        conv_k,
                        eps,
                        &mut sc.gdn_mixed,
                        &mut sc.gdn_q_norm,
                        &mut sc.gdn_k_norm,
                        &mut sc.gdn_kv_mem,
                        &mut sc.gdn_y_head,
                        &mut sc.attn_buf[..gdn_val_dim],
                    );
                    apply_prep_inplace(
                        &mut sc.attn_buf[..gdn_val_dim],
                        hblk,
                        gdn.o_smooth_inv.as_deref(),
                    );
                    run_sharded_proj(
                        &gdn.out_proj,
                        &sc.attn_buf[..gdn_val_dim],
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
                            run_sharded_proj(
                                qkv,
                                &sc.xn_rot,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut sc.qkv_buf[..q_proj_dim + 2 * kv_dim],
                                npu_ns,
                            )?;
                        }
                        QkvProj::Separate { q, k, v } => {
                            run_sharded_proj(
                                q,
                                &sc.xn_rot,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut sc.qkv_buf[..q_proj_dim],
                                npu_ns,
                            )?;
                            run_sharded_proj(
                                k,
                                &sc.xn_rot,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut sc.qkv_buf[q_proj_dim..q_proj_dim + kv_dim],
                                npu_ns,
                            )?;
                            run_sharded_proj(
                                v,
                                &sc.xn_rot,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut sc.qkv_buf[q_proj_dim + kv_dim..q_proj_dim + 2 * kv_dim],
                                npu_ns,
                            )?;
                        }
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
                    }
                    if let Some(ref kn) = attn.k_norm {
                        rms_norm_heads_inplace(k_part, kn, eps);
                    }
                    self.rope.apply_inplace(q_slice, pos);
                    self.rope.apply_inplace(k_part, pos);
                    attn.kv_cache.write_pos(pos, k_part, v_part);
                    attn.kv_cache.attend_into(
                        q_slice,
                        pos + 1,
                        n_heads,
                        attn_scale,
                        None,
                        &mut sc.scores_buf,
                        &mut sc.attn_buf[..q_dim],
                    );
                    if attn_output_gate {
                        for i in 0..q_dim {
                            sc.attn_buf[i] *= sigmoid_f32(sc.q_gate[i]);
                        }
                    }
                    apply_prep_inplace(
                        &mut sc.attn_buf[..q_dim],
                        hblk,
                        attn.o_smooth_inv.as_deref(),
                    );
                    run_sharded_proj(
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

            for i in 0..h {
                sc.hidden[i] += sc.o_buf[i];
            }

            // MLP (SwiGLU)
            rms_norm_into(&sc.hidden, &layer.post_ln, eps, &mut sc.xn_rot);
            if hblk > 1 {
                fwht_blocks_inplace(&mut sc.xn_rot, hblk);
            }
            match &layer.gate_up {
                MlpGateUp::Fused(gu) => {
                    run_sharded_proj(
                        gu,
                        &sc.xn_rot,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.gu_buf[..2 * inter],
                        npu_ns,
                    )?;
                }
                MlpGateUp::Separate { gate, up } => {
                    run_sharded_proj(
                        gate,
                        &sc.xn_rot,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.gu_buf[..inter],
                        npu_ns,
                    )?;
                    run_sharded_proj(
                        up,
                        &sc.xn_rot,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.gu_buf[inter..2 * inter],
                        npu_ns,
                    )?;
                }
            }
            for i in 0..inter {
                sc.act_buf[i] = silu_f32(sc.gu_buf[i]) * sc.gu_buf[inter + i];
            }
            apply_prep_inplace(
                &mut sc.act_buf[..inter],
                hblk,
                layer.down_smooth_inv.as_deref(),
            );
            run_sharded_proj(
                &layer.down_proj,
                &sc.act_buf[..inter],
                &self.opts.backend,
                self.dev.as_ref(),
                self.io.as_mut(),
                self.opts.timeout_ms,
                &mut sc.down_buf,
                npu_ns,
            )?;
            for i in 0..h {
                sc.hidden[i] += sc.down_buf[i];
            }
        }

        rms_norm_into(&sc.hidden, &self.final_norm, eps, &mut sc.xn_rot);
        if hblk > 1 {
            fwht_blocks_inplace(&mut sc.xn_rot, hblk);
        }
        Ok(())
    }

    /// Run a single autoregressive token step at position `pos`, returning full logits when
    /// `compute_logits` is true (or `None` during intermediate prefill tokens).
    pub fn step_token(
        &mut self,
        token_id: usize,
        pos: usize,
        compute_logits: bool,
        npu_ns: &mut u64,
    ) -> Result<Option<Vec<f32>>> {
        self.forward_to_final_xn(token_id, pos, npu_ns)?;
        if !compute_logits {
            return Ok(None);
        }
        run_sharded_proj(
            &self.lm_head,
            &self.scratch.xn_rot,
            &self.opts.backend,
            self.dev.as_ref(),
            self.io.as_mut(),
            self.opts.timeout_ms,
            &mut self.scratch.logits,
            npu_ns,
        )?;
        Ok(Some(self.scratch.logits.clone()))
    }

    /// Fast zero-alloc greedy decode step using direct `i8` `lm_head` argmax.
    pub fn step_token_argmax(
        &mut self,
        token_id: usize,
        pos: usize,
        npu_ns: &mut u64,
    ) -> Result<u32> {
        self.forward_to_final_xn(token_id, pos, npu_ns)?;
        run_sharded_argmax(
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
        if prompt_ids.is_empty() {
            return Err(ExtRuntimeError::Validation("empty prompt_ids".into()));
        }
        self.reset_state();

        let mut prefill_npu_ns = 0u64;
        let t_prefill = Instant::now();
        let mut last_logits = Vec::new();
        for (pos, &tid) in prompt_ids.iter().enumerate() {
            let need_logits = pos + 1 == prompt_ids.len();
            if let Some(logits) =
                self.step_token(tid as usize, pos, need_logits, &mut prefill_npu_ns)?
            {
                last_logits = logits;
            }
        }
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let mut ranked: Vec<(usize, f32)> = last_logits.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let last_logits_top5: Vec<(usize, f32)> = ranked.into_iter().take(5).collect();

        let mut next_tok = last_logits_top5.first().map(|x| x.0 as u32).unwrap_or(0);
        let mut gen_ids = Vec::with_capacity(max_new_tokens);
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
            next_tok = self.step_token_argmax(next_tok as usize, pos, &mut decode_npu_ns)?;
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
            decode_ms,
            decode_tok_s,
            host_ms_per_tok,
            npu_ms_per_tok,
            ddr_allocated_mib: self.ddr_allocated_bytes as f64 / (1024.0 * 1024.0),
            last_logits_top5,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::archive::{
        BundleEntryMeta, CompressionKind, EntryKind, FLAG_HAS_HADAMARD_ROTATION, FLAG_HAS_XYLO_EXT,
        HostTensorDtype, MXQP_HEADER_SIZE, MXQP_MAGIC, MXQP_VERSION, MXQP_VERSION_EXTENDED,
        MxqPackManifest, PAYLOAD_ALIGN, crc32_hash, sha256_bytes,
    };
    use crate::pack_llm::PackLlmRunner;
    use crate::schema::XyloExt;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn f32_to_le(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn build_synthetic_single_i8_mxq(ic: usize, oc: usize, w_val: i8) -> Vec<u8> {
        use aries_ioctl::ARIES_DRAM_BASE_ADDR;
        use aries_mxq::{MXQ_MAGIC, MXQ_SENTINEL, mxq_byte_sum};

        let k = ic as u32;
        let n = oc as u32;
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
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&7u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        for d in [1u32, 1, n, 1, 1, n, 1, 1, n] {
            out.extend_from_slice(&d.to_le_bytes());
        }
        for d in [-1i32, -1, -1] {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes());
        let out_sc = (1.0f32 / 127.0f32).to_le_bytes();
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
            (0xFF4Cu32, ARIES_DRAM_BASE_ADDR + 0x2000, &weg_bytes[..]),
            (0xFF44u32, ARIES_DRAM_BASE_ADDR + prm_off, &prm_bytes[..]),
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

    struct SynthEntry<'a> {
        name: &'a str,
        kind: EntryKind,
        meta: Option<(HostTensorDtype, Vec<u64>)>,
        data: Vec<u8>,
    }

    impl<'a> SynthEntry<'a> {
        fn tensor(name: &'a str, shape: Vec<u64>, data: &[f32]) -> Self {
            Self {
                name,
                kind: EntryKind::HostTensor,
                meta: Some((HostTensorDtype::Fp32, shape)),
                data: f32_to_le(data),
            }
        }

        fn mxq(name: &'a str, data: Vec<u8>) -> Self {
            Self {
                name,
                kind: EntryKind::MxqSubgraph,
                meta: None,
                data,
            }
        }
    }

    struct OwnedEntry {
        name: String,
        kind: EntryKind,
        meta: Option<(HostTensorDtype, Vec<u64>)>,
        data: Vec<u8>,
    }

    struct RawPayload {
        entry_id: u32,
        kind: EntryKind,
        data: Vec<u8>,
        crc: u32,
        sha: [u8; 32],
    }

    struct TempPack(PathBuf);
    impl Drop for TempPack {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn write_synthetic_pack(
        family: ArchFamily,
        config: serde_json::Value,
        hadamard_blk: usize,
        entries: &[SynthEntry<'_>],
    ) -> TempPack {
        let mut arch = XyloArch::new(family);
        arch.model_name = Some(format!("synth-{family:?}"));
        let xylo_ext = XyloExt {
            schema_version: crate::schema::XYLO_EXT_SCHEMA_VERSION,
            xylo_arch: Some(arch),
            ..XyloExt::default()
        };
        let mut required_features = Vec::new();
        let mut flags = FLAG_HAS_XYLO_EXT;
        let version = if hadamard_blk > 1 {
            required_features.push(FEATURE_HADAMARD_BLOCK_V1.to_string());
            flags |= FLAG_HAS_HADAMARD_ROTATION;
            MXQP_VERSION_EXTENDED
        } else {
            MXQP_VERSION
        };

        let mut all_entries: Vec<OwnedEntry> = vec![OwnedEntry {
            name: "config.json".into(),
            kind: EntryKind::Config,
            meta: None,
            data: serde_json::to_vec(&config).unwrap(),
        }];
        if hadamard_blk > 1 {
            all_entries.push(OwnedEntry {
                name: "hadamard_max_block".into(),
                kind: EntryKind::HostTensor,
                meta: Some((HostTensorDtype::Fp32, vec![1])),
                data: (hadamard_blk as f32).to_le_bytes().to_vec(),
            });
        }
        for e in entries {
            all_entries.push(OwnedEntry {
                name: e.name.to_string(),
                kind: e.kind,
                meta: e.meta.clone(),
                data: e.data.clone(),
            });
        }

        let mut manifest_entries = Vec::new();
        let mut raw_payloads: Vec<RawPayload> = Vec::new();
        for (idx, e) in all_entries.iter().enumerate() {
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

    #[test]
    fn incremental_gdn_step_matches_batch_reference() {
        let h = 16;
        let hk = 2;
        let hv = 4;
        let dk = 8;
        let dv = 8;
        let conv_k = 4;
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
        let mut block = GdnBlock {
            in_proj: GdnInProj::Fused(ShardedProj::empty_for_test()),
            in_proj_a,
            in_proj_b,
            conv1d_w,
            a_log,
            dt_bias,
            gdn_norm,
            out_proj: ShardedProj::empty_for_test(),
            o_smooth_inv: None,
            conv_hist: vec![0.0f32; (conv_k - 1) * conv_dim],
            state: vec![0.0f32; hv * dk * dv],
        };
        let mut mixed = vec![0.0f32; conv_dim];
        let mut qn = vec![0.0f32; dk];
        let mut kn = vec![0.0f32; dk];
        let mut kv_mem = vec![0.0f32; dv];
        let mut yh = vec![0.0f32; dv];
        let mut out = vec![0.0f32; val_dim];

        for t in 0..seq_len {
            block.step_into(
                &xns[t],
                &raw_qkvs[t],
                &zs[t],
                hk,
                hv,
                dk,
                dv,
                conv_k,
                eps,
                &mut mixed,
                &mut qn,
                &mut kn,
                &mut kv_mem,
                &mut yh,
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
    }

    #[test]
    fn qwen35_hybrid_gdn_and_attn_pack_runs_cpusim_and_mock() {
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
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": 2,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv_heads,
            "head_dim": hd,
            "vocab_size": vocab,
            "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.5},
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

        let pack = write_synthetic_pack(ArchFamily::Qwen3_5, cfg, 64, &entries);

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
}
