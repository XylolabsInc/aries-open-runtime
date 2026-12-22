// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! `.mxqpack` multi-core runner for `MiniCPM5-15B-A2.5B` (`ArchFamily::MiniCpm5MoE`) on Mobilint
//! ARIES (MLA100) across `Device`, `Mock`, and `CpuSim` backends.
//!
//! Architecture summary (`openbmb/MiniCPM5-15B-A2.5B`):
//! - 28 layers: `first_k_dense_replace` (1) dense SwiGLU layer (`H=2048, I=8192`) followed by 27
//!   MoE layers (`160` routed experts, `top-16`, `I_moe=512`, `routed_scaling_factor=3.66`) +
//!   `1` always-active shared expert (`I_shared=512`).
//! - Gated GQA attention (`32` Q heads, `2` KV heads, `head_dim=128`, `use_gated_attention=true`
//!   -> `a * sigmoid(linear(x, att_gate))` via `layer_{l:02}_att_gate.mxq`, or fused `q_proj`
//!   fallback when `q_proj` outputs `2 * q_dim`).
//! - Dynamic MoE expert-offset dispatch via [`crate::moe_dispatch::MoeLayerDispatch`]: host router
//!   (`RouterScoring::SigmoidWithBiasTopK`: `sigmoid(x @ gate.weight.T)`) selects top-k expert IDs
//!   and dispatches NPU projections directly at each active expert's 4-bank DDR slab offset.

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
    MlpGateUp, PackBackend, PackGenReport, PackLlmOptions, ShardedProj, SharedIoArena,
    apply_prep_inplace, checked_arena_bytes, checked_dimension, extract_pack_compiler_info,
    fwht_blocks_inplace, has_proj_entry, load_sharded_proj, open_mock_device,
    pack_batched_arena_requirements, parse_hadamard_max_block, prompt_logits_buffer, read_host_f32,
    read_host_table, rms_norm_heads_inplace, rms_norm_into, run_sharded_argmax, run_sharded_proj,
    run_with_dispatch_trace, runtime_build_info, top5_logits, validate_length, zeroed_f32,
};
use crate::pack_qwen::format_qwen_chat_prompt;
use crate::schema::{ArchFamily, XyloArch};

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + crate::portable_math::portable_exp_f32(-x))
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

/// Parsed configuration for a `MiniCPM5MoEForCausalLM` `.mxqpack` bundle.
#[derive(Debug, Clone)]
pub struct MiniCpm5MoEPackConfig {
    pub model_name: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub first_k_dense_replace: usize,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub n_shared_experts: usize,
    pub routed_scaling_factor: f32,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub rope_theta: f64,
    pub rms_norm_eps: f32,
    pub use_gated_attention: bool,
    pub q_proj_has_gate: bool,
    pub q_dim: usize,
    pub q_proj_out_dim: usize,
    pub kv_dim: usize,
    pub qkv_proj_dim: usize,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
}

/// Arena sizing helper for `pack-probe --m1-stages` and `MiniCpm5MoEPackRunner::load`.
pub(crate) fn minicpm5_moe_arena_requirements(
    reader: &MxqPackArchive,
    arch: &XyloArch,
) -> Result<(usize, usize)> {
    MiniCpm5MoEPackConfig::from_pack(reader, arch, None)?.arena_requirements(reader)
}

impl MiniCpm5MoEPackConfig {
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
        let shared_inter = self.moe_intermediate_size.saturating_mul(self.n_shared_experts);
        let max_in_elems = self
            .hidden_size
            .max(self.intermediate_size)
            .max(self.moe_intermediate_size)
            .max(shared_inter)
            .max(self.q_dim);
        let max_out_elems = self
            .vocab_size
            .max(self.intermediate_size.saturating_mul(2))
            .max(self.moe_intermediate_size.saturating_mul(2))
            .max(shared_inter.saturating_mul(2))
            .max(self.qkv_proj_dim);
        let base_max_in =
            checked_arena_bytes(max_in_elems, a16_scale * w6_scale, "MiniCPM5-MoE input arena")?;
        let base_max_out =
            checked_arena_bytes(max_out_elems, a16_scale, "MiniCPM5-MoE output arena")?;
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
        let v = top.get("text_config").filter(|x| x.is_object()).unwrap_or(&top);

        let get_usize = |key: &str, fallback: Option<u32>| -> Result<usize> {
            config_usize(v, key)?
                .or_else(|| fallback.map(|x| x as usize))
                .ok_or_else(|| {
                    ExtRuntimeError::Validation(format!("missing required config field '{key}'"))
                })
        };

        let hidden_size = get_usize("hidden_size", arch.hidden_size)?;
        let intermediate_size = get_usize("intermediate_size", arch.intermediate_size)?;
        let moe_intermediate_size = config_usize(v, "moe_intermediate_size")?.unwrap_or(512);
        let cfg_layers = get_usize("num_hidden_layers", arch.num_hidden_layers)?;
        let num_hidden_layers = match arch.num_hidden_layers.map(|x| x as usize) {
            Some(al) if al > 0 && al <= cfg_layers => al,
            _ => cfg_layers,
        };
        let first_k_dense_replace = config_usize(v, "first_k_dense_replace")?.unwrap_or(1);
        let n_routed_experts = config_usize(v, "n_routed_experts")?
            .or(config_usize(v, "num_experts")?)
            .or_else(|| arch.num_experts.map(|x| x as usize))
            .unwrap_or(160);
        let num_experts_per_tok = config_usize(v, "num_experts_per_tok")?
            .or_else(|| arch.num_experts_per_tok.map(|x| x as usize))
            .unwrap_or(16);
        let n_shared_experts = config_usize(v, "n_shared_experts")?.unwrap_or(1);
        let routed_scaling_factor = config_f64(v, "routed_scaling_factor")?.unwrap_or(1.0) as f32;
        let num_attention_heads = get_usize("num_attention_heads", arch.num_attention_heads)?;
        let num_key_value_heads = config_usize(v, "num_key_value_heads")?
            .or_else(|| arch.num_key_value_heads.map(|x| x as usize))
            .unwrap_or(num_attention_heads);
        let head_dim = config_usize(v, "head_dim")?
            .or_else(|| arch.head_dim.map(|x| x as usize))
            .unwrap_or_else(|| hidden_size.checked_div(num_attention_heads).unwrap_or(0));
        let vocab_size = get_usize("vocab_size", arch.vocab_size)?;

        for (name, dim) in [
            ("hidden_size", hidden_size),
            ("intermediate_size", intermediate_size),
            ("moe_intermediate_size", moe_intermediate_size),
            ("num_attention_heads", num_attention_heads),
            ("num_key_value_heads", num_key_value_heads),
            ("head_dim", head_dim),
            ("vocab_size", vocab_size),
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

        let rope_theta = config_f64(v, "rope_theta")?
            .or(arch.rope_theta)
            .unwrap_or(5_000_000.0);
        let rms_norm_eps = config_f64(v, "rms_norm_eps")?
            .or(arch.rms_norm_eps)
            .unwrap_or(1e-6) as f32;
        let use_gated_attention = v
            .get("use_gated_attention")
            .or_else(|| v.get("attn_output_gate"))
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let has_separate_att_gate = has_proj_entry(reader, "layer_00_att_gate")
            || has_proj_entry(reader, "layer_00_attn_gate_proj")
            || reader.manifest().find_entry("layer_00_att_gate_head").is_some();
        let q_proj_has_gate = v
            .get("q_proj_has_gate")
            .and_then(Value::as_bool)
            .unwrap_or(use_gated_attention && !has_separate_att_gate);

        let q_dim = checked_dimension(num_attention_heads.checked_mul(head_dim), "Q dimension")?;
        let q_proj_out_dim = checked_dimension(
            q_dim.checked_mul(if q_proj_has_gate { 2 } else { 1 }),
            "Q projection dimension",
        )?;
        let kv_dim = checked_dimension(num_key_value_heads.checked_mul(head_dim), "KV dimension")?;
        let qkv_proj_dim = checked_dimension(
            kv_dim
                .checked_mul(2)
                .and_then(|n| q_proj_out_dim.checked_add(n)),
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
            .unwrap_or_else(|| "MiniCPM5-MoE".to_string());

        Ok(Self {
            model_name,
            hidden_size,
            intermediate_size,
            moe_intermediate_size,
            num_hidden_layers,
            first_k_dense_replace,
            n_routed_experts,
            num_experts_per_tok,
            n_shared_experts,
            routed_scaling_factor,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            vocab_size,
            rope_theta,
            rms_norm_eps,
            use_gated_attention,
            q_proj_has_gate,
            q_dim,
            q_proj_out_dim,
            kv_dim,
            qkv_proj_dim,
            bos_token_id,
            eos_token_ids,
        })
    }

    pub fn is_dense_layer(&self, l: usize) -> bool {
        l < self.first_k_dense_replace
    }
}

struct RopeTableSimple {
    head_dim: usize,
    half: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl RopeTableSimple {
    fn new(max_seq: usize, head_dim: usize, theta: f64) -> Result<Self> {
        let half = head_dim / 2;
        let len = checked_dimension(max_seq.checked_mul(half), "MiniCPM5 RoPE table")?;
        let mut cos = zeroed_f32(len, "MiniCPM5 RoPE cos")?;
        let mut sin = zeroed_f32(len, "MiniCPM5 RoPE sin")?;
        for i in 0..half {
            let inv_freq = theta.powf(2.0 * (i as f64) / (head_dim as f64)).recip();
            for pos in 0..max_seq {
                let angle = (pos as f64) * inv_freq;
                cos[pos * half + i] = angle.cos() as f32;
                sin[pos * half + i] = angle.sin() as f32;
            }
        }
        Ok(Self {
            head_dim,
            half,
            cos,
            sin,
        })
    }

    #[inline]
    fn apply_inplace(&self, x: &mut [f32], pos: usize) {
        let cs = &self.cos[pos * self.half..(pos + 1) * self.half];
        let sn = &self.sin[pos * self.half..(pos + 1) * self.half];
        crate::host_simd::rope_apply_inplace(x, self.head_dim, self.half, self.half, cs, sn);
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

enum MiniCpm5Ffn {
    Dense {
        gate_up: MlpGateUp,
        down_proj: ShardedProj,
        down_smooth_inv: Option<Vec<f32>>,
    },
    Moe(Box<MoeLayerDispatch>),
}

struct MiniCpm5Layer {
    in_ln: Vec<f32>,
    qkv: QkvProj,
    att_gate: Option<ShardedProj>,
    att_gate_head: Option<Vec<f32>>,
    att_gate_bias: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    o_proj: ShardedProj,
    o_smooth_inv: Option<Vec<f32>>,
    post_ln: Vec<f32>,
    ffn: MiniCpm5Ffn,
}

struct MiniCpm5Scratch {
    hidden: Vec<f32>,
    xn_raw: Vec<f32>,
    xn_rot: Vec<f32>,
    qkv_buf: Vec<f32>,
    q_split: Vec<f32>,
    q_gate: Vec<f32>,
    attn_buf: Vec<f32>,
    o_buf: Vec<f32>,
    dense_gu_buf: Vec<f32>,
    dense_act_buf: Vec<f32>,
    ffn_out: Vec<f32>,
    scores_buf: Vec<f32>,
    moe: MoeScratch,
    logits: Vec<f32>,
}

/// Multi-core `.mxqpack` runner for `MiniCPM5-15B-A2.5B` (`ArchFamily::MiniCpm5MoE`).
pub struct MiniCpm5MoEPackRunner {
    cfg: MiniCpm5MoEPackConfig,
    opts: PackLlmOptions,
    dev: Option<Arc<dyn AriesDevice>>,
    io: Option<SharedIoArena>,
    tokenizer: Option<SimpleTokenizer>,
    embed_tokens: HostTable,
    hadamard_blk: usize,
    layers: Vec<MiniCpm5Layer>,
    kv_caches: Vec<FlatKvCache>,
    final_norm: Vec<f32>,
    lm_head: ShardedProj,
    rope: RopeTableSimple,
    scratch: MiniCpm5Scratch,
    ddr_allocated_bytes: u64,
    load_ms: f64,
    pack_compiler: String,
}

impl Drop for MiniCpm5MoEPackRunner {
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

impl MiniCpm5MoEPackRunner {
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
        if arch.family != ArchFamily::MiniCpm5MoE {
            return Err(ExtRuntimeError::Validation(format!(
                "expected ArchFamily::MiniCpm5MoE in {}, got {:?}",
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

        let cfg = MiniCpm5MoEPackConfig::from_pack(&reader, arch, tokenizer.as_ref())?;
        let hadamard_blk = parse_hadamard_max_block(&reader)?;
        let (max_in, max_out) = cfg.arena_requirements(&reader)?;
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let q_dim = cfg.q_dim;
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
        let mut kv_caches = Vec::with_capacity(cfg.num_hidden_layers);

        for l in 0..cfg.num_hidden_layers {
            let prefix = format!("layer_{l:02}");
            let name = |suffix: &str| format!("{prefix}_{suffix}");
            let in_ln = tensor(&name("input_layernorm"), h)?;
            let post_ln = tensor(&name("post_attention_layernorm"), h)?;

            let qkv_name = name("qkv_proj");
            let qkv = if has_proj_entry(&reader, &qkv_name) {
                QkvProj::Fused(load_proj(&mut alloc, &qkv_name, h, cfg.qkv_proj_dim)?)
            } else {
                QkvProj::Separate {
                    q: load_proj(&mut alloc, &name("q_proj"), h, cfg.q_proj_out_dim)?,
                    k: load_proj(&mut alloc, &name("k_proj"), h, kv_dim)?,
                    v: load_proj(&mut alloc, &name("v_proj"), h, kv_dim)?,
                }
            };
            let ag_name = name("att_gate");
            let ag_alt = name("attn_gate_proj");
            let att_gate = if has_proj_entry(&reader, &ag_name) {
                Some(load_proj(&mut alloc, &ag_name, h, q_dim)?)
            } else if has_proj_entry(&reader, &ag_alt) {
                Some(load_proj(&mut alloc, &ag_alt, h, q_dim)?)
            } else {
                None
            };
            let att_gate_head = optional_tensor(
                &name("att_gate_head"),
                checked_dimension(
                    cfg.num_attention_heads.checked_mul(h),
                    "MiniCPM5 att_gate_head",
                )?,
            )?;
            let att_gate_bias = if att_gate.is_some() {
                optional_tensor(&name("att_gate_bias"), q_dim)?
            } else if att_gate_head.is_some() {
                optional_tensor(&name("att_gate_bias"), cfg.num_attention_heads)?
            } else {
                None
            };
            let q_norm = optional_tensor(&name("q_norm"), cfg.head_dim)?;
            let k_norm = optional_tensor(&name("k_norm"), cfg.head_dim)?;
            let o_proj = load_proj(&mut alloc, &name("o_proj"), q_dim, h)?;
            let o_smooth_inv = optional_tensor(&name("o_in_smooth_inv"), q_dim)?;

            let ffn = if cfg.is_dense_layer(l) {
                let gu_name = name("gate_up_proj");
                let gate_up = if has_proj_entry(&reader, &gu_name) {
                    MlpGateUp::Fused(load_proj(&mut alloc, &gu_name, h, 2 * inter)?)
                } else {
                    MlpGateUp::Separate {
                        gate: load_proj(&mut alloc, &name("gate_proj"), h, inter)?,
                        up: load_proj(&mut alloc, &name("up_proj"), h, inter)?,
                    }
                };
                let down_proj = load_proj(&mut alloc, &name("down_proj"), inter, h)?;
                let down_smooth_inv = optional_tensor(&name("down_in_smooth_inv"), inter)?;
                MiniCpm5Ffn::Dense {
                    gate_up,
                    down_proj,
                    down_smooth_inv,
                }
            } else {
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
                MiniCpm5Ffn::Moe(Box::new(moe))
            };

            layers.push(MiniCpm5Layer {
                in_ln,
                qkv,
                att_gate,
                att_gate_head,
                att_gate_bias,
                q_norm,
                k_norm,
                o_proj,
                o_smooth_inv,
                post_ln,
                ffn,
            });
            kv_caches.push(if opts.kv_compact {
                FlatKvCache::new_compact(opts.max_seq_len, cfg.num_key_value_heads, cfg.head_dim)?
            } else {
                FlatKvCache::new(opts.max_seq_len, cfg.num_key_value_heads, cfg.head_dim)?
            });
        }

        let lm_head = load_proj(&mut alloc, "lm_head", h, cfg.vocab_size)?;
        let rope = RopeTableSimple::new(opts.max_seq_len, cfg.head_dim, cfg.rope_theta)?;
        let shared_inter = cfg.moe_intermediate_size.saturating_mul(cfg.n_shared_experts);
        let need_q_gate_buf = cfg.q_proj_has_gate || layers.iter().any(|l| l.att_gate.is_some());
        let scratch = MiniCpm5Scratch {
            hidden: zeroed_f32(h, "MiniCPM5 hidden")?,
            xn_raw: zeroed_f32(h, "MiniCPM5 xn_raw")?,
            xn_rot: zeroed_f32(h, "MiniCPM5 xn_rot")?,
            qkv_buf: zeroed_f32(cfg.qkv_proj_dim, "MiniCPM5 qkv_buf")?,
            q_split: zeroed_f32(q_dim, "MiniCPM5 q_split")?,
            q_gate: zeroed_f32(
                if need_q_gate_buf { q_dim } else { 0 },
                "MiniCPM5 q_gate",
            )?,
            attn_buf: zeroed_f32(q_dim, "MiniCPM5 attn_buf")?,
            o_buf: zeroed_f32(h, "MiniCPM5 o_buf")?,
            dense_gu_buf: zeroed_f32(2 * inter, "MiniCPM5 dense_gu_buf")?,
            dense_act_buf: zeroed_f32(inter, "MiniCPM5 dense_act_buf")?,
            ffn_out: zeroed_f32(h, "MiniCPM5 ffn_out")?,
            scores_buf: zeroed_f32(opts.max_seq_len, "MiniCPM5 scores")?,
            moe: MoeScratch::new(
                h,
                cfg.moe_intermediate_size,
                shared_inter,
                cfg.num_experts_per_tok,
            ),
            logits: zeroed_f32(cfg.vocab_size, "MiniCPM5 logits")?,
        };

        let pack_compiler = extract_pack_compiler_info(&reader, lm_head.first_header());
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        if let Some(io) = &io {
            io.write_dispatch_trace_header(pack_path);
        }
        if opts.verbose {
            let (rt_ver, rt_sha) = runtime_build_info();
            eprintln!(
                "  [pack-llm] loaded {} (MiniCpm5MoE, runtime=aries-ext {rt_ver}@{rt_sha}, compiler={pack_compiler}, ddr={:.2} MiB, load={load_ms:.1} ms)",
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
            kv_caches,
            final_norm,
            lm_head,
            rope,
            scratch,
            ddr_allocated_bytes: alloc.total_allocated,
            load_ms,
            pack_compiler,
        })
    }

    pub fn config(&self) -> &MiniCpm5MoEPackConfig {
        &self.cfg
    }

    pub fn arch_family(&self) -> ArchFamily {
        ArchFamily::MiniCpm5MoE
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

    pub fn reset_state(&mut self) {
        // FlatKvCache overwrites positions 0..seq_len sequentially.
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
        let eps = self.cfg.rms_norm_eps;
        let hblk = self.hadamard_blk;
        let q_dim = self.cfg.q_dim;
        let q_proj_dim = self.cfg.q_proj_out_dim;
        let kv_dim = self.cfg.kv_dim;
        let hd = self.cfg.head_dim;
        let n_heads = self.cfg.num_attention_heads;
        let attn_scale = (hd as f32).sqrt().recip();
        let inter = self.cfg.intermediate_size;
        let q_has_gate = self.cfg.q_proj_has_gate;

        let sc = &mut self.scratch;
        self.embed_tokens.decode_row_scaled(token_id, 1.0, &mut sc.hidden);

        for (l, layer) in self.layers.iter().enumerate() {
            rms_norm_into(&sc.hidden, &layer.in_ln, eps, &mut sc.xn_rot);
            if layer.att_gate_head.is_some() {
                sc.xn_raw.copy_from_slice(&sc.xn_rot);
            }
            if hblk > 1 {
                fwht_blocks_inplace(&mut sc.xn_rot, hblk);
            }

            match &layer.qkv {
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

            if let Some(ref ag) = layer.att_gate {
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
                if let Some(ref b) = layer.att_gate_bias {
                    crate::host_simd::add_inplace(&mut sc.q_gate[..q_dim], b);
                }
            }

            let (q_raw, kv_rest) = sc.qkv_buf.split_at_mut(q_proj_dim);
            let (k_part, v_rest) = kv_rest.split_at_mut(kv_dim);
            let v_part = &mut v_rest[..kv_dim];

            let q_slice: &mut [f32] = if q_has_gate {
                for h_idx in 0..n_heads {
                    let src = h_idx * 2 * hd;
                    let dst = h_idx * hd;
                    sc.q_split[dst..dst + hd].copy_from_slice(&q_raw[src..src + hd]);
                    sc.q_gate[dst..dst + hd].copy_from_slice(&q_raw[src + hd..src + 2 * hd]);
                }
                &mut sc.q_split[..q_dim]
            } else {
                &mut q_raw[..q_dim]
            };

            if let Some(ref qn) = layer.q_norm {
                rms_norm_heads_inplace(q_slice, qn, eps);
            }
            if let Some(ref kn) = layer.k_norm {
                rms_norm_heads_inplace(k_part, kn, eps);
            }
            self.rope.apply_inplace(q_slice, pos);
            self.rope.apply_inplace(k_part, pos);
            let kv = &mut self.kv_caches[l];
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
            if q_has_gate || layer.att_gate.is_some() {
                for (a, &g) in sc.attn_buf[..q_dim].iter_mut().zip(&sc.q_gate[..q_dim]) {
                    *a *= sigmoid_f32(g);
                }
            } else if let Some(ref hg) = layer.att_gate_head {
                for h_idx in 0..n_heads {
                    let row = &hg[h_idx * h..(h_idx + 1) * h];
                    let mut dot = crate::host_simd::dot_f32(&sc.xn_raw[..h], row);
                    if let Some(ref b) = layer.att_gate_bias {
                        dot += b[h_idx];
                    }
                    let g = sigmoid_f32(dot);
                    for a in &mut sc.attn_buf[h_idx * hd..(h_idx + 1) * hd] {
                        *a *= g;
                    }
                }
            }
            apply_prep_inplace(&mut sc.attn_buf[..q_dim], hblk, layer.o_smooth_inv.as_deref());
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
            crate::host_simd::add_inplace(&mut sc.hidden[..h], &sc.o_buf[..h]);

            // Post-attention norm (keep unrotated `xn_raw` for MoE host router).
            rms_norm_into(&sc.hidden, &layer.post_ln, eps, &mut sc.xn_raw);
            sc.xn_rot.copy_from_slice(&sc.xn_raw);
            if hblk > 1 {
                fwht_blocks_inplace(&mut sc.xn_rot, hblk);
            }

            match &layer.ffn {
                MiniCpm5Ffn::Dense {
                    gate_up,
                    down_proj,
                    down_smooth_inv,
                } => {
                    match gate_up {
                        MlpGateUp::Fused(gu) => {
                            run_sharded_proj::<TRACE>(
                                gu,
                                &sc.xn_rot,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut sc.dense_gu_buf[..2 * inter],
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
                                &mut sc.dense_gu_buf[..inter],
                                npu_ns,
                            )?;
                            run_sharded_proj::<TRACE>(
                                up,
                                &sc.xn_rot,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut sc.dense_gu_buf[inter..2 * inter],
                                npu_ns,
                            )?;
                        }
                    }
                    crate::host_simd::silu_mul_into(
                        &sc.dense_gu_buf[..inter],
                        &sc.dense_gu_buf[inter..2 * inter],
                        &mut sc.dense_act_buf[..inter],
                    );
                    apply_prep_inplace(
                        &mut sc.dense_act_buf[..inter],
                        hblk,
                        down_smooth_inv.as_deref(),
                    );
                    run_sharded_proj::<TRACE>(
                        down_proj,
                        &sc.dense_act_buf[..inter],
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.ffn_out[..h],
                        npu_ns,
                    )?;
                }
                MiniCpm5Ffn::Moe(moe) => {
                    moe.forward_token::<TRACE>(
                        &sc.xn_raw,
                        &sc.xn_rot,
                        hblk,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.moe,
                        &mut sc.ffn_out[..h],
                        npu_ns,
                    )?;
                }
            }
            crate::host_simd::add_inplace(&mut sc.hidden[..h], &sc.ffn_out[..h]);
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
        self.reset_state();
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
            arch_family: format!("{:?}", ArchFamily::MiniCpm5MoE),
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
            let v = (((idx as u32).wrapping_mul(37).wrapping_add(u32::from(seed) * 13) % 7) as i8)
                - 3;
            *b = v as u8;
        }
        let mut prm = vec![0u8; oc_blk * 512];
        for blk in 0..oc_blk {
            let base = blk * 512;
            prm[base + 192..base + 256].fill(1);
            prm[base + 320..base + 384].fill(1);
            prm[base + 496] = 23;
        }
        (weg, prm)
    }

    #[test]
    fn minicpm5_moe_pack_runs_cpu_sim_and_mock_with_dynamic_expert_offset_dispatch() {
        let (h, inter, moe_inter, n_heads, n_kv, hd, vocab) =
            (64usize, 128usize, 64usize, 2usize, 1usize, 32usize, 64usize);
        let q_dim = n_heads * hd;
        let q_proj_out = q_dim;
        let kv_dim = n_kv * hd;
        let n_experts = 4usize;

        let embed: Vec<f32> = (0..vocab * h)
            .map(|i| (((i * 29 + 3) % 89) as f32 - 44.0) * 0.02)
            .collect();
        let ones_h = vec![1.0f32; h];
        let router_w: Vec<f32> = (0..n_experts * h)
            .map(|i| (((i * 19 + 5) % 41) as f32 - 20.0) * 0.03)
            .collect();

        let mk_mxq = |ic: usize, oc: usize, seed: u8| {
            let (w, p) = make_weg_prm(ic, oc, seed);
            build_synthetic_i8_mxq(ic, oc, &w, &p, &[1.0 / 127.0])
        };

        // Build 4-expert contiguous slabs for layer 1 up (64 -> 128) and down (64 -> 64).
        let mut up_weg = Vec::new();
        let mut up_prm = Vec::new();
        let mut dn_weg = Vec::new();
        let mut dn_prm = Vec::new();
        for e in 0..n_experts {
            let (uw, up) = make_weg_prm(h, 2 * moe_inter, 40 + e as u8);
            up_weg.extend_from_slice(&uw);
            up_prm.extend_from_slice(&up);
            let (dw, dp) = make_weg_prm(moe_inter, h, 80 + e as u8);
            dn_weg.extend_from_slice(&dw);
            dn_prm.extend_from_slice(&dp);
        }
        let (up_w0, up_p0) = make_weg_prm(h, 2 * moe_inter, 40);
        let (dn_w0, dn_p0) = make_weg_prm(moe_inter, h, 80);
        let up_tmpl = build_synthetic_i8_mxq(h, 2 * moe_inter, &up_w0, &up_p0, &[1.0 / 127.0]);
        let dn_tmpl = build_synthetic_i8_mxq(moe_inter, h, &dn_w0, &dn_p0, &[1.0 / 127.0]);

        let moe_meta = MoeLayerMeta {
            version: 1,
            num_experts: n_experts,
            top_k: 2,
            moe_intermediate_size: moe_inter,
            shared_intermediate_size: moe_inter,
            routed_scaling_factor: 3.66,
            norm_topk_prob: true,
            scoring: RouterScoring::SigmoidWithBiasTopK,
            activation: MoeActivation::swiglu(),
            up_bank: MoeBankMeta {
                k: h,
                n: 2 * moe_inter,
                groups: vec![MoeGroupMeta {
                    bits: 8,
                    template_mxq: "layer_01_moe_gate_up_g0_tmpl.mxq".into(),
                    expert_ids: vec![0, 1, 2, 3],
                    weg_entries: [Some("layer_01_moe_gate_up_g0_weg_b0".into()), None, None, None],
                    weg_per_expert_bytes: [up_w0.len(), 0, 0, 0],
                    prm_entry: "layer_01_moe_gate_up_g0_prm".into(),
                    prm_per_expert_bytes: up_p0.len(),
                    out_scales_entry: "layer_01_moe_gate_up_g0_out_scales".into(),
                    out_scales_per_expert: 1,
                    max_w_l2_entry: "layer_01_moe_gate_up_g0_max_w_l2".into(),
                }],
            },
            down_bank: MoeBankMeta {
                k: moe_inter,
                n: h,
                groups: vec![MoeGroupMeta {
                    bits: 8,
                    template_mxq: "layer_01_moe_down_g0_tmpl.mxq".into(),
                    expert_ids: vec![0, 1, 2, 3],
                    weg_entries: [Some("layer_01_moe_down_g0_weg_b0".into()), None, None, None],
                    weg_per_expert_bytes: [dn_w0.len(), 0, 0, 0],
                    prm_entry: "layer_01_moe_down_g0_prm".into(),
                    prm_per_expert_bytes: dn_p0.len(),
                    out_scales_entry: "layer_01_moe_down_g0_out_scales".into(),
                    out_scales_per_expert: 1,
                    max_w_l2_entry: "layer_01_moe_down_g0_max_w_l2".into(),
                }],
            },
        };

        let cfg = json!({
            "architectures": ["MiniCPM5MoEForCausalLM"],
            "model_type": "minicpm5_moe",
            "hidden_size": h,
            "intermediate_size": inter,
            "moe_intermediate_size": moe_inter,
            "num_hidden_layers": 2,
            "first_k_dense_replace": 1,
            "n_routed_experts": n_experts,
            "num_experts_per_tok": 2,
            "n_shared_experts": 1,
            "routed_scaling_factor": 3.66,
            "use_gated_attention": true,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv,
            "head_dim": hd,
            "vocab_size": vocab,
            "rope_theta": 5000000.0,
            "rms_norm_eps": 1e-6,
            "bos_token_id": 0,
            "eos_token_id": [1]
        });

        let entries = vec![
            SynthEntry::tensor("embed_tokens", vec![vocab as u64, h as u64], &embed),
            // Layer 0 (dense)
            SynthEntry::tensor("layer_00_input_layernorm", vec![h as u64], &ones_h),
            SynthEntry::mxq("layer_00_qkv_proj.mxq", mk_mxq(h, q_proj_out + 2 * kv_dim, 1)),
            SynthEntry::mxq("layer_00_att_gate.mxq", mk_mxq(h, q_dim, 11)),
            SynthEntry::mxq("layer_00_o_proj.mxq", mk_mxq(q_dim, h, 2)),
            SynthEntry::tensor("layer_00_post_attention_layernorm", vec![h as u64], &ones_h),
            SynthEntry::mxq("layer_00_gate_up_proj.mxq", mk_mxq(h, 2 * inter, 3)),
            SynthEntry::mxq("layer_00_down_proj.mxq", mk_mxq(inter, h, 4)),
            // Layer 1 (MoE + shared expert)
            SynthEntry::tensor("layer_01_input_layernorm", vec![h as u64], &ones_h),
            SynthEntry::mxq("layer_01_qkv_proj.mxq", mk_mxq(h, q_proj_out + 2 * kv_dim, 5)),
            SynthEntry::mxq("layer_01_att_gate.mxq", mk_mxq(h, q_dim, 12)),
            SynthEntry::mxq("layer_01_o_proj.mxq", mk_mxq(q_dim, h, 6)),
            SynthEntry::tensor("layer_01_post_attention_layernorm", vec![h as u64], &ones_h),
            SynthEntry::config_json(
                "layer_01_moe_meta.json",
                &serde_json::to_value(&moe_meta).unwrap(),
            ),
            SynthEntry::tensor(
                "layer_01_moe_router_w",
                vec![n_experts as u64, h as u64],
                &router_w,
            ),
            SynthEntry::mxq(
                "layer_01_shared_gate_up_proj.mxq",
                mk_mxq(h, 2 * moe_inter, 7),
            ),
            SynthEntry::mxq("layer_01_shared_down_proj.mxq", mk_mxq(moe_inter, h, 8)),
            SynthEntry::mxq("layer_01_moe_gate_up_g0_tmpl.mxq", up_tmpl),
            SynthEntry::raw_bytes("layer_01_moe_gate_up_g0_weg_b0", up_weg),
            SynthEntry::raw_bytes("layer_01_moe_gate_up_g0_prm", up_prm),
            SynthEntry::tensor(
                "layer_01_moe_gate_up_g0_out_scales",
                vec![n_experts as u64],
                &vec![1.0 / 127.0; n_experts],
            ),
            SynthEntry::tensor(
                "layer_01_moe_gate_up_g0_max_w_l2",
                vec![n_experts as u64],
                &vec![8.0; n_experts],
            ),
            SynthEntry::mxq("layer_01_moe_down_g0_tmpl.mxq", dn_tmpl),
            SynthEntry::raw_bytes("layer_01_moe_down_g0_weg_b0", dn_weg),
            SynthEntry::raw_bytes("layer_01_moe_down_g0_prm", dn_prm),
            SynthEntry::tensor(
                "layer_01_moe_down_g0_out_scales",
                vec![n_experts as u64],
                &vec![1.0 / 127.0; n_experts],
            ),
            SynthEntry::tensor(
                "layer_01_moe_down_g0_max_w_l2",
                vec![n_experts as u64],
                &vec![8.0; n_experts],
            ),
            // Head
            SynthEntry::tensor("final_norm", vec![h as u64], &ones_h),
            SynthEntry::mxq("lm_head.mxq", mk_mxq(h, vocab, 9)),
        ];

        let pack = write_synthetic_pack(ArchFamily::MiniCpm5MoE, cfg, 0, &entries);
        let prompt = [2u32, 7, 13, 21];

        // 1. Unified PackLlmRunner on CpuSim.
        let mut runner = PackLlmRunner::load(
            &pack.0,
            PackLlmOptions {
                backend: PackBackend::CpuSim,
                max_seq_len: 16,
                ..PackLlmOptions::default()
            },
        )
        .unwrap();
        assert_eq!(runner.arch_family(), ArchFamily::MiniCpm5MoE);
        let logits = runner.eval_prompt_logits(&prompt).unwrap();
        assert_eq!(logits.len(), prompt.len() * vocab);
        assert!(logits.iter().all(|v| v.is_finite()));
        let rep = runner.generate_ids(&prompt, 3, false).unwrap();
        assert_eq!(rep.generated_tokens, 3);

        // 2. Unified PackLlmRunner on Mock (verifies 4-bank DDR allocation + dynamic offset dispatch).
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
