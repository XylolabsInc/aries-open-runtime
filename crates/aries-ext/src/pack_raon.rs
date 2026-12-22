// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! `.mxqpack` (`MXQP` v2) multi-core LLM runner for KRAFTON `Raon-1-nano` on Mobilint ARIES
//! (`MLA100`), supporting 4-stream `Raon_mHC`, hybrid 18 RDA (short conv + V-first delta rule)
//! and 6 NoPE gated MLA layers, SwiGLU MLP, and Per-Layer Embeddings across `Device`, `Mock`, and
//! `CpuSim` backends.

use std::ops::ControlFlow;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use aries_ioctl::{AriesDevice, CoreSelection, LockCoreMode};
use aries_rt::{AriesRuntime, SimpleTokenizer};
use serde::Deserialize;

use crate::archive::MxqPackArchive;
use crate::error::{ExtRuntimeError, Result};
use crate::pack_chat::{ChatTemplate, PackChatTemplate, extend_generation_eos};
use crate::pack_llm::{
    BankAllocator, DispatchTraceFile, HostTable, PackBackend, PackGenReport, PackLlmOptions,
    ShardedProj, SharedIoArena, TokenSink, checked_dimension, extract_pack_compiler_info,
    fwht_blocks_inplace, load_sharded_proj, pack_batched_arena_requirements,
    parse_hadamard_max_block, prompt_logits_buffer, read_host_f32, read_host_table, rms_norm_into,
    run_sharded_argmax, run_sharded_proj, run_sharded_proj_batched, runtime_build_info,
    top5_logits, validate_length, zeroed_f32,
};
use crate::portable_math::{
    portable_exp_f32, portable_exp_f64, portable_ln_f32, portable_tanh_f32,
};
use crate::schema::ArchFamily;

// ============================================================================
// Portable Scalar Ops & Raon_mHC Math
// ============================================================================

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + portable_exp_f32(-x))
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + portable_exp_f32(-x))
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
fn logsigmoid_f32(x: f32) -> f32 {
    -softplus_f32(-x)
}

#[inline]
fn gelu_tanh_f32(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const COEFF: f32 = 0.044_715;
    0.5 * x * (1.0 + portable_tanh_f32(SQRT_2_OVER_PI * (x + COEFF * x * x * x)))
}

fn helmert_basis(n: usize) -> Vec<f32> {
    let nm = n - 1;
    let mut q = vec![0.0f32; n * nm];
    for k in 1..n {
        let denom = ((k * (k + 1)) as f32).sqrt();
        for r in 0..k {
            q[r * nm + (k - 1)] = 1.0 / denom;
        }
        q[k * nm + (k - 1)] = -(k as f32) / denom;
    }
    q
}

fn mhc_chart_b(n: usize) -> Vec<f32> {
    let mut b = vec![0.5 / (n as f32); n * n];
    for i in 0..n {
        b[i * n + i] += 0.5;
    }
    b
}

// ============================================================================
// Configuration
// ============================================================================

fn default_mla_latent_eps() -> f32 {
    1e-6
}
fn default_mhc_streams() -> usize {
    4
}
fn default_mhc_post_factor() -> f32 {
    2.0
}
fn default_mhc_selector_eps() -> f32 {
    1e-5
}
fn default_rda_decay_rank() -> usize {
    128
}

#[derive(Debug, Clone, Deserialize)]
struct RaonPackConfig {
    model_name: String,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    #[allow(dead_code)]
    head_dim: usize,
    vocab_size: usize,
    max_position_embeddings: usize,
    rms_norm_eps: f32,
    #[serde(default = "default_mla_latent_eps")]
    mla_latent_norm_eps: f32,
    bos_token_id: Option<u32>,
    eos_token_ids: Vec<u32>,
    q_lora_rank: usize,
    kv_lora_rank: usize,
    qk_nope_head_dim: usize,
    qk_rope_head_dim: usize,
    v_head_dim: usize,
    mla_use_output_gate: bool,
    rda_num_heads: usize,
    rda_head_dim: usize,
    rda_conv_kernel_size: usize,
    #[serde(default = "default_rda_decay_rank")]
    rda_decay_rank: usize,
    rda_gate_lower_bound: Option<f32>,
    layer_is_rda: Vec<bool>,
    #[serde(default = "default_mhc_streams")]
    raon_mhc_streams: usize,
    #[serde(default = "default_mhc_post_factor")]
    raon_mhc_post_factor: f32,
    #[serde(default = "default_mhc_selector_eps")]
    raon_mhc_selector_eps: f32,
    #[serde(default)]
    per_layer_embedding_dim: usize,
}

impl RaonPackConfig {
    fn from_pack(reader: &MxqPackArchive) -> Result<Self> {
        let raw = reader.read_entry("raon1_nano_config.json")?;
        let cfg: Self = serde_json::from_slice(&raw)
            .map_err(|e| ExtRuntimeError::Validation(format!("raon1_nano_config.json: {e}")))?;
        if cfg.hidden_size == 0 || cfg.num_hidden_layers == 0 || cfg.raon_mhc_streams < 2 {
            return Err(ExtRuntimeError::Validation(
                "invalid raon1_nano_config.json dimensions".into(),
            ));
        }
        Ok(cfg)
    }

    #[inline]
    fn is_rda(&self, l: usize) -> bool {
        self.layer_is_rda.get(l).copied().unwrap_or(false)
    }
    #[inline]
    fn rda_proj_size(&self) -> usize {
        self.rda_num_heads * self.rda_head_dim
    }
    #[inline]
    fn mla_q_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }
    #[inline]
    fn mla_q_dim(&self) -> usize {
        self.num_attention_heads * self.mla_q_head_dim()
    }
    #[inline]
    fn mla_kv_b_dim(&self) -> usize {
        self.num_attention_heads * (self.qk_nope_head_dim + self.v_head_dim)
    }
    #[inline]
    fn mla_v_dim(&self) -> usize {
        self.num_attention_heads * self.v_head_dim
    }
    #[inline]
    fn mla_in_proj_dim(&self) -> usize {
        self.q_lora_rank
            + self.kv_lora_rank
            + self.qk_rope_head_dim
            + if self.mla_use_output_gate {
                self.mla_v_dim()
            } else {
                0
            }
    }
    #[inline]
    fn has_ple(&self) -> bool {
        self.per_layer_embedding_dim > 0
    }

    fn arena_requirements(&self, reader: &MxqPackArchive) -> Result<(usize, usize)> {
        let h = self.hidden_size;
        let inter = self.intermediate_size;
        let ps = self.rda_proj_size();
        let ple_total = checked_dimension(
            self.num_hidden_layers
                .checked_mul(self.per_layer_embedding_dim),
            "raon ple_total",
        )?;
        let max_in_single = h
            .max(inter)
            .max(ps)
            .max(self.mla_v_dim())
            .max(self.q_lora_rank)
            .max(self.kv_lora_rank)
            .max(self.per_layer_embedding_dim);
        let max_out_single = h
            .max(2 * inter)
            .max(4 * ps)
            .max(self.mla_in_proj_dim())
            .max(self.mla_q_dim())
            .max(self.mla_kv_b_dim())
            .max(ple_total)
            .max(self.vocab_size);
        pack_batched_arena_requirements(reader, max_in_single, max_out_single)
    }
}

pub(crate) fn raon_arena_requirements(reader: &MxqPackArchive) -> Result<(usize, usize)> {
    let cfg = RaonPackConfig::from_pack(reader)?;
    cfg.arena_requirements(reader)
}

// ============================================================================
// Layer & State Structures
// ============================================================================

struct MhcSite {
    weight: Vec<f32>,
    alpha_pre: f32,
    alpha_post: f32,
    alpha_z: f32,
    eta: f32,
    b_pre: Vec<f32>,
    b_post: Vec<f32>,
    b_z: Vec<f32>,
}

impl MhcSite {
    fn load(reader: &MxqPackArchive, prefix: &str, n: usize, c: usize) -> Result<Self> {
        let nm = n - 1;
        let rows = 2 * n + nm * nm;
        let weight = read_host_f32(reader, &format!("{prefix}_w"))?;
        validate_length(
            &format!("{prefix}_w"),
            "element",
            weight.len(),
            rows * n * c,
        )?;
        let p = read_host_f32(reader, &format!("{prefix}_params"))?;
        validate_length(
            &format!("{prefix}_params"),
            "element",
            p.len(),
            4 + 2 * n + nm * nm,
        )?;
        Ok(Self {
            weight,
            alpha_pre: p[0],
            alpha_post: p[1],
            alpha_z: p[2],
            eta: p[3],
            b_pre: p[4..4 + n].to_vec(),
            b_post: p[4 + n..4 + 2 * n].to_vec(),
            b_z: p[4 + 2 * n..4 + 2 * n + nm * nm].to_vec(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn route(
        &self,
        stream_flat: &[f32],
        n: usize,
        eps: f32,
        post_factor: f32,
        helmert: &[f32],
        chart_b: &[f32],
        h_pre: &mut [f32],
        h_post: &mut [f32],
        h_res: &mut [f32],
    ) {
        let nc = stream_flat.len();
        let nm = n - 1;
        let rows = 2 * n + nm * nm;
        let mean_sq = crate::host_simd::dot_f32(stream_flat, stream_flat) / (nc as f32);
        let inv = (mean_sq + eps).sqrt().recip();

        let mut z = [0.0f32; 32];
        for r in 0..rows {
            let w_row = &self.weight[r * nc..(r + 1) * nc];
            z[r] = crate::host_simd::dot_f32(w_row, stream_flat) * inv;
        }
        for i in 0..n {
            h_pre[i] = sigmoid_f32(self.alpha_pre * z[i] + self.b_pre[i]);
            h_post[i] = post_factor * sigmoid_f32(self.alpha_post * z[n + i] + self.b_post[i]);
        }
        let mut t_z = [0.0f32; 16];
        for k in 0..nm * nm {
            t_z[k] = self.alpha_z * z[2 * n + k] + self.b_z[k];
        }
        let mut qt = [0.0f32; 16];
        for i in 0..n {
            for k in 0..nm {
                let mut acc = 0.0f32;
                for m in 0..nm {
                    acc += helmert[i * nm + m] * t_z[m * nm + k];
                }
                qt[i * nm + k] = acc;
            }
        }
        let mut e = [0.0f32; 16];
        let mut rho = 0.0f32;
        for i in 0..n {
            for j in 0..n {
                let mut acc = 0.0f32;
                for k in 0..nm {
                    acc += qt[i * nm + k] * helmert[j * nm + k];
                }
                e[i * n + j] = acc;
                let ratio = -acc / chart_b[i * n + j];
                if ratio > rho {
                    rho = ratio;
                }
            }
        }
        let gamma = sigmoid_f32(self.eta);
        let inv_1p_rho = 1.0 / (1.0 + rho);
        for i in 0..n {
            for j in 0..n {
                let phi = chart_b[i * n + j] + e[i * n + j] * inv_1p_rho;
                let eye = if i == j { 1.0 } else { 0.0 };
                h_res[i * n + j] = (1.0 - gamma) * eye + gamma * phi;
            }
        }
    }
}

fn mhc_aggregate_into(stream_flat: &[f32], h_pre: &[f32], n: usize, c: usize, dst: &mut [f32]) {
    dst[..c].fill(0.0);
    for s in 0..n {
        let hp = h_pre[s];
        let src = &stream_flat[s * c..(s + 1) * c];
        for (d, &v) in dst[..c].iter_mut().zip(src.iter()) {
            *d += hp * v;
        }
    }
}

fn mhc_mix_inplace(
    stream_flat: &mut [f32],
    prev_buf: &mut [f32],
    branch_out: &[f32],
    h_post: &[f32],
    h_res: &[f32],
    n: usize,
    c: usize,
) {
    prev_buf[..n * c].copy_from_slice(&stream_flat[..n * c]);
    for i in 0..n {
        let dst = &mut stream_flat[i * c..(i + 1) * c];
        let hp = h_post[i];
        for d in 0..c {
            let mut acc = hp * branch_out[d];
            for j in 0..n {
                acc += h_res[i * n + j] * prev_buf[j * c + d];
            }
            dst[d] = acc;
        }
    }
}

struct RdaBlock {
    in_proj: ShardedProj,
    o_proj: ShardedProj,
    q_conv1d: Vec<f32>,
    k_conv1d: Vec<f32>,
    v_conv1d: Vec<f32>,
    f_a_proj: Vec<f32>,
    f_b_proj: Vec<f32>,
    b_proj: Vec<f32>,
    w_proj: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    o_norm: Vec<f32>,
}

struct MlaBlock {
    in_proj: ShardedProj,
    q_a_ln: Vec<f32>,
    kv_a_ln: Vec<f32>,
    q_b_proj: ShardedProj,
    kv_b_proj: ShardedProj,
    o_proj: ShardedProj,
}

enum RaonMixer {
    Rda(RdaBlock),
    Mla(MlaBlock),
}

struct PleGate {
    gate: ShardedProj,
    proj: ShardedProj,
    output_norm: Vec<f32>,
}

struct RaonLayer {
    in_ln: Vec<f32>,
    post_ln: Vec<f32>,
    attn_mhc: MhcSite,
    mlp_mhc: MhcSite,
    mixer: RaonMixer,
    gate_up_proj: ShardedProj,
    down_proj: ShardedProj,
    ple: Option<PleGate>,
}

struct RdaState {
    /// `[3 * proj_size * (k - 1)]`: q, k, v raw history windows.
    conv_hist: Vec<f32>,
    /// `[num_heads * head_dim * head_dim]` V-first `[vi, ki]`.
    recurrent: Vec<f32>,
}

impl RdaState {
    fn new(proj_size: usize, k: usize, num_heads: usize, head_dim: usize) -> Self {
        Self {
            conv_hist: vec![0.0f32; 3 * proj_size * k.saturating_sub(1)],
            recurrent: vec![0.0f32; num_heads * head_dim * head_dim],
        }
    }
    fn reset(&mut self) {
        self.conv_hist.fill(0.0);
        self.recurrent.fill(0.0);
    }
}

struct MlaKvCache {
    /// `[len, num_heads * (qk_nope + qk_pe)]`
    k: Vec<f32>,
    /// `[len, num_heads * v_dim]`
    v: Vec<f32>,
    k_stride: usize,
    v_stride: usize,
    len: usize,
}

impl MlaKvCache {
    fn new(k_stride: usize, v_stride: usize) -> Self {
        Self {
            k: Vec::new(),
            v: Vec::new(),
            k_stride,
            v_stride,
            len: 0,
        }
    }
    fn reset(&mut self) {
        self.k.clear();
        self.v.clear();
        self.len = 0;
    }
    fn push(&mut self, k_row: &[f32], v_row: &[f32]) {
        self.k.extend_from_slice(&k_row[..self.k_stride]);
        self.v.extend_from_slice(&v_row[..self.v_stride]);
        self.len += 1;
    }
}

enum RaonLayerState {
    Rda(RdaState),
    Mla(MlaKvCache),
}

impl RaonLayerState {
    fn reset(&mut self) {
        match self {
            Self::Rda(s) => s.reset(),
            Self::Mla(kv) => kv.reset(),
        }
    }
}

fn matvec_host(w: &[f32], rows: usize, cols: usize, x: &[f32], dst: &mut [f32]) {
    for r in 0..rows {
        dst[r] = crate::host_simd::dot_f32(&w[r * cols..(r + 1) * cols], &x[..cols]);
    }
}

fn conv1d_step_silu(
    raw_x: &[f32],
    conv_w: &[f32],
    hist: &mut [f32],
    channels: usize,
    k: usize,
    dst: &mut [f32],
) {
    let km1 = k.saturating_sub(1);
    for c in 0..channels {
        let w = &conv_w[c * k..(c + 1) * k];
        let h = &mut hist[c * km1..(c + 1) * km1];
        let mut acc = 0.0f32;
        for j in 0..km1 {
            acc += w[j] * h[j];
        }
        acc += w[km1] * raw_x[c];
        if km1 > 0 {
            h.copy_within(1..km1, 0);
            h[km1 - 1] = raw_x[c];
        }
        dst[c] = silu_f32(acc);
    }
}

// ============================================================================
// Runner
// ============================================================================

pub struct RaonPackRunner {
    pub(crate) chat_template: PackChatTemplate,
    cfg: RaonPackConfig,
    opts: PackLlmOptions,
    pack_compiler: String,
    tokenizer: Option<SimpleTokenizer>,
    hadamard_blk: usize,
    helmert: Vec<f32>,
    chart_b: Vec<f32>,
    embed_tokens: HostTable,
    embed_ple: Option<HostTable>,
    ple_proj_norm: Option<Vec<f32>>,
    ple_model_proj: Option<ShardedProj>,
    layers: Vec<RaonLayer>,
    final_norm: Vec<f32>,
    lm_head: ShardedProj,
    states: Vec<RaonLayerState>,
    dev: Option<Arc<dyn AriesDevice>>,
    io: Option<SharedIoArena>,
    ddr_allocated_bytes: u64,
    load_ms: f64,
    max_batch_rows: usize,
    /// Scratch logits buffer `[vocab_size]` reused across decode steps.
    logits_buf: Vec<f32>,
}

impl Drop for RaonPackRunner {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}

impl RaonPackRunner {
    pub(crate) fn load_with_trace_file(
        pack_path: &Path,
        opts: PackLlmOptions,
        trace_file: Option<DispatchTraceFile>,
    ) -> Result<Self> {
        let t_load = Instant::now();
        let reader = MxqPackArchive::open(pack_path)?;
        let arch = reader
            .xylo_ext()
            .xylo_arch
            .as_ref()
            .ok_or_else(|| ExtRuntimeError::Validation("mxqpack missing xylo_arch".into()))?;
        if arch.family != ArchFamily::Raon1Nano {
            return Err(ExtRuntimeError::Validation(format!(
                "expected ArchFamily::Raon1Nano in {}, got {:?}",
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

        let mut cfg = RaonPackConfig::from_pack(&reader)?;
        extend_generation_eos(&reader, &mut cfg.eos_token_ids)?;
        let chat_template = ChatTemplate::for_pack(&reader);
        let hadamard_blk = parse_hadamard_max_block(&reader)?;
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let n_s = cfg.raon_mhc_streams;
        let (max_in, max_out) = cfg.arena_requirements(&reader)?;

        let embed_tokens = read_host_table(
            &reader,
            "embed_tokens",
            "embed_tokens_scales",
            h,
            cfg.vocab_size,
        )?;
        let final_norm = read_host_f32(&reader, "final_norm")?;
        validate_length("final_norm", "element", final_norm.len(), h)?;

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

        let mut proj = |name: &str, k: usize, n: usize| -> Result<ShardedProj> {
            let p = load_sharded_proj(
                &reader,
                name,
                &opts.backend,
                dev.as_ref(),
                &mut alloc,
                io.as_ref(),
                opts.shared_io,
            )?;
            p.validate_dims(k, n, name)?;
            Ok(p)
        };

        let (embed_ple, ple_proj_norm, ple_model_proj) = if cfg.has_ple() {
            let ple_d = cfg.per_layer_embedding_dim;
            let ple_rows = checked_dimension(
                cfg.vocab_size.checked_mul(cfg.num_hidden_layers),
                "raon ple_rows",
            )?;
            let tbl = read_host_table(
                &reader,
                "embed_tokens_per_layer",
                "embed_tokens_per_layer_scales",
                ple_d,
                ple_rows,
            )?;
            let pn = read_host_f32(&reader, "per_layer_projection_norm")?;
            validate_length("per_layer_projection_norm", "element", pn.len(), ple_d)?;
            let pm = proj("ple_model_proj", h, cfg.num_hidden_layers * ple_d)?;
            (Some(tbl), Some(pn), Some(pm))
        } else {
            (None, None, None)
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut states = Vec::with_capacity(cfg.num_hidden_layers);
        let mut common_batch: Option<usize> =
            ple_model_proj.as_ref().map(ShardedProj::max_prefill_rows);

        let mut track_batch = |p: &ShardedProj| {
            let b = p.max_prefill_rows();
            common_batch = Some(match common_batch {
                Some(prev) => prev.min(b),
                None => b,
            });
        };

        for l in 0..cfg.num_hidden_layers {
            let pfx = format!("layer_{l:02}");
            let in_ln = read_host_f32(&reader, &format!("{pfx}_input_layernorm"))?;
            let post_ln = read_host_f32(&reader, &format!("{pfx}_post_attention_layernorm"))?;
            validate_length(&format!("{pfx}_input_layernorm"), "element", in_ln.len(), h)?;
            validate_length(
                &format!("{pfx}_post_attention_layernorm"),
                "element",
                post_ln.len(),
                h,
            )?;
            let attn_mhc = MhcSite::load(&reader, &format!("{pfx}_attn_mhc"), n_s, h)?;
            let mlp_mhc = MhcSite::load(&reader, &format!("{pfx}_mlp_mhc"), n_s, h)?;

            let mixer = if cfg.is_rda(l) {
                let ps = cfg.rda_proj_size();
                let nh = cfg.rda_num_heads;
                let hd = cfg.rda_head_dim;
                let ksz = cfg.rda_conv_kernel_size;
                let dr = cfg.rda_decay_rank;
                let in_proj = proj(&format!("{pfx}_rda_in_proj"), h, 4 * ps)?;
                let o_proj = proj(&format!("{pfx}_o_proj"), ps, h)?;
                track_batch(&in_proj);
                track_batch(&o_proj);
                let q_conv1d = read_host_f32(&reader, &format!("{pfx}_rda_q_conv1d"))?;
                let k_conv1d = read_host_f32(&reader, &format!("{pfx}_rda_k_conv1d"))?;
                let v_conv1d = read_host_f32(&reader, &format!("{pfx}_rda_v_conv1d"))?;
                let f_a_proj = read_host_f32(&reader, &format!("{pfx}_rda_f_a_proj"))?;
                let f_b_proj = read_host_f32(&reader, &format!("{pfx}_rda_f_b_proj"))?;
                let b_proj = read_host_f32(&reader, &format!("{pfx}_rda_b_proj"))?;
                let w_proj = read_host_f32(&reader, &format!("{pfx}_rda_w_proj"))?;
                let a_log = read_host_f32(&reader, &format!("{pfx}_rda_a_log"))?;
                let dt_bias = read_host_f32(&reader, &format!("{pfx}_rda_dt_bias"))?;
                let o_norm = read_host_f32(&reader, &format!("{pfx}_rda_o_norm"))?;
                validate_length("rda_q_conv1d", "element", q_conv1d.len(), ps * ksz)?;
                validate_length("rda_k_conv1d", "element", k_conv1d.len(), ps * ksz)?;
                validate_length("rda_v_conv1d", "element", v_conv1d.len(), ps * ksz)?;
                validate_length("rda_f_a_proj", "element", f_a_proj.len(), dr * h)?;
                validate_length("rda_f_b_proj", "element", f_b_proj.len(), ps * dr)?;
                validate_length("rda_b_proj", "element", b_proj.len(), nh * h)?;
                validate_length("rda_w_proj", "element", w_proj.len(), nh * h)?;
                validate_length("rda_a_log", "element", a_log.len(), nh)?;
                validate_length("rda_dt_bias", "element", dt_bias.len(), ps)?;
                validate_length("rda_o_norm", "element", o_norm.len(), hd)?;
                states.push(RaonLayerState::Rda(RdaState::new(ps, ksz, nh, hd)));
                RaonMixer::Rda(RdaBlock {
                    in_proj,
                    o_proj,
                    q_conv1d,
                    k_conv1d,
                    v_conv1d,
                    f_a_proj,
                    f_b_proj,
                    b_proj,
                    w_proj,
                    a_log,
                    dt_bias,
                    o_norm,
                })
            } else {
                let in_proj = proj(&format!("{pfx}_mla_in_proj"), h, cfg.mla_in_proj_dim())?;
                let q_b_proj = proj(&format!("{pfx}_q_b_proj"), cfg.q_lora_rank, cfg.mla_q_dim())?;
                let kv_b_proj = proj(
                    &format!("{pfx}_kv_b_proj"),
                    cfg.kv_lora_rank,
                    cfg.mla_kv_b_dim(),
                )?;
                let o_proj = proj(&format!("{pfx}_o_proj"), cfg.mla_v_dim(), h)?;
                track_batch(&in_proj);
                track_batch(&q_b_proj);
                track_batch(&kv_b_proj);
                track_batch(&o_proj);
                let q_a_ln = read_host_f32(&reader, &format!("{pfx}_q_a_layernorm"))?;
                let kv_a_ln = read_host_f32(&reader, &format!("{pfx}_kv_a_layernorm"))?;
                validate_length("q_a_layernorm", "element", q_a_ln.len(), cfg.q_lora_rank)?;
                validate_length("kv_a_layernorm", "element", kv_a_ln.len(), cfg.kv_lora_rank)?;
                states.push(RaonLayerState::Mla(MlaKvCache::new(
                    cfg.mla_q_dim(),
                    cfg.mla_v_dim(),
                )));
                RaonMixer::Mla(MlaBlock {
                    in_proj,
                    q_a_ln,
                    kv_a_ln,
                    q_b_proj,
                    kv_b_proj,
                    o_proj,
                })
            };

            let gate_up_proj = proj(&format!("{pfx}_gate_up_proj"), h, 2 * inter)?;
            let down_proj = proj(&format!("{pfx}_down_proj"), inter, h)?;
            track_batch(&gate_up_proj);
            track_batch(&down_proj);

            let ple = if cfg.has_ple() {
                let ple_d = cfg.per_layer_embedding_dim;
                let gate = proj(&format!("{pfx}_ple_gate"), h, ple_d)?;
                let pp = proj(&format!("{pfx}_ple_proj"), ple_d, h)?;
                track_batch(&gate);
                track_batch(&pp);
                let output_norm = read_host_f32(&reader, &format!("{pfx}_ple_output_norm"))?;
                validate_length("ple_output_norm", "element", output_norm.len(), h)?;
                Some(PleGate {
                    gate,
                    proj: pp,
                    output_norm,
                })
            } else {
                None
            };

            layers.push(RaonLayer {
                in_ln,
                post_ln,
                attn_mhc,
                mlp_mhc,
                mixer,
                gate_up_proj,
                down_proj,
                ple,
            });
        }

        let lm_head = proj("lm_head", h, cfg.vocab_size)?;
        let ddr_allocated_bytes = alloc.total_allocated;
        let pack_compiler = extract_pack_compiler_info(&reader, lm_head.first_header());
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        let max_batch_rows = common_batch.unwrap_or(1);

        Ok(Self {
            helmert: helmert_basis(n_s),
            chart_b: mhc_chart_b(n_s),
            logits_buf: zeroed_f32(cfg.vocab_size, "raon logits")?,
            cfg,
            chat_template,
            opts,
            pack_compiler,
            tokenizer,
            hadamard_blk,
            embed_tokens,
            embed_ple,
            ple_proj_norm,
            ple_model_proj,
            layers,
            final_norm,
            lm_head,
            states,
            dev,
            io,
            ddr_allocated_bytes,
            load_ms,
            max_batch_rows,
        })
    }

    #[cfg(test)]
    pub(crate) fn io_phys(&self) -> Option<(u64, u64)> {
        self.io.as_ref().map(SharedIoArena::phys)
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
        self.io.as_mut().map_or(Ok(()), |io| io.shutdown())
    }

    pub fn format_chat_prompt(&self, user_prompt: &str, thought_stub: Option<bool>) -> String {
        ChatTemplate::or_general(&self.chat_template, ArchFamily::Raon1Nano).render(
            user_prompt,
            thought_stub,
            None,
        )
    }

    pub fn reset_state(&mut self) {
        for s in &mut self.states {
            s.reset();
        }
    }

    fn prep_rows(&self, buf: &mut [f32], rows: usize, dim: usize) {
        if self.hadamard_blk > 1 {
            for r in 0..rows {
                fwht_blocks_inplace(&mut buf[r * dim..(r + 1) * dim], self.hadamard_blk);
            }
        }
    }

    /// Run a chunk of `T` tokens (`1 <= T <= max_batch_rows`) through all layers, updating
    /// recurrent RDA states and MLA KV caches, returning final normalized hidden states `[T * H]`.
    fn forward_chunk(&mut self, token_ids: &[u32], npu_ns: &mut u64) -> Result<Vec<f32>> {
        let t_len = token_ids.len();
        let h = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let n_l = self.cfg.num_hidden_layers;
        let n_s = self.cfg.raon_mhc_streams;
        let use_batch = t_len > 1 && self.max_batch_rows > 1;
        let timeout_ms = self.opts.timeout_ms;

        let hadamard_blk = self.hadamard_blk;
        let prep_rows_fn = |buf: &mut [f32], rows: usize, dim: usize| {
            if hadamard_blk > 1 {
                for r in 0..rows {
                    fwht_blocks_inplace(&mut buf[r * dim..(r + 1) * dim], hadamard_blk);
                }
            }
        };

        // 1. Embeddings -> streams `[t_len, n_s * h]`
        let mut embeds = vec![0.0f32; t_len * h];
        let mut streams = vec![0.0f32; t_len * n_s * h];
        for (t, &tid) in token_ids.iter().enumerate() {
            let erow = &mut embeds[t * h..(t + 1) * h];
            self.embed_tokens.decode_row_scaled(tid as usize, 1.0, erow);
            for s in 0..n_s {
                streams[t * n_s * h + s * h..t * n_s * h + (s + 1) * h].copy_from_slice(erow);
            }
        }

        // 2. Global PLE `[t_len, n_l * ple_d]`
        let ple_all = if self.cfg.has_ple() {
            let ple_d = self.cfg.per_layer_embedding_dim;
            let total_ple = n_l * ple_d;
            let mut x_in = embeds.clone();
            prep_rows_fn(&mut x_in, t_len, h);
            let mut proj_raw = vec![0.0f32; t_len * total_ple];
            let pm = self.ple_model_proj.as_ref().unwrap();
            if use_batch {
                run_sharded_proj_batched::<false>(
                    pm,
                    t_len,
                    &x_in,
                    &self.opts.backend,
                    self.dev.as_ref(),
                    self.io.as_mut(),
                    timeout_ms,
                    &mut proj_raw,
                    npu_ns,
                )?;
            } else {
                for t in 0..t_len {
                    run_sharded_proj::<false>(
                        pm,
                        &x_in[t * h..(t + 1) * h],
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        timeout_ms,
                        &mut proj_raw[t * total_ple..(t + 1) * total_ple],
                        npu_ns,
                    )?;
                }
            }
            let tbl = self.embed_ple.as_ref().unwrap();
            let pnorm = self.ple_proj_norm.as_ref().unwrap();
            let scale_tbl = (ple_d as f32).sqrt();
            let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
            let mut out = vec![0.0f32; t_len * total_ple];
            let mut tbl_row = vec![0.0f32; ple_d];
            let mut normed = vec![0.0f32; ple_d];
            for (t, &tid) in token_ids.iter().enumerate() {
                let tok_idx = (tid as usize) % self.cfg.vocab_size;
                for l in 0..n_l {
                    let off = t * total_ple + l * ple_d;
                    rms_norm_into(
                        &proj_raw[off..off + ple_d],
                        pnorm,
                        self.cfg.rms_norm_eps,
                        &mut normed,
                    );
                    tbl.decode_row_scaled(tok_idx * n_l + l, scale_tbl, &mut tbl_row);
                    for d in 0..ple_d {
                        out[off + d] = (normed[d] + tbl_row[d]) * inv_sqrt2;
                    }
                }
            }
            Some(out)
        } else {
            None
        };

        // Per-layer reusable work buffers
        let mut h_pre_all = vec![0.0f32; t_len * n_s];
        let mut h_post_all = vec![0.0f32; t_len * n_s];
        let mut h_res_all = vec![0.0f32; t_len * n_s * n_s];
        let mut agg_tmp = vec![0.0f32; h];
        let mut branch_in = vec![0.0f32; t_len * h];
        let mut branch_in_prep = vec![0.0f32; t_len * h];
        let mut branch_out = vec![0.0f32; t_len * h];
        let mut prev_stream = vec![0.0f32; n_s * h];

        for l in 0..n_l {
            let layer = &self.layers[l];

            // Attention Raon_mHC route + aggregate + input_layernorm
            for t in 0..t_len {
                let st = &streams[t * n_s * h..(t + 1) * n_s * h];
                layer.attn_mhc.route(
                    st,
                    n_s,
                    self.cfg.raon_mhc_selector_eps,
                    self.cfg.raon_mhc_post_factor,
                    &self.helmert,
                    &self.chart_b,
                    &mut h_pre_all[t * n_s..(t + 1) * n_s],
                    &mut h_post_all[t * n_s..(t + 1) * n_s],
                    &mut h_res_all[t * n_s * n_s..(t + 1) * n_s * n_s],
                );
                mhc_aggregate_into(st, &h_pre_all[t * n_s..(t + 1) * n_s], n_s, h, &mut agg_tmp);
                rms_norm_into(
                    &agg_tmp,
                    &layer.in_ln,
                    self.cfg.rms_norm_eps,
                    &mut branch_in[t * h..(t + 1) * h],
                );
            }
            branch_in_prep.copy_from_slice(&branch_in);
            prep_rows_fn(&mut branch_in_prep, t_len, h);

            match (&layer.mixer, &mut self.states[l]) {
                (RaonMixer::Rda(rda), RaonLayerState::Rda(state)) => {
                    let ps = self.cfg.rda_proj_size();
                    let nh = self.cfg.rda_num_heads;
                    let hd = self.cfg.rda_head_dim;
                    let ksz = self.cfg.rda_conv_kernel_size;
                    let dr = self.cfg.rda_decay_rank;
                    let km1 = ksz.saturating_sub(1);

                    let mut rda_in = vec![0.0f32; t_len * 4 * ps];
                    if use_batch {
                        run_sharded_proj_batched::<false>(
                            &rda.in_proj,
                            t_len,
                            &branch_in_prep,
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            timeout_ms,
                            &mut rda_in,
                            npu_ns,
                        )?;
                    } else {
                        for t in 0..t_len {
                            run_sharded_proj::<false>(
                                &rda.in_proj,
                                &branch_in_prep[t * h..(t + 1) * h],
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                timeout_ms,
                                &mut rda_in[t * 4 * ps..(t + 1) * 4 * ps],
                                npu_ns,
                            )?;
                        }
                    }

                    let mut o_in = vec![0.0f32; t_len * ps];
                    let mut q_c = vec![0.0f32; ps];
                    let mut k_c = vec![0.0f32; ps];
                    let mut v_c = vec![0.0f32; ps];
                    let mut fa = vec![0.0f32; dr];
                    let mut decay_raw = vec![0.0f32; ps];
                    let mut beta_raw = vec![0.0f32; nh];
                    let mut rda_delta = vec![0.0f32; nh];
                    let mut q_u = vec![0.0f32; hd];
                    let mut k_u = vec![0.0f32; hd];
                    let mut alpha = vec![0.0f32; hd];
                    let mut out_h = vec![0.0f32; hd];
                    let mut normed_h = vec![0.0f32; hd];
                    let q_scale = (hd as f32).sqrt().recip();
                    let hist_stride = ps * km1;

                    for t in 0..t_len {
                        let row = &rda_in[t * 4 * ps..(t + 1) * 4 * ps];
                        let (q_hist, rest) = state.conv_hist.split_at_mut(hist_stride);
                        let (k_hist, v_hist) = rest.split_at_mut(hist_stride);
                        conv1d_step_silu(&row[0..ps], &rda.q_conv1d, q_hist, ps, ksz, &mut q_c);
                        conv1d_step_silu(
                            &row[ps..2 * ps],
                            &rda.k_conv1d,
                            k_hist,
                            ps,
                            ksz,
                            &mut k_c,
                        );
                        conv1d_step_silu(
                            &row[2 * ps..3 * ps],
                            &rda.v_conv1d,
                            v_hist,
                            ps,
                            ksz,
                            &mut v_c,
                        );

                        let bi = &branch_in[t * h..(t + 1) * h];
                        matvec_host(&rda.f_a_proj, dr, h, bi, &mut fa);
                        matvec_host(&rda.f_b_proj, ps, dr, &fa, &mut decay_raw);
                        matvec_host(&rda.b_proj, nh, h, bi, &mut beta_raw);
                        matvec_host(&rda.w_proj, nh, h, bi, &mut rda_delta);

                        for head in 0..nh {
                            let off = head * hd;
                            let qh = &q_c[off..off + hd];
                            let kh = &k_c[off..off + hd];
                            let vh = &v_c[off..off + hd];
                            let gh = &row[3 * ps + off..3 * ps + off + hd];

                            let qn = crate::host_simd::dot_f32(qh, qh).sqrt().max(1e-6);
                            let kn = crate::host_simd::dot_f32(kh, kh).sqrt().max(1e-6);
                            let q_mul = q_scale / qn;
                            let k_mul = 1.0 / kn;
                            for j in 0..hd {
                                q_u[j] = qh[j] * q_mul;
                                k_u[j] = kh[j] * k_mul;
                            }
                            let a_exp = portable_exp_f32(rda.a_log[head]);
                            for j in 0..hd {
                                let scaled = a_exp * (decay_raw[off + j] + rda.dt_bias[off + j]);
                                let la = match self.cfg.rda_gate_lower_bound {
                                    Some(lb) => lb * sigmoid_f32(scaled),
                                    None => -softplus_f32(scaled),
                                };
                                alpha[j] = portable_exp_f32(la);
                            }
                            let br = beta_raw[head];
                            let beta = sigmoid_f32(br);
                            let ratio = portable_exp_f32(
                                logsigmoid_f32(br + rda_delta[head]) - logsigmoid_f32(br),
                            );

                            let st_h = &mut state.recurrent[head * hd * hd..(head + 1) * hd * hd];
                            for vi in 0..hd {
                                let srow = &mut st_h[vi * hd..(vi + 1) * hd];
                                let mut pred = 0.0f32;
                                for ki in 0..hd {
                                    let s = srow[ki] * alpha[ki];
                                    srow[ki] = s;
                                    pred += s * k_u[ki];
                                }
                                let scale_err = beta * (vh[vi] * ratio - pred);
                                let mut acc = 0.0f32;
                                for ki in 0..hd {
                                    let s = srow[ki] + scale_err * k_u[ki];
                                    srow[ki] = s;
                                    acc += s * q_u[ki];
                                }
                                out_h[vi] = acc;
                            }
                            rms_norm_into(
                                &out_h,
                                &rda.o_norm,
                                self.cfg.rms_norm_eps,
                                &mut normed_h,
                            );
                            let dst = &mut o_in[t * ps + off..t * ps + off + hd];
                            for j in 0..hd {
                                dst[j] = normed_h[j] * sigmoid_f32(gh[j]);
                            }
                        }
                    }

                    prep_rows_fn(&mut o_in, t_len, ps);
                    if use_batch {
                        run_sharded_proj_batched::<false>(
                            &rda.o_proj,
                            t_len,
                            &o_in,
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            timeout_ms,
                            &mut branch_out,
                            npu_ns,
                        )?;
                    } else {
                        for t in 0..t_len {
                            run_sharded_proj::<false>(
                                &rda.o_proj,
                                &o_in[t * ps..(t + 1) * ps],
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                timeout_ms,
                                &mut branch_out[t * h..(t + 1) * h],
                                npu_ns,
                            )?;
                        }
                    }
                }
                (RaonMixer::Mla(mla), RaonLayerState::Mla(kv_cache)) => {
                    let ql = self.cfg.q_lora_rank;
                    let kvl = self.cfg.kv_lora_rank;
                    let qk_nope = self.cfg.qk_nope_head_dim;
                    let qk_pe = self.cfg.qk_rope_head_dim;
                    let vd = self.cfg.v_head_dim;
                    let q_hd = self.cfg.mla_q_head_dim();
                    let nh = self.cfg.num_attention_heads;
                    let mla_in_dim = self.cfg.mla_in_proj_dim();
                    let q_dim = self.cfg.mla_q_dim();
                    let kv_b_dim = self.cfg.mla_kv_b_dim();
                    let v_dim = self.cfg.mla_v_dim();

                    let mut mla_in = vec![0.0f32; t_len * mla_in_dim];
                    if use_batch {
                        run_sharded_proj_batched::<false>(
                            &mla.in_proj,
                            t_len,
                            &branch_in_prep,
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            timeout_ms,
                            &mut mla_in,
                            npu_ns,
                        )?;
                    } else {
                        for t in 0..t_len {
                            run_sharded_proj::<false>(
                                &mla.in_proj,
                                &branch_in_prep[t * h..(t + 1) * h],
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                timeout_ms,
                                &mut mla_in[t * mla_in_dim..(t + 1) * mla_in_dim],
                                npu_ns,
                            )?;
                        }
                    }

                    let mut q_lat = vec![0.0f32; t_len * ql];
                    let mut kv_lat = vec![0.0f32; t_len * kvl];
                    for t in 0..t_len {
                        let r = &mla_in[t * mla_in_dim..(t + 1) * mla_in_dim];
                        rms_norm_into(
                            &r[0..ql],
                            &mla.q_a_ln,
                            self.cfg.mla_latent_norm_eps,
                            &mut q_lat[t * ql..(t + 1) * ql],
                        );
                        rms_norm_into(
                            &r[ql..ql + kvl],
                            &mla.kv_a_ln,
                            self.cfg.mla_latent_norm_eps,
                            &mut kv_lat[t * kvl..(t + 1) * kvl],
                        );
                    }
                    prep_rows_fn(&mut q_lat, t_len, ql);
                    prep_rows_fn(&mut kv_lat, t_len, kvl);

                    let mut q_all = vec![0.0f32; t_len * q_dim];
                    let mut kv_all = vec![0.0f32; t_len * kv_b_dim];
                    if use_batch {
                        run_sharded_proj_batched::<false>(
                            &mla.q_b_proj,
                            t_len,
                            &q_lat,
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            timeout_ms,
                            &mut q_all,
                            npu_ns,
                        )?;
                        run_sharded_proj_batched::<false>(
                            &mla.kv_b_proj,
                            t_len,
                            &kv_lat,
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            timeout_ms,
                            &mut kv_all,
                            npu_ns,
                        )?;
                    } else {
                        for t in 0..t_len {
                            run_sharded_proj::<false>(
                                &mla.q_b_proj,
                                &q_lat[t * ql..(t + 1) * ql],
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                timeout_ms,
                                &mut q_all[t * q_dim..(t + 1) * q_dim],
                                npu_ns,
                            )?;
                            run_sharded_proj::<false>(
                                &mla.kv_b_proj,
                                &kv_lat[t * kvl..(t + 1) * kvl],
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                timeout_ms,
                                &mut kv_all[t * kv_b_dim..(t + 1) * kv_b_dim],
                                npu_ns,
                            )?;
                        }
                    }

                    let mut k_row = vec![0.0f32; q_dim];
                    let mut v_row = vec![0.0f32; v_dim];
                    let mut o_in = vec![0.0f32; t_len * v_dim];
                    let scale = (q_hd as f64).sqrt().recip();
                    let mut scores = Vec::new();

                    for t in 0..t_len {
                        let k_pe =
                            &mla_in[t * mla_in_dim + ql + kvl..t * mla_in_dim + ql + kvl + qk_pe];
                        let kv_t = &kv_all[t * kv_b_dim..(t + 1) * kv_b_dim];
                        for head in 0..nh {
                            let kv_off = head * (qk_nope + vd);
                            let k_off = head * q_hd;
                            k_row[k_off..k_off + qk_nope]
                                .copy_from_slice(&kv_t[kv_off..kv_off + qk_nope]);
                            k_row[k_off + qk_nope..k_off + q_hd].copy_from_slice(k_pe);
                            v_row[head * vd..(head + 1) * vd]
                                .copy_from_slice(&kv_t[kv_off + qk_nope..kv_off + qk_nope + vd]);
                        }
                        kv_cache.push(&k_row, &v_row);
                        let kv_len = kv_cache.len;
                        scores.resize(kv_len, 0.0f64);

                        for head in 0..nh {
                            let qh = &q_all[t * q_dim + head * q_hd..t * q_dim + (head + 1) * q_hd];
                            let mut max_s = f64::NEG_INFINITY;
                            for s in 0..kv_len {
                                let kh = &kv_cache.k
                                    [s * q_dim + head * q_hd..s * q_dim + (head + 1) * q_hd];
                                let dot = f64::from(crate::host_simd::dot_f32(qh, kh)) * scale;
                                scores[s] = dot;
                                if dot > max_s {
                                    max_s = dot;
                                }
                            }
                            let mut denom = 0.0f64;
                            for sc in &mut scores[..kv_len] {
                                *sc = portable_exp_f64(*sc - max_s);
                                denom += *sc;
                            }
                            let inv_d = 1.0 / denom;
                            let dst = &mut o_in[t * v_dim + head * vd..t * v_dim + (head + 1) * vd];
                            dst.fill(0.0);
                            for s in 0..kv_len {
                                let w = (scores[s] * inv_d) as f32;
                                let vh =
                                    &kv_cache.v[s * v_dim + head * vd..s * v_dim + (head + 1) * vd];
                                for (d, &vv) in dst.iter_mut().zip(vh.iter()) {
                                    *d += w * vv;
                                }
                            }
                        }
                        if self.cfg.mla_use_output_gate {
                            let g_off = t * mla_in_dim + ql + kvl + qk_pe;
                            let gate = &mla_in[g_off..g_off + v_dim];
                            let dst = &mut o_in[t * v_dim..(t + 1) * v_dim];
                            for (o, &g) in dst.iter_mut().zip(gate.iter()) {
                                *o *= sigmoid_f32(g);
                            }
                        }
                    }

                    prep_rows_fn(&mut o_in, t_len, v_dim);
                    if use_batch {
                        run_sharded_proj_batched::<false>(
                            &mla.o_proj,
                            t_len,
                            &o_in,
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            timeout_ms,
                            &mut branch_out,
                            npu_ns,
                        )?;
                    } else {
                        for t in 0..t_len {
                            run_sharded_proj::<false>(
                                &mla.o_proj,
                                &o_in[t * v_dim..(t + 1) * v_dim],
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                timeout_ms,
                                &mut branch_out[t * h..(t + 1) * h],
                                npu_ns,
                            )?;
                        }
                    }
                }
                _ => unreachable!("RaonLayer mixer/state variant mismatch"),
            }

            // Attention Raon_mHC residual mix
            for t in 0..t_len {
                mhc_mix_inplace(
                    &mut streams[t * n_s * h..(t + 1) * n_s * h],
                    &mut prev_stream,
                    &branch_out[t * h..(t + 1) * h],
                    &h_post_all[t * n_s..(t + 1) * n_s],
                    &h_res_all[t * n_s * n_s..(t + 1) * n_s * n_s],
                    n_s,
                    h,
                );
            }

            // MLP Raon_mHC route + aggregate + post_attention_layernorm
            for t in 0..t_len {
                let st = &streams[t * n_s * h..(t + 1) * n_s * h];
                layer.mlp_mhc.route(
                    st,
                    n_s,
                    self.cfg.raon_mhc_selector_eps,
                    self.cfg.raon_mhc_post_factor,
                    &self.helmert,
                    &self.chart_b,
                    &mut h_pre_all[t * n_s..(t + 1) * n_s],
                    &mut h_post_all[t * n_s..(t + 1) * n_s],
                    &mut h_res_all[t * n_s * n_s..(t + 1) * n_s * n_s],
                );
                mhc_aggregate_into(st, &h_pre_all[t * n_s..(t + 1) * n_s], n_s, h, &mut agg_tmp);
                rms_norm_into(
                    &agg_tmp,
                    &layer.post_ln,
                    self.cfg.rms_norm_eps,
                    &mut branch_in_prep[t * h..(t + 1) * h],
                );
            }
            prep_rows_fn(&mut branch_in_prep, t_len, h);

            let mut gu = vec![0.0f32; t_len * 2 * inter];
            if use_batch {
                run_sharded_proj_batched::<false>(
                    &layer.gate_up_proj,
                    t_len,
                    &branch_in_prep,
                    &self.opts.backend,
                    self.dev.as_ref(),
                    self.io.as_mut(),
                    timeout_ms,
                    &mut gu,
                    npu_ns,
                )?;
            } else {
                for t in 0..t_len {
                    run_sharded_proj::<false>(
                        &layer.gate_up_proj,
                        &branch_in_prep[t * h..(t + 1) * h],
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        timeout_ms,
                        &mut gu[t * 2 * inter..(t + 1) * 2 * inter],
                        npu_ns,
                    )?;
                }
            }
            let mut act = vec![0.0f32; t_len * inter];
            for t in 0..t_len {
                let g = &gu[t * 2 * inter..t * 2 * inter + inter];
                let u = &gu[t * 2 * inter + inter..(t + 1) * 2 * inter];
                let a = &mut act[t * inter..(t + 1) * inter];
                for d in 0..inter {
                    a[d] = silu_f32(g[d]) * u[d];
                }
            }
            prep_rows_fn(&mut act, t_len, inter);
            if use_batch {
                run_sharded_proj_batched::<false>(
                    &layer.down_proj,
                    t_len,
                    &act,
                    &self.opts.backend,
                    self.dev.as_ref(),
                    self.io.as_mut(),
                    timeout_ms,
                    &mut branch_out,
                    npu_ns,
                )?;
            } else {
                for t in 0..t_len {
                    run_sharded_proj::<false>(
                        &layer.down_proj,
                        &act[t * inter..(t + 1) * inter],
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        timeout_ms,
                        &mut branch_out[t * h..(t + 1) * h],
                        npu_ns,
                    )?;
                }
            }
            for t in 0..t_len {
                mhc_mix_inplace(
                    &mut streams[t * n_s * h..(t + 1) * n_s * h],
                    &mut prev_stream,
                    &branch_out[t * h..(t + 1) * h],
                    &h_post_all[t * n_s..(t + 1) * n_s],
                    &h_res_all[t * n_s * n_s..(t + 1) * n_s * n_s],
                    n_s,
                    h,
                );
            }

            // Per-layer input gate
            if let (Some(ple_gate), Some(ple_vals)) = (&layer.ple, &ple_all) {
                let ple_d = self.cfg.per_layer_embedding_dim;
                let total_ple = n_l * ple_d;
                let inv_ns = 1.0 / (n_s as f32);
                for t in 0..t_len {
                    let dst = &mut branch_in_prep[t * h..(t + 1) * h];
                    dst.fill(0.0);
                    for s in 0..n_s {
                        let src = &streams[t * n_s * h + s * h..t * n_s * h + (s + 1) * h];
                        for (d, &v) in dst.iter_mut().zip(src.iter()) {
                            *d += v;
                        }
                    }
                    for d in dst.iter_mut() {
                        *d *= inv_ns;
                    }
                }
                prep_rows_fn(&mut branch_in_prep, t_len, h);
                let mut pg = vec![0.0f32; t_len * ple_d];
                if use_batch {
                    run_sharded_proj_batched::<false>(
                        &ple_gate.gate,
                        t_len,
                        &branch_in_prep,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        timeout_ms,
                        &mut pg,
                        npu_ns,
                    )?;
                } else {
                    for t in 0..t_len {
                        run_sharded_proj::<false>(
                            &ple_gate.gate,
                            &branch_in_prep[t * h..(t + 1) * h],
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            timeout_ms,
                            &mut pg[t * ple_d..(t + 1) * ple_d],
                            npu_ns,
                        )?;
                    }
                }
                for t in 0..t_len {
                    let pli = &ple_vals[t * total_ple + l * ple_d..t * total_ple + (l + 1) * ple_d];
                    let row = &mut pg[t * ple_d..(t + 1) * ple_d];
                    for d in 0..ple_d {
                        row[d] = gelu_tanh_f32(row[d]) * pli[d];
                    }
                }
                prep_rows_fn(&mut pg, t_len, ple_d);
                if use_batch {
                    run_sharded_proj_batched::<false>(
                        &ple_gate.proj,
                        t_len,
                        &pg,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        timeout_ms,
                        &mut branch_out,
                        npu_ns,
                    )?;
                } else {
                    for t in 0..t_len {
                        run_sharded_proj::<false>(
                            &ple_gate.proj,
                            &pg[t * ple_d..(t + 1) * ple_d],
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            timeout_ms,
                            &mut branch_out[t * h..(t + 1) * h],
                            npu_ns,
                        )?;
                    }
                }
                for t in 0..t_len {
                    rms_norm_into(
                        &branch_out[t * h..(t + 1) * h],
                        &ple_gate.output_norm,
                        self.cfg.rms_norm_eps,
                        &mut agg_tmp,
                    );
                    for s in 0..n_s {
                        let dst = &mut streams[t * n_s * h + s * h..t * n_s * h + (s + 1) * h];
                        crate::host_simd::add_inplace(dst, &agg_tmp);
                    }
                }
            }
        }

        // Final mean reduction + final_norm
        let inv_ns = 1.0 / (n_s as f32);
        let mut h_out = vec![0.0f32; t_len * h];
        for t in 0..t_len {
            agg_tmp.fill(0.0);
            for s in 0..n_s {
                let src = &streams[t * n_s * h + s * h..t * n_s * h + (s + 1) * h];
                crate::host_simd::add_inplace(&mut agg_tmp, src);
            }
            for v in &mut agg_tmp {
                *v *= inv_ns;
            }
            rms_norm_into(
                &agg_tmp,
                &self.final_norm,
                self.cfg.rms_norm_eps,
                &mut h_out[t * h..(t + 1) * h],
            );
        }
        Ok(h_out)
    }

    pub fn eval_prompt_logits(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>> {
        if prompt_ids.is_empty() {
            return Err(ExtRuntimeError::Validation("empty prompt_ids".into()));
        }
        self.reset_state();
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let mut all_logits = prompt_logits_buffer(prompt_ids.len(), v, self.opts.max_seq_len)?;
        let mut npu_ns = 0u64;
        let chunk_sz = self.max_batch_rows.max(1);
        let mut pos = 0usize;
        while pos < prompt_ids.len() {
            let take = (prompt_ids.len() - pos).min(chunk_sz);
            let mut hidden = self.forward_chunk(&prompt_ids[pos..pos + take], &mut npu_ns)?;
            self.prep_rows(&mut hidden, take, h);
            for t in 0..take {
                run_sharded_proj::<false>(
                    &self.lm_head,
                    &hidden[t * h..(t + 1) * h],
                    &self.opts.backend,
                    self.dev.as_ref(),
                    self.io.as_mut(),
                    self.opts.timeout_ms,
                    &mut self.logits_buf,
                    &mut npu_ns,
                )?;
                all_logits.extend_from_slice(&self.logits_buf[..v]);
            }
            pos += take;
        }
        Ok(all_logits)
    }

    pub fn eval_last_logits(&mut self, prompt_ids: &[u32]) -> Result<(Vec<f32>, f64, f64)> {
        if prompt_ids.is_empty() {
            return Err(ExtRuntimeError::Validation("empty prompt_ids".into()));
        }
        self.reset_state();
        let t0 = Instant::now();
        let mut npu_ns = 0u64;
        let h = self.cfg.hidden_size;
        let chunk_sz = self.max_batch_rows.max(1);
        let mut pos = 0usize;
        let mut last_h = vec![0.0f32; h];
        while pos < prompt_ids.len() {
            let take = (prompt_ids.len() - pos).min(chunk_sz);
            let hidden = self.forward_chunk(&prompt_ids[pos..pos + take], &mut npu_ns)?;
            last_h.copy_from_slice(&hidden[(take - 1) * h..take * h]);
            pos += take;
        }
        self.prep_rows(&mut last_h, 1, h);
        let mut logits = zeroed_f32(self.cfg.vocab_size, "raon last logits")?;
        run_sharded_proj::<false>(
            &self.lm_head,
            &last_h,
            &self.opts.backend,
            self.dev.as_ref(),
            self.io.as_mut(),
            self.opts.timeout_ms,
            &mut logits,
            &mut npu_ns,
        )?;
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let prefill_npu_ms = (npu_ns as f64) / 1e6;
        Ok((logits, prefill_ms, prefill_npu_ms))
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
        if prompt_ids.is_empty() {
            return Err(ExtRuntimeError::Validation("empty prompt_ids".into()));
        }
        if prompt_ids.len() + max_new_tokens > self.cfg.max_position_embeddings {
            return Err(ExtRuntimeError::Validation(format!(
                "sequence length {} exceeds max_position_embeddings {}",
                prompt_ids.len() + max_new_tokens,
                self.cfg.max_position_embeddings
            )));
        }

        let (last_logits, prefill_ms, prefill_npu_ms) = self.eval_last_logits(prompt_ids)?;
        self.logits_buf.copy_from_slice(&last_logits);
        let prefill_host_ms = (prefill_ms - prefill_npu_ms).max(0.0);

        let mut next_id = argmax_slice(&self.logits_buf);
        let mut generated_ids = Vec::with_capacity(max_new_tokens);
        let t_dec = Instant::now();
        let mut callback = Duration::ZERO;
        let mut dec_npu_ns = 0u64;
        // The argmax path of a card or the mock leaves `logits_buf` as it was.
        let mut logits_current = true;
        let h = self.cfg.hidden_size;

        for step in 0..max_new_tokens {
            generated_ids.push(next_id);
            let t_callback = Instant::now();
            let ended = on_token(next_id).is_break();
            callback += t_callback.elapsed();
            if ended {
                break;
            }
            if stop_on_eos && self.cfg.eos_token_ids.contains(&next_id) {
                break;
            }
            if step + 1 >= max_new_tokens {
                break;
            }
            let mut hidden = self.forward_chunk(&[next_id], &mut dec_npu_ns)?;
            self.prep_rows(&mut hidden, 1, h);
            let need_full_logits = step + 2 >= max_new_tokens;
            logits_current = need_full_logits || matches!(self.opts.backend, PackBackend::CpuSim);
            if need_full_logits {
                run_sharded_proj::<false>(
                    &self.lm_head,
                    &hidden,
                    &self.opts.backend,
                    self.dev.as_ref(),
                    self.io.as_mut(),
                    self.opts.timeout_ms,
                    &mut self.logits_buf,
                    &mut dec_npu_ns,
                )?;
                next_id = argmax_slice(&self.logits_buf);
            } else {
                next_id = run_sharded_argmax::<false>(
                    &self.lm_head,
                    &hidden,
                    &self.opts.backend,
                    self.dev.as_ref(),
                    self.io.as_mut(),
                    self.opts.timeout_ms,
                    &mut self.logits_buf,
                    &mut dec_npu_ns,
                )?;
            }
        }

        let decode_ms = t_dec.elapsed().saturating_sub(callback).as_secs_f64() * 1000.0;
        let dec_steps = generated_ids.len().saturating_sub(1);
        let decode_tok_s = if dec_steps > 0 && decode_ms > 0.0 {
            (dec_steps as f64) * 1000.0 / decode_ms
        } else {
            0.0
        };
        let npu_ms_per_tok = if dec_steps > 0 {
            (dec_npu_ns as f64) / 1e6 / (dec_steps as f64)
        } else {
            0.0
        };
        let host_ms_per_tok = if dec_steps > 0 {
            (decode_ms / (dec_steps as f64) - npu_ms_per_tok).max(0.0)
        } else {
            0.0
        };

        let indexed = if logits_current {
            top5_logits(&self.logits_buf)
        } else {
            Vec::new()
        };

        let generated_text = match self.tokenizer.as_ref() {
            Some(t) => t.decode(&generated_ids).unwrap_or_default(),
            None => String::new(),
        };
        let (runtime_version, runtime_commit) = runtime_build_info();

        Ok(PackGenReport {
            model_name: self.cfg.model_name.clone(),
            arch_family: format!("{:?}", ArchFamily::Raon1Nano),
            backend: format!("{:?}", self.opts.backend),
            runtime_version: runtime_version.to_string(),
            runtime_commit: runtime_commit.to_string(),
            pack_compiler: self.pack_compiler.clone(),
            prompt_tokens: prompt_ids.len(),
            generated_tokens: generated_ids.len(),
            generated_ids,
            generated_text,
            load_ms: self.load_ms,
            prefill_ms,
            prefill_npu_ms,
            prefill_host_ms,
            decode_ms,
            decode_tok_s,
            host_ms_per_tok,
            npu_ms_per_tok,
            ddr_allocated_mib: (self.ddr_allocated_bytes as f64) / (1024.0 * 1024.0),
            last_logits_top5: indexed,
            dispatch: None,
            phase_timings: None,
        })
    }
}

fn argmax_slice(xs: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raon_mhc_helmert_and_doubly_stochastic_chart_invariants() {
        let n = 4usize;
        let nm = n - 1;
        let q = helmert_basis(n);
        // Q^T Q == I_{n-1}
        for a in 0..nm {
            for b in 0..nm {
                let mut dot = 0.0f32;
                for r in 0..n {
                    dot += q[r * nm + a] * q[r * nm + b];
                }
                let exp = if a == b { 1.0 } else { 0.0 };
                assert!((dot - exp).abs() < 1e-6, "Q^T Q[{a},{b}] = {dot}");
            }
            // Q^T 1 == 0
            let col_sum: f32 = (0..n).map(|r| q[r * nm + a]).sum();
            assert!(col_sum.abs() < 1e-6, "Q^T 1[{a}] = {col_sum}");
        }

        // Route produces doubly-stochastic h_res (rows & cols sum to 1, all entries >= 0).
        let c = 8usize;
        let rows = 2 * n + nm * nm;
        let site = MhcSite {
            weight: (0..rows * n * c)
                .map(|i| ((i as f32) * 0.13).sin() * 0.3)
                .collect(),
            alpha_pre: 0.5,
            alpha_post: 0.5,
            alpha_z: 1.2,
            eta: 0.4,
            b_pre: vec![0.1; n],
            b_post: vec![-0.1; n],
            b_z: (0..nm * nm).map(|i| (i as f32) * 0.2 - 0.8).collect(),
        };
        let stream: Vec<f32> = (0..n * c).map(|i| ((i as f32) * 0.27).cos()).collect();
        let chart_b = mhc_chart_b(n);
        let mut h_pre = vec![0.0; n];
        let mut h_post = vec![0.0; n];
        let mut h_res = vec![0.0; n * n];
        site.route(
            &stream,
            n,
            1e-5,
            2.0,
            &q,
            &chart_b,
            &mut h_pre,
            &mut h_post,
            &mut h_res,
        );
        for i in 0..n {
            let row_sum: f32 = (0..n).map(|j| h_res[i * n + j]).sum();
            let col_sum: f32 = (0..n).map(|j| h_res[j * n + i]).sum();
            assert!((row_sum - 1.0).abs() < 1e-5, "row {i} sum = {row_sum}");
            assert!((col_sum - 1.0).abs() < 1e-5, "col {i} sum = {col_sum}");
            for j in 0..n {
                assert!(h_res[i * n + j] >= -1e-6, "neg h_res[{i},{j}]");
            }
        }
    }

    #[test]
    fn raon_short_conv_step_matches_causal_silu() {
        let w = [0.1f32, 0.2, 0.3, 0.4, -0.2, 0.1, 0.5, 0.3];
        let mut hist = vec![0.0f32; 2 * 3];
        let mut out = [0.0f32; 2];
        conv1d_step_silu(&[1.0, 2.0], &w, &mut hist, 2, 4, &mut out);
        assert!((out[0] - silu_f32(0.4)).abs() < 1e-6);
        assert!((out[1] - silu_f32(0.6)).abs() < 1e-6);
        conv1d_step_silu(&[3.0, -1.0], &w, &mut hist, 2, 4, &mut out);
        assert!((out[0] - silu_f32(0.3 * 1.0 + 0.4 * 3.0)).abs() < 1e-6);
        assert!((out[1] - silu_f32(0.5 * 2.0 - 0.3)).abs() < 1e-6);
    }
}
