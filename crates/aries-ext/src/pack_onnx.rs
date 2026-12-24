// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! General `.mxqpack` (`onnx_pack_v1`) multi-input ONNX graph runner for Mobilint ARIES (MLA100).
//!
//! Executes hybrid `.mxqpack` bundles emitted by `mxcc compile-onnx-pack`:
//! - Dense `Conv2d` (`1x1` pointwise and `kxk` via chunked `im2col`) and `Linear`/`Gemm` layers
//!   execute as silicon-verified resident ARIES MLA100 GEMM subgraphs via `pack_llm` across
//!   `PackBackend::Device` (`/dev/aries0`), `PackBackend::Mock`, or `PackBackend::CpuSim`.
//! - Depthwise convolutions, elementwise activations, normalizations, and N-D spatial ops
//!   (`Concat`, `Split`, `Slice`, `Resize`) execute directly on the host with zero tensor
//!   copies across live lifetimes and automatic dead-tensor reclamation.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use aries_ioctl::{AriesDevice, CoreSelection, LockCoreMode};
use aries_rt::{AriesRuntime, DdrKeepSwitch};
use serde::{Deserialize, Serialize};

use crate::archive::{FEATURE_A16_S8S8_V1, HostTensorDtype, MxqPackArchive, onnx_plan_feature};
use crate::error::{ExtRuntimeError, Result};
use crate::onnx_kernels::{
    Binary, ConvTranspose, Recurrent, RecurrentTensors, group_norm, resample,
};
use crate::onnx_unary::Unary;
use crate::pack_llm::{
    BankAllocator, PackBackend, PackLlmOptions, ShardedProj, SharedIoArena, load_sharded_proj,
    open_mock_device, pack_batched_arena_requirements, run_sharded_proj, run_sharded_proj_batched,
};
use crate::portable_math::{portable_exp_f32, portable_pow_f32, portable_tanh_f32};

/// Config entry name inside `.mxqpack` carrying the serialized [`OnnxPackPlan`].
pub const ONNX_PACK_PLAN_ENTRY: &str = "onnx_pack_plan.json";

/// Newest supported schema version of [`OnnxPackPlan`]. Version 2 adds
/// [`OnnxPackOpKind::HostUnary`], version 3 more functions for it and the ops from
/// [`OnnxPackOpKind::HostBinary`] on. Their packs also require [`onnx_plan_feature`].
pub const ONNX_PACK_PLAN_VERSION: u32 = 3;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnnxPackTensorInfo {
    pub vid: usize,
    pub name: String,
    pub shape: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum PackFusedAct {
    None,
    Relu,
    Clip { min: f32, max: f32 },
    Gelu,
    Silu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PackPadMode {
    Constant,
    Reflect,
    Edge,
}

/// Hybrid NPU+host graph plan embedded in `onnx_pack_plan.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnnxPackPlan {
    pub version: u32,
    pub model_name: String,
    pub inputs: Vec<OnnxPackTensorInfo>,
    pub outputs: Vec<OnnxPackTensorInfo>,
    pub num_values: usize,
    pub value_shapes: Vec<Vec<usize>>,
    pub ops: Vec<OnnxPackOp>,
    pub npu_subgraphs: usize,
    pub host_ops: usize,
    pub npu_macs: u64,
    pub total_macs: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnnxPackOp {
    pub name: String,
    pub inputs: Vec<usize>,
    pub output: usize,
    pub out_shape: Vec<usize>,
    pub kind: OnnxPackOpKind,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum OnnxPackOpKind {
    NpuConv2d {
        subgraph: String,
        bias_tensor: Option<String>,
        oc: usize,
        ic: usize,
        kh: usize,
        kw: usize,
        strides: [usize; 2],
        pads: [usize; 4],
        dilations: [usize; 2],
        act: PackFusedAct,
        m_chunk: usize,
        #[serde(default)]
        k_npu: usize,
    },
    NpuLinear {
        subgraph: String,
        bias_tensor: Option<String>,
        oc: usize,
        ic: usize,
        act: PackFusedAct,
        m_chunk: usize,
        #[serde(default)]
        k_npu: usize,
    },
    HostConv2d {
        weight_tensor: String,
        bias_tensor: Option<String>,
        oc: usize,
        ic_g: usize,
        kh: usize,
        kw: usize,
        strides: [usize; 2],
        pads: [usize; 4],
        dilations: [usize; 2],
        groups: usize,
        act: PackFusedAct,
    },
    HostLinear {
        weight_tensor: String,
        bias_tensor: Option<String>,
        oc: usize,
        ic: usize,
        act: PackFusedAct,
    },
    HostConstant {
        tensor: String,
        shape: Vec<usize>,
    },
    HostLayerNorm {
        gamma_tensor: String,
        beta_tensor: Option<String>,
        eps: f32,
    },
    HostRmsNorm {
        gamma_tensor: String,
        eps: f32,
    },
    HostBatchNorm {
        scale_tensor: String,
        bias_tensor: String,
        mean_tensor: String,
        var_tensor: String,
        eps: f32,
    },
    HostMatMul,
    HostMaxPool2d {
        kernel: [usize; 2],
        strides: [usize; 2],
        pads: [usize; 4],
    },
    HostAvgPool2d {
        kernel: [usize; 2],
        strides: [usize; 2],
        pads: [usize; 4],
    },
    HostGlobalAvgPool,
    HostConcat {
        axis: i64,
    },
    HostSlice {
        starts: Vec<i64>,
        ends: Vec<i64>,
        axes: Vec<i64>,
        steps: Vec<i64>,
    },
    HostSplitChunk {
        axis: i64,
        index: usize,
        num_outputs: usize,
    },
    HostResize {
        scales: Vec<f32>,
        sizes: Vec<usize>,
        linear: bool,
        half_pixel: bool,
        align_corners: bool,
    },
    HostRelu,
    HostClip {
        min: f32,
        max: f32,
    },
    HostGelu,
    HostSilu,
    /// Plan version 2.
    HostUnary {
        func: Unary,
    },
    /// Plan version 3, like the ops up to `HostRecurrent`.
    HostBinary {
        func: Binary,
    },
    HostReduceMin {
        axes: Vec<i64>,
        keepdims: bool,
    },
    HostGroupNorm {
        groups: usize,
        scale_tensor: String,
        bias_tensor: String,
        eps: f32,
    },
    HostConvTranspose2d {
        weight_tensor: String,
        bias_tensor: Option<String>,
        geometry: ConvTranspose,
    },
    HostResample {
        axis: usize,
        taps: usize,
        index_tensor: String,
        weight_tensor: String,
    },
    /// Output `[states, seq, directions, batch, hidden]`. Inputs: the sequence, then the initial
    /// hidden and cell states that are given.
    HostRecurrent {
        spec: Recurrent,
        w_tensor: String,
        r_tensor: String,
        b_tensor: Option<String>,
        peephole_tensor: Option<String>,
        has_initial_h: bool,
        has_initial_c: bool,
    },
    HostElu {
        alpha: f32,
    },
    HostTanh,
    HostSigmoid,
    HostSoftmax {
        axis: i32,
    },
    HostPad {
        pads: Vec<i64>,
        value: f32,
        mode: PackPadMode,
    },
    HostAdd,
    HostSub,
    HostMul,
    HostDiv,
    HostPow,
    HostSqrt,
    HostReduceMean {
        axes: Vec<i64>,
        keepdims: bool,
    },
    HostReduceSum {
        axes: Vec<i64>,
        keepdims: bool,
    },
    HostReduceMax {
        axes: Vec<i64>,
        keepdims: bool,
    },
    HostReduceL2 {
        axes: Vec<i64>,
        keepdims: bool,
    },
    HostReshape,
    HostTranspose {
        perm: Vec<usize>,
    },
    HostExpand,
    HostGather {
        axis: i64,
    },
    HostGatherNd {
        batch_dims: usize,
    },
    HostWhere,
    HostTile {
        repeats: Vec<i64>,
    },
    HostIdentity,
}

impl OnnxPackOpKind {
    /// First plan version that has this op.
    fn plan_version(&self) -> u32 {
        match self {
            Self::HostUnary { func } => func.plan_version(),
            Self::HostBinary { .. }
            | Self::HostReduceMin { .. }
            | Self::HostGroupNorm { .. }
            | Self::HostConvTranspose2d { .. }
            | Self::HostResample { .. }
            | Self::HostRecurrent { .. } => 3,
            _ => 1,
        }
    }

    /// Bounds of a Clip, on its own or fused into another op.
    fn clip_bounds(&self) -> Option<(f32, f32)> {
        match self {
            Self::HostClip { min, max }
            | Self::NpuConv2d {
                act: PackFusedAct::Clip { min, max },
                ..
            }
            | Self::NpuLinear {
                act: PackFusedAct::Clip { min, max },
                ..
            }
            | Self::HostConv2d {
                act: PackFusedAct::Clip { min, max },
                ..
            }
            | Self::HostLinear {
                act: PackFusedAct::Clip { min, max },
                ..
            } => Some((*min, *max)),
            _ => None,
        }
    }
}

/// One output tensor returned by [`OnnxPackRunner::infer`].
#[derive(Debug, Clone)]
pub struct OnnxPackOutput {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// Outputs and latency breakdown for one [`OnnxPackRunner::infer`] call.
#[derive(Debug, Clone)]
pub struct OnnxPackInferResult {
    pub outputs: Vec<OnnxPackOutput>,
    /// End-to-end wall time of the inference call in microseconds.
    pub total_us: f64,
    /// Pure NPU submit + WAIT_DONE time accumulated across all NPU dispatches (microseconds).
    pub npu_wait_us: f64,
    /// Total wall time spent inside NPU dispatch calls including DMA, IMEM, and quant/dequant.
    pub npu_call_us: f64,
    /// Host time spent on im2col/transpose, depthwise convolutions, elementwise, and spatial ops.
    pub host_us: f64,
}

#[derive(Debug, Clone)]
struct HostTensor {
    shape: Vec<usize>,
    data: Vec<f32>,
}

/// Silicon-executable runner for general single- or multi-input ONNX `.mxqpack` bundles.
pub struct OnnxPackRunner {
    plan: OnnxPackPlan,
    opts: PackLlmOptions,
    dev: Option<Arc<dyn AriesDevice>>,
    io: Option<SharedIoArena>,
    ddr_keep: DdrKeepSwitch,
    ddr_allocated_bytes: u64,
    load_ms: f64,
    projs: HashMap<String, ShardedProj>,
    host_f32: HashMap<String, Vec<f32>>,
    last_use: Vec<usize>,
    is_output_vid: Vec<bool>,
    im2col_buf: Vec<f32>,
    out_rows_buf: Vec<f32>,
    host_threads: usize,
}

impl Drop for OnnxPackRunner {
    fn drop(&mut self) {
        let Some(dev) = self.dev.clone() else {
            return;
        };
        let timeout_ms = self.opts.timeout_ms;
        let idle = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.io
                .as_mut()
                .is_none_or(|io| io.confirm_idle(dev.as_ref(), timeout_ms))
        }))
        .unwrap_or(false);
        if idle {
            let _ = dev.unlock_cores(CoreSelection::all());
            return;
        }
        self.ddr_keep.keep_allocated();
    }
}

impl OnnxPackRunner {
    /// Load an `onnx_pack_v1` `.mxqpack` bundle onto `Device`, `Mock`, or `CpuSim`.
    pub fn load(pack_path: &Path, opts: PackLlmOptions) -> Result<Self> {
        let t0 = Instant::now();
        let reader = MxqPackArchive::open(pack_path)?;
        crate::pack_llm::check_pack_relocs(&reader, &opts.backend)?;
        let raw_plan = reader.read_entry(ONNX_PACK_PLAN_ENTRY)?;
        let plan = parse_plan(&raw_plan, &reader.manifest().required_features)?;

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

        let a16_scale = if reader.has_required_feature(FEATURE_A16_S8S8_V1) {
            2usize
        } else {
            1usize
        };
        let mut base_in = 65_536usize;
        let mut base_out = 65_536usize;
        let mut sg_names: Vec<String> = Vec::new();
        for op in &plan.ops {
            match &op.kind {
                OnnxPackOpKind::NpuConv2d {
                    subgraph,
                    oc,
                    ic,
                    kh,
                    kw,
                    k_npu,
                    ..
                } => {
                    let k_pad = (*k_npu).max(ic * kh * kw).div_ceil(64) * 64;
                    let n_pad = oc.div_ceil(64) * 64;
                    base_in = base_in.max(k_pad.saturating_mul(a16_scale));
                    base_out = base_out.max(n_pad.saturating_mul(a16_scale));
                    sg_names.push(subgraph.clone());
                }
                OnnxPackOpKind::NpuLinear {
                    subgraph,
                    oc,
                    ic,
                    k_npu,
                    ..
                } => {
                    let k_pad = (*k_npu).max(*ic).div_ceil(64) * 64;
                    let n_pad = oc.div_ceil(64) * 64;
                    base_in = base_in.max(k_pad.saturating_mul(a16_scale));
                    base_out = base_out.max(n_pad.saturating_mul(a16_scale));
                    sg_names.push(subgraph.clone());
                }
                _ => {}
            }
        }
        let (max_in, max_out) = pack_batched_arena_requirements(&reader, base_in, base_out)?;

        let mut alloc = BankAllocator::new(opts.num_banks);
        let ddr_keep = alloc.keep_switch();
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

        let mut projs: HashMap<String, ShardedProj> = HashMap::with_capacity(sg_names.len());
        for sg in sg_names {
            if projs.contains_key(&sg) {
                continue;
            }
            let p = load_sharded_proj(
                &reader,
                &sg,
                &opts.backend,
                dev.as_ref(),
                &mut alloc,
                io.as_ref(),
                opts.shared_io,
            )?;
            projs.insert(sg, p);
        }

        let mut host_f32: HashMap<String, Vec<f32>> = HashMap::new();
        for ent in &reader.manifest().entries {
            if ent.dtype == Some(HostTensorDtype::Fp32) {
                let raw = reader.read_entry(&ent.name)?;
                if !raw.len().is_multiple_of(4) {
                    return Err(ExtRuntimeError::Validation(format!(
                        "host fp32 tensor {} has non-4-byte length {}",
                        ent.name,
                        raw.len()
                    )));
                }
                let vals: Vec<f32> = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect();
                host_f32.insert(ent.name.clone(), vals);
            }
        }

        let mut last_use = vec![0usize; plan.num_values];
        for (op_idx, op) in plan.ops.iter().enumerate() {
            for &vid in &op.inputs {
                if vid < last_use.len() {
                    last_use[vid] = op_idx;
                }
            }
        }
        let mut is_output_vid = vec![false; plan.num_values];
        for out in &plan.outputs {
            if out.vid < is_output_vid.len() {
                is_output_vid[out.vid] = true;
            }
        }

        let host_threads = std::env::var("ARIES_ONNX_HOST_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get().min(8))
                    .unwrap_or(4)
            });

        let ddr_allocated_bytes = alloc.total_allocated;
        let load_ms = t0.elapsed().as_secs_f64() * 1e3;

        Ok(Self {
            plan,
            opts,
            dev,
            io,
            ddr_keep,
            ddr_allocated_bytes,
            load_ms,
            projs,
            host_f32,
            last_use,
            is_output_vid,
            im2col_buf: Vec::new(),
            out_rows_buf: Vec::new(),
            host_threads,
        })
    }

    pub fn plan(&self) -> &OnnxPackPlan {
        &self.plan
    }

    pub fn ddr_allocated_bytes(&self) -> u64 {
        self.ddr_allocated_bytes
    }

    pub fn load_ms(&self) -> f64 {
        self.load_ms
    }

    pub fn input_infos(&self) -> &[OnnxPackTensorInfo] {
        &self.plan.inputs
    }

    pub fn output_infos(&self) -> &[OnnxPackTensorInfo] {
        &self.plan.outputs
    }

    /// Run one full forward pass on `inputs` (in `plan.inputs` order).
    pub fn infer(&mut self, inputs: &[&[f32]]) -> Result<OnnxPackInferResult> {
        if inputs.len() != self.plan.inputs.len() {
            return Err(ExtRuntimeError::Validation(format!(
                "expected {} input tensor(s), got {}",
                self.plan.inputs.len(),
                inputs.len()
            )));
        }
        let t_total = Instant::now();
        let mut npu_ns = 0u64;
        let mut npu_call_ns = 0u64;

        let mut env: Vec<Option<HostTensor>> = vec![None; self.plan.num_values];
        for (info, &buf) in self.plan.inputs.iter().zip(inputs.iter()) {
            if elements(&info.shape) != Some(buf.len()) {
                return Err(ExtRuntimeError::Validation(format!(
                    "input {:?} of shape {:?} got {} elements",
                    info.name,
                    info.shape,
                    buf.len()
                )));
            }
            env[info.vid] = Some(HostTensor {
                shape: info.shape.clone(),
                data: buf.to_vec(),
            });
        }

        let host_threads = self.host_threads;
        for op_idx in 0..self.plan.ops.len() {
            let op = &self.plan.ops[op_idx];
            let out = match &op.kind {
                OnnxPackOpKind::NpuConv2d {
                    subgraph,
                    bias_tensor,
                    oc,
                    ic,
                    kh,
                    kw,
                    strides,
                    pads,
                    dilations,
                    act,
                    m_chunk,
                    k_npu,
                } => {
                    let x = env[op.inputs[0]].as_ref().ok_or_else(|| {
                        ExtRuntimeError::Validation(format!("missing input for {}", op.name))
                    })?;
                    let proj = self.projs.get(subgraph).ok_or_else(|| {
                        ExtRuntimeError::Validation(format!("missing subgraph {subgraph}"))
                    })?;
                    let bias = bias_tensor
                        .as_ref()
                        .and_then(|k| self.host_f32.get(k))
                        .map(Vec::as_slice);
                    let (n, ih, iw) = (x.shape[0], x.shape[2], x.shape[3]);
                    let (oh, ow) = (op.out_shape[2], op.out_shape[3]);
                    let hw_out = oh * ow;
                    let hw_in = ih * iw;
                    let m_total = n * hw_out;
                    let k_eff = ic * kh * kw;
                    let k_row = (*k_npu).max(k_eff);
                    let chunk_rows = (*m_chunk).max(1).min(m_total.max(1));

                    if self.im2col_buf.len() < chunk_rows * k_row {
                        self.im2col_buf.resize(chunk_rows * k_row, 0.0);
                    }
                    if self.out_rows_buf.len() < chunk_rows * oc {
                        self.out_rows_buf.resize(chunk_rows * oc, 0.0);
                    }

                    let mut y_nchw = vec![0.0f32; n * oc * hw_out];
                    let is_1x1_direct =
                        *kh == 1 && *kw == 1 && *strides == [1, 1] && *pads == [0, 0, 0, 0];

                    let mut m_off = 0usize;
                    while m_off < m_total {
                        let take = (m_total - m_off).min(chunk_rows);
                        let x_rows = &mut self.im2col_buf[..take * k_row];
                        if is_1x1_direct {
                            fill_im2col_1x1_direct(
                                &x.data,
                                *ic,
                                k_row,
                                hw_in,
                                hw_out,
                                m_off,
                                take,
                                x_rows,
                                host_threads,
                            );
                        } else {
                            fill_im2col_general(
                                &x.data,
                                *ic,
                                k_row,
                                ih,
                                iw,
                                oh,
                                ow,
                                *kh,
                                *kw,
                                *strides,
                                *pads,
                                *dilations,
                                m_off,
                                take,
                                x_rows,
                                host_threads,
                            );
                        }

                        let y_rows = &mut self.out_rows_buf[..take * oc];
                        let t_npu = Instant::now();
                        if take == 1 {
                            run_sharded_proj::<false>(
                                proj,
                                x_rows,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                y_rows,
                                &mut npu_ns,
                            )?;
                        } else {
                            run_sharded_proj_batched::<false>(
                                proj,
                                take,
                                x_rows,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                y_rows,
                                &mut npu_ns,
                            )?;
                        }
                        npu_call_ns += t_npu.elapsed().as_nanos() as u64;

                        scatter_rows_nchw(
                            y_rows,
                            bias,
                            *oc,
                            hw_out,
                            m_off,
                            take,
                            *act,
                            &mut y_nchw,
                        );
                        m_off += take;
                    }

                    HostTensor {
                        shape: op.out_shape.clone(),
                        data: y_nchw,
                    }
                }
                OnnxPackOpKind::NpuLinear {
                    subgraph,
                    bias_tensor,
                    oc,
                    ic,
                    act,
                    k_npu,
                    ..
                } => {
                    let x = env[op.inputs[0]].as_ref().ok_or_else(|| {
                        ExtRuntimeError::Validation(format!("missing input for {}", op.name))
                    })?;
                    let proj = self.projs.get(subgraph).ok_or_else(|| {
                        ExtRuntimeError::Validation(format!("missing subgraph {subgraph}"))
                    })?;
                    let bias = bias_tensor
                        .as_ref()
                        .and_then(|k| self.host_f32.get(k))
                        .map(Vec::as_slice);
                    let m_total = x.data.len() / (*ic).max(1);
                    let k_row = (*k_npu).max(*ic);
                    let x_slice: &[f32] = if k_row == *ic {
                        &x.data
                    } else {
                        if self.im2col_buf.len() < m_total * k_row {
                            self.im2col_buf.resize(m_total * k_row, 0.0);
                        }
                        let buf = &mut self.im2col_buf[..m_total * k_row];
                        for r in 0..m_total {
                            let row = &mut buf[r * k_row..(r + 1) * k_row];
                            row[..*ic].copy_from_slice(&x.data[r * ic..(r + 1) * ic]);
                            row[*ic..].fill(0.0);
                        }
                        buf
                    };
                    let mut out_data = vec![0.0f32; m_total * oc];
                    let t_npu = Instant::now();
                    if m_total == 1 {
                        run_sharded_proj::<false>(
                            proj,
                            x_slice,
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            self.opts.timeout_ms,
                            &mut out_data,
                            &mut npu_ns,
                        )?;
                    } else {
                        run_sharded_proj_batched::<false>(
                            proj,
                            m_total,
                            x_slice,
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            self.opts.timeout_ms,
                            &mut out_data,
                            &mut npu_ns,
                        )?;
                    }
                    npu_call_ns += t_npu.elapsed().as_nanos() as u64;

                    if bias.is_some() || !matches!(act, PackFusedAct::None) {
                        for r in 0..m_total {
                            let row = &mut out_data[r * oc..(r + 1) * oc];
                            if let Some(bv) = bias {
                                for o in 0..*oc {
                                    row[o] = apply_fused_act(row[o] + bv[o], *act);
                                }
                            } else {
                                for v in row.iter_mut() {
                                    *v = apply_fused_act(*v, *act);
                                }
                            }
                        }
                    }

                    HostTensor {
                        shape: op.out_shape.clone(),
                        data: out_data,
                    }
                }
                _ => eval_host_op(op, &env, &self.host_f32, host_threads)?,
            };
            // The ops index their inputs by shape. Constants and Reshape take it from the plan.
            if elements(&out.shape) != Some(out.data.len()) {
                return Err(ExtRuntimeError::Validation(format!(
                    "{}: shape {:?} does not fit its {} elements",
                    op.name,
                    out.shape,
                    out.data.len()
                )));
            }

            let out_vid = op.output;
            let op_inputs: Vec<usize> = op.inputs.clone();
            env[out_vid] = Some(out);
            for vid in op_inputs {
                if vid < self.last_use.len()
                    && self.last_use[vid] <= op_idx
                    && !self.is_output_vid[vid]
                {
                    env[vid] = None;
                }
            }
        }

        let mut outputs = Vec::with_capacity(self.plan.outputs.len());
        for info in &self.plan.outputs {
            let t = env[info.vid].clone().ok_or_else(|| {
                ExtRuntimeError::Validation(format!("missing output tensor {:?}", info.name))
            })?;
            outputs.push(OnnxPackOutput {
                name: info.name.clone(),
                shape: t.shape,
                data: t.data,
            });
        }

        let total_us = t_total.elapsed().as_secs_f64() * 1e6;
        let npu_wait_us = npu_ns as f64 * 1e-3;
        let npu_call_us = npu_call_ns as f64 * 1e-3;
        let host_us = (total_us - npu_call_us).max(0.0);

        Ok(OnnxPackInferResult {
            outputs,
            total_us,
            npu_wait_us,
            npu_call_us,
            host_us,
        })
    }
}

/// Parse the graph plan. The version is checked before the ops, so a plan from a newer compiler
/// is refused by its version and not by the first op this runtime doesn't know.
fn parse_plan(raw: &[u8], features: &[String]) -> Result<OnnxPackPlan> {
    #[derive(Deserialize)]
    struct Version {
        version: u32,
    }
    let bad =
        |e: serde_json::Error| ExtRuntimeError::Validation(format!("{ONNX_PACK_PLAN_ENTRY}: {e}"));
    let Version { version } = serde_json::from_slice(raw).map_err(bad)?;
    if !(1..=ONNX_PACK_PLAN_VERSION).contains(&version) {
        return Err(ExtRuntimeError::Validation(format!(
            "this runtime supports onnx_pack_plan versions 1 to {ONNX_PACK_PLAN_VERSION}, and the \
             pack has version {version}; it needs a newer aries-open-runtime"
        )));
    }
    for v in 2..=ONNX_PACK_PLAN_VERSION {
        let token = onnx_plan_feature(v).unwrap_or_default();
        if (v == version) != features.iter().any(|f| f == token) {
            return Err(ExtRuntimeError::Validation(format!(
                "onnx_pack_plan version {version} does not match required_feature '{token}'"
            )));
        }
    }
    let plan: OnnxPackPlan = serde_json::from_slice(raw).map_err(bad)?;
    if let Some(op) = plan.ops.iter().find(|op| op.kind.plan_version() > version) {
        return Err(ExtRuntimeError::Validation(format!(
            "{}: this op needs onnx_pack_plan version {}",
            op.name,
            op.kind.plan_version()
        )));
    }
    for op in &plan.ops {
        // `f32::clamp` panics on these. The compiler never writes them.
        if let Some((min, max)) = op.kind.clip_bounds().filter(|(min, max)| min > max) {
            return Err(ExtRuntimeError::Validation(format!(
                "{}: Clip bounds {min} and {max} are in the wrong order",
                op.name
            )));
        }
    }
    // The plan lists a shape for every value, so it can't have more values than bytes.
    if plan.num_values > raw.len() {
        return Err(ExtRuntimeError::Validation(format!(
            "{ONNX_PACK_PLAN_ENTRY}: {} values are more than the plan can hold",
            plan.num_values
        )));
    }
    let ids = (plan.inputs.iter().chain(&plan.outputs).map(|t| t.vid)).chain(
        plan.ops
            .iter()
            .flat_map(|op| op.inputs.iter().copied().chain([op.output])),
    );
    if let Some(id) = ids.into_iter().find(|&id| id >= plan.num_values) {
        return Err(ExtRuntimeError::Validation(format!(
            "{ONNX_PACK_PLAN_ENTRY}: value {id} is not one of the {} values",
            plan.num_values
        )));
    }
    Ok(plan)
}

#[inline]
fn apply_fused_act(v: f32, act: PackFusedAct) -> f32 {
    match act {
        PackFusedAct::None => v,
        PackFusedAct::Relu => v.max(0.0),
        PackFusedAct::Clip { min, max } => v.clamp(min, max),
        PackFusedAct::Gelu => {
            let c = (2.0f32 / std::f32::consts::PI).sqrt();
            0.5 * v * (1.0 + portable_tanh_f32(c * (v + 0.044_715 * v * v * v)))
        }
        PackFusedAct::Silu => v / (1.0 + portable_exp_f32(-v)),
    }
}

#[allow(clippy::too_many_arguments)]
fn fill_im2col_1x1_direct(
    x: &[f32],
    ic: usize,
    k_row: usize,
    hw_in: usize,
    hw_out: usize,
    m_off: usize,
    take: usize,
    dst: &mut [f32],
    threads: usize,
) {
    let work = take * k_row;
    if threads > 1 && work >= 65_536 && take >= 64 {
        let rows_per_t = take.div_ceil(threads);
        std::thread::scope(|s| {
            for (ti, chunk) in dst.chunks_mut(rows_per_t * k_row).enumerate() {
                let r_start = ti * rows_per_t;
                let r_cnt = chunk.len() / k_row;
                s.spawn(move || {
                    for lr in 0..r_cnt {
                        let m = m_off + r_start + lr;
                        let b = m / hw_out;
                        let px = m % hw_out;
                        let row = &mut chunk[lr * k_row..(lr + 1) * k_row];
                        let b_base = b * ic * hw_in + px;
                        for (c, out_c) in row[..ic].iter_mut().enumerate() {
                            *out_c = x[b_base + c * hw_in];
                        }
                        if k_row > ic {
                            row[ic..].fill(0.0);
                        }
                    }
                });
            }
        });
    } else {
        for lr in 0..take {
            let m = m_off + lr;
            let b = m / hw_out;
            let px = m % hw_out;
            let row = &mut dst[lr * k_row..(lr + 1) * k_row];
            let b_base = b * ic * hw_in + px;
            for (c, out_c) in row[..ic].iter_mut().enumerate() {
                *out_c = x[b_base + c * hw_in];
            }
            if k_row > ic {
                row[ic..].fill(0.0);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn fill_im2col_general(
    x: &[f32],
    ic: usize,
    k_row: usize,
    ih: usize,
    iw: usize,
    oh: usize,
    ow: usize,
    kh: usize,
    kw: usize,
    strides: [usize; 2],
    pads: [usize; 4],
    dilations: [usize; 2],
    m_off: usize,
    take: usize,
    dst: &mut [f32],
    threads: usize,
) {
    let hw_in = ih * iw;
    let hw_out = oh * ow;
    let k_eff = ic * kh * kw;
    let work = take * k_row;
    let fill_range = |chunk: &mut [f32], r_start: usize, r_cnt: usize| {
        for lr in 0..r_cnt {
            let m = m_off + r_start + lr;
            let b = m / hw_out;
            let rem = m % hw_out;
            let oy = rem / ow;
            let ox = rem % ow;
            let row = &mut chunk[lr * k_row..(lr + 1) * k_row];
            let mut col = 0usize;
            for c in 0..ic {
                let c_base = (b * ic + c) * hw_in;
                for ky in 0..kh {
                    let iy = (oy * strides[0] + ky * dilations[0]) as isize - pads[0] as isize;
                    if iy < 0 || iy >= ih as isize {
                        for _ in 0..kw {
                            row[col] = 0.0;
                            col += 1;
                        }
                        continue;
                    }
                    let y_off = c_base + iy as usize * iw;
                    for kx in 0..kw {
                        let ix = (ox * strides[1] + kx * dilations[1]) as isize - pads[1] as isize;
                        row[col] = if ix >= 0 && ix < iw as isize {
                            x[y_off + ix as usize]
                        } else {
                            0.0
                        };
                        col += 1;
                    }
                }
            }
            if k_row > k_eff {
                row[k_eff..].fill(0.0);
            }
        }
    };

    if threads > 1 && work >= 65_536 && take >= 32 {
        let rows_per_t = take.div_ceil(threads);
        std::thread::scope(|s| {
            for (ti, chunk) in dst.chunks_mut(rows_per_t * k_row).enumerate() {
                let r_start = ti * rows_per_t;
                let r_cnt = chunk.len() / k_row;
                s.spawn(move || fill_range(chunk, r_start, r_cnt));
            }
        });
    } else {
        fill_range(dst, 0, take);
    }
}

#[allow(clippy::too_many_arguments)]
fn scatter_rows_nchw(
    y_rows: &[f32],
    bias: Option<&[f32]>,
    oc: usize,
    hw_out: usize,
    m_off: usize,
    take: usize,
    act: PackFusedAct,
    y_nchw: &mut [f32],
) {
    match (bias, act) {
        (Some(bv), PackFusedAct::None) => {
            for lr in 0..take {
                let m = m_off + lr;
                let b = m / hw_out;
                let px = m % hw_out;
                let yr = &y_rows[lr * oc..(lr + 1) * oc];
                let b_base = b * oc * hw_out + px;
                for o in 0..oc {
                    y_nchw[b_base + o * hw_out] = yr[o] + bv[o];
                }
            }
        }
        (Some(bv), _) => {
            for lr in 0..take {
                let m = m_off + lr;
                let b = m / hw_out;
                let px = m % hw_out;
                let yr = &y_rows[lr * oc..(lr + 1) * oc];
                let b_base = b * oc * hw_out + px;
                for o in 0..oc {
                    y_nchw[b_base + o * hw_out] = apply_fused_act(yr[o] + bv[o], act);
                }
            }
        }
        (None, PackFusedAct::None) => {
            for lr in 0..take {
                let m = m_off + lr;
                let b = m / hw_out;
                let px = m % hw_out;
                let yr = &y_rows[lr * oc..(lr + 1) * oc];
                let b_base = b * oc * hw_out + px;
                for o in 0..oc {
                    y_nchw[b_base + o * hw_out] = yr[o];
                }
            }
        }
        (None, _) => {
            for lr in 0..take {
                let m = m_off + lr;
                let b = m / hw_out;
                let px = m % hw_out;
                let yr = &y_rows[lr * oc..(lr + 1) * oc];
                let b_base = b * oc * hw_out + px;
                for o in 0..oc {
                    y_nchw[b_base + o * hw_out] = apply_fused_act(yr[o], act);
                }
            }
        }
    }
}

fn eval_host_op(
    op: &OnnxPackOp,
    env: &[Option<HostTensor>],
    host_f32: &HashMap<String, Vec<f32>>,
    threads: usize,
) -> Result<HostTensor> {
    let get = |i: usize| -> Result<&HostTensor> {
        let vid = *op.inputs.get(i).ok_or_else(|| {
            ExtRuntimeError::Validation(format!("{}: missing input {i}", op.name))
        })?;
        env[vid].as_ref().ok_or_else(|| {
            ExtRuntimeError::Validation(format!("missing tensor vid={vid} for {}", op.name))
        })
    };
    let get_w = |name: &str| -> Result<&[f32]> {
        host_f32
            .get(name)
            .map(Vec::as_slice)
            .ok_or_else(|| ExtRuntimeError::Validation(format!("missing host tensor {name}")))
    };
    let opt_w = |name: &Option<String>| name.as_deref().map(&get_w).transpose();
    let output = |data: std::result::Result<Vec<f32>, String>| {
        let invalid = |e: String| ExtRuntimeError::Validation(format!("{}: {e}", op.name));
        let data = data.map_err(invalid)?;
        if data.len() != op.out_shape.iter().product::<usize>() {
            return Err(invalid("output does not have the planned shape".into()));
        }
        Ok(HostTensor {
            shape: op.out_shape.clone(),
            data,
        })
    };

    match &op.kind {
        OnnxPackOpKind::HostConstant { tensor, shape } => Ok(HostTensor {
            shape: shape.clone(),
            data: get_w(tensor)?.to_vec(),
        }),
        OnnxPackOpKind::HostConv2d {
            weight_tensor,
            bias_tensor,
            oc,
            ic_g,
            kh,
            kw,
            strides,
            pads,
            dilations,
            groups,
            act,
        } => {
            let x = get(0)?;
            let w = get_w(weight_tensor)?;
            let bias = match bias_tensor {
                Some(bn) => Some(get_w(bn)?),
                None => None,
            };
            let (n, ic, ih, iw) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
            let (oh, ow) = (op.out_shape[2], op.out_shape[3]);
            let mut out = vec![0.0f32; n * oc * oh * ow];
            let oc_g = oc / (*groups).max(1);
            let is_depthwise = *groups == *oc && *ic_g == 1 && *oc == ic;

            if is_depthwise {
                let hw_in = ih * iw;
                let hw_out = oh * ow;
                let run_ch = |b: usize, c: usize, dst_plane: &mut [f32]| {
                    let x_plane = &x.data[(b * ic + c) * hw_in..(b * ic + c + 1) * hw_in];
                    let w_ch = &w[c * kh * kw..(c + 1) * kh * kw];
                    let bv = bias.map_or(0.0f32, |bvec| bvec[c]);
                    for oy in 0..oh {
                        let y0 = (oy * strides[0]) as isize - pads[0] as isize;
                        let dst_row = &mut dst_plane[oy * ow..(oy + 1) * ow];
                        for (ox, dst_px) in dst_row.iter_mut().enumerate().take(ow) {
                            let x0 = (ox * strides[1]) as isize - pads[1] as isize;
                            let mut acc = bv;
                            for ky in 0..*kh {
                                let iy = y0 + (ky * dilations[0]) as isize;
                                if iy >= 0 && iy < ih as isize {
                                    let x_row = iy as usize * iw;
                                    let w_row = ky * kw;
                                    for kx in 0..*kw {
                                        let ix = x0 + (kx * dilations[1]) as isize;
                                        if ix >= 0 && ix < iw as isize {
                                            acc += x_plane[x_row + ix as usize] * w_ch[w_row + kx];
                                        }
                                    }
                                }
                            }
                            *dst_px = apply_fused_act(acc, *act);
                        }
                    }
                };
                let total_planes = n * oc;
                if threads > 1 && total_planes * hw_out >= 32_768 && total_planes >= 4 {
                    let planes_per_t = total_planes.div_ceil(threads);
                    std::thread::scope(|s| {
                        for (ti, chunk) in out.chunks_mut(planes_per_t * hw_out).enumerate() {
                            let p_start = ti * planes_per_t;
                            let p_cnt = chunk.len() / hw_out;
                            s.spawn(move || {
                                for lp in 0..p_cnt {
                                    let p = p_start + lp;
                                    let b = p / oc;
                                    let c = p % oc;
                                    run_ch(b, c, &mut chunk[lp * hw_out..(lp + 1) * hw_out]);
                                }
                            });
                        }
                    });
                } else {
                    for p in 0..total_planes {
                        let b = p / oc;
                        let c = p % oc;
                        run_ch(b, c, &mut out[p * hw_out..(p + 1) * hw_out]);
                    }
                }
            } else {
                let hw_in = ih * iw;
                let hw_out = oh * ow;
                for b in 0..n {
                    for g in 0..*groups {
                        for o_l in 0..oc_g {
                            let o = g * oc_g + o_l;
                            let bv = bias.map_or(0.0f32, |bvec| bvec[o]);
                            for oy in 0..oh {
                                for ox in 0..ow {
                                    let mut acc = bv;
                                    for c_l in 0..*ic_g {
                                        let c = g * ic_g + c_l;
                                        let x_base = (b * ic + c) * hw_in;
                                        let w_base = (o * ic_g + c_l) * kh * kw;
                                        for ky in 0..*kh {
                                            let iy = (oy * strides[0] + ky * dilations[0]) as isize
                                                - pads[0] as isize;
                                            if iy < 0 || iy >= ih as isize {
                                                continue;
                                            }
                                            let y_off = x_base + iy as usize * iw;
                                            for kx in 0..*kw {
                                                let ix = (ox * strides[1] + kx * dilations[1])
                                                    as isize
                                                    - pads[1] as isize;
                                                if ix >= 0 && ix < iw as isize {
                                                    acc += x.data[y_off + ix as usize]
                                                        * w[w_base + ky * kw + kx];
                                                }
                                            }
                                        }
                                    }
                                    out[(b * oc + o) * hw_out + oy * ow + ox] =
                                        apply_fused_act(acc, *act);
                                }
                            }
                        }
                    }
                }
            }
            Ok(HostTensor {
                shape: op.out_shape.clone(),
                data: out,
            })
        }
        OnnxPackOpKind::HostLinear {
            weight_tensor,
            bias_tensor,
            oc,
            ic,
            act,
        } => {
            let x = get(0)?;
            let w = get_w(weight_tensor)?;
            let bias = match bias_tensor {
                Some(bn) => Some(get_w(bn)?),
                None => None,
            };
            let rows = x.data.len() / (*ic).max(1);
            let mut out = vec![0.0f32; rows * oc];
            for r in 0..rows {
                let xr = &x.data[r * ic..(r + 1) * ic];
                for o in 0..*oc {
                    let wr = &w[o * ic..(o + 1) * ic];
                    let mut acc = bias.map_or(0.0f32, |bv| bv[o]);
                    for k in 0..*ic {
                        acc += xr[k] * wr[k];
                    }
                    out[r * oc + o] = apply_fused_act(acc, *act);
                }
            }
            Ok(HostTensor {
                shape: op.out_shape.clone(),
                data: out,
            })
        }
        OnnxPackOpKind::HostLayerNorm {
            gamma_tensor,
            beta_tensor,
            eps,
        } => {
            let x = get(0)?;
            let gamma = get_w(gamma_tensor)?;
            let beta = match beta_tensor {
                Some(bn) => Some(get_w(bn)?),
                None => None,
            };
            let d = gamma.len().max(1);
            let rows = x.data.len() / d;
            let mut out = vec![0.0f32; x.data.len()];
            for r in 0..rows {
                let xr = &x.data[r * d..(r + 1) * d];
                let mean = xr.iter().sum::<f32>() / d as f32;
                let var = xr.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
                let inv = 1.0 / (var + eps).sqrt();
                for i in 0..d {
                    let b = beta.map_or(0.0, |bv| bv[i]);
                    out[r * d + i] = (xr[i] - mean) * inv * gamma[i] + b;
                }
            }
            Ok(HostTensor {
                shape: x.shape.clone(),
                data: out,
            })
        }
        OnnxPackOpKind::HostRmsNorm { gamma_tensor, eps } => {
            let x = get(0)?;
            let gamma = get_w(gamma_tensor)?;
            let d = gamma.len().max(1);
            let rows = x.data.len() / d;
            let mut out = vec![0.0f32; x.data.len()];
            for r in 0..rows {
                let xr = &x.data[r * d..(r + 1) * d];
                let ms = xr.iter().map(|&v| v * v).sum::<f32>() / d as f32;
                let inv = 1.0 / (ms + eps).sqrt();
                for i in 0..d {
                    out[r * d + i] = xr[i] * inv * gamma[i];
                }
            }
            Ok(HostTensor {
                shape: x.shape.clone(),
                data: out,
            })
        }
        OnnxPackOpKind::HostBatchNorm {
            scale_tensor,
            bias_tensor,
            mean_tensor,
            var_tensor,
            eps,
        } => {
            let x = get(0)?;
            let sc = get_w(scale_tensor)?;
            let bi = get_w(bias_tensor)?;
            let mn = get_w(mean_tensor)?;
            let vr = get_w(var_tensor)?;
            let c = sc.len();
            let mut out = vec![0.0f32; x.data.len()];
            if x.shape.len() == 4 {
                let (n, ih, iw) = (x.shape[0], x.shape[2], x.shape[3]);
                let hw = ih * iw;
                for b in 0..n {
                    for ch in 0..c {
                        let a = sc[ch] / (vr[ch] + eps).sqrt();
                        let off = bi[ch] - mn[ch] * a;
                        let base = (b * c + ch) * hw;
                        for px in 0..hw {
                            out[base + px] = x.data[base + px] * a + off;
                        }
                    }
                }
            } else {
                let rows = x.data.len() / c.max(1);
                for r in 0..rows {
                    for ch in 0..c {
                        let a = sc[ch] / (vr[ch] + eps).sqrt();
                        let off = bi[ch] - mn[ch] * a;
                        out[r * c + ch] = x.data[r * c + ch] * a + off;
                    }
                }
            }
            Ok(HostTensor {
                shape: x.shape.clone(),
                data: out,
            })
        }
        OnnxPackOpKind::HostMatMul => {
            let a = get(0)?;
            let b = get(1)?;
            eval_matmul_broadcast(a, b, &op.out_shape)
        }
        OnnxPackOpKind::HostMaxPool2d {
            kernel,
            strides,
            pads,
        } => {
            let x = get(0)?;
            let (n, c, ih, iw) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
            let (oh, ow) = (op.out_shape[2], op.out_shape[3]);
            let mut out = vec![0.0f32; n * c * oh * ow];
            for bi in 0..n {
                for ch in 0..c {
                    let x_base = (bi * c + ch) * ih * iw;
                    let o_base = (bi * c + ch) * oh * ow;
                    for oy in 0..oh {
                        for ox in 0..ow {
                            let mut mv = f32::NEG_INFINITY;
                            for ky in 0..kernel[0] {
                                let iy = (oy * strides[0] + ky) as isize - pads[0] as isize;
                                if iy < 0 || iy >= ih as isize {
                                    continue;
                                }
                                for kx in 0..kernel[1] {
                                    let ix = (ox * strides[1] + kx) as isize - pads[1] as isize;
                                    if ix >= 0 && ix < iw as isize {
                                        mv =
                                            mv.max(x.data[x_base + iy as usize * iw + ix as usize]);
                                    }
                                }
                            }
                            out[o_base + oy * ow + ox] = mv;
                        }
                    }
                }
            }
            Ok(HostTensor {
                shape: op.out_shape.clone(),
                data: out,
            })
        }
        OnnxPackOpKind::HostAvgPool2d {
            kernel,
            strides,
            pads,
        } => {
            let x = get(0)?;
            let (n, c, ih, iw) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
            let (oh, ow) = (op.out_shape[2], op.out_shape[3]);
            let mut out = vec![0.0f32; n * c * oh * ow];
            for bi in 0..n {
                for ch in 0..c {
                    let x_base = (bi * c + ch) * ih * iw;
                    let o_base = (bi * c + ch) * oh * ow;
                    for oy in 0..oh {
                        for ox in 0..ow {
                            let mut sum = 0.0f32;
                            let mut cnt = 0usize;
                            for ky in 0..kernel[0] {
                                let iy = (oy * strides[0] + ky) as isize - pads[0] as isize;
                                if iy < 0 || iy >= ih as isize {
                                    continue;
                                }
                                for kx in 0..kernel[1] {
                                    let ix = (ox * strides[1] + kx) as isize - pads[1] as isize;
                                    if ix >= 0 && ix < iw as isize {
                                        sum += x.data[x_base + iy as usize * iw + ix as usize];
                                        cnt += 1;
                                    }
                                }
                            }
                            out[o_base + oy * ow + ox] = sum / (cnt.max(1) as f32);
                        }
                    }
                }
            }
            Ok(HostTensor {
                shape: op.out_shape.clone(),
                data: out,
            })
        }
        OnnxPackOpKind::HostGlobalAvgPool => {
            let x = get(0)?;
            let (n, c, ih, iw) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
            let hw = (ih * iw).max(1);
            let mut out = vec![0.0f32; n * c];
            for bi in 0..n {
                for ch in 0..c {
                    let s = &x.data[(bi * c + ch) * hw..(bi * c + ch + 1) * hw];
                    out[bi * c + ch] = s.iter().sum::<f32>() / hw as f32;
                }
            }
            Ok(HostTensor {
                shape: op.out_shape.clone(),
                data: out,
            })
        }
        OnnxPackOpKind::HostConcat { axis } => {
            let mut inps = Vec::with_capacity(op.inputs.len());
            for i in 0..op.inputs.len() {
                inps.push(get(i)?);
            }
            eval_concat(&inps, *axis)
        }
        OnnxPackOpKind::HostSlice {
            starts,
            ends,
            axes,
            steps,
        } => eval_slice(get(0)?, starts, ends, axes, steps),
        OnnxPackOpKind::HostSplitChunk {
            axis,
            index,
            num_outputs,
        } => eval_split_chunk(get(0)?, *axis, *index, *num_outputs),
        OnnxPackOpKind::HostResize {
            scales,
            sizes,
            linear,
            half_pixel,
            align_corners,
        } => eval_resize(
            get(0)?,
            scales,
            sizes,
            *linear,
            *half_pixel,
            *align_corners,
            &op.out_shape,
        ),
        OnnxPackOpKind::HostRelu => {
            let x = get(0)?;
            Ok(HostTensor {
                shape: x.shape.clone(),
                data: x.data.iter().map(|&v| v.max(0.0)).collect(),
            })
        }
        OnnxPackOpKind::HostClip { min, max } => {
            let x = get(0)?;
            Ok(HostTensor {
                shape: x.shape.clone(),
                data: x.data.iter().map(|&v| v.clamp(*min, *max)).collect(),
            })
        }
        OnnxPackOpKind::HostGelu => {
            let x = get(0)?;
            Ok(HostTensor {
                shape: x.shape.clone(),
                data: map_values(&x.data, threads, |v| apply_fused_act(v, PackFusedAct::Gelu)),
            })
        }
        OnnxPackOpKind::HostSilu => {
            let x = get(0)?;
            Ok(HostTensor {
                shape: x.shape.clone(),
                data: x
                    .data
                    .iter()
                    .map(|&v| apply_fused_act(v, PackFusedAct::Silu))
                    .collect(),
            })
        }
        OnnxPackOpKind::HostBinary { func } => {
            eval_binary(get(0)?, get(1)?, |a, b| func.apply(a, b))
        }
        OnnxPackOpKind::HostReduceMin { axes, keepdims } => {
            eval_reduce(get(0)?, axes, *keepdims, ReduceKind::Min)
        }
        OnnxPackOpKind::HostGroupNorm {
            groups,
            scale_tensor,
            bias_tensor,
            eps,
        } => {
            let x = get(0)?;
            let (scale, bias) = (get_w(scale_tensor)?, get_w(bias_tensor)?);
            output(group_norm(&x.data, &x.shape, *groups, scale, bias, *eps))
        }
        OnnxPackOpKind::HostConvTranspose2d {
            weight_tensor,
            bias_tensor,
            geometry,
        } => {
            let x = get(0)?;
            let &[_, _, oh, ow] = op.out_shape.as_slice() else {
                return output(Err("transposed convolution needs a rank-4 output".into()));
            };
            let (w, b) = (get_w(weight_tensor)?, opt_w(bias_tensor)?);
            output(geometry.run(&x.data, &x.shape, w, b, [oh, ow], threads))
        }
        OnnxPackOpKind::HostResample {
            axis,
            taps,
            index_tensor,
            weight_tensor,
        } => {
            let x = get(0)?;
            let (index, weight) = (get_w(index_tensor)?, get_w(weight_tensor)?);
            output(resample(&x.data, &x.shape, *axis, *taps, index, weight))
        }
        OnnxPackOpKind::HostRecurrent {
            spec,
            w_tensor,
            r_tensor,
            b_tensor,
            peephole_tensor,
            has_initial_h,
            has_initial_c,
        } => {
            let x = get(0)?;
            let state = |given: bool, i: usize| -> Result<Option<&[f32]>> {
                given.then(|| get(i).map(|t| t.data.as_slice())).transpose()
            };
            let tensors = RecurrentTensors {
                w: get_w(w_tensor)?,
                r: get_w(r_tensor)?,
                b: opt_w(b_tensor)?,
                peephole: opt_w(peephole_tensor)?,
                initial_h: state(*has_initial_h, 1)?,
                initial_c: state(*has_initial_c, 1 + usize::from(*has_initial_h))?,
            };
            output(spec.run(&x.data, &x.shape, &tensors))
        }
        OnnxPackOpKind::HostUnary { func } => {
            let x = get(0)?;
            Ok(HostTensor {
                shape: x.shape.clone(),
                data: map_values(&x.data, threads, |v| func.apply(v)),
            })
        }
        OnnxPackOpKind::HostElu { alpha } => {
            let x = get(0)?;
            Ok(HostTensor {
                shape: x.shape.clone(),
                data: x
                    .data
                    .iter()
                    .map(|&v| {
                        if v >= 0.0 {
                            v
                        } else {
                            alpha * (portable_exp_f32(v) - 1.0)
                        }
                    })
                    .collect(),
            })
        }
        OnnxPackOpKind::HostTanh => {
            let x = get(0)?;
            Ok(HostTensor {
                shape: x.shape.clone(),
                data: map_values(&x.data, threads, portable_tanh_f32),
            })
        }
        OnnxPackOpKind::HostSigmoid => {
            let x = get(0)?;
            Ok(HostTensor {
                shape: x.shape.clone(),
                data: x
                    .data
                    .iter()
                    .map(|&v| 1.0 / (1.0 + portable_exp_f32(-v)))
                    .collect(),
            })
        }
        OnnxPackOpKind::HostSoftmax { axis } => eval_softmax(get(0)?, *axis),
        OnnxPackOpKind::HostPad { pads, value, mode } => eval_pad(get(0)?, pads, *value, *mode),
        OnnxPackOpKind::HostAdd => eval_binary(get(0)?, get(1)?, |a, b| a + b),
        OnnxPackOpKind::HostSub => eval_binary(get(0)?, get(1)?, |a, b| a - b),
        OnnxPackOpKind::HostMul => eval_binary(get(0)?, get(1)?, |a, b| a * b),
        OnnxPackOpKind::HostDiv => eval_binary(get(0)?, get(1)?, |a, b| a / b),
        OnnxPackOpKind::HostPow => eval_binary(get(0)?, get(1)?, portable_pow_f32),
        OnnxPackOpKind::HostSqrt => {
            let x = get(0)?;
            Ok(HostTensor {
                shape: x.shape.clone(),
                data: x.data.iter().map(|&v| v.sqrt()).collect(),
            })
        }
        OnnxPackOpKind::HostReduceMean { axes, keepdims } => {
            eval_reduce(get(0)?, axes, *keepdims, ReduceKind::Mean)
        }
        OnnxPackOpKind::HostReduceSum { axes, keepdims } => {
            eval_reduce(get(0)?, axes, *keepdims, ReduceKind::Sum)
        }
        OnnxPackOpKind::HostReduceMax { axes, keepdims } => {
            eval_reduce(get(0)?, axes, *keepdims, ReduceKind::Max)
        }
        OnnxPackOpKind::HostReduceL2 { axes, keepdims } => {
            eval_reduce(get(0)?, axes, *keepdims, ReduceKind::L2)
        }
        OnnxPackOpKind::HostReshape => {
            let x = get(0)?;
            Ok(HostTensor {
                shape: op.out_shape.clone(),
                data: x.data.clone(),
            })
        }
        OnnxPackOpKind::HostTranspose { perm } => eval_transpose(get(0)?, perm),
        OnnxPackOpKind::HostExpand => eval_expand(get(0)?, &op.out_shape),
        OnnxPackOpKind::HostGather { axis } => eval_gather(get(0)?, get(1)?, *axis),
        OnnxPackOpKind::HostGatherNd { batch_dims } => {
            eval_gather_nd(get(0)?, get(1)?, *batch_dims)
        }
        OnnxPackOpKind::HostWhere => eval_where(get(0)?, get(1)?, get(2)?),
        OnnxPackOpKind::HostTile { repeats } => eval_tile(get(0)?, repeats),
        OnnxPackOpKind::HostIdentity => Ok(get(0)?.clone()),
        OnnxPackOpKind::NpuConv2d { .. } | OnnxPackOpKind::NpuLinear { .. } => unreachable!(),
    }
}

fn norm_axis(axis: i64, rank: usize) -> usize {
    let r = rank as i64;
    let a = if axis < 0 { axis + r } else { axis };
    a.clamp(0, r.saturating_sub(1)) as usize
}

fn strides_for(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * shape[i + 1].max(1);
    }
    s
}

/// Number of elements of a tensor, or `None` if it doesn't fit in a `usize`.
fn elements(shape: &[usize]) -> Option<usize> {
    shape.iter().try_fold(1usize, |n, &dim| n.checked_mul(dim))
}

fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    const MAX_ELEMENTS: usize = 1 << 30;
    let rank = a.len().max(b.len());
    let dim = |shape: &[usize], i: usize| (i + shape.len()).checked_sub(rank).map(|i| shape[i]);
    let dims = (0..rank).map(|i| match (dim(a, i).unwrap_or(1), dim(b, i).unwrap_or(1)) {
        (a, b) if a == b || b == 1 => Some(a),
        (1, b) => Some(b),
        _ => None,
    });
    let shape: Option<Vec<usize>> = dims.collect();
    shape
        .filter(|shape| elements(shape).is_some_and(|n| n <= MAX_ELEMENTS))
        .ok_or_else(|| {
            ExtRuntimeError::Validation(format!("shapes {a:?} and {b:?} can't be broadcast"))
        })
}

/// Strides that read a tensor of shape `from` as if it were broadcast to `to`.
fn broadcast_strides(from: &[usize], to: &[usize]) -> Vec<isize> {
    let pad = to.len().saturating_sub(from.len());
    let strides = from.iter().zip(strides_for(from));
    let strides = strides.map(|(&dim, st)| if dim <= 1 { 0 } else { st as isize });
    std::iter::repeat_n(0, pad).chain(strides).collect()
}

/// Walk an output of shape `shape` in rows that are as long as the strides of all `N` operands
/// allow. `row` gets the output range, the index of the first value in each operand, and the step
/// between values in each operand.
fn for_rows<const N: usize>(
    shape: &[usize],
    strides: &[Vec<isize>; N],
    start: [isize; N],
    mut row: impl FnMut(std::ops::Range<usize>, [isize; N], [isize; N]),
) {
    let total: usize = shape.iter().product();
    if total == 0 {
        return;
    }
    // (size, step per operand) of each axis, neighbours joined where no operand jumps between them.
    let mut axes: Vec<(usize, [isize; N])> = vec![];
    for (d, &size) in shape.iter().enumerate().filter(|&(_, &size)| size > 1) {
        let step: [isize; N] = std::array::from_fn(|k| strides[k][d]);
        match axes.last_mut() {
            Some((outer, at)) if *at == step.map(|s| s * size as isize) => {
                (*outer, *at) = (*outer * size, step);
            }
            _ => axes.push((size, step)),
        }
    }
    let (len, step) = axes.pop().unwrap_or((1, [0; N]));
    let mut at = start;
    let mut count = vec![0usize; axes.len()];
    for first in (0..total).step_by(len) {
        row(first..first + len, at, step);
        for (count, (size, step)) in count.iter_mut().zip(&axes).rev() {
            *count += 1;
            for (at, step) in at.iter_mut().zip(step) {
                *at += step;
            }
            if *count < *size {
                break;
            }
            *count = 0;
            for (at, step) in at.iter_mut().zip(step) {
                *at -= step * *size as isize;
            }
        }
    }
}

/// The values of `x` in the order given by `strides`, beginning at `start`.
fn copy_strided(x: &[f32], shape: &[usize], strides: Vec<isize>, start: isize) -> Vec<f32> {
    let mut out = vec![0.0f32; shape.iter().product()];
    for_rows(shape, &[strides], [start], |range, [at], [step]| {
        let row = &mut out[range];
        match step {
            0 => row.fill(x[at as usize]),
            1 => row.copy_from_slice(&x[at as usize..][..row.len()]),
            _ => {
                for (k, v) in row.iter_mut().enumerate() {
                    *v = x[(at + k as isize * step) as usize];
                }
            }
        }
    });
    out
}

/// `f` of every value, on `threads` threads where that is worth starting them.
fn map_values(x: &[f32], threads: usize, f: impl Fn(f32) -> f32 + Sync) -> Vec<f32> {
    const MIN_VALUES_PER_THREAD: usize = 8192;
    let threads = threads.min(x.len() / MIN_VALUES_PER_THREAD);
    if threads < 2 {
        return x.iter().map(|&v| f(v)).collect();
    }
    let mut out = vec![0.0f32; x.len()];
    let chunk = x.len().div_ceil(threads);
    std::thread::scope(|s| {
        for (out, x) in out.chunks_mut(chunk).zip(x.chunks(chunk)) {
            let f = &f;
            s.spawn(move || {
                for (out, &v) in out.iter_mut().zip(x) {
                    *out = f(v);
                }
            });
        }
    });
    out
}

fn broadcast_index(flat: usize, out_shape: &[usize], in_shape: &[usize], in_st: &[usize]) -> usize {
    let rank = out_shape.len();
    let pad = rank.saturating_sub(in_shape.len());
    let mut rem = flat;
    let mut idx = 0usize;
    let mut out_stride: usize = out_shape.iter().product();
    for (d, &out_d) in out_shape.iter().enumerate() {
        let dim = out_d.max(1);
        out_stride /= dim;
        let coord = rem / out_stride;
        rem %= out_stride;
        if d >= pad {
            let id = d - pad;
            let c = if in_shape[id] <= 1 { 0 } else { coord };
            idx += c * in_st[id];
        }
    }
    idx
}

fn eval_binary(a: &HostTensor, b: &HostTensor, f: impl Fn(f32, f32) -> f32) -> Result<HostTensor> {
    if a.shape == b.shape {
        return Ok(HostTensor {
            shape: a.shape.clone(),
            data: a
                .data
                .iter()
                .zip(b.data.iter())
                .map(|(&x, &y)| f(x, y))
                .collect(),
        });
    }
    if b.data.len() == 1 {
        let bv = b.data[0];
        return Ok(HostTensor {
            shape: broadcast_shape(&a.shape, &b.shape)?,
            data: a.data.iter().map(|&x| f(x, bv)).collect(),
        });
    }
    if a.data.len() == 1 {
        let av = a.data[0];
        return Ok(HostTensor {
            shape: broadcast_shape(&a.shape, &b.shape)?,
            data: b.data.iter().map(|&y| f(av, y)).collect(),
        });
    }
    let out_shape = broadcast_shape(&a.shape, &b.shape)?;
    let total: usize = out_shape.iter().product();
    let strides = [&a.shape, &b.shape].map(|shape| broadcast_strides(shape, &out_shape));
    let mut out = vec![0.0f32; total];
    for_rows(&out_shape, &strides, [0, 0], |range, [ia, ib], [sa, sb]| {
        let row = &mut out[range];
        let (a, b, n) = (&a.data[ia as usize..], &b.data[ib as usize..], row.len());
        // The common steps get loops of their own, which the compiler can vectorize.
        match (sa, sb) {
            (1, 0) => {
                let b = b[0];
                row.iter_mut().zip(&a[..n]).for_each(|(v, &a)| *v = f(a, b));
            }
            (0, 1) => {
                let a = a[0];
                row.iter_mut().zip(&b[..n]).for_each(|(v, &b)| *v = f(a, b));
            }
            _ => {
                for (k, v) in row.iter_mut().enumerate() {
                    *v = f(a[k * sa as usize], b[k * sb as usize]);
                }
            }
        }
    });
    Ok(HostTensor {
        shape: out_shape,
        data: out,
    })
}

fn eval_matmul_broadcast(
    a: &HostTensor,
    b: &HostTensor,
    out_shape: &[usize],
) -> Result<HostTensor> {
    let a_rank = a.shape.len();
    let b_rank = b.shape.len();
    let (m, k) = if a_rank == 1 {
        (1, a.shape[0])
    } else {
        (a.shape[a_rank - 2], a.shape[a_rank - 1])
    };
    let n = if b_rank == 1 { 1 } else { b.shape[b_rank - 1] };
    let a_batch = &a.shape[..a_rank.saturating_sub(2)];
    let b_batch = &b.shape[..b_rank.saturating_sub(2)];
    let out_batch = broadcast_shape(a_batch, b_batch)?;
    let batch_total: usize = out_batch.iter().product::<usize>().max(1);
    let a_bst = strides_for(a_batch);
    let b_bst = strides_for(b_batch);
    let a_mat = m * k;
    let b_mat = k * n;
    let o_mat = m * n;
    let mut out = vec![0.0f32; batch_total * o_mat];
    for bi in 0..batch_total {
        let ai = if a_batch.is_empty() {
            0
        } else {
            broadcast_index(bi, &out_batch, a_batch, &a_bst)
        };
        let bbi = if b_batch.is_empty() {
            0
        } else {
            broadcast_index(bi, &out_batch, b_batch, &b_bst)
        };
        let aslice = &a.data[ai * a_mat..(ai + 1) * a_mat];
        let bslice = &b.data[bbi * b_mat..(bbi + 1) * b_mat];
        let oslice = &mut out[bi * o_mat..(bi + 1) * o_mat];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f32;
                for kk in 0..k {
                    acc += aslice[r * k + kk] * bslice[kk * n + c];
                }
                oslice[r * n + c] = acc;
            }
        }
    }
    Ok(HostTensor {
        shape: out_shape.to_vec(),
        data: out,
    })
}

fn eval_concat(inputs: &[&HostTensor], axis: i64) -> Result<HostTensor> {
    let rank = inputs[0].shape.len();
    let ax = norm_axis(axis, rank);
    let mut out_shape = inputs[0].shape.clone();
    out_shape[ax] = inputs.iter().map(|t| t.shape[ax]).sum();
    let outer: usize = out_shape[..ax].iter().product::<usize>().max(1);
    let inner: usize = out_shape[ax + 1..].iter().product::<usize>().max(1);
    let mut out = Vec::with_capacity(out_shape.iter().product());
    for o in 0..outer {
        for inp in inputs {
            let chunk = inp.shape[ax] * inner;
            let start = o * chunk;
            out.extend_from_slice(&inp.data[start..start + chunk]);
        }
    }
    Ok(HostTensor {
        shape: out_shape,
        data: out,
    })
}

fn eval_slice(
    x: &HostTensor,
    starts: &[i64],
    ends: &[i64],
    axes: &[i64],
    steps: &[i64],
) -> Result<HostTensor> {
    let rank = x.shape.len();
    let mut ax_starts: Vec<isize> = vec![0; rank];
    let mut ax_steps: Vec<isize> = vec![1; rank];
    let mut out_shape = x.shape.clone();
    for i in 0..starts.len() {
        let ax = if i < axes.len() {
            norm_axis(axes[i], rank)
        } else {
            i.min(rank.saturating_sub(1))
        };
        let step = if i < steps.len() { steps[i] } else { 1 };
        let dim = x.shape[ax] as i64;
        let clamp_idx = |v: i64, step_neg: bool| -> i64 {
            let v = if v < 0 { v + dim } else { v };
            if step_neg {
                v.clamp(-1, dim - 1)
            } else {
                v.clamp(0, dim)
            }
        };
        let s = clamp_idx(starts[i], step < 0);
        let e = clamp_idx(ends[i], step < 0);
        let len = if step > 0 {
            if e <= s {
                0
            } else {
                ((e - s + step - 1) / step) as usize
            }
        } else if e >= s {
            0
        } else {
            ((s - e - step - 1) / (-step)) as usize
        };
        ax_starts[ax] = s as isize;
        ax_steps[ax] = step as isize;
        out_shape[ax] = len;
    }
    let strides = strides_for(&x.shape).into_iter().map(|s| s as isize);
    let start = strides.clone().zip(&ax_starts).map(|(s, at)| s * at).sum();
    let strides = strides.zip(&ax_steps).map(|(s, step)| s * step).collect();
    Ok(HostTensor {
        data: copy_strided(&x.data, &out_shape, strides, start),
        shape: out_shape,
    })
}

fn eval_split_chunk(
    x: &HostTensor,
    axis: i64,
    index: usize,
    num_outputs: usize,
) -> Result<HostTensor> {
    let rank = x.shape.len();
    let ax = norm_axis(axis, rank);
    let dim = x.shape[ax];
    let base = dim.div_ceil(num_outputs.max(1));
    let start = (index * base).min(dim);
    let end = (start + base).min(dim);
    eval_slice(x, &[start as i64], &[end as i64], &[ax as i64], &[1])
}

fn eval_resize(
    x: &HostTensor,
    scales: &[f32],
    sizes: &[usize],
    linear: bool,
    half_pixel: bool,
    align_corners: bool,
    out_shape: &[usize],
) -> Result<HostTensor> {
    let rank = x.shape.len();
    if rank != 4 {
        let mut target = out_shape.to_vec();
        if !sizes.is_empty() && sizes.len() == rank {
            target = sizes.to_vec();
        }
        let total: usize = target.iter().product();
        let in_st = strides_for(&x.shape);
        let out_st = strides_for(&target);
        let mut out = vec![0.0f32; total];
        for (flat, dst) in out.iter_mut().enumerate() {
            let mut rem = flat;
            let mut src_idx = 0usize;
            for d in 0..rank {
                let c = rem / out_st[d];
                rem %= out_st[d];
                let scale = if d < scales.len() && scales[d] > 0.0 {
                    scales[d]
                } else {
                    target[d] as f32 / x.shape[d].max(1) as f32
                };
                let sc = ((c as f32 / scale).floor() as isize)
                    .clamp(0, x.shape[d].saturating_sub(1) as isize)
                    as usize;
                src_idx += sc * in_st[d];
            }
            *dst = x.data[src_idx];
        }
        return Ok(HostTensor {
            shape: target,
            data: out,
        });
    }
    let (n, c, ih, iw) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    let (oh, ow) = if sizes.len() == 4 {
        (sizes[2], sizes[3])
    } else if out_shape.len() == 4 {
        (out_shape[2], out_shape[3])
    } else {
        (
            ((ih as f32) * scales.get(2).copied().unwrap_or(1.0)).round() as usize,
            ((iw as f32) * scales.get(3).copied().unwrap_or(1.0)).round() as usize,
        )
    };
    let map_coord = |o: usize, i_len: usize, o_len: usize| -> f32 {
        if align_corners {
            if o_len <= 1 {
                0.0
            } else {
                (o as f32) * ((i_len - 1) as f32) / ((o_len - 1) as f32)
            }
        } else if half_pixel {
            ((o as f32 + 0.5) * (i_len as f32) / (o_len.max(1) as f32) - 0.5)
                .clamp(0.0, i_len.saturating_sub(1) as f32)
        } else {
            ((o as f32) * (i_len as f32) / (o_len.max(1) as f32))
                .clamp(0.0, i_len.saturating_sub(1) as f32)
        }
    };
    let mut out = vec![0.0f32; n * c * oh * ow];
    for bi in 0..n {
        for ch in 0..c {
            let x_base = (bi * c + ch) * ih * iw;
            let o_base = (bi * c + ch) * oh * ow;
            for oy in 0..oh {
                let fy = map_coord(oy, ih, oh);
                for ox in 0..ow {
                    let fx = map_coord(ox, iw, ow);
                    let val = if linear {
                        let y0 = (fy.floor() as usize).min(ih.saturating_sub(1));
                        let x0 = (fx.floor() as usize).min(iw.saturating_sub(1));
                        let y1 = (y0 + 1).min(ih.saturating_sub(1));
                        let x1 = (x0 + 1).min(iw.saturating_sub(1));
                        let wy = fy - y0 as f32;
                        let wx = fx - x0 as f32;
                        let v00 = x.data[x_base + y0 * iw + x0];
                        let v01 = x.data[x_base + y0 * iw + x1];
                        let v10 = x.data[x_base + y1 * iw + x0];
                        let v11 = x.data[x_base + y1 * iw + x1];
                        (v00 * (1.0 - wx) + v01 * wx) * (1.0 - wy)
                            + (v10 * (1.0 - wx) + v11 * wx) * wy
                    } else {
                        let iy = (fy.floor() as usize).min(ih.saturating_sub(1));
                        let ix = (fx.floor() as usize).min(iw.saturating_sub(1));
                        x.data[x_base + iy * iw + ix]
                    };
                    out[o_base + oy * ow + ox] = val;
                }
            }
        }
    }
    Ok(HostTensor {
        shape: vec![n, c, oh, ow],
        data: out,
    })
}

fn eval_softmax(x: &HostTensor, axis: i32) -> Result<HostTensor> {
    let rank = x.shape.len();
    let ax = norm_axis(axis as i64, rank);
    let outer: usize = x.shape[..ax].iter().product::<usize>().max(1);
    let dim = x.shape[ax].max(1);
    let inner: usize = x.shape[ax + 1..].iter().product::<usize>().max(1);
    let mut out = vec![0.0f32; x.data.len()];
    for o in 0..outer {
        for inn in 0..inner {
            let mut mx = f32::NEG_INFINITY;
            for d in 0..dim {
                mx = mx.max(x.data[(o * dim + d) * inner + inn]);
            }
            let mut sum = 0.0f32;
            for d in 0..dim {
                let e = portable_exp_f32(x.data[(o * dim + d) * inner + inn] - mx);
                out[(o * dim + d) * inner + inn] = e;
                sum += e;
            }
            let inv = 1.0 / sum.max(1e-30);
            for d in 0..dim {
                out[(o * dim + d) * inner + inn] *= inv;
            }
        }
    }
    Ok(HostTensor {
        shape: x.shape.clone(),
        data: out,
    })
}

fn eval_pad(x: &HostTensor, pads: &[i64], value: f32, mode: PackPadMode) -> Result<HostTensor> {
    let rank = x.shape.len();
    let mut out_shape = x.shape.clone();
    for d in 0..rank {
        let pb = pads.get(d).copied().unwrap_or(0);
        let pe = pads.get(rank + d).copied().unwrap_or(0);
        out_shape[d] = ((x.shape[d] as i64) + pb + pe).max(0) as usize;
    }
    let total: usize = out_shape.iter().product();
    let in_st = strides_for(&x.shape);
    let out_st = strides_for(&out_shape);
    let mut out = vec![value; total];
    for (flat, dst) in out.iter_mut().enumerate() {
        let mut rem = flat;
        let mut src_idx = 0usize;
        let mut oob = false;
        for d in 0..rank {
            let coord = (rem / out_st[d]) as i64;
            rem %= out_st[d];
            let pb = pads.get(d).copied().unwrap_or(0);
            let dim = x.shape[d] as i64;
            let mut sc = coord - pb;
            if sc < 0 || sc >= dim {
                match mode {
                    PackPadMode::Constant => {
                        oob = true;
                        break;
                    }
                    PackPadMode::Edge => {
                        sc = sc.clamp(0, dim - 1);
                    }
                    PackPadMode::Reflect if dim == 1 => sc = 0,
                    PackPadMode::Reflect => {
                        let max_i = (dim - 1).max(1);
                        while sc < 0 || sc >= dim {
                            if sc < 0 {
                                sc = -sc;
                            }
                            if sc >= dim {
                                sc = 2 * max_i - sc;
                            }
                        }
                    }
                }
            }
            src_idx += (sc as usize) * in_st[d];
        }
        if !oob {
            *dst = x.data[src_idx];
        }
    }
    Ok(HostTensor {
        shape: out_shape,
        data: out,
    })
}

#[derive(Clone, Copy)]
enum ReduceKind {
    Mean,
    Sum,
    Max,
    Min,
    L2,
}

fn eval_reduce(
    x: &HostTensor,
    axes: &[i64],
    keepdims: bool,
    kind: ReduceKind,
) -> Result<HostTensor> {
    let rank = x.shape.len();
    let mut is_red = vec![false; rank];
    if axes.is_empty() {
        is_red.fill(true);
    } else {
        for &a in axes {
            is_red[norm_axis(a, rank)] = true;
        }
    }
    let mut red_shape = Vec::with_capacity(rank);
    let mut out_shape = Vec::new();
    let mut red_count = 1usize;
    for d in 0..rank {
        if is_red[d] {
            red_shape.push(1);
            red_count *= x.shape[d].max(1);
            if keepdims {
                out_shape.push(1);
            }
        } else {
            red_shape.push(x.shape[d]);
            out_shape.push(x.shape[d]);
        }
    }
    let total_out: usize = red_shape.iter().product();
    let in_st = strides_for(&x.shape);
    let red_st = strides_for(&red_shape);
    let init = match kind {
        ReduceKind::Max => f32::NEG_INFINITY,
        ReduceKind::Min => f32::INFINITY,
        _ => 0.0f32,
    };
    let mut acc = vec![init; total_out];
    for (flat, &v) in x.data.iter().enumerate() {
        let mut rem = flat;
        let mut o_idx = 0usize;
        for d in 0..rank {
            let c = rem / in_st[d];
            rem %= in_st[d];
            if !is_red[d] {
                o_idx += c * red_st[d];
            }
        }
        match kind {
            ReduceKind::Mean | ReduceKind::Sum => acc[o_idx] += v,
            ReduceKind::Max => acc[o_idx] = acc[o_idx].max(v),
            ReduceKind::Min => acc[o_idx] = acc[o_idx].min(v),
            ReduceKind::L2 => acc[o_idx] += v * v,
        }
    }
    match kind {
        ReduceKind::Mean => {
            let inv = 1.0 / red_count.max(1) as f32;
            for v in &mut acc {
                *v *= inv;
            }
        }
        ReduceKind::L2 => {
            for v in &mut acc {
                *v = v.sqrt();
            }
        }
        _ => {}
    }
    Ok(HostTensor {
        shape: out_shape,
        data: acc,
    })
}

fn eval_transpose(x: &HostTensor, perm: &[usize]) -> Result<HostTensor> {
    let rank = x.shape.len();
    // An empty permutation reverses the axes, as ONNX Transpose does without `perm`.
    let reversed: Vec<usize>;
    let perm = if perm.is_empty() {
        reversed = (0..rank).rev().collect();
        &reversed
    } else {
        perm
    };
    if perm.len() != rank || (0..rank).any(|axis| !perm.contains(&axis)) {
        return Err(ExtRuntimeError::Validation(format!(
            "{perm:?} is not a permutation of the {rank} axes"
        )));
    }
    let out_shape: Vec<usize> = perm.iter().map(|&p| x.shape[p]).collect();
    let strides = strides_for(&x.shape);
    let strides = perm.iter().map(|&p| strides[p] as isize).collect();
    Ok(HostTensor {
        data: copy_strided(&x.data, &out_shape, strides, 0),
        shape: out_shape,
    })
}

fn eval_expand(x: &HostTensor, out_shape: &[usize]) -> Result<HostTensor> {
    if broadcast_shape(&x.shape, out_shape)? != out_shape {
        return Err(ExtRuntimeError::Validation(format!(
            "shape {:?} can't be expanded to {out_shape:?}",
            x.shape
        )));
    }
    let strides = broadcast_strides(&x.shape, out_shape);
    Ok(HostTensor {
        data: copy_strided(&x.data, out_shape, strides, 0),
        shape: out_shape.to_vec(),
    })
}

fn eval_gather(data: &HostTensor, indices: &HostTensor, axis: i64) -> Result<HostTensor> {
    let rank = data.shape.len();
    let ax = norm_axis(axis, rank);
    let dim = data.shape[ax] as i64;
    let mut out_shape = Vec::with_capacity(rank - 1 + indices.shape.len());
    out_shape.extend_from_slice(&data.shape[..ax]);
    out_shape.extend_from_slice(&indices.shape);
    out_shape.extend_from_slice(&data.shape[ax + 1..]);
    let outer: usize = data.shape[..ax].iter().product::<usize>().max(1);
    let inner: usize = data.shape[ax + 1..].iter().product::<usize>().max(1);
    let mut out = Vec::with_capacity(out_shape.iter().product());
    for o in 0..outer {
        for &raw_i in &indices.data {
            let mut idx = raw_i.round() as i64;
            if idx < 0 {
                idx += dim;
            }
            let idx = idx.clamp(0, dim.saturating_sub(1)) as usize;
            let base = (o * data.shape[ax] + idx) * inner;
            out.extend_from_slice(&data.data[base..base + inner]);
        }
    }
    Ok(HostTensor {
        shape: out_shape,
        data: out,
    })
}

fn eval_gather_nd(
    data: &HostTensor,
    indices: &HostTensor,
    batch_dims: usize,
) -> Result<HostTensor> {
    let k = *indices.shape.last().unwrap_or(&1);
    let idx_prefix = &indices.shape[..indices.shape.len().saturating_sub(1)];
    let mut out_shape = idx_prefix.to_vec();
    out_shape.extend_from_slice(&data.shape[batch_dims + k..]);
    let slice_len: usize = data.shape[batch_dims + k..]
        .iter()
        .product::<usize>()
        .max(1);
    let batch_size: usize = data.shape[..batch_dims].iter().product::<usize>().max(1);
    let idx_per_batch: usize = idx_prefix[batch_dims..].iter().product::<usize>().max(1);
    let data_per_batch = data.data.len() / batch_size.max(1);
    let data_st = strides_for(&data.shape[batch_dims..]);
    let mut out = Vec::with_capacity(out_shape.iter().product());
    for b in 0..batch_size {
        for j in 0..idx_per_batch {
            let idx_base = (b * idx_per_batch + j) * k;
            let mut off = 0usize;
            for d in 0..k {
                let dim = data.shape[batch_dims + d] as i64;
                let mut c = indices.data[idx_base + d].round() as i64;
                if c < 0 {
                    c += dim;
                }
                let c = c.clamp(0, dim.saturating_sub(1)) as usize;
                off += c * data_st[d];
            }
            let start = b * data_per_batch + off;
            out.extend_from_slice(&data.data[start..start + slice_len]);
        }
    }
    Ok(HostTensor {
        shape: out_shape,
        data: out,
    })
}

fn eval_where(cond: &HostTensor, x: &HostTensor, y: &HostTensor) -> Result<HostTensor> {
    let out_shape = broadcast_shape(&broadcast_shape(&cond.shape, &x.shape)?, &y.shape)?;
    let total: usize = out_shape.iter().product();
    let strides =
        [&cond.shape, &x.shape, &y.shape].map(|shape| broadcast_strides(shape, &out_shape));
    let mut out = vec![0.0f32; total];
    for_rows(&out_shape, &strides, [0; 3], |range, at, step| {
        for (k, v) in out[range].iter_mut().enumerate() {
            let [c, x_at, y_at] = std::array::from_fn(|i| (at[i] + k as isize * step[i]) as usize);
            *v = if cond.data[c] != 0.0 {
                x.data[x_at]
            } else {
                y.data[y_at]
            };
        }
    });
    Ok(HostTensor {
        shape: out_shape,
        data: out,
    })
}

fn eval_tile(x: &HostTensor, repeats: &[i64]) -> Result<HostTensor> {
    let rank = x.shape.len();
    let mut out_shape = x.shape.clone();
    for (d, dim) in out_shape.iter_mut().enumerate() {
        let r = repeats.get(d).copied().unwrap_or(1).max(1) as usize;
        *dim *= r;
    }
    let total: usize = out_shape.iter().product();
    let in_st = strides_for(&x.shape);
    let out_st = strides_for(&out_shape);
    let mut out = vec![0.0f32; total];
    for (flat, dst) in out.iter_mut().enumerate() {
        let mut rem = flat;
        let mut src_idx = 0usize;
        for d in 0..rank {
            let c = rem / out_st[d];
            rem %= out_st[d];
            src_idx += (c % x.shape[d].max(1)) * in_st[d];
        }
        *dst = x.data[src_idx];
    }
    Ok(HostTensor {
        shape: out_shape,
        data: out,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concat_split_slice_resize_and_depthwise_match_reference() {
        let a = HostTensor {
            shape: vec![1, 2, 2, 2],
            data: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        };
        let b = HostTensor {
            shape: vec![1, 1, 2, 2],
            data: vec![9.0, 10.0, 11.0, 12.0],
        };
        let cat = eval_concat(&[&a, &b], 1).unwrap();
        assert_eq!(cat.shape, vec![1, 3, 2, 2]);
        assert_eq!(cat.data.len(), 12);

        let sl = eval_slice(&cat, &[1], &[3], &[1], &[1]).unwrap();
        assert_eq!(sl.shape, vec![1, 2, 2, 2]);
        assert_eq!(sl.data, vec![5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);

        let sp0 = eval_split_chunk(&sl, 1, 0, 2).unwrap();
        let sp1 = eval_split_chunk(&sl, 1, 1, 2).unwrap();
        assert_eq!(sp0.data, vec![5.0, 6.0, 7.0, 8.0]);
        assert_eq!(sp1.data, vec![9.0, 10.0, 11.0, 12.0]);

        let up = eval_resize(
            &sp0,
            &[1.0, 1.0, 2.0, 2.0],
            &[],
            false,
            false,
            false,
            &[1, 1, 4, 4],
        )
        .unwrap();
        assert_eq!(up.shape, vec![1, 1, 4, 4]);
        assert_eq!(up.data[0], 5.0);
        assert_eq!(up.data[15], 8.0);
    }

    /// Every combination of small axes against a lookup by coordinates for each value.
    #[test]
    fn row_loops_match_a_lookup_per_value() {
        let tensor = |shape: &[usize], first: usize| HostTensor {
            shape: shape.to_vec(),
            data: (first..)
                .take(shape.iter().product())
                .map(|v| v as f32)
                .collect(),
        };
        // The value of `x`, broadcast to a larger shape, at the coordinates `c`.
        let at = |x: &HostTensor, c: &[usize]| {
            let c = &c[c.len() - x.shape.len()..];
            let flat = x.shape.iter().zip(c);
            x.data[flat.fold(0, |i, (&dim, &c)| i * dim + if dim == 1 { 0 } else { c })]
        };
        let each = |shape: &[usize], f: &dyn Fn(&[usize]) -> f32| -> Vec<f32> {
            (0..shape.iter().product())
                .map(|mut flat: usize| {
                    let mut c = vec![0; shape.len()];
                    for (c, &dim) in c.iter_mut().zip(shape).rev() {
                        (*c, flat) = (flat % dim, flat / dim);
                    }
                    f(&c)
                })
                .collect()
        };

        let shape = [2usize, 3, 1, 4];
        // Each bit of a mask turns one axis into a broadcast one; leading ones are dropped.
        let part = |mask: usize, first: usize| {
            let dims: Vec<usize> = (0..4)
                .map(|d| if mask >> d & 1 == 1 { 1 } else { shape[d] })
                .collect();
            let skip = if mask & 16 == 0 {
                0
            } else {
                dims.iter().take_while(|&&d| d == 1).count()
            };
            tensor(&dims[skip..], first)
        };
        for (ma, mb) in (0..32).flat_map(|a| (0..32).map(move |b| (a, b))) {
            let (a, b) = (part(ma, 1), part(mb, 100));
            let got = eval_binary(&a, &b, |a, b| a * 1000.0 + b).unwrap();
            let want = each(&got.shape, &|c| at(&a, c) * 1000.0 + at(&b, c));
            assert_eq!(got.data, want, "{:?} and {:?}", a.shape, b.shape);

            let mut cond = part(ma ^ mb, 0);
            cond.data.iter_mut().for_each(|v| *v = (*v % 3.0).min(1.0));
            let got = eval_where(&cond, &a, &b).unwrap();
            let pick = |c: &[usize]| at(if at(&cond, c) != 0.0 { &a } else { &b }, c);
            assert_eq!(got.data, each(&got.shape, &pick), "where {ma} {mb}");
        }
        for mask in 0..32 {
            let x = part(mask, 1);
            let got = eval_expand(&x, &shape).unwrap();
            assert_eq!(got.data, each(&shape, &|c| at(&x, c)), "{:?}", x.shape);
        }

        let x = tensor(&[2, 3, 4, 5], 0);
        for code in 0..256 {
            let perm: Vec<usize> = (0..4).map(|i| code >> (2 * i) & 3).collect();
            if (0..4).any(|d| !perm.contains(&d)) {
                continue;
            }
            let got = eval_transpose(&x, &perm).unwrap();
            let want = each(&got.shape, &|c| {
                let mut from = [0; 4];
                perm.iter().zip(c).for_each(|(&p, &c)| from[p] = c);
                at(&x, &from)
            });
            assert_eq!(got.data, want, "{perm:?}");
        }

        for (axis, start, end, step) in [0usize, 2, 3].into_iter().flat_map(|axis| {
            let ends = (0..6i64).flat_map(|s| (0..6i64).map(move |e| (s, e)));
            ends.flat_map(move |(s, e)| [1i64, 2, 3, -1, -2].map(|step| (axis, s, e, step)))
        }) {
            // Counted from the end, so that -6 lies before the first value of every axis.
            let (from, to) = (start - 6, end - 6);
            let got = eval_slice(&x, &[from, 1], &[to, 3], &[axis as i64, 1], &[step, 1]).unwrap();
            let dim = x.shape[axis] as i64;
            let (low, high) = if step > 0 { (0, dim) } else { (-1, dim - 1) };
            let (from, to) = ((from + dim).clamp(low, high), (to + dim).clamp(low, high));
            let picked: Vec<i64> = std::iter::successors(Some(from), |v| Some(v + step))
                .take_while(|&v| if step > 0 { v < to } else { v > to })
                .collect();
            let mut shape = x.shape.clone();
            (shape[1], shape[axis]) = (2, picked.len());
            assert_eq!(got.shape, shape, "axis {axis} {start}..{end} by {step}");
            let want = each(&shape, &|c| {
                let mut c = c.to_vec();
                (c[1], c[axis]) = (c[1] + 1, picked[c[axis]] as usize);
                at(&x, &c)
            });
            assert_eq!(got.data, want, "axis {axis} {start}..{end} by {step}");
        }

        // Uneven shares per thread.
        let x: Vec<f32> = (0..50_001).map(|v| v as f32).collect();
        let want: Vec<f32> = x.iter().map(|v| v + 0.5).collect();
        for threads in [1, 2, 5, 64] {
            assert_eq!(map_values(&x, threads, |v| v + 0.5), want);
        }
    }

    fn unhex(v: &serde_json::Value) -> Vec<f32> {
        v.as_str()
            .unwrap()
            .as_bytes()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| u32::from_str_radix(std::str::from_utf8(c).unwrap(), 16).unwrap())
            .map(|v| f32::from_bits(v.swap_bytes()))
            .collect()
    }

    /// Runs a plan without NPU ops, as [`OnnxPackRunner::infer`] does.
    fn run_host_plan(
        plan: OnnxPackPlan,
        host_f32: HashMap<String, Vec<f32>>,
        inputs: &[&[f32]],
    ) -> Result<Vec<OnnxPackOutput>> {
        let mut runner = OnnxPackRunner {
            last_use: vec![usize::MAX; plan.num_values],
            is_output_vid: vec![false; plan.num_values],
            plan,
            opts: PackLlmOptions::default(),
            dev: None,
            io: None,
            ddr_keep: BankAllocator::new(1).keep_switch(),
            ddr_allocated_bytes: 0,
            load_ms: 0.0,
            projs: HashMap::new(),
            host_f32,
            im2col_buf: Vec::new(),
            out_rows_buf: Vec::new(),
            host_threads: 2,
        };
        Ok(runner.infer(inputs)?.outputs)
    }

    /// Host-only packs of one-operator ONNX models against outputs recorded from onnxruntime.
    #[test]
    fn host_ops_match_onnxruntime() {
        let cases: Vec<serde_json::Value> =
            serde_json::from_str(include_str!("../tests/fixtures/onnx_ops.json")).unwrap();
        assert!(!cases.is_empty());
        for case in &cases {
            let name = case["name"].as_str().unwrap();
            let plan = serde_json::to_vec(&case["plan"]).unwrap();
            let version = case["plan"]["version"].as_u64().unwrap() as u32;
            let features: Vec<String> = onnx_plan_feature(version)
                .into_iter()
                .map(str::to_owned)
                .collect();
            let plan = parse_plan(&plan, &features).unwrap();
            let host_f32 = case["tensors"]
                .as_object()
                .unwrap()
                .iter()
                .map(|(k, v)| (k.clone(), unhex(v)))
                .collect();
            let inputs: Vec<Vec<f32>> = case["inputs"]
                .as_array()
                .unwrap()
                .iter()
                .map(|t| unhex(&t["data"]))
                .collect();
            let refs: Vec<&[f32]> = inputs.iter().map(Vec::as_slice).collect();
            let got = run_host_plan(plan, host_f32, &refs).unwrap();
            let want = case["outputs"].as_array().unwrap();
            assert_eq!(got.len(), want.len(), "{name}");
            for (g, w) in got.iter().zip(want) {
                assert_eq!(serde_json::json!(g.shape), w["shape"], "{name}");
                for (i, (&a, b)) in g.data.iter().zip(unhex(&w["data"])).enumerate() {
                    let close = a == b
                        || (a.is_nan() && b.is_nan())
                        || (a.is_finite() && (a - b).abs() <= 2e-5 * b.abs().max(1.0));
                    assert!(close, "{name}: value {i} is {a}, onnxruntime has {b}");
                }
            }
        }
    }

    /// The inputs are values where `expf`, `tanhf` or `powf` of glibc 2.39 round differently, and
    /// the expected bits were computed with exact arithmetic.
    #[test]
    fn host_math_does_not_depend_on_the_c_library() {
        let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let floats = |v: &[u32]| v.iter().map(|&v| f32::from_bits(v)).collect::<Vec<_>>();
        let run = |op: serde_json::Value, inputs: &[&[f32]], shape: &[usize]| {
            let n = inputs.len();
            let ids: Vec<usize> = (0..n).collect();
            let ios: Vec<_> = ids
                .iter()
                .map(|i| serde_json::json!({"vid": i, "name": format!("x{i}"), "shape": shape}))
                .collect();
            let plan = serde_json::json!({
                "version": 1, "model_name": "m", "inputs": ios,
                "outputs": [{"vid": n, "name": "y", "shape": shape}],
                "num_values": n + 1, "value_shapes": vec![shape; n + 1], "npu_subgraphs": 0,
                "host_ops": 1, "npu_macs": 0, "total_macs": 0,
                "ops": [{"name": "n", "inputs": ids, "output": n, "out_shape": shape, "kind": op}],
            });
            let plan = parse_plan(&serde_json::to_vec(&plan).unwrap(), &[]).unwrap();
            bits(&run_host_plan(plan, HashMap::new(), inputs).unwrap()[0].data)
        };

        let sigmoid_x = floats(&[0x3f78_3db8, 0xc017_a5b0, 0xc03a_0f51]);
        for (op, x, want) in [
            (
                serde_json::json!({"op": "host_tanh"}),
                floats(&[0x3f35_4cd8, 0xbe2b_3270, 0x3ebf_6750]),
                [0x3f1c_0b6b, 0xbe29_9ea0, 0x3eb6_f57c],
            ),
            (
                serde_json::json!({"op": "host_sigmoid"}),
                sigmoid_x.clone(),
                [0x3f39_9d68, 0x3daf_29ef, 0x3d54_2bc0],
            ),
            (
                serde_json::json!({"op": "host_elu", "alpha": 1.0}),
                floats(&[0xc005_81b4, 0xbf22_db88, 0xbeea_6fc0]),
                [0xbf60_35e4, 0xbef0_fcfc, 0xbebc_191c],
            ),
        ] {
            assert_eq!(run(op.clone(), &[&x], &[3]), want, "{op}");
        }

        let softmax = serde_json::json!({"op": "host_softmax", "axis": 1});
        let x = floats(&[0, 0xbead_7980, 0, 0xc020_870a, 0, 0xbfad_b629]);
        let want = [
            0x3f15_7ab0,
            0x3ed5_0aa2,
            0x3f6c_ba4b,
            0x3d9a_2da7,
            0x3f4b_9839,
            0x3e51_9f1b,
        ];
        assert_eq!(run(softmax, &[&x], &[3, 2]), want);

        for (y, x, want) in [
            (
                2.0f32,
                [0xbea0_8800, 0x3e05_0800, 0xc022_e1de],
                [0x3dc9_5490, 0x3c8a_42a0, 0x40cf_4548],
            ),
            (
                0.5,
                [0x3faf_a014, 0x3f46_dce0, 0x3fba_2770],
                [0x3f95_eef6, 0x3f61_a144, 0x3f9a_5cbf],
            ),
            (
                2.2,
                [0x3f45_2960, 0x3ff5_c994, 0x4025_bb14],
                [0x3f10_1e78, 0x4086_6fe8, 0x4101_c7ed],
            ),
        ] {
            let pow = serde_json::json!({"op": "host_pow"});
            assert_eq!(run(pow, &[&floats(&x), &[y; 3]], &[3]), want, "pow {y}");
        }

        let fused = |x: &[f32], act| {
            let y: Vec<f32> = x.iter().map(|&v| apply_fused_act(v, act)).collect();
            bits(&y)
        };
        assert_eq!(
            fused(
                &floats(&[0xbf00_65c8, 0x3f6a_33e8, 0xbf55_fef8]),
                PackFusedAct::Gelu
            ),
            [0xbe1e_32f4, 0x3f3f_fbc6, 0xbe2c_a9ec]
        );
        assert_eq!(
            fused(&sigmoid_x, PackFusedAct::Silu),
            [0x3f33_fd3d, 0xbe4f_8635, 0xbe1a_347b]
        );
    }

    /// Shape in the plan and number of values in the pack.
    type Constant<'a> = (&'a [usize], usize);

    /// Runs `op` on constants.
    fn run_on_constants(
        op: serde_json::Value,
        constants: &[Constant],
        out_shape: &[usize],
    ) -> Result<Vec<usize>> {
        let n = constants.len();
        let mut ops: Vec<_> = constants
            .iter()
            .enumerate()
            .map(|(i, (shape, _))| {
                serde_json::json!({
                    "name": format!("c{i}"), "inputs": [], "output": i, "out_shape": shape,
                    "kind": {"op": "host_constant", "tensor": format!("c{i}"), "shape": shape},
                })
            })
            .collect();
        ops.push(serde_json::json!({
            "name": "n", "inputs": (0..n).collect::<Vec<_>>(), "output": n,
            "out_shape": out_shape, "kind": op,
        }));
        let plan = serde_json::json!({
            "version": 3, "model_name": "m", "inputs": [],
            "outputs": [{"vid": n, "name": "y", "shape": out_shape}],
            "num_values": n + 1, "value_shapes": vec![out_shape; n + 1], "npu_subgraphs": 0,
            "host_ops": n + 1, "npu_macs": 0, "total_macs": 0, "ops": ops,
        });
        let plan = parse_plan(
            &serde_json::to_vec(&plan).unwrap(),
            &["onnx_plan_v3".into()],
        )?;
        let data = constants.iter().enumerate();
        let data = data.map(|(i, &(_, len))| (format!("c{i}"), vec![1.0; len]));
        run_host_plan(plan, data.collect(), &[]).map(|mut out| out.remove(0).shape)
    }

    #[test]
    fn shapes_that_do_not_fit_the_data_are_refused() {
        let op = |name: &str| serde_json::json!({"op": name});
        let binary = [
            op("host_add"),
            op("host_sub"),
            op("host_mul"),
            op("host_div"),
            op("host_pow"),
            serde_json::json!({"op": "host_binary", "func": "max"}),
        ];
        let huge = 1usize << 32;
        for op in &binary {
            let run = |a: Constant, b: Constant, out: &[usize]| {
                run_on_constants(op.clone(), &[a, b], out)
            };
            assert_eq!(run((&[2, 3], 6), (&[3], 3), &[2, 3]).unwrap(), [2, 3]);
            assert_eq!(run((&[2, 1], 2), (&[], 1), &[2, 1]).unwrap(), [2, 1]);
            assert_eq!(run((&[0, 1], 0), (&[1, 3], 3), &[0, 3]).unwrap(), [0, 3]);
            // More or fewer values than the shape has, also where the product wraps.
            for (shape, len) in [
                (&[2, 3][..], 5),
                (&[2, 3], 7),
                (&[2, 3], 1),
                (&[huge, huge], 0),
            ] {
                assert!(
                    run((shape, len), (&[3], 3), &[2, 3]).is_err(),
                    "{op} {shape:?}"
                );
                assert!(
                    run((&[3], 3), (shape, len), &[2, 3]).is_err(),
                    "{op} {shape:?}"
                );
            }
            // Shapes that can't be broadcast, and a result far larger than the inputs.
            assert!(run((&[2, 3], 6), (&[2, 2], 4), &[2, 3]).is_err());
            assert!(run((&[2, 0], 0), (&[2, 3], 6), &[2, 3]).is_err());
            let long = 1usize << 16;
            assert!(run((&[long, 1], long), (&[1, long], long), &[long, long]).is_err());
        }

        let pick = |c: Constant, x: Constant, y: Constant| {
            run_on_constants(op("host_where"), &[c, x, y], &[2, 3])
        };
        assert_eq!(pick((&[2, 1], 2), (&[3], 3), (&[], 1)).unwrap(), [2, 3]);
        assert!(pick((&[2, 3], 5), (&[3], 3), (&[3], 3)).is_err());
        assert!(pick((&[2, 1], 2), (&[2], 2), (&[3], 3)).is_err());

        let expand = |x: Constant, out: &[usize]| run_on_constants(op("host_expand"), &[x], out);
        assert_eq!(expand((&[2, 1], 2), &[4, 2, 3]).unwrap(), [4, 2, 3]);
        assert!(expand((&[2, 3], 5), &[2, 3]).is_err());
        assert!(expand((&[2, 3], 6), &[2, 2]).is_err());
        assert!(expand((&[1, 2, 3], 6), &[2, 3]).is_err());

        // Unary ops and Reshape pass the shape on.
        for name in [
            "host_relu",
            "host_tanh",
            "host_sigmoid",
            "host_gelu",
            "host_sqrt",
        ] {
            assert!(
                run_on_constants(op(name), &[(&[2, 3], 5)], &[2, 3]).is_err(),
                "{name}"
            );
        }
        assert!(run_on_constants(op("host_reshape"), &[(&[2, 3], 6)], &[2, 4]).is_err());
        assert_eq!(
            run_on_constants(op("host_reshape"), &[(&[2, 3], 6)], &[3, 2]).unwrap(),
            [3, 2]
        );
    }

    #[test]
    fn plans_are_refused_by_version_before_their_ops_are_read() {
        let plan = |version: u32, op: serde_json::Value| {
            serde_json::to_vec(&serde_json::json!({
                "version": version, "model_name": "m", "inputs": [], "outputs": [],
                "num_values": 1, "value_shapes": [[1]], "npu_subgraphs": 0, "host_ops": 1,
                "npu_macs": 0, "total_macs": 0,
                "ops": [{"name": "n", "inputs": [], "output": 0, "out_shape": [1], "kind": op}],
            }))
            .unwrap()
        };
        let gelu = serde_json::json!({"op": "host_unary", "func": {"type": "gelu_erf"}});
        let exp = serde_json::json!({"op": "host_unary", "func": {"type": "exp"}});
        let max = serde_json::json!({"op": "host_binary", "func": "max"});
        let relu = serde_json::json!({"op": "host_relu"});
        let future = serde_json::json!({"op": "host_from_the_future"});
        let (none, v2, v3) = (
            vec![],
            vec!["onnx_plan_v2".into()],
            vec!["onnx_plan_v3".into()],
        );
        for (version, op, features) in [
            (1, &relu, &none),
            (2, &gelu, &v2),
            (3, &gelu, &v3),
            (3, &exp, &v3),
            (3, &max, &v3),
        ] {
            parse_plan(&plan(version, op.clone()), features).unwrap();
        }
        let mut many: serde_json::Value = serde_json::from_slice(&plan(1, relu.clone())).unwrap();
        many["num_values"] = (1u64 << 62).into();
        let many = serde_json::to_vec(&many).unwrap();
        for (raw, features, want) in [
            (many, &none, "more than the plan can hold"),
            (plan(4, future), &v3, "newer aries-open-runtime"),
            (plan(0, relu.clone()), &none, "versions 1 to 3"),
            (
                plan(1, gelu.clone()),
                &none,
                "needs onnx_pack_plan version 2",
            ),
            (plan(2, exp), &v2, "needs onnx_pack_plan version 3"),
            (plan(2, max), &v2, "needs onnx_pack_plan version 3"),
            (
                plan(2, gelu.clone()),
                &none,
                "does not match required_feature",
            ),
            (plan(3, gelu), &v2, "does not match required_feature"),
            (plan(1, relu), &v2, "does not match required_feature"),
        ] {
            let err = parse_plan(&raw, features).unwrap_err().to_string();
            assert!(err.contains(want), "{err}");
        }
    }

    #[test]
    fn clip_bounds_in_the_wrong_order_are_refused() {
        let parse = |min: f32, max: f32, fused: Option<&str>| {
            let act = serde_json::json!({"type": "clip", "min": min, "max": max});
            let kind = match fused {
                None => serde_json::json!({"op": "host_clip", "min": min, "max": max}),
                Some(op) => serde_json::json!({
                    "op": op, "act": act, "subgraph": "s", "weight_tensor": "w",
                    "bias_tensor": null, "oc": 1, "ic": 1, "ic_g": 1, "kh": 1, "kw": 1,
                    "strides": [1, 1], "pads": [0, 0, 0, 0], "dilations": [1, 1], "groups": 1,
                    "m_chunk": 1,
                }),
            };
            let plan = serde_json::json!({
                "version": 1, "model_name": "m", "inputs": [], "outputs": [],
                "num_values": 1, "value_shapes": [[1]], "npu_subgraphs": 0, "host_ops": 1,
                "npu_macs": 0, "total_macs": 0,
                "ops": [{"name": "n", "inputs": [], "output": 0, "out_shape": [1], "kind": kind}],
            });
            parse_plan(&serde_json::to_vec(&plan).unwrap(), &[])
        };
        let ops = ["npu_conv2d", "npu_linear", "host_conv2d", "host_linear"];
        for fused in ops.map(Some).into_iter().chain([None]) {
            for (min, max) in [(0.0, 6.0), (1.0, 1.0), (f32::MIN, f32::MAX)] {
                parse(min, max, fused).unwrap();
            }
            let err = parse(3.0, 1.0, fused).unwrap_err().to_string();
            assert!(err.contains("wrong order"), "{fused:?}: {err}");
        }
    }

    /// One element of a higher rank still gives the other operand its axes.
    #[test]
    fn one_element_operands_broadcast_their_rank() {
        let t = |shape: &[usize], data: &[f32]| HostTensor {
            shape: shape.to_vec(),
            data: data.to_vec(),
        };
        for (a, b, shape) in [
            (t(&[], &[2.0]), t(&[1], &[3.0]), vec![1]),
            (t(&[1, 1], &[2.0]), t(&[2], &[3.0, 4.0]), vec![1, 2]),
            (t(&[2], &[3.0, 4.0]), t(&[1, 1, 1], &[2.0]), vec![1, 1, 2]),
        ] {
            assert_eq!(eval_binary(&a, &b, |a, b| a + b).unwrap().shape, shape);
        }
    }

    #[test]
    fn transpose_needs_a_permutation_of_the_axes() {
        let x = HostTensor {
            shape: vec![2, 1],
            data: vec![1.0, 2.0],
        };
        assert_eq!(eval_transpose(&x, &[1, 0]).unwrap().shape, [1, 2]);
        for perm in [&[1][..], &[0, 0], &[1, 1], &[0, 2], &[0, 1, 1]] {
            assert!(eval_transpose(&x, perm).is_err(), "{perm:?}");
        }
        let scalar = HostTensor {
            shape: vec![],
            data: vec![1.0],
        };
        assert_eq!(eval_transpose(&scalar, &[]).unwrap().data, [1.0]);
    }

    /// Plans of released compilers hold an empty permutation for a Transpose without `perm`.
    #[test]
    fn empty_permutation_reverses_the_axes() {
        let x = HostTensor {
            shape: vec![2, 3],
            data: vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        };
        let y = eval_transpose(&x, &[]).unwrap();
        assert_eq!(y.shape, [3, 2]);
        assert_eq!(y.data, [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
    }

    #[test]
    fn plan_json_roundtrip_multi_input() {
        let plan = OnnxPackPlan {
            version: 1,
            model_name: "multi_in_test".to_string(),
            inputs: vec![
                OnnxPackTensorInfo {
                    vid: 0,
                    name: "img".to_string(),
                    shape: vec![1, 3, 4, 4],
                },
                OnnxPackTensorInfo {
                    vid: 1,
                    name: "calib".to_string(),
                    shape: vec![1, 3],
                },
            ],
            outputs: vec![OnnxPackTensorInfo {
                vid: 2,
                name: "out".to_string(),
                shape: vec![1, 3],
            }],
            num_values: 3,
            value_shapes: vec![vec![1, 3, 4, 4], vec![1, 3], vec![1, 3]],
            ops: vec![OnnxPackOp {
                name: "id".to_string(),
                inputs: vec![1],
                output: 2,
                out_shape: vec![1, 3],
                kind: OnnxPackOpKind::HostIdentity,
            }],
            npu_subgraphs: 0,
            host_ops: 1,
            npu_macs: 0,
            total_macs: 0,
        };
        let bytes = serde_json::to_vec(&plan).unwrap();
        let parsed: OnnxPackPlan = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(parsed.inputs.len(), 2);
        assert_eq!(parsed.outputs.len(), 1);
    }
}
