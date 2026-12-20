// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Built-in pure-Rust pre/post-processing operators (`PrePostProcessor`) and CPU/NPU
//! hybrid cut-graph DAG executor (`HybridGraphExecutor`).

use std::collections::BTreeMap;
use std::f32::consts::PI;
use std::sync::Arc;

use aries_rt::LoadedModel;
use serde::{Deserialize, Serialize};

use crate::error::{ExtRuntimeError, Result};
use crate::schema::{
    AudioMelHint, HostOpKind, HybridNodeKind, RgbNormalizeHint, XyloHybridGraph, YoloDecodeHint,
};

/// One post-NMS YOLO bounding-box detection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct YoloDetection {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub score: f32,
    pub class_id: usize,
}

/// One selected MoE expert returned by `PrePostProcessor::router_top_k`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RoutedExpert {
    pub expert_idx: usize,
    pub weight: f32,
}

/// Pure-Rust host pre/post-processing and neural helper operators matching `xylo_io_hints`
/// and `xylo_hybrid` `HostOpKind`.
pub struct PrePostProcessor;

impl PrePostProcessor {
    /// Resize (with optional letterbox) and normalize an 8-bit RGB/BGR HWC image to FP32 NHWC.
    pub fn rgb_normalize(
        rgb: &[u8],
        src_w: usize,
        src_h: usize,
        hint: &RgbNormalizeHint,
    ) -> Result<Vec<f32>> {
        let dst_h = hint.target_hw[0] as usize;
        let dst_w = hint.target_hw[1] as usize;
        if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
            return Err(ExtRuntimeError::InvalidGraph(
                "rgb_normalize dimensions must be > 0".into(),
            ));
        }
        if rgb.len() < src_w * src_h * 3 {
            return Err(ExtRuntimeError::InvalidGraph(format!(
                "rgb_normalize input too small: got {} bytes, need {}",
                rgb.len(),
                src_w * src_h * 3
            )));
        }

        let (pad_x, pad_y, eff_w, eff_h) = if hint.letterbox {
            let r = (dst_w as f32 / src_w as f32).min(dst_h as f32 / src_h as f32);
            let ew = ((src_w as f32 * r).round() as usize).clamp(1, dst_w);
            let eh = ((src_h as f32 * r).round() as usize).clamp(1, dst_h);
            ((dst_w - ew) / 2, (dst_h - eh) / 2, ew, eh)
        } else {
            (0, 0, dst_w, dst_h)
        };

        let mut out = vec![0.0f32; dst_h * dst_w * 3];
        let pad_val = 114.0f32 * hint.scale;
        let scale_y = src_h as f32 / eff_h as f32;
        let scale_x = src_w as f32 / eff_w as f32;

        for y in 0..dst_h {
            for x in 0..dst_w {
                let dst_base = (y * dst_w + x) * 3;
                if y < pad_y || y >= pad_y + eff_h || x < pad_x || x >= pad_x + eff_w {
                    for c in 0..3 {
                        let std_c = if hint.std[c] == 0.0 { 1.0 } else { hint.std[c] };
                        out[dst_base + c] = (pad_val - hint.mean[c]) / std_c;
                    }
                    continue;
                }

                let ly = y - pad_y;
                let lx = x - pad_x;
                let sy = ((ly as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (src_h - 1) as f32);
                let sx = ((lx as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (src_w - 1) as f32);
                let y0 = sy.floor() as usize;
                let y1 = (y0 + 1).min(src_h - 1);
                let x0 = sx.floor() as usize;
                let x1 = (x0 + 1).min(src_w - 1);
                let fy = sy - y0 as f32;
                let fx = sx - x0 as f32;

                for c in 0..3 {
                    let src_c = if hint.bgr_order { 2 - c } else { c };
                    let p00 = f32::from(rgb[(y0 * src_w + x0) * 3 + src_c]);
                    let p01 = f32::from(rgb[(y0 * src_w + x1) * 3 + src_c]);
                    let p10 = f32::from(rgb[(y1 * src_w + x0) * 3 + src_c]);
                    let p11 = f32::from(rgb[(y1 * src_w + x1) * 3 + src_c]);
                    let top = p00 + (p01 - p00) * fx;
                    let bot = p10 + (p11 - p10) * fx;
                    let val = (top + (bot - top) * fy) * hint.scale;
                    let std_c = if hint.std[c] == 0.0 { 1.0 } else { hint.std[c] };
                    out[dst_base + c] = (val - hint.mean[c]) / std_c;
                }
            }
        }
        Ok(out)
    }

    /// Numerically stable Softmax over a 1D slice.
    pub fn softmax(logits: &[f32]) -> Vec<f32> {
        if logits.is_empty() {
            return Vec::new();
        }
        let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut exps = Vec::with_capacity(logits.len());
        let mut sum = 0.0f64;
        for &v in logits {
            let e = f64::from(v - max_v).exp();
            sum += e;
            exps.push(e);
        }
        let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        exps.into_iter().map(|e| (e * inv) as f32).collect()
    }

    /// Return Top-K `(index, value)` pairs sorted in descending order.
    pub fn top_k(values: &[f32], k: usize) -> Vec<(usize, f32)> {
        if values.is_empty() || k == 0 {
            return Vec::new();
        }
        let mut indexed: Vec<(usize, f32)> = values.iter().copied().enumerate().collect();
        indexed.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        indexed.truncate(k);
        indexed
    }

    /// Decode anchor-free YOLO predictions `[num_boxes, 4 + num_classes]` (`[cx, cy, w, h, cls...]`)
    /// with confidence thresholding and per-class greedy IoU NMS.
    pub fn yolo_decode_and_nms(
        preds: &[f32],
        num_boxes: usize,
        hint: &YoloDecodeHint,
    ) -> Result<Vec<YoloDetection>> {
        let nc = hint.num_classes as usize;
        let row_stride = 4 + nc;
        if nc == 0 || preds.len() < num_boxes * row_stride {
            return Err(ExtRuntimeError::InvalidGraph(format!(
                "yolo_decode input too small: got {}, need {} ({} boxes x {})",
                preds.len(),
                num_boxes * row_stride,
                num_boxes,
                row_stride
            )));
        }

        let mut candidates = Vec::new();
        for b in 0..num_boxes {
            let row = &preds[b * row_stride..(b + 1) * row_stride];
            let (cx, cy, w, h) = (row[0], row[1], row[2].max(0.0), row[3].max(0.0));
            let mut best_cls = 0usize;
            let mut best_score = f32::NEG_INFINITY;
            for (c, &s) in row[4..].iter().enumerate() {
                if s > best_score {
                    best_score = s;
                    best_cls = c;
                }
            }
            if best_score >= hint.conf_threshold {
                candidates.push(YoloDetection {
                    x1: cx - 0.5 * w,
                    y1: cy - 0.5 * h,
                    x2: cx + 0.5 * w,
                    y2: cy + 0.5 * h,
                    score: best_score,
                    class_id: best_cls,
                });
            }
        }

        candidates.sort_by(|a, b| b.score.total_cmp(&a.score));

        let mut kept: Vec<YoloDetection> = Vec::new();
        for cand in candidates {
            let suppressed = kept
                .iter()
                .any(|k| k.class_id == cand.class_id && box_iou(k, &cand) > hint.iou_threshold);
            if !suppressed {
                kept.push(cand);
                if kept.len() >= hint.max_detections as usize {
                    break;
                }
            }
        }
        Ok(kept)
    }

    /// Row-wise RMSNorm over `x` where each row has length `weight.len()`.
    pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Result<Vec<f32>> {
        let d = weight.len();
        if d == 0 || !x.len().is_multiple_of(d) {
            return Err(ExtRuntimeError::InvalidGraph(format!(
                "rms_norm length {} is not a multiple of weight len {}",
                x.len(),
                d
            )));
        }
        let mut out = vec![0.0f32; x.len()];
        for (row_in, row_out) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
            let mean_sq: f64 = row_in
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                / (d as f64);
            let inv_rms = (mean_sq + f64::from(eps)).sqrt().recip() as f32;
            for i in 0..d {
                row_out[i] = row_in[i] * inv_rms * weight[i];
            }
        }
        Ok(out)
    }

    /// Row-wise LayerNorm over `x` where each row has length `weight.len()`.
    pub fn layer_norm(
        x: &[f32],
        weight: &[f32],
        bias: Option<&[f32]>,
        eps: f32,
    ) -> Result<Vec<f32>> {
        let d = weight.len();
        if d == 0 || !x.len().is_multiple_of(d) {
            return Err(ExtRuntimeError::InvalidGraph(format!(
                "layer_norm length {} is not a multiple of weight len {}",
                x.len(),
                d
            )));
        }
        if let Some(b) = bias
            && b.len() != d
        {
            return Err(ExtRuntimeError::InvalidGraph(format!(
                "layer_norm bias len {} != weight len {}",
                b.len(),
                d
            )));
        }
        let mut out = vec![0.0f32; x.len()];
        for (row_in, row_out) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
            let mean: f64 = row_in.iter().map(|&v| f64::from(v)).sum::<f64>() / (d as f64);
            let var: f64 = row_in
                .iter()
                .map(|&v| {
                    let diff = f64::from(v) - mean;
                    diff * diff
                })
                .sum::<f64>()
                / (d as f64);
            let inv_std = (var + f64::from(eps)).sqrt().recip();
            for i in 0..d {
                let norm = ((f64::from(row_in[i]) - mean) * inv_std) as f32;
                let b = bias.map(|bs| bs[i]).unwrap_or(0.0);
                row_out[i] = norm * weight[i] + b;
            }
        }
        Ok(out)
    }

    /// Apply NeoX / Llama / Qwen half-rotated Rotary Position Embedding in-place across heads.
    pub fn rope(x: &mut [f32], head_dim: usize, pos: usize, rope_theta: f64) -> Result<()> {
        if head_dim == 0 || !head_dim.is_multiple_of(2) || !x.len().is_multiple_of(head_dim) {
            return Err(ExtRuntimeError::InvalidGraph(format!(
                "rope requires even head_dim ({head_dim}) dividing tensor len ({})",
                x.len()
            )));
        }
        let half = head_dim / 2;
        let mut cos = Vec::with_capacity(half);
        let mut sin = Vec::with_capacity(half);
        for i in 0..half {
            let inv_freq = rope_theta.powf(-(2.0 * i as f64) / (head_dim as f64));
            let angle = (pos as f64) * inv_freq;
            cos.push(angle.cos() as f32);
            sin.push(angle.sin() as f32);
        }
        for head in x.chunks_exact_mut(head_dim) {
            for i in 0..half {
                let x1 = head[i];
                let x2 = head[i + half];
                head[i] = x1 * cos[i] - x2 * sin[i];
                head[i + half] = x2 * cos[i] + x1 * sin[i];
            }
        }
        Ok(())
    }

    /// Element-wise SwiGLU: `silu(gate) * up`.
    pub fn swiglu(gate: &[f32], up: &[f32]) -> Result<Vec<f32>> {
        if gate.len() != up.len() {
            return Err(ExtRuntimeError::InvalidGraph(format!(
                "swiglu gate len {} != up len {}",
                gate.len(),
                up.len()
            )));
        }
        Ok(gate
            .iter()
            .zip(up.iter())
            .map(|(&g, &u)| {
                let sig = 1.0 / (1.0 + crate::portable_math::portable_exp_f32(-g));
                (g * sig) * u
            })
            .collect())
    }

    /// Element-wise GeGLU: `gelu_tanh(gate) * up`.
    pub fn geglu(gate: &[f32], up: &[f32]) -> Result<Vec<f32>> {
        if gate.len() != up.len() {
            return Err(ExtRuntimeError::InvalidGraph(format!(
                "geglu gate len {} != up len {}",
                gate.len(),
                up.len()
            )));
        }
        let c = (2.0f32 / PI).sqrt();
        Ok(gate
            .iter()
            .zip(up.iter())
            .map(|(&g, &u)| {
                let inner = c * (g + 0.044_715 * g * g * g);
                let gelu = 0.5 * g * (1.0 + crate::portable_math::portable_tanh_f32(inner));
                gelu * u
            })
            .collect())
    }

    /// Compute a Hann-windowed Mel spectrogram `[num_frames, n_mels]` from mono PCM samples.
    pub fn mel_spectrogram(pcm: &[f32], hint: &AudioMelHint) -> Result<Vec<f32>> {
        let n_fft = hint.n_fft as usize;
        let hop = hint.hop_length as usize;
        let n_mels = hint.n_mels as usize;
        if n_fft < 2 || hop == 0 || n_mels == 0 || hint.sample_rate == 0 {
            return Err(ExtRuntimeError::InvalidGraph(
                "invalid audio_mel parameters".into(),
            ));
        }
        if pcm.len() < n_fft {
            return Err(ExtRuntimeError::InvalidGraph(format!(
                "pcm len {} shorter than n_fft {}",
                pcm.len(),
                n_fft
            )));
        }

        let n_bins = n_fft / 2 + 1;
        let n_frames = (pcm.len() - n_fft) / hop + 1;

        // Hann window
        let window: Vec<f32> = (0..n_fft)
            .map(|n| 0.5 * (1.0 - (2.0 * PI * n as f32 / n_fft as f32).cos()))
            .collect();

        // Build HTK triangular Mel filterbank [n_mels, n_bins].
        let mel_min = hz_to_mel(hint.f_min);
        let mel_max = hz_to_mel(hint.f_max.min(hint.sample_rate as f32 * 0.5));
        let mut mel_pts = Vec::with_capacity(n_mels + 2);
        for i in 0..(n_mels + 2) {
            let m = mel_min + (mel_max - mel_min) * (i as f32 / (n_mels + 1) as f32);
            let hz = mel_to_hz(m);
            mel_pts.push(hz * (n_fft as f32) / (hint.sample_rate as f32));
        }
        let mut filters = vec![0.0f32; n_mels * n_bins];
        for m in 0..n_mels {
            let left = mel_pts[m];
            let center = mel_pts[m + 1];
            let right = mel_pts[m + 2];
            for k in 0..n_bins {
                let kf = k as f32;
                let w = if kf >= left && kf <= center && center > left {
                    (kf - left) / (center - left)
                } else if kf > center && kf <= right && right > center {
                    (right - kf) / (right - center)
                } else {
                    0.0
                };
                filters[m * n_bins + k] = w;
            }
        }

        let mut out = vec![0.0f32; n_frames * n_mels];
        let mut power = vec![0.0f32; n_bins];
        for f in 0..n_frames {
            let frame = &pcm[f * hop..f * hop + n_fft];
            for (k, p_slot) in power.iter_mut().enumerate().take(n_bins) {
                let mut re = 0.0f32;
                let mut im = 0.0f32;
                let base_ang = -2.0 * PI * (k as f32) / (n_fft as f32);
                for n in 0..n_fft {
                    let s = frame[n] * window[n];
                    let ang = base_ang * (n as f32);
                    re += s * ang.cos();
                    im += s * ang.sin();
                }
                *p_slot = re * re + im * im;
            }
            for m in 0..n_mels {
                let filt = &filters[m * n_bins..(m + 1) * n_bins];
                let mut energy = 0.0f32;
                for k in 0..n_bins {
                    energy += filt[k] * power[k];
                }
                out[f * n_mels + m] = if hint.log_mel {
                    energy.max(1e-10).ln()
                } else {
                    energy
                };
            }
        }
        Ok(out)
    }

    /// MoE router gating: softmax over expert logits -> Top-K experts -> optional renormalization.
    pub fn router_top_k(logits: &[f32], k: usize, renormalize: bool) -> Vec<RoutedExpert> {
        let probs = Self::softmax(logits);
        let top = Self::top_k(&probs, k);
        let sum: f32 = top.iter().map(|&(_, w)| w).sum();
        top.into_iter()
            .map(|(expert_idx, w)| RoutedExpert {
                expert_idx,
                weight: if renormalize && sum > 0.0 { w / sum } else { w },
            })
            .collect()
    }
}

fn box_iou(a: &YoloDetection, b: &YoloDetection) -> f32 {
    let ix1 = a.x1.max(b.x1);
    let iy1 = a.y1.max(b.y1);
    let ix2 = a.x2.min(b.x2);
    let iy2 = a.y2.min(b.y2);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    let area_a = (a.x2 - a.x1).max(0.0) * (a.y2 - a.y1).max(0.0);
    let area_b = (b.x2 - b.x1).max(0.0) * (b.y2 - b.y1).max(0.0);
    let denom = area_a + area_b - inter;
    if denom <= 0.0 { 0.0 } else { inter / denom }
}

fn hz_to_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10.0f32.powf(mel / 2595.0) - 1.0)
}

/// Abstract NPU subgraph runner invoked by `HybridGraphExecutor`.
pub trait SubgraphRunner: Send + Sync {
    fn run_subgraph(
        &self,
        component: &str,
        entry_point: Option<&str>,
        core_mode: Option<&str>,
        inputs: &[&[f32]],
    ) -> Result<Vec<Vec<f32>>>;
}

/// `SubgraphRunner` backed by loaded `aries_rt::LoadedModel` instances (on `MockDevice` or `/dev/aries0`).
#[derive(Default)]
pub struct AriesSubgraphRunner {
    models: BTreeMap<String, Arc<LoadedModel>>,
}

impl AriesSubgraphRunner {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, component_name: impl Into<String>, model: Arc<LoadedModel>) {
        self.models.insert(component_name.into(), model);
    }
}

impl SubgraphRunner for AriesSubgraphRunner {
    fn run_subgraph(
        &self,
        component: &str,
        _entry_point: Option<&str>,
        _core_mode: Option<&str>,
        inputs: &[&[f32]],
    ) -> Result<Vec<Vec<f32>>> {
        let model = self.models.get(component).ok_or_else(|| {
            ExtRuntimeError::InvalidGraph(format!(
                "NPU subgraph component '{component}' is not registered"
            ))
        })?;
        let res = if model.input_descs().len() > 1 || inputs.len() > 1 {
            model.infer_multi_f32_with_regs(inputs, None, None, &[], None)?
        } else {
            let first_in = inputs.first().copied().unwrap_or(&[]);
            model.infer_f32(first_in, None, None)?
        };
        Ok(res.outputs)
    }
}

/// Executes a `XyloHybridGraph` DAG interleaving NPU `.mxq` subgraphs and built-in Rust host ops.
pub struct HybridGraphExecutor {
    graph: XyloHybridGraph,
    host_weights: BTreeMap<String, Vec<f32>>,
}

impl HybridGraphExecutor {
    pub fn new(graph: XyloHybridGraph) -> Self {
        Self {
            graph,
            host_weights: BTreeMap::new(),
        }
    }

    pub fn with_weight(mut self, name: impl Into<String>, data: Vec<f32>) -> Self {
        self.host_weights.insert(name.into(), data);
        self
    }

    pub fn execute(
        &self,
        runner: &dyn SubgraphRunner,
        initial_inputs: BTreeMap<String, Vec<f32>>,
    ) -> Result<BTreeMap<String, Vec<f32>>> {
        self.execute_profiled(runner, initial_inputs, None)
    }

    pub fn execute_profiled(
        &self,
        runner: &dyn SubgraphRunner,
        initial_inputs: BTreeMap<String, Vec<f32>>,
        profiler: Option<&aries_prof::Profiler>,
    ) -> Result<BTreeMap<String, Vec<f32>>> {
        let mut env = initial_inputs;
        for (k, v) in &self.host_weights {
            env.entry(k.clone()).or_insert_with(|| v.clone());
        }
        for req_in in &self.graph.inputs {
            if !env.contains_key(req_in) {
                return Err(ExtRuntimeError::InvalidGraph(format!(
                    "missing graph input '{req_in}'"
                )));
            }
        }

        for node in &self.graph.nodes {
            let mut node_inputs: Vec<&[f32]> = Vec::with_capacity(node.inputs.len());
            for in_name in &node.inputs {
                let slice = env.get(in_name).ok_or_else(|| {
                    ExtRuntimeError::InvalidGraph(format!(
                        "node '{}' missing input tensor '{in_name}'",
                        node.id
                    ))
                })?;
                node_inputs.push(slice.as_slice());
            }

            let produced = match &node.node {
                HybridNodeKind::NpuSubgraph {
                    component,
                    entry_point,
                    core_mode,
                } => runner.run_subgraph(
                    component,
                    entry_point.as_deref(),
                    core_mode.as_deref(),
                    &node_inputs,
                )?,
                HybridNodeKind::HostOp { op, attrs } => {
                    let elem_count: usize = node_inputs.iter().map(|s| s.len()).sum();
                    let _pg = aries_prof::TraceGuard::host_op(
                        profiler,
                        &node.id,
                        host_op_label(*op),
                        elem_count,
                    );
                    execute_host_op(&node.id, *op, attrs, &node_inputs)?
                }
            };

            if produced.len() < node.outputs.len() {
                return Err(ExtRuntimeError::InvalidGraph(format!(
                    "node '{}' produced {} outputs, expected {}",
                    node.id,
                    produced.len(),
                    node.outputs.len()
                )));
            }
            for (name, data) in node.outputs.iter().zip(produced) {
                env.insert(name.clone(), data);
            }
        }

        let mut outputs = BTreeMap::new();
        for out_name in &self.graph.outputs {
            let val = env.remove(out_name).ok_or_else(|| {
                ExtRuntimeError::InvalidGraph(format!("graph output '{out_name}' was not produced"))
            })?;
            outputs.insert(out_name.clone(), val);
        }
        Ok(outputs)
    }
}

fn host_op_label(op: HostOpKind) -> &'static str {
    match op {
        HostOpKind::RmsNorm => "rmsnorm",
        HostOpKind::LayerNorm => "layernorm",
        HostOpKind::RoPE => "rope",
        HostOpKind::SwiGLU => "swiglu",
        HostOpKind::GeGLU => "geglu",
        HostOpKind::Softmax => "softmax",
        HostOpKind::TopK => "topk",
        HostOpKind::YoloNms => "yolo_nms",
        HostOpKind::RgbNormalize => "rgb_normalize",
        HostOpKind::MelSpectrogram => "mel_spectrogram",
        HostOpKind::RouterTopK => "router_topk",
    }
}

fn attr_f32(attrs: &BTreeMap<String, serde_json::Value>, key: &str, default: f32) -> f32 {
    attrs
        .get(key)
        .and_then(serde_json::Value::as_f64)
        .map(|v| v as f32)
        .unwrap_or(default)
}

fn attr_usize(attrs: &BTreeMap<String, serde_json::Value>, key: &str, default: usize) -> usize {
    attrs
        .get(key)
        .and_then(serde_json::Value::as_u64)
        .map(|v| v as usize)
        .unwrap_or(default)
}

fn execute_host_op(
    node_id: &str,
    op: HostOpKind,
    attrs: &BTreeMap<String, serde_json::Value>,
    inputs: &[&[f32]],
) -> Result<Vec<Vec<f32>>> {
    let first = inputs.first().copied().ok_or_else(|| {
        ExtRuntimeError::InvalidGraph(format!("node '{node_id}' needs >= 1 input"))
    })?;

    match op {
        HostOpKind::RmsNorm => {
            let eps = attr_f32(attrs, "eps", 1e-6);
            let default_w;
            let weight = if let Some(w) = inputs.get(1) {
                *w
            } else {
                default_w = vec![1.0f32; first.len()];
                &default_w
            };
            Ok(vec![PrePostProcessor::rms_norm(first, weight, eps)?])
        }
        HostOpKind::LayerNorm => {
            let eps = attr_f32(attrs, "eps", 1e-5);
            let default_w;
            let weight = if let Some(w) = inputs.get(1) {
                *w
            } else {
                default_w = vec![1.0f32; first.len()];
                &default_w
            };
            let bias = inputs.get(2).copied();
            Ok(vec![PrePostProcessor::layer_norm(
                first, weight, bias, eps,
            )?])
        }
        HostOpKind::RoPE => {
            let head_dim = attr_usize(attrs, "head_dim", first.len());
            let pos = attr_usize(attrs, "pos", 0);
            let theta = attrs
                .get("rope_theta")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(10_000.0);
            let mut buf = first.to_vec();
            PrePostProcessor::rope(&mut buf, head_dim, pos, theta)?;
            Ok(vec![buf])
        }
        HostOpKind::SwiGLU => {
            let up = inputs.get(1).copied().ok_or_else(|| {
                ExtRuntimeError::InvalidGraph(format!("SwiGLU node '{node_id}' needs 2 inputs"))
            })?;
            Ok(vec![PrePostProcessor::swiglu(first, up)?])
        }
        HostOpKind::GeGLU => {
            let up = inputs.get(1).copied().ok_or_else(|| {
                ExtRuntimeError::InvalidGraph(format!("GeGLU node '{node_id}' needs 2 inputs"))
            })?;
            Ok(vec![PrePostProcessor::geglu(first, up)?])
        }
        HostOpKind::Softmax => Ok(vec![PrePostProcessor::softmax(first)]),
        HostOpKind::TopK => {
            let k = attr_usize(attrs, "k", 5);
            let top = PrePostProcessor::top_k(first, k);
            let indices: Vec<f32> = top.iter().map(|&(idx, _)| idx as f32).collect();
            let scores: Vec<f32> = top.iter().map(|&(_, s)| s).collect();
            Ok(vec![scores, indices])
        }
        HostOpKind::YoloNms => {
            let num_classes = attr_usize(attrs, "num_classes", 80) as u32;
            let num_boxes =
                attr_usize(attrs, "num_boxes", first.len() / (4 + num_classes as usize));
            let hint = YoloDecodeHint {
                num_classes,
                conf_threshold: attr_f32(attrs, "conf_threshold", 0.25),
                iou_threshold: attr_f32(attrs, "iou_threshold", 0.45),
                max_detections: attr_usize(attrs, "max_detections", 100) as u32,
                strides: Vec::new(),
                reg_max: 0,
                anchor_free: true,
            };
            let dets = PrePostProcessor::yolo_decode_and_nms(first, num_boxes, &hint)?;
            let mut flat = Vec::with_capacity(dets.len() * 6);
            for d in dets {
                flat.extend_from_slice(&[d.x1, d.y1, d.x2, d.y2, d.score, d.class_id as f32]);
            }
            Ok(vec![flat])
        }
        HostOpKind::RgbNormalize => {
            let src_w = attr_usize(attrs, "src_w", 1);
            let src_h = attr_usize(attrs, "src_h", 1);
            let dst_w = attr_usize(attrs, "dst_w", src_w) as u32;
            let dst_h = attr_usize(attrs, "dst_h", src_h) as u32;
            let rgb_u8: Vec<u8> = first
                .iter()
                .map(|&v| v.clamp(0.0, 255.0).round() as u8)
                .collect();
            let hint = RgbNormalizeHint {
                mean: [0.485, 0.456, 0.406],
                std: [0.229, 0.224, 0.225],
                scale: 1.0 / 255.0,
                bgr_order: false,
                letterbox: false,
                target_hw: [dst_h, dst_w],
            };
            Ok(vec![PrePostProcessor::rgb_normalize(
                &rgb_u8, src_w, src_h, &hint,
            )?])
        }
        HostOpKind::MelSpectrogram => {
            let hint = AudioMelHint {
                sample_rate: attr_usize(attrs, "sample_rate", 16000) as u32,
                n_fft: attr_usize(attrs, "n_fft", 64) as u32,
                hop_length: attr_usize(attrs, "hop_length", 32) as u32,
                n_mels: attr_usize(attrs, "n_mels", 16) as u32,
                f_min: attr_f32(attrs, "f_min", 0.0),
                f_max: attr_f32(attrs, "f_max", 8000.0),
                log_mel: true,
            };
            Ok(vec![PrePostProcessor::mel_spectrogram(first, &hint)?])
        }
        HostOpKind::RouterTopK => {
            let k = attr_usize(attrs, "k", 2);
            let renorm = attrs
                .get("renormalize")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(true);
            let routed = PrePostProcessor::router_top_k(first, k, renorm);
            let weights: Vec<f32> = routed.iter().map(|r| r.weight).collect();
            let experts: Vec<f32> = routed.iter().map(|r| r.expert_idx as f32).collect();
            Ok(vec![weights, experts])
        }
    }
}
