// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Vision classification & detection runner (ImageNet preprocess + NPU dispatch + Top-K).

use crate::engine::LoadedModel;
use crate::error::{Result, RuntimeError};
use aries_prof::TraceGuard;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

pub const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
pub const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TopKPrediction {
    pub class_id: usize,
    pub score: f32,
    pub probability: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisionResult {
    pub top_k: Vec<TopKPrediction>,
    pub elapsed_us: u64,
    pub input_shape: [u32; 3],
    pub num_classes: usize,
}

pub struct VisionRunner {
    model: Arc<LoadedModel>,
    mean: [f32; 3],
    std: [f32; 3],
}

impl VisionRunner {
    pub fn new(model: Arc<LoadedModel>) -> Self {
        Self {
            model,
            mean: IMAGENET_MEAN,
            std: IMAGENET_STD,
        }
    }

    pub fn with_normalization(mut self, mean: [f32; 3], std: [f32; 3]) -> Self {
        self.mean = mean;
        self.std = std;
        self
    }

    /// Resize and normalize an RGB8 HWC image into the model's expected NHWC FP32 tensor.
    pub fn preprocess_rgb_u8(
        &self,
        rgb: &[u8],
        src_width: usize,
        src_height: usize,
    ) -> Result<Vec<f32>> {
        let in_desc = self
            .model
            .input_descs()
            .first()
            .ok_or_else(|| RuntimeError::InvalidConfig("model has no input tensor".into()))?;
        let dst_h = in_desc.orig_shape[0] as usize;
        let dst_w = in_desc.orig_shape[1] as usize;
        let dst_c = in_desc.orig_shape[2] as usize;

        if dst_c != 3 {
            return Err(RuntimeError::InvalidConfig(format!(
                "expected 3-channel RGB input, model expects {dst_c} channels"
            )));
        }
        if src_width == 0 || src_height == 0 || rgb.len() < src_width * src_height * 3 {
            return Err(RuntimeError::InputSizeMismatch {
                expected: src_width * src_height * 3,
                actual: rgb.len(),
            });
        }

        let _pg = TraceGuard::host_op(
            self.model.profiler().map(Arc::as_ref),
            self.model.model_name(),
            "vision_preprocess",
            dst_h * dst_w * 3,
        );
        let mut out = vec![0.0f32; dst_h * dst_w * 3];
        let scale_y = src_height as f32 / dst_h as f32;
        let scale_x = src_width as f32 / dst_w as f32;

        for y in 0..dst_h {
            let sy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (src_height - 1) as f32);
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(src_height - 1);
            let fy = sy - y0 as f32;

            for x in 0..dst_w {
                let sx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (src_width - 1) as f32);
                let x0 = sx.floor() as usize;
                let x1 = (x0 + 1).min(src_width - 1);
                let fx = sx - x0 as f32;

                let dst_idx = (y * dst_w + x) * 3;
                for c in 0..3 {
                    let p00 = f32::from(rgb[(y0 * src_width + x0) * 3 + c]);
                    let p01 = f32::from(rgb[(y0 * src_width + x1) * 3 + c]);
                    let p10 = f32::from(rgb[(y1 * src_width + x0) * 3 + c]);
                    let p11 = f32::from(rgb[(y1 * src_width + x1) * 3 + c]);
                    let top = p00 + (p01 - p00) * fx;
                    let bot = p10 + (p11 - p10) * fx;
                    let val = (top + (bot - top) * fy) / 255.0;
                    out[dst_idx + c] = (val - self.mean[c]) / self.std[c];
                }
            }
        }
        Ok(out)
    }

    /// Run end-to-end vision classification on an RGB8 image and return Top-K predictions.
    pub fn classify_rgb_u8(
        &self,
        rgb: &[u8],
        src_width: usize,
        src_height: usize,
        top_k: usize,
    ) -> Result<VisionResult> {
        let input = self.preprocess_rgb_u8(rgb, src_width, src_height)?;
        self.classify_tensor(&input, top_k)
    }

    /// Run classification on an already-normalized FP32 NHWC input tensor.
    pub fn classify_tensor(&self, input: &[f32], top_k: usize) -> Result<VisionResult> {
        let in_shape = self
            .model
            .input_descs()
            .first()
            .map(|d| d.orig_shape)
            .unwrap_or([0, 0, 0]);
        let res = self.model.infer_f32(input, None, None)?;
        let logits = res
            .outputs
            .first()
            .ok_or_else(|| RuntimeError::InvalidConfig("model produced no output tensor".into()))?;
        let preds = {
            let _pg = TraceGuard::host_op(
                self.model.profiler().map(Arc::as_ref),
                self.model.model_name(),
                "softmax_topk",
                logits.len(),
            );
            softmax_top_k(logits, top_k)
        };
        if let Some(p) = self.model.profiler() {
            p.record_frames(1);
        }

        Ok(VisionResult {
            top_k: preds,
            elapsed_us: res.elapsed_us,
            input_shape: in_shape,
            num_classes: logits.len(),
        })
    }
}

pub fn softmax_top_k(logits: &[f32], k: usize) -> Vec<TopKPrediction> {
    if logits.is_empty() || k == 0 {
        return Vec::new();
    }
    let max_val = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f64;
    let exps: Vec<f64> = logits
        .iter()
        .map(|&x| {
            let e = f64::from(x - max_val).exp();
            sum += e;
            e
        })
        .collect();

    let mut ranked: Vec<(usize, f32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &score)| {
            let prob = if sum > 0.0 {
                (exps[i] / sum) as f32
            } else {
                0.0
            };
            (i, score, prob)
        })
        .collect();

    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked
        .into_iter()
        .take(k)
        .map(|(class_id, score, probability)| TopKPrediction {
            class_id,
            score,
            probability,
        })
        .collect()
}
