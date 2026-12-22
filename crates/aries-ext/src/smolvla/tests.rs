// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::host_simd::{dot_f32, host_thread_cap, parallel_for_chunks_mut};
use std::collections::HashMap;
use std::path::PathBuf;

/// The checkpoint's linear layers in FP32, from the folder `mxcc compile-linears` takes as input.
struct Fp32 {
    layers: HashMap<String, Layer32>,
}

/// K, N, weights and biases.
type Layer32 = (usize, usize, Vec<f32>, Option<Vec<f32>>);

fn floats(path: PathBuf) -> Vec<f32> {
    let raw = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

impl Fp32 {
    fn open(dir: &Path) -> Self {
        let json: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).unwrap()).unwrap();
        let layers = json["projections"].as_array().unwrap().iter().map(|p| {
            let file = |key: &str| p[key].as_str().map(|f| floats(dir.join(f)));
            let size = |key: &str| p[key].as_u64().unwrap() as usize;
            let layer = (size("k"), size("n"), file("weight").unwrap(), file("bias"));
            (p["name"].as_str().unwrap().to_owned(), layer)
        });
        Self {
            layers: layers.collect(),
        }
    }
}

impl Linears for Fp32 {
    fn run(&mut self, name: &str, rows: usize, x: &[f32], y: &mut [f32]) -> Result<()> {
        let (k, n, w, b) = &self.layers[name];
        assert_eq!((x.len(), y.len()), (rows * k, rows * n), "{name}");
        parallel_for_chunks_mut(y, &vec![*n; rows], host_thread_cap(), |r, out| {
            let row = &x[r * k..][..*k];
            for (i, (v, w)) in out.iter_mut().zip(w.chunks_exact(*k)).enumerate() {
                *v = dot_f32(row, w) + b.as_ref().map_or(0.0, |b| b[i]);
            }
        });
        Ok(())
    }
}

/// Whole chunks with FP32 linear layers against PyTorch's actions. Set
/// `ARIES_SMOLVLA_REFS` to a folder with `host.safetensors`, `tokenizer.json`, `stats.json`,
/// `linears/manifest.json`, `requests.jsonl` (the format of `aries-rt smolvla --requests`, paths
/// relative to the folder) and `<id>.actions.f32` for every request.
#[test]
#[ignore = "needs the checkpoint's files, see ARIES_SMOLVLA_REFS"]
fn host_math_agrees_with_pytorch() {
    let dir = PathBuf::from(std::env::var_os("ARIES_SMOLVLA_REFS").expect("ARIES_SMOLVLA_REFS"));
    let policy = SmolVla::open(&dir.join("host.safetensors")).unwrap();
    let tokenizer = SimpleTokenizer::from_hf_json(dir.join("tokenizer.json")).unwrap();
    let stats = Stats::open(&dir.join("stats.json")).unwrap();
    let mut linears = Fp32::open(&dir.join("linears"));
    let mut worst = (0.0f32, 0.0f32);
    for line in std::fs::read_to_string(dir.join("requests.jsonl"))
        .unwrap()
        .lines()
    {
        let r: serde_json::Value = serde_json::from_str(line).unwrap();
        let id = r["id"].as_str().unwrap();
        let images: Vec<_> = r["images"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| RgbImage::from_file(dir.join(p.as_str().unwrap())).unwrap())
            .collect();
        let state: Vec<f32> = r["state"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let obs = Observation {
            images: &images,
            tokens: &SmolVla::tokens(&tokenizer, r["task"].as_str().unwrap()).unwrap(),
            state: &state,
            noise: &floats(dir.join(r["noise"].as_str().unwrap())),
        };
        let got = policy.infer(&mut linears, &obs, &stats, STEPS).unwrap();
        let want = floats(dir.join(format!("{id}.actions.f32")));
        assert_eq!(got.values.len(), want.len());
        let mut here = (0.0f32, 0.0f32);
        for (g, w) in got
            .values
            .as_chunks::<6>()
            .0
            .iter()
            .zip(want.as_chunks::<6>().0)
        {
            let d: Vec<f32> = g.iter().zip(w).map(|(g, w)| (g - w).abs()).collect();
            here = (
                d[..5].iter().copied().fold(here.0, f32::max),
                here.1.max(d[5]),
            );
        }
        println!(
            "{id}: {:.6} degrees, {:.6} gripper points, {:?}",
            here.0, here.1, got.timing
        );
        worst = (worst.0.max(here.0), worst.1.max(here.1));
    }
    println!(
        "largest difference: {:.6} degrees, {:.6} gripper points",
        worst.0, worst.1
    );
    assert!(worst.0 <= 0.01 && worst.1 <= 0.05);
}
