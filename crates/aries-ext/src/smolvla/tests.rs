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

/// Answers every call with zeros and keeps its name.
struct Zeros(Vec<String>);

impl Linears for Zeros {
    fn run(&mut self, name: &str, _: usize, _: &[f32], y: &mut [f32]) -> Result<()> {
        self.0.push(name.to_owned());
        y.fill(0.0);
        Ok(())
    }
}

/// A host file with ones in every tensor and `embedding` as its table.
fn host_file(embedding: &[f32]) -> PathBuf {
    let mut tensors = vec![
        (EMBEDDING.to_owned(), vec![embedding.len() / PREFIX, PREFIX]),
        ("vision_position".to_owned(), vec![GRID * GRID, VISION]),
        ("vision_norm.weight".to_owned(), vec![VISION]),
        ("vision_norm.bias".to_owned(), vec![VISION]),
        ("expert_norm.weight".to_owned(), vec![EXPERT]),
    ];
    for (tower, layers, width) in [
        ("vision", VISION_LAYERS, VISION),
        ("prefix", LAYERS, PREFIX),
        ("expert", LAYERS, EXPERT),
    ] {
        for i in 0..layers {
            for norm in ["attention_norm", "ffn_norm"] {
                tensors.push((format!("{tower}_{i:02}.{norm}.weight"), vec![width]));
                if tower == "vision" {
                    tensors.push((format!("{tower}_{i:02}.{norm}.bias"), vec![width]));
                }
            }
        }
    }
    let (mut header, mut data) = (serde_json::Map::new(), Vec::new());
    for (name, shape) in tensors {
        let from = data.len();
        if name == EMBEDDING {
            data.extend(embedding.iter().flat_map(|v| v.to_le_bytes()));
        } else {
            let count = shape.iter().product();
            data.extend(std::iter::repeat_n(1f32.to_le_bytes(), count).flatten());
        }
        let entry =
            serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [from, data.len()]});
        header.insert(name, entry);
    }
    let header = serde_json::to_vec(&header).unwrap();
    static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("aries_smolvla_{}_{n}", std::process::id()));
    let size = (header.len() as u64).to_le_bytes();
    std::fs::write(&path, [&size[..], &header, &data].concat()).unwrap();
    path
}

/// Zeros, but `bad` in the result of one projection.
struct Damaged(&'static str, f32);

impl Linears for Damaged {
    fn run(&mut self, name: &str, _: usize, _: &[f32], y: &mut [f32]) -> Result<()> {
        y.fill(0.0);
        if name == self.0 {
            y[y.len() / 2] = self.1;
        }
        Ok(())
    }
}

#[test]
#[cfg_attr(debug_assertions, ignore = "many minutes without --release")]
fn a_value_that_is_not_finite_stops_the_run() {
    let stats = Stats {
        state: (vec![0.0; 6], vec![1.0; 6]),
        action: (vec![0.0; 6], vec![1.0; 6]),
    };
    let images = [RgbImage::synthetic(8, 8)];
    let noise = seeded_noise(1, CHUNK * ACTION_PAD);
    let mut embedding = vec![0.5; 4 * PREFIX];
    let path = host_file(&embedding);
    let policy = SmolVla::open(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    let infer_steps = |linears: &mut dyn Linears, token: u32, steps: usize| {
        let obs = Observation {
            images: &images,
            tokens: &[0, token, 3],
            state: &[0.0; 6],
            noise: &noise,
        };
        policy.infer(linears, &obs, &stats, steps)
    };
    let infer = |linears: &mut dyn Linears, token: u32| infer_steps(linears, token, STEPS);
    let mut linears = Zeros(Vec::new());
    assert_eq!(infer(&mut linears, 1).unwrap().values.len(), CHUNK * 6);
    // One camera, the state, the prefix with its cross-attention K and V, ten steps.
    assert_eq!(linears.0.len(), 50 + 1 + 16 * 4 + 8 * 2 + 10 * (16 * 4 + 4));
    let names: std::collections::BTreeSet<_> = linears.0.into_iter().collect();
    let all = SmolVla::projections().into_iter().map(|(name, _, _)| name);
    assert_eq!(names, all.collect());
    assert!(infer(&mut Zeros(Vec::new()), 4).is_err(), "no such token");

    let bad = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
    let names = [
        "vision_patch",
        "vision_00_qkv",
        "vision_11_down",
        "vision_connector",
        "state_proj",
        "prefix_00_qkv",
        "prefix_03_gu",
        "expert_01_k",
        "expert_01_v",
        "action_in",
        "time_in",
        "expert_00_qkv",
        "expert_01_q",
        "expert_15_down",
        "action_out",
    ];
    for (name, bad) in names.into_iter().zip(bad.into_iter().cycle()) {
        let result = infer_steps(&mut Damaged(name, bad), 1, 2);
        assert!(result.is_err(), "{name} {bad}");
    }
    // In the last step no other layer comes after it.
    for bad in bad {
        let error = infer_steps(&mut Damaged("action_out", bad), 1, 1).err();
        let error = error.expect("refused").to_string();
        assert!(error.contains("an action is not finite"), "{error}");
    }
    // The host file: refused when it is opened, whether or not a task uses the row.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 3e19, 1001.0] {
        embedding[2 * PREFIX + 100] = bad;
        let path = host_file(&embedding);
        let error = SmolVla::open(&path).err().expect("refused").to_string();
        std::fs::remove_file(path).unwrap();
        assert!(error.contains("token_embedding has values"), "{error}");
    }
}

#[test]
fn bad_statistics_are_refused() {
    let parse = |mean: &str, std: &str| {
        let good = r#"{"mean": [0, 1], "std": [1, 2]}"#;
        let action = format!(r#"{{"mean": {mean}, "std": {std}}}"#);
        Stats::parse(format!(r#"{{"observation.state": {good}, "action": {action}}}"#).as_bytes())
    };
    assert_eq!(parse("[0, 1, 2]", "[1, 2, 3]").unwrap().action_len(), 3);
    // 1e-50 is 0 and 1e39 infinite in f32.
    for std in [
        "[1, 0]",
        "[1, -1]",
        "[1, 1e-50]",
        "[1, 1e39]",
        "[1]",
        "[]",
        "[1, null]",
    ] {
        assert!(parse("[0, 1]", std).is_err(), "{std}");
    }
    assert!(parse("[0, 1e39]", "[1, 1]").is_err());
}

#[test]
fn a_pack_for_another_model_is_named_as_such() {
    let info = |(name, k, n): (String, usize, usize)| LinearInfo {
        bias: SmolVla::has_bias(&name),
        name,
        role: String::new(),
        k,
        k_compiled: k,
        n,
        prefill_rows: 0,
    };
    let all: Vec<_> = SmolVla::projections().into_iter().map(info).collect();
    assert_eq!(all.len(), 199);
    // vision: patches and 4 x 12 layers; state, 2 x action, 2 x time
    assert_eq!(all.iter().filter(|p| p.bias).count(), 1 + 48 + 5);
    SmolVla::check_pack(&all).unwrap();
    let message = |infos: &[LinearInfo]| SmolVla::check_pack(infos).unwrap_err().to_string();
    assert!(message(&all[1..]).contains("no projection vision_patch"));
    let mut other = all.clone();
    other[3].n = 64;
    assert!(message(&other).contains("action_in is 32 x 64, expected 32 x 720"));
    other = all.clone();
    other[3].bias = false;
    assert!(message(&other).contains("action_in has no bias"));
    other[3] = all[3].clone();
    other[1].bias = true;
    assert!(message(&other).contains("vision_connector has an unknown bias"));
    other[1] = all[1].clone();
    other[3].name = "lm_head".into();
    assert!(message(&other).contains("unknown projection lm_head"));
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
