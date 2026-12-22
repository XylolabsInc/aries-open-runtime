// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! SmolVLA (`lerobot/smolvla_base`): camera frames, a task and joint positions in, 50 actions out.
//!
//! Every linear layer is a projection of a [`LinearsPack`] and runs on the card. Attention, norms,
//! activations and the flow-matching steps run on the host. The keys and values of the prefix
//! belong to one observation and are reused by every denoising step.

mod attention;
mod math;

use std::path::Path;
use std::time::{Duration, Instant};

use aries_rt::safetensors::SafeTensorsReader;
use aries_rt::tokenizer::SimpleTokenizer;
use aries_rt::vlm::RgbImage;

use crate::{ExtRuntimeError, LinearInfo, LinearsPack, Result};
use attention::{Heads, Kv, Mask, attend, attend_qkv};
pub use math::seeded_noise;
use math::{
    Rope, add, check_finite, gated, gelu, layer_norm, patches, rms_norm, rope_table, shuffle, silu,
    time_embedding,
};

/// Actions in one chunk.
pub const CHUNK: usize = 50;
/// Width of the starting noise: actions are padded to it.
pub const ACTION_PAD: usize = 32;
/// Cameras the checkpoint knows, in the order of its `observation.images.camera1` to `camera3`.
pub const MAX_CAMERAS: usize = 3;
/// Longest task, in tokens.
pub const MAX_TOKENS: usize = 48;
/// Widest and highest camera frame. The policy scales every frame to 512 x 512.
pub const MAX_FRAME: usize = 4096;
/// Denoising steps of the checkpoint.
pub const STEPS: usize = 10;

const STATE_PAD: usize = 32;
const SIDE: usize = 512;
const PATCH: usize = 16;
const GRID: usize = SIDE / PATCH;
const SHUFFLE: usize = 4;
const VISION: usize = 768;
const VISION_LAYERS: usize = 12;
const VISION_HEADS: Heads = Heads { q: 12, kv: 12 };
const PREFIX: usize = 960;
const PREFIX_FFN: usize = 2560;
const EXPERT: usize = 720;
const EXPERT_FFN: usize = 2048;
const LAYERS: usize = 16;
const HEADS: Heads = Heads { q: 15, kv: 5 };
const VISION_EPS: f32 = 1e-6;
const TEXT_EPS: f32 = 1e-5;
/// Largest size of a host value. The checkpoint stays under 13.
const HOST_LIMIT: f32 = 1000.0;

/// Runs the linear layers by projection name, biases included.
pub trait Linears {
    /// `rows` rows of `x` through projection `name` into `y`.
    fn run(&mut self, name: &str, rows: usize, x: &[f32], y: &mut [f32]) -> Result<()>;
}

impl Linears for LinearsPack {
    fn run(&mut self, name: &str, rows: usize, x: &[f32], y: &mut [f32]) -> Result<()> {
        Self::run(self, name, rows, x, y)
    }
}

/// Mean and standard deviation of the joint positions and actions of a LeRobot dataset.
#[derive(Debug, Clone)]
pub struct Stats {
    state: (Vec<f32>, Vec<f32>),
    action: (Vec<f32>, Vec<f32>),
}

impl Stats {
    /// Read `meta/stats.json` of a LeRobot dataset.
    pub fn open(path: &Path) -> Result<Self> {
        Self::parse(&std::fs::read(path)?)
    }

    /// [`Self::open`] for a file that is already read.
    pub fn parse(json: &[u8]) -> Result<Self> {
        let bad = ExtRuntimeError::Validation;
        let json: serde_json::Value = serde_json::from_slice(json)?;
        let read = |key: &str, field: &str| -> Result<Vec<f32>> {
            let values: Option<Vec<f32>> = json[key][field].as_array().and_then(|a| {
                a.iter()
                    .map(|v| v.as_f64().map(|v| v as f32).filter(|v| v.is_finite()))
                    .collect()
            });
            values
                .filter(|v| !v.is_empty())
                .ok_or_else(|| bad(format!("no numbers in {key}.{field}")))
        };
        let pair = |key: &str, widest: usize| -> Result<(Vec<f32>, Vec<f32>)> {
            let (mean, std) = (read(key, "mean")?, read(key, "std")?);
            if std.iter().any(|&s| s <= 0.0) {
                return Err(bad(format!("{key}.std has a value that is not over 0")));
            }
            if mean.len() != std.len() || mean.len() > widest {
                return Err(bad(format!(
                    "{key} has {} means and {} deviations, expected 1 to {widest} of each",
                    mean.len(),
                    std.len()
                )));
            }
            Ok((mean, std))
        };
        Ok(Self {
            state: pair("observation.state", STATE_PAD)?,
            action: pair("action", ACTION_PAD)?,
        })
    }

    /// Joint positions the policy expects.
    pub fn state_len(&self) -> usize {
        self.state.0.len()
    }

    /// Values in one action.
    pub fn action_len(&self) -> usize {
        self.action.0.len()
    }
}

/// One observation. `noise` is the starting point of the denoising, `CHUNK x ACTION_PAD` values.
pub struct Observation<'a> {
    pub images: &'a [RgbImage],
    pub tokens: &'a [u32],
    pub state: &'a [f32],
    pub noise: &'a [f32],
}

/// Time spent on one observation.
#[derive(Debug, Clone, Copy, Default)]
pub struct Timing {
    pub vision: Duration,
    pub prefix: Duration,
    pub expert: Duration,
    /// Part of the above spent in [`Linears::run`].
    pub linears: Duration,
}

impl Timing {
    pub fn total(&self) -> Duration {
        self.vision + self.prefix + self.expert
    }
}

/// `CHUNK` actions in the units of the dataset's statistics, one row each.
pub struct Actions {
    pub values: Vec<f32>,
    pub timing: Timing,
}

struct Norm {
    weight: Vec<f32>,
    /// Present in the vision encoder, whose norms are LayerNorm; the others are RMSNorm.
    bias: Option<Vec<f32>>,
}

impl Norm {
    fn apply(&self, x: &mut [f32]) {
        match &self.bias {
            Some(bias) => layer_norm(x, &self.weight, bias, VISION_EPS),
            None => rms_norm(x, &self.weight, TEXT_EPS),
        }
    }

    fn of(&self, x: &[f32]) -> Vec<f32> {
        let mut y = x.to_vec();
        self.apply(&mut y);
        y
    }
}

struct Layer {
    attention: Norm,
    ffn: Norm,
}

/// Host tensors of the policy.
pub struct SmolVla {
    host: SafeTensorsReader,
    position: Vec<f32>,
    vision: Vec<Layer>,
    vision_norm: Norm,
    prefix: Vec<Layer>,
    expert: Vec<Layer>,
    expert_norm: Norm,
    vocab: usize,
}

const EMBEDDING: &str = "token_embedding";

impl SmolVla {
    /// Open the host tensors that `scripts/smolvla_host_file.py` writes from the checkpoint.
    /// Values that are not finite or over [`HOST_LIMIT`] are refused.
    pub fn open(path: &Path) -> Result<Self> {
        Self::new(SafeTensorsReader::open(path)?)
    }

    /// [`Self::open`] for a file that is already open.
    pub fn new(host: SafeTensorsReader) -> Result<Self> {
        let bad = ExtRuntimeError::Validation;
        let in_range = |name: &str, values: &[f32]| -> Result<()> {
            // NaN is in no range.
            if values.iter().all(|v| v.abs() <= HOST_LIMIT) {
                return Ok(());
            }
            Err(bad(format!(
                "{name} has values that are not finite or over {HOST_LIMIT}"
            )))
        };
        let shape = |name: &str| -> Result<Vec<usize>> {
            let meta = host
                .tensor_meta(name)
                .ok_or_else(|| bad(format!("no tensor {name}")))?;
            Ok(meta.shape.clone())
        };
        let read = |name: String, len: usize| -> Result<Vec<f32>> {
            let shape = shape(&name)?;
            if shape.iter().product::<usize>() != len {
                return Err(bad(format!(
                    "{name} has shape {shape:?}, expected {len} values"
                )));
            }
            let values = host.read_all_f32(&name)?;
            in_range(&name, &values)?;
            Ok(values)
        };
        let norm = |name: &str, width: usize, bias: bool| -> Result<Norm> {
            Ok(Norm {
                weight: read(format!("{name}.weight"), width)?,
                bias: bias
                    .then(|| read(format!("{name}.bias"), width))
                    .transpose()?,
            })
        };
        let layers = |tower: &str, count: usize, width: usize, bias: bool| {
            (0..count)
                .map(|i| {
                    Ok(Layer {
                        attention: norm(&format!("{tower}_{i:02}.attention_norm"), width, bias)?,
                        ffn: norm(&format!("{tower}_{i:02}.ffn_norm"), width, bias)?,
                    })
                })
                .collect::<Result<Vec<_>>>()
        };
        let vocab = match shape(EMBEDDING)?[..] {
            [vocab, PREFIX] if vocab > 0 => vocab,
            ref other => return Err(bad(format!("{EMBEDDING} has shape {other:?}"))),
        };
        let ids: Vec<u32> = (0..vocab as u32).collect();
        for ids in ids.chunks(1024) {
            in_range(EMBEDDING, &host.read_embedding_rows(EMBEDDING, ids)?)?;
        }
        Ok(Self {
            position: read("vision_position".into(), GRID * GRID * VISION)?,
            vision: layers("vision", VISION_LAYERS, VISION, true)?,
            vision_norm: norm("vision_norm", VISION, true)?,
            prefix: layers("prefix", LAYERS, PREFIX, false)?,
            expert: layers("expert", LAYERS, EXPERT, false)?,
            expert_norm: norm("expert_norm", EXPERT, false)?,
            vocab,
            host,
        })
    }

    /// Token IDs of a task, as LeRobot makes them: a newline at the end, no special tokens. A task
    /// over [`MAX_TOKENS`] is refused; LeRobot would drop its beginning.
    pub fn tokens(tokenizer: &SimpleTokenizer, task: &str) -> Result<Vec<u32>> {
        let newline = if task.ends_with('\n') { "" } else { "\n" };
        let ids = tokenizer.encode(&format!("{task}{newline}"))?;
        if ids.len() > MAX_TOKENS {
            return Err(ExtRuntimeError::Validation(format!(
                "the task is {} tokens long, the policy takes at most {MAX_TOKENS}",
                ids.len()
            )));
        }
        Ok(ids)
    }

    /// Compare the projections of a pack with those the policy calls.
    pub fn check_pack(infos: &[LinearInfo]) -> Result<()> {
        let mut missing: std::collections::BTreeMap<String, (usize, usize)> = Self::projections()
            .into_iter()
            .map(|(n, k, m)| (n, (k, m)))
            .collect();
        let bad = |what: String| {
            ExtRuntimeError::Validation(format!("this is not a SmolVLA pack: {what}"))
        };
        for info in infos {
            match missing.remove(&info.name) {
                Some(size) if size == (info.k, info.n) => {
                    if info.bias != Self::has_bias(&info.name) {
                        let what = if info.bias { "an unknown" } else { "no" };
                        return Err(bad(format!("{} has {what} bias", info.name)));
                    }
                }
                Some((k, n)) => {
                    return Err(bad(format!(
                        "{} is {} x {}, expected {k} x {n}",
                        info.name, info.k, info.n
                    )));
                }
                None => return Err(bad(format!("unknown projection {}", info.name))),
            }
        }
        match missing.keys().next() {
            Some(name) => Err(bad(format!("no projection {name}"))),
            None => Ok(()),
        }
    }

    /// Whether the checkpoint has a bias for a projection.
    fn has_bias(name: &str) -> bool {
        let with = ["vision_", "state_", "action_", "time_"];
        name != "vision_connector" && with.iter().any(|part| name.starts_with(part))
    }

    /// Name, K and N of every projection the policy calls.
    fn projections() -> Vec<(String, usize, usize)> {
        let (query, width) = (HEADS.query(), HEADS.key_value());
        let mut all = vec![
            ("vision_patch".to_owned(), 3 * PATCH * PATCH, VISION),
            (
                "vision_connector".to_owned(),
                SHUFFLE * SHUFFLE * VISION,
                PREFIX,
            ),
            ("state_proj".to_owned(), STATE_PAD, PREFIX),
            ("action_in".to_owned(), ACTION_PAD, EXPERT),
            ("time_in".to_owned(), 2 * EXPERT, EXPERT),
            ("time_out".to_owned(), EXPERT, EXPERT),
            ("action_out".to_owned(), EXPERT, ACTION_PAD),
        ];
        for i in 0..VISION_LAYERS {
            for (part, k, n) in [
                ("qkv", VISION, 3 * VISION),
                ("o", VISION, VISION),
                ("up", VISION, 4 * VISION),
                ("down", 4 * VISION, VISION),
            ] {
                all.push((format!("vision_{i:02}_{part}"), k, n));
            }
        }
        for (tower, size, ffn) in [
            ("prefix", PREFIX, PREFIX_FFN),
            ("expert", EXPERT, EXPERT_FFN),
        ] {
            for i in 0..LAYERS {
                let mut push =
                    |part: &str, k, n| all.push((format!("{tower}_{i:02}_{part}"), k, n));
                if tower == "expert" && i % 2 == 1 {
                    push("q", size, query);
                    push("k", width, width);
                    push("v", width, width);
                } else {
                    push("qkv", size, query + 2 * width);
                }
                push("o", query, size);
                push("gu", size, 2 * ffn);
                push("down", ffn, size);
            }
        }
        all
    }

    /// Number of tokens the policy knows.
    pub fn vocab(&self) -> usize {
        self.vocab
    }

    /// Check an observation without the host tensors: everything but the range of the tokens.
    pub fn check(obs: &Observation, stats: &Stats, steps: usize) -> Result<()> {
        let error = if !(1..=MAX_CAMERAS).contains(&obs.images.len()) {
            format!(
                "expected 1 to {MAX_CAMERAS} images, got {}",
                obs.images.len()
            )
        } else if obs.images.iter().any(|i| {
            !(1..=MAX_FRAME).contains(&i.width)
                || !(1..=MAX_FRAME).contains(&i.height)
                || i.data.len() != i.width * i.height * 3
        }) {
            format!("an image is empty, incomplete or over {MAX_FRAME} x {MAX_FRAME}")
        } else if obs.state.len() != stats.state_len() {
            format!(
                "expected {} joint positions, got {}",
                stats.state_len(),
                obs.state.len()
            )
        } else if obs.tokens.len() > MAX_TOKENS {
            format!("the task is over {MAX_TOKENS} tokens long")
        } else if obs.noise.len() != CHUNK * ACTION_PAD {
            format!(
                "expected {} noise values, got {}",
                CHUNK * ACTION_PAD,
                obs.noise.len()
            )
        } else if obs.state.iter().chain(obs.noise).any(|v| !v.is_finite()) {
            "a joint position or noise value is not finite".into()
        } else if steps == 0 || steps > 1000 {
            format!("expected 1 to 1000 steps, got {steps}")
        } else {
            return Ok(());
        };
        Err(ExtRuntimeError::Validation(error))
    }

    /// The next actions for one observation.
    pub fn infer(
        &self,
        linears: &mut dyn Linears,
        obs: &Observation,
        stats: &Stats,
        steps: usize,
    ) -> Result<Actions> {
        Self::check(obs, stats, steps)?;
        if obs.tokens.iter().any(|&t| t as usize >= self.vocab) {
            return Err(ExtRuntimeError::Validation(
                "the task has a token outside the host file's vocabulary".into(),
            ));
        }
        let mut run = Run {
            host: self,
            linears,
            spent: Duration::ZERO,
        };
        let start = Instant::now();
        let mut prefix = Vec::new();
        for image in obs.images {
            prefix.extend(run.vision(image)?);
        }
        let vision = start.elapsed();

        let start = Instant::now();
        let gain = (PREFIX as f64).sqrt() as f32;
        let text = self.host.read_embedding_rows(EMBEDDING, obs.tokens)?;
        prefix.extend(text.iter().map(|v| v * gain));
        let mut state = vec![0.0; STATE_PAD];
        let (mean, std) = &stats.state;
        for (((out, x), mean), std) in state.iter_mut().zip(obs.state).zip(mean).zip(std) {
            *out = (x - mean) / (std + 1e-8);
        }
        prefix.extend(run.linear("state_proj", &state, STATE_PAD, PREFIX)?);
        let prefix_rows = prefix.len() / PREFIX;
        let rope = rope_table(prefix_rows + CHUNK);
        let cache = run.prefix(prefix, &rope)?;
        let prefix = start.elapsed();

        let start = Instant::now();
        let mut x = obs.noise.to_vec();
        let dt = -1.0 / steps as f64;
        for i in 0..steps {
            let time = (1.0 + i as f64 * dt) as f32;
            let velocity = run.velocity(&x, time, &cache, &rope, prefix_rows)?;
            for (x, v) in x.iter_mut().zip(velocity) {
                *x += dt as f32 * v;
            }
        }
        let (mean, std) = &stats.action;
        let values: Vec<f32> = x
            .as_chunks::<ACTION_PAD>()
            .0
            .iter()
            .flat_map(|row| row.iter().zip(std).zip(mean).map(|((x, s), m)| x * s + m))
            .collect();
        if values.iter().any(|v| !v.is_finite()) {
            return Err(ExtRuntimeError::Validation(
                "an action is not finite".into(),
            ));
        }
        Ok(Actions {
            values,
            timing: Timing {
                vision,
                prefix,
                expert: start.elapsed(),
                linears: run.spent,
            },
        })
    }
}

struct Run<'a> {
    host: &'a SmolVla,
    linears: &'a mut dyn Linears,
    spent: Duration,
}

impl Run<'_> {
    fn linear(&mut self, name: &str, x: &[f32], k: usize, n: usize) -> Result<Vec<f32>> {
        let rows = x.len() / k;
        // The quantized input of a linear layer cannot carry NaN or infinity on to the actions.
        let mut finite = true;
        check_finite(x, &mut finite);
        if !finite {
            return Err(ExtRuntimeError::Validation(format!(
                "the input of {name} has values that are not finite; the host file or the pack may be damaged"
            )));
        }
        let mut y = vec![0.0; rows * n];
        let start = Instant::now();
        self.linears.run(name, rows, x, &mut y)?;
        self.spent += start.elapsed();
        Ok(y)
    }

    fn vision(&mut self, image: &RgbImage) -> Result<Vec<f32>> {
        const WIDTH: usize = VISION;
        let pixels = patches((image.height, image.width, &image.data), SIDE, PATCH);
        let mut x = self.linear("vision_patch", &pixels, 3 * PATCH * PATCH, WIDTH)?;
        add(&mut x, &self.host.position);
        for (i, layer) in self.host.vision.iter().enumerate() {
            let y = layer.attention.of(&x);
            let mut qkv = self.linear(&format!("vision_{i:02}_qkv"), &y, WIDTH, 3 * WIDTH)?;
            let (y, _) = attend_qkv(&mut qkv, VISION_HEADS, None, None, Mask::Full);
            add(
                &mut x,
                &self.linear(&format!("vision_{i:02}_o"), &y, WIDTH, WIDTH)?,
            );
            let y = layer.ffn.of(&x);
            let mut y = self.linear(&format!("vision_{i:02}_up"), &y, WIDTH, 4 * WIDTH)?;
            gelu(&mut y);
            add(
                &mut x,
                &self.linear(&format!("vision_{i:02}_down"), &y, 4 * WIDTH, WIDTH)?,
            );
        }
        self.host.vision_norm.apply(&mut x);
        let x = shuffle(&x, GRID, WIDTH, SHUFFLE);
        let mut x = self.linear("vision_connector", &x, SHUFFLE * SHUFFLE * WIDTH, PREFIX)?;
        let gain = (PREFIX as f64).sqrt() as f32;
        x.iter_mut().for_each(|v| *v *= gain);
        Ok(x)
    }

    /// Output projection and gated feed-forward layer, both added to `x`.
    fn finish(
        &mut self,
        name: &str,
        x: &mut [f32],
        attended: &[f32],
        norm: &Norm,
        (width, ffn): (usize, usize),
    ) -> Result<()> {
        add(
            x,
            &self.linear(&format!("{name}_o"), attended, HEADS.query(), width)?,
        );
        let y = self.linear(&format!("{name}_gu"), &norm.of(x), width, 2 * ffn)?;
        let y = gated(&y, ffn);
        add(x, &self.linear(&format!("{name}_down"), &y, ffn, width)?);
        Ok(())
    }

    /// Run the prefix and return, for every expert layer, the keys and values it attends to: the
    /// prefix's own for self-attention layers (even), projected ones for cross-attention (odd).
    fn prefix(&mut self, mut x: Vec<f32>, rope: &[Rope]) -> Result<Vec<Kv>> {
        let (query, width) = (HEADS.query(), HEADS.key_value());
        let stride = query + 2 * width;
        let rows = x.len() / PREFIX;
        let mut cache = Vec::with_capacity(LAYERS);
        for (i, layer) in self.host.prefix.iter().enumerate() {
            let y = layer.attention.of(&x);
            let name = format!("prefix_{i:02}");
            let mut qkv = self.linear(&format!("{name}_qkv"), &y, PREFIX, stride)?;
            let (y, own) = attend_qkv(&mut qkv, HEADS, Some(rope), None, Mask::StateLast);
            self.finish(&name, &mut x, &y, &layer.ffn, (PREFIX, PREFIX_FFN))?;
            cache.push(if i % 2 == 0 {
                own
            } else {
                let part = |at: usize| -> Vec<f32> {
                    qkv.chunks_exact(stride)
                        .flat_map(|row| &row[at..at + width])
                        .copied()
                        .collect()
                };
                let k = self.linear(&format!("expert_{i:02}_k"), &part(query), width, width)?;
                let v = self.linear(
                    &format!("expert_{i:02}_v"),
                    &part(query + width),
                    width,
                    width,
                )?;
                Kv::new(&k, &v, rows, width, HEADS)
            });
        }
        Ok(cache)
    }

    fn velocity(
        &mut self,
        noisy: &[f32],
        time: f32,
        cache: &[Kv],
        rope: &[Rope],
        prefix_rows: usize,
    ) -> Result<Vec<f32>> {
        let actions = self.linear("action_in", noisy, ACTION_PAD, EXPERT)?;
        let time = time_embedding(time, EXPERT);
        let joined: Vec<f32> = actions
            .as_chunks::<EXPERT>()
            .0
            .iter()
            .flat_map(|row| row.iter().chain(&time))
            .copied()
            .collect();
        let mut x = self.linear("time_in", &joined, 2 * EXPERT, EXPERT)?;
        x.iter_mut().for_each(|v| *v = silu(*v));
        let mut x = self.linear("time_out", &x, EXPERT, EXPERT)?;
        for (i, (layer, kv)) in self.host.expert.iter().zip(cache).enumerate() {
            let y = layer.attention.of(&x);
            let name = format!("expert_{i:02}");
            let y = if i % 2 == 0 {
                let stride = HEADS.query() + 2 * HEADS.key_value();
                let mut qkv = self.linear(&format!("{name}_qkv"), &y, EXPERT, stride)?;
                attend_qkv(
                    &mut qkv,
                    HEADS,
                    Some(&rope[prefix_rows..]),
                    Some(kv),
                    Mask::Causal,
                )
                .0
            } else {
                let mut q = self.linear(&format!("{name}_q"), &y, EXPERT, HEADS.query())?;
                // Cross-attention counts positions from the first action.
                for (row, rope) in q.chunks_exact_mut(HEADS.query()).zip(rope) {
                    rope.apply(row);
                }
                attend(&q, HEADS.query(), HEADS, None, kv, Mask::Full)
            };
            self.finish(&name, &mut x, &y, &layer.ffn, (EXPERT, EXPERT_FFN))?;
        }
        self.host.expert_norm.apply(&mut x);
        self.linear("action_out", &x, EXPERT, ACTION_PAD)
    }
}

#[cfg(test)]
mod tests;
