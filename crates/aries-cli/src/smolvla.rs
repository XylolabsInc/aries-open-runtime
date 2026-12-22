// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! `aries-rt smolvla`: camera frames, a task and joint positions in, 50 actions out.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use aries_ext::smolvla::{
    ACTION_PAD, CHUNK, Linears, MAX_CAMERAS, MAX_FRAME, Observation, STEPS, SmolVla, Stats,
    seeded_noise,
};
use aries_ext::{LinearsPack, PackBackend, PackLlmOptions};
use aries_rt::tokenizer::SimpleTokenizer;
use aries_rt::vlm::RgbImage;
use serde::Deserialize;

#[derive(clap::Args)]
pub struct Args {
    /// Path to the SmolVLA `.mxqpack`
    pack: PathBuf,
    /// Host tensors of the policy (`smolvla_host.safetensors`)
    #[arg(long, required_unless_present = "replay")]
    host: Option<PathBuf>,
    /// `tokenizer.json` of SmolVLM2
    #[arg(long, required_unless_present = "replay")]
    tokenizer: Option<PathBuf>,
    /// `meta/stats.json` of the LeRobot dataset your robot was recorded with
    #[arg(long, required_unless_present = "replay")]
    stats: Option<PathBuf>,
    /// What the robot should do
    #[arg(long, requires_all = ["image", "state"], required_unless_present_any = ["requests", "replay"])]
    task: Option<String>,
    /// A camera frame (.png, .jpg, .ppm or .bmp); repeat for each camera, in the policy's order
    #[arg(long)]
    image: Vec<PathBuf>,
    /// Joint positions, separated by commas
    #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
    state: Vec<f32>,
    /// Starting noise, 50 x 32 raw little-endian f32 (default: random, from --seed)
    #[arg(long)]
    noise: Option<PathBuf>,
    /// Seed of the random starting noise; request i of --requests uses seed + i
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// JSON lines instead of --task, --image, --state and --noise: id, task, images, state, noise
    #[arg(long, conflicts_with_all = ["task", "image", "state", "noise"])]
    requests: Option<PathBuf>,
    /// Denoising steps
    #[arg(long, default_value_t = STEPS)]
    steps: usize,
    /// Write the actions to this file, one JSON line per request (default: stdout)
    #[arg(long)]
    out: Option<PathBuf>,
    /// Target ARIES device node
    #[arg(long, default_value = "/dev/aries0")]
    device: PathBuf,
    /// Run on MockDevice, which computes nothing
    #[arg(long, conflicts_with = "cpu_sim")]
    mock: bool,
    /// Run on the exact CPU simulator, without a card (about a minute per request)
    #[arg(long)]
    cpu_sim: bool,
    /// Per-dispatch timeout in milliseconds
    #[arg(long, default_value_t = 10_000)]
    timeout_ms: u32,
    /// Write every call of a linear layer with its result to this file (about 1.7 GB per request
    /// with two cameras)
    #[arg(long, conflicts_with = "replay")]
    record: Option<PathBuf>,
    /// Run the calls of a --record file again and compare the results bit for bit
    #[arg(long)]
    replay: Option<PathBuf>,
}

#[derive(Deserialize)]
struct Request {
    #[serde(default)]
    id: Option<String>,
    task: String,
    images: Vec<PathBuf>,
    state: Vec<f32>,
    #[serde(default)]
    noise: Option<PathBuf>,
}

/// What the policy needs from a request, read from its files.
struct Input {
    images: Vec<RgbImage>,
    tokens: Vec<u32>,
    noise: Vec<f32>,
}

impl Input {
    fn read(request: &Request, tokenizer: &SimpleTokenizer, seed: u64) -> Result<Self, String> {
        if request.images.len() > MAX_CAMERAS {
            // `SmolVla::check` says the same; this keeps the extra files from being read.
            return Err(format!(
                "expected 1 to {MAX_CAMERAS} images, got {}",
                request.images.len()
            ));
        }
        let image = |p: &PathBuf| {
            RgbImage::from_file_within(p, MAX_FRAME).map_err(|e| format!("{}: {e}", p.display()))
        };
        Ok(Self {
            images: request.images.iter().map(image).collect::<Result<_, _>>()?,
            tokens: SmolVla::tokens(tokenizer, &request.task).map_err(|e| e.to_string())?,
            noise: match &request.noise {
                Some(path) => floats(path, CHUNK * ACTION_PAD)?,
                None => seeded_noise(seed, CHUNK * ACTION_PAD),
            },
        })
    }

    fn observation<'a>(&'a self, request: &'a Request) -> Observation<'a> {
        Observation {
            images: &self.images,
            tokens: &self.tokens,
            state: &request.state,
            noise: &self.noise,
        }
    }
}

/// Counts the calls and, with `--record`, writes them in the format of `pack-linears --serve`:
/// each request followed by its reply.
struct Recorder<'a> {
    pack: &'a mut LinearsPack,
    file: Option<BufWriter<File>>,
    calls: u64,
}

impl Linears for Recorder<'_> {
    fn run(&mut self, name: &str, rows: usize, x: &[f32], y: &mut [f32]) -> aries_ext::Result<()> {
        self.pack.run(name, rows, x, y)?;
        self.calls += 1;
        if let Some(file) = &mut self.file {
            let mut part = |tag: &[u8], width: usize, values: &[f32]| -> std::io::Result<()> {
                file.write_all(tag)?;
                file.write_all(&(rows as u32).to_le_bytes())?;
                file.write_all(&(width as u32).to_le_bytes())?;
                values
                    .iter()
                    .try_for_each(|v| file.write_all(&v.to_le_bytes()))
            };
            let mut request = b"LNRQ".to_vec();
            request.extend((name.len() as u32).to_le_bytes());
            request.extend(name.as_bytes());
            part(&request, x.len() / rows, x)?;
            part(b"LNRS", y.len() / rows, y)?;
        }
        Ok(())
    }
}

fn floats(path: &Path, count: usize) -> Result<Vec<f32>, String> {
    let raw = std::fs::read(path).map_err(|e| format!("reading {}: {e}", path.display()))?;
    if raw.len() != 4 * count {
        return Err(format!(
            "{}: {} bytes, expected {count} f32",
            path.display(),
            raw.len()
        ));
    }
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}

fn requests(args: &Args) -> Result<Vec<Request>, String> {
    let Some(path) = &args.requests else {
        return Ok(vec![Request {
            id: None,
            task: args.task.clone().unwrap_or_default(),
            images: args.image.clone(),
            state: args.state.clone(),
            noise: args.noise.clone(),
        }]);
    };
    let text =
        std::fs::read_to_string(path).map_err(|e| format!("reading {}: {e}", path.display()))?;
    let lines = text
        .lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty());
    let list: Vec<Request> = lines
        .map(|(i, l)| {
            serde_json::from_str(l).map_err(|e| format!("{} line {}: {e}", path.display(), i + 1))
        })
        .collect::<Result<_, _>>()?;
    if list.is_empty() {
        return Err(format!("{}: no requests", path.display()));
    }
    Ok(list)
}

pub fn run(args: &Args) -> Result<(), String> {
    let text = |e: aries_ext::ExtRuntimeError| e.to_string();
    let backend = if args.cpu_sim {
        PackBackend::CpuSim
    } else if args.mock {
        PackBackend::Mock
    } else {
        PackBackend::Device(args.device.clone())
    };
    let load = || {
        let opts = PackLlmOptions {
            backend,
            timeout_ms: args.timeout_ms,
            ..PackLlmOptions::default()
        };
        LinearsPack::load(&args.pack, opts).map_err(text)
    };
    if let Some(path) = &args.replay {
        return replay(&mut load()?, path);
    }
    let (Some(host), Some(tokenizer), Some(stats)) = (&args.host, &args.tokenizer, &args.stats)
    else {
        return Err("smolvla needs --host, --tokenizer and --stats".into());
    };
    let requests = requests(args)?;
    let policy = SmolVla::open(host).map_err(text)?;
    let tokenizer = SimpleTokenizer::from_hf_json(tokenizer)
        .map_err(|e| format!("{}: {e}", tokenizer.display()))?;
    let stats = Stats::open(stats).map_err(text)?;
    // Every request is read and checked before the card is opened.
    let read = |i: usize| -> Result<(String, Input), String> {
        let request = &requests[i];
        let id = request.id.clone().unwrap_or_else(|| i.to_string());
        let input = Input::read(request, &tokenizer, args.seed.wrapping_add(i as u64))
            .and_then(|input| {
                policy
                    .check(&input.observation(request), &stats, args.steps)
                    .map_err(text)?;
                Ok(input)
            })
            .map_err(|e| format!("request {id}: {e}"))?;
        Ok((id, input))
    };
    for i in 0..requests.len() {
        read(i)?;
    }
    SmolVla::check_pack(&LinearsPack::read_infos(&args.pack).map_err(text)?)
        .map_err(|e| format!("{}: {e}", args.pack.display()))?;
    let mut out: Box<dyn Write> = match &args.out {
        Some(path) => Box::new(File::create(path).map_err(|e| format!("{}: {e}", path.display()))?),
        None => Box::new(std::io::stdout()),
    };
    let file = args.record.as_ref().map(|path| {
        File::create(path)
            .map(BufWriter::new)
            .map_err(|e| format!("{}: {e}", path.display()))
    });
    let mut pack = load()?;
    let mut linears = Recorder {
        pack: &mut pack,
        file: file.transpose()?,
        calls: 0,
    };
    for (i, request) in requests.iter().enumerate() {
        let (id, input) = read(i)?;
        let (calls, npu) = (linears.calls, linears.pack.npu_ns());
        let start = Instant::now();
        let actions = policy
            .infer(
                &mut linears,
                &input.observation(request),
                &stats,
                args.steps,
            )
            .map_err(|e| format!("request {id}: {e}"))?;
        let (total, t) = (start.elapsed().as_secs_f64(), actions.timing);
        eprintln!(
            "{id}: {total:.3} s: vision {:.3}, prefix {:.3}, expert {:.3}; linear layers {:.3} (NPU {:.3}), host math {:.3} ({} calls)",
            t.vision.as_secs_f64(),
            t.prefix.as_secs_f64(),
            t.expert.as_secs_f64(),
            t.linears.as_secs_f64(),
            (linears.pack.npu_ns() - npu) as f64 / 1e9,
            total - t.linears.as_secs_f64(),
            linears.calls - calls,
        );
        let rows: Vec<&[f32]> = actions.values.chunks_exact(stats.action_len()).collect();
        let line = serde_json::json!({"id": id, "actions": rows});
        writeln!(out, "{line}").map_err(|e| format!("writing the actions: {e}"))?;
    }
    if let Some(mut file) = linears.file.take() {
        file.flush()
            .map_err(|e| format!("writing the record: {e}"))?;
    }
    out.flush().map_err(|e| format!("writing the actions: {e}"))
}

fn replay(pack: &mut LinearsPack, path: &Path) -> Result<(), String> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let size = file.metadata().map_err(|e| e.to_string())?.len();
    let mut file = BufReader::with_capacity(1 << 20, file);
    let cut = |e: std::io::Error| format!("{} is cut off or damaged: {e}", path.display());
    let (mut calls, mut different, mut at) = (0u64, 0u64, 0u64);
    while at < size {
        let mut bytes = |n: usize| -> Result<Vec<u8>, String> {
            let mut data = Vec::new();
            let got = (&mut file)
                .take(n as u64)
                .read_to_end(&mut data)
                .map_err(cut)?;
            at += n as u64;
            if got == n {
                Ok(data)
            } else {
                Err(cut(std::io::ErrorKind::UnexpectedEof.into()))
            }
        };
        let word = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize;
        let values = |b: Vec<u8>| -> Vec<f32> {
            b.as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect()
        };
        let bad = || cut(std::io::ErrorKind::InvalidData.into());
        let head = bytes(8)?;
        if &head[..4] != b"LNRQ" || word(&head[4..]) > 4096 {
            return Err(bad());
        }
        let name = String::from_utf8(bytes(word(&head[4..]))?).map_err(|_| bad())?;
        let shape = bytes(8)?;
        let (rows, k) = (word(&shape), word(&shape[4..]));
        let x = values(bytes(
            rows.checked_mul(k)
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(bad)?,
        )?);
        let head = bytes(12)?;
        let n = word(&head[8..]);
        if &head[..4] != b"LNRS" || word(&head[4..]) != rows {
            return Err(bad());
        }
        let want = bytes(
            rows.checked_mul(n)
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(bad)?,
        )?;
        let mut y = vec![0.0f32; rows * n];
        pack.run(&name, rows, &x, &mut y)
            .map_err(|e| e.to_string())?;
        calls += 1;
        if y.iter().flat_map(|v| v.to_le_bytes()).ne(want) {
            different += 1;
            println!("call {calls}, {name}: result differs");
        }
    }
    println!("replayed {calls} calls, {different} differ");
    if calls == 0 || different > 0 {
        return Err("the replay does not match the record".into());
    }
    Ok(())
}
