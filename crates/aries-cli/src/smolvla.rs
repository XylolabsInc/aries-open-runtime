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
use aries_ext::{FILE_SUMS, FileSums, LinearsPack, MxqPackArchive, PackBackend, PackLlmOptions};
use aries_rt::safetensors::SafeTensorsReader;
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
    /// Write the actions to this file, one JSON line per request (default: stdout). An earlier file
    /// is removed at the start; the new one appears when all requests are done
    #[arg(long, conflicts_with = "replay")]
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
    file: Option<&'a mut BufWriter<File>>,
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

/// The requests of a run. After an error, `list` holds those that could be read.
struct Requests {
    list: Vec<Request>,
    error: Option<String>,
    /// Lines that could not be parsed: they may name files that are not in `list`.
    unread: Vec<String>,
}

impl Requests {
    fn read(args: &Args) -> Self {
        let mut requests = Self {
            list: Vec::new(),
            error: None,
            unread: Vec::new(),
        };
        let Some(path) = &args.requests else {
            if args.replay.is_none() {
                requests.list.push(Request {
                    id: None,
                    task: args.task.clone().unwrap_or_default(),
                    images: args.image.clone(),
                    state: args.state.clone(),
                    noise: args.noise.clone(),
                });
            }
            return requests;
        };
        let text = match std::fs::read(path) {
            Ok(raw) => String::from_utf8_lossy(&raw).into_owned(),
            Err(e) => {
                requests.error = Some(format!("reading {}: {e}", path.display()));
                return requests;
            }
        };
        for (i, line) in text
            .lines()
            .enumerate()
            .filter(|(_, l)| !l.trim().is_empty())
        {
            match serde_json::from_str(line) {
                Ok(request) => requests.list.push(request),
                Err(e) => {
                    let error = format!("{} line {}: {e}", path.display(), i + 1);
                    requests.error.get_or_insert(error);
                    requests.unread.push(line.to_owned());
                }
            }
        }
        if requests.list.is_empty() {
            let error = format!("{}: no requests", path.display());
            requests.error.get_or_insert(error);
        }
        requests
    }

    /// Whether a line that could not be parsed may name `path`.
    fn may_name(&self, path: &Path) -> bool {
        let name = path.file_name().map(|n| n.to_string_lossy());
        // JSON can write any character as \u and four digits.
        let named = |line: &String| {
            line.contains("\\u") || name.as_ref().is_none_or(|n| line.contains(&**n))
        };
        self.unread.iter().any(named)
    }
}

/// Every name of a file on the way through its links, the real one last.
fn hops(path: &Path) -> std::io::Result<Vec<PathBuf>> {
    let mut hops = Vec::new();
    let mut next = path.to_owned();
    // The system gives up after 40 links as well.
    while hops.len() < 40 {
        let path = std::path::absolute(&next)?;
        let (Some(dir), Some(name)) = (path.parent(), path.file_name()) else {
            hops.push(path);
            return Ok(hops);
        };
        let dir = dir.canonicalize()?;
        let path = dir.join(name);
        hops.push(path.clone());
        match path.read_link() {
            Ok(link) => next = dir.join(link),
            Err(_) => return Ok(hops),
        }
    }
    Err(std::io::Error::other("too many links"))
}

/// Where a result goes.
struct Target {
    path: PathBuf,
    /// Written under this name first. `None` for a stream or device, such as `/dev/stdout`: it is
    /// written to, never removed or replaced, whatever it leads to.
    temp: Option<PathBuf>,
}

impl Target {
    fn of(path: &Path) -> Result<Self, String> {
        let fail = |what: &dyn std::fmt::Display| format!("{}: {what}", path.display());
        let hops = hops(path).map_err(|e| fail(&e))?;
        let system = |p: &PathBuf| {
            ["/dev", "/proc", "/sys"].iter().any(|d| p.starts_with(d)) && !p.starts_with("/dev/shm")
        };
        if hops.iter().any(system) {
            return Ok(Self {
                path: path.to_owned(),
                temp: None,
            });
        }
        // A link stays; the file it leads to is replaced.
        let real = hops.into_iter().next_back().unwrap_or_default();
        match real.symlink_metadata() {
            Ok(m) if m.is_dir() => return Err(fail(&"is a folder")),
            Ok(m) if !m.is_file() => {
                return Ok(Self {
                    path: real,
                    temp: None,
                });
            }
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(fail(&e)),
            _ => {}
        }
        let mut temp = real.as_os_str().to_owned();
        // Two runs with the same result must not share it.
        temp.push(format!(".{}.partial", std::process::id()));
        Ok(Self {
            path: real,
            temp: Some(temp.into()),
        })
    }

    /// The names it needs for itself.
    fn names(&self) -> impl Iterator<Item = &PathBuf> {
        self.temp.iter().flat_map(|temp| [&self.path, temp])
    }

    /// Remove the results of an earlier run, unless a target would replace an input or another
    /// target.
    fn clear(targets: &[Self], inputs: &[&PathBuf], requests: &Requests) -> Result<(), String> {
        let inputs: Vec<PathBuf> = inputs
            .iter()
            .filter_map(|p| hops(p).ok())
            .flatten()
            .collect();
        for (i, target) in targets.iter().enumerate() {
            let others = || targets[..i].iter().flat_map(Self::names).chain(&inputs);
            if let Some(name) = target.names().find(|n| others().any(|o| o == *n)) {
                let what = "is used twice, a result needs a file of its own";
                return Err(format!("{}: {what}", name.display()));
            }
            if let Some(name) = target.names().find(|n| requests.may_name(n)) {
                let error = requests.error.as_deref().unwrap_or_default();
                let what = "may be named in that line and was left in place";
                return Err(format!("{error}; {} {what}", name.display()));
            }
        }
        for path in targets.iter().filter(|t| t.temp.is_some()).map(|t| &t.path) {
            match std::fs::remove_file(path) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                    return Err(format!("removing {}: {e}", path.display()));
                }
                _ => {}
            }
        }
        Ok(())
    }
}

/// A result file. It gets its name when the run succeeds, so that a file with that name is always
/// complete and from the last run.
struct Output {
    path: PathBuf,
    temp: Option<PathBuf>,
    file: BufWriter<File>,
}

impl Output {
    fn create(target: Target) -> Result<Self, String> {
        let Target { path, temp } = target;
        let mut options = File::options();
        match temp {
            Some(_) => options.write(true).create_new(true),
            // Not from the start: the output may be redirected to the end of a file.
            None => options.append(true),
        };
        let name = temp.as_deref().unwrap_or(&path);
        let file = options
            .open(name)
            .map_err(|e| format!("{}: {e}", name.display()))?;
        Ok(Self {
            path,
            temp,
            file: BufWriter::new(file),
        })
    }

    fn finish(mut self) -> Result<(), String> {
        let done = self.file.flush().and_then(|()| match &self.temp {
            Some(temp) => std::fs::rename(temp, &self.path),
            None => Ok(()),
        });
        done.map_err(|e| format!("writing {}: {e}", self.path.display()))?;
        self.temp = None;
        Ok(())
    }
}

impl Drop for Output {
    fn drop(&mut self) {
        if let Some(temp) = &self.temp {
            let _ = std::fs::remove_file(temp);
        }
    }
}

pub fn run(args: &Args) -> Result<(), String> {
    let text = |e: aries_ext::ExtRuntimeError| e.to_string();
    let requests = Requests::read(args);
    // First of all: whatever stops this run, no earlier result may pass for a new one.
    let target = |path: &Option<PathBuf>| path.as_deref().map(Target::of).transpose();
    let mut targets = Vec::from_iter(target(&args.record)?);
    targets.extend(target(&args.out)?);
    let sums = args.pack.with_file_name(FILE_SUMS);
    let mut inputs: Vec<&PathBuf> = vec![&args.pack, &sums];
    inputs.extend(args.host.iter().chain(&args.tokenizer).chain(&args.stats));
    inputs.extend(args.requests.iter().chain(&args.replay));
    for request in &requests.list {
        inputs.extend(request.images.iter().chain(&request.noise));
    }
    Target::clear(&targets, &inputs, &requests)?;
    if let Some(error) = requests.error {
        return Err(error);
    }
    let requests = requests.list;

    let sums = FileSums::beside(&args.pack).map_err(text)?;
    let checked = |path: &Path, bytes: &[u8]| match &sums {
        Some(sums) => sums.check(path, bytes),
        None => Ok(()),
    };
    // Checked and loaded from one mapping of the file.
    let open_pack = || {
        if sums.is_none() {
            eprintln!(
                "warning: no {FILE_SUMS} beside {}; damaged files may go unnoticed",
                args.pack.display()
            );
        }
        MxqPackArchive::open_checked(&args.pack, |bytes| checked(&args.pack, bytes))
            .map_err(|e| format!("{}: {e}", args.pack.display()))
    };
    let load = |pack: &MxqPackArchive| {
        let backend = if args.cpu_sim {
            PackBackend::CpuSim
        } else if args.mock {
            PackBackend::Mock
        } else {
            PackBackend::Device(args.device.clone())
        };
        let opts = PackLlmOptions {
            backend,
            timeout_ms: args.timeout_ms,
            ..PackLlmOptions::default()
        };
        LinearsPack::load_archive(pack, opts).map_err(text)
    };
    if let Some(path) = &args.replay {
        return replay(&mut load(&open_pack()?)?, path);
    }
    let (Some(host), Some(tokenizer), Some(stats)) = (&args.host, &args.tokenizer, &args.stats)
    else {
        return Err("smolvla needs --host, --tokenizer and --stats".into());
    };
    let read_file =
        |path: &Path| std::fs::read(path).map_err(|e| format!("reading {}: {e}", path.display()));
    let raw = read_file(tokenizer)?;
    checked(tokenizer, &raw).map_err(text)?;
    let tokenizer = SimpleTokenizer::from_hf_bytes(&raw)
        .map_err(|e| format!("{}: {e}", tokenizer.display()))?;
    let raw = read_file(stats)?;
    // The statistics belong to the robot, not to the model: they need not be listed.
    match &sums {
        Some(sums) if sums.lists(stats) => sums.check(stats, &raw).map_err(text)?,
        Some(_) => eprintln!(
            "note: {} is not in {FILE_SUMS} and was not checked; make sure it belongs to your robot",
            stats.display()
        ),
        None => {}
    }
    let stats = Stats::parse(&raw).map_err(|e| format!("{}: {e}", stats.display()))?;

    // Every request is read and checked before the weights are read and the card is opened.
    let read = |i: usize| -> Result<(String, Input), String> {
        let request = &requests[i];
        let id = request.id.clone().unwrap_or_else(|| i.to_string());
        let input = Input::read(request, &tokenizer, args.seed.wrapping_add(i as u64))
            .and_then(|input| {
                SmolVla::check(&input.observation(request), &stats, args.steps).map_err(text)?;
                Ok(input)
            })
            .map_err(|e| format!("request {id}: {e}"))?;
        Ok((id, input))
    };
    let mut last_token = 0;
    for i in 0..requests.len() {
        last_token = read(i)?.1.tokens.into_iter().fold(last_token, u32::max);
    }

    let of_host = |e: String| format!("{}: {e}", host.display());
    let tensors = SafeTensorsReader::open(host).map_err(|e| of_host(e.to_string()))?;
    if sums.is_some() {
        let bytes = tensors
            .mapped()
            .ok_or_else(|| of_host("cannot be mapped".into()))?;
        checked(host, bytes).map_err(text)?;
    }
    let archive = open_pack()?;
    let policy = SmolVla::new(tensors).map_err(|e| of_host(e.to_string()))?;
    if last_token as usize >= policy.vocab() {
        return Err(of_host(format!("no embedding for token {last_token}")));
    }
    LinearsPack::read_infos(&archive)
        .and_then(|infos| SmolVla::check_pack(&infos))
        .map_err(|e| format!("{}: {e}", args.pack.display()))?;
    // Before the device opens: a result that cannot be written must not cost a run.
    let mut outputs = targets.into_iter().map(Output::create);
    let mut record = args
        .record
        .as_ref()
        .and_then(|_| outputs.next())
        .transpose()?;
    let out = outputs.next().transpose()?;

    let mut pack = load(&archive)?;
    let mut linears = Recorder {
        pack: &mut pack,
        file: record.as_mut().map(|r| &mut r.file),
        calls: 0,
    };
    // Kept until every request is done: a run that fails gives no actions at all.
    let mut lines = String::new();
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
        lines.push_str(&format!("{line}\n"));
    }
    if let Some(record) = record {
        record.finish()?;
    }
    match out {
        Some(mut out) => {
            out.file
                .write_all(lines.as_bytes())
                .map_err(|e| format!("writing the actions: {e}"))?;
            out.finish()
        }
        None => std::io::stdout()
            .write_all(lines.as_bytes())
            .map_err(|e| format!("writing the actions: {e}")),
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_result_gets_its_name_at_the_end() {
        let dir = std::env::temp_dir().join(format!("aries_output_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("o");
        let temp = dir.join(format!("o.{}.partial", std::process::id()));
        let create = || Output::create(Target::of(&path).unwrap()).unwrap();
        let mut output = create();
        output.file.write_all(b"new").unwrap();
        assert!(!path.exists() && temp.exists());
        // It is never opened twice.
        assert!(Output::create(Target::of(&path).unwrap()).is_err());
        output.finish().unwrap();
        assert!(std::fs::read(&path).unwrap() == b"new" && !temp.exists());
        drop(create());
        assert!(!temp.exists(), "a failed run leaves nothing");
        #[cfg(unix)]
        {
            // The link stays and leads to the new result.
            let link = dir.join("link");
            std::os::unix::fs::symlink("o", &link).unwrap();
            let mut output = Output::create(Target::of(&link).unwrap()).unwrap();
            output.file.write_all(b"newer").unwrap();
            output.finish().unwrap();
            assert!(link.is_symlink() && std::fs::read(&path).unwrap() == b"newer");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
