// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! `aries-rt` CLI for Mobilint ARIES / MLA100 open runtime.

#![forbid(unsafe_code)]

use crate::profile::{ProfileArgs, ProfileSession, cmd_profile_report};
use aries_ext::{
    AriesSubgraphRunner, DynParamValues, DynParamWriter, Gemma4MmEncoder, HybridGraphExecutor,
    LinearsPack, MxqPackArchive, OnnxPackRunner, PackBackend, PackLlmOptions,
    extract_xylo_ext_from_file,
};
use aries_ioctl::{
    ARIES_DRAM_BASE_ADDR, ARIES_OPEN_OP_USE_CQ, ARIES_OPEN_OP_WAIT_DONE, CoreSelection, CqBatchOp,
    LockCoreMode, MockDevice,
};
use aries_mxq::{CoreMode, MXQ_MAGIC, MXQ_SENTINEL, MxqFile, MxqPackage, mxq_byte_sum};
use aries_rt::{AriesRuntime, GenerationParams, LlmRunner, VisionRunner};
use clap::{Parser, Subcommand};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "aries-rt",
    version = aries_ext::VERSION_WITH_COMMIT,
    about = "Community open-source Rust runtime CLI for Mobilint ARIES / MLA100"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Show device identity, FAST_ABI capabilities, and hardware telemetry
    Info {
        #[arg(long, default_value = "/dev/aries0")]
        device: PathBuf,
        #[arg(long)]
        mock: bool,
        #[arg(long)]
        json: bool,
    },
    /// Inspect an .mxq file or Hugging Face *-aries-rb bundle directory
    Inspect {
        path: PathBuf,
        #[arg(long)]
        verify_checksums: bool,
        #[arg(long)]
        json: bool,
    },
    /// Load and run an .mxq model (vision or generic tensor inference)
    Run {
        model: PathBuf,
        #[arg(long, default_value = "/dev/aries0")]
        device: PathBuf,
        #[arg(long)]
        mock: bool,
        #[arg(long)]
        mode: Option<String>,
        /// Optional input file (.npy f32/u8, raw .bin/.f32 float32, or binary P6 .ppm image)
        #[arg(long)]
        input: Option<PathBuf>,
        /// Optional input tensor files for multi-input models (comma-separated or repeatable)
        #[arg(long = "inputs", value_delimiter = ',')]
        inputs: Vec<PathBuf>,
        #[arg(long, default_value_t = 1)]
        iters: usize,
        #[command(flatten)]
        profile: ProfileArgs,
        #[arg(long)]
        json: bool,
    },
    /// Run autoregressive LLM decoding on a Hugging Face *-aries-rb bundle
    Llm(llm::LlmArgs),
    /// Benchmark latency and throughput across single/multi/global core modes
    Bench {
        model: Option<PathBuf>,
        #[arg(long, default_value = "/dev/aries0")]
        device: PathBuf,
        #[arg(long)]
        mock: bool,
        #[arg(long)]
        mode: Option<String>,
        #[arg(long, default_value_t = 50)]
        iters: usize,
        #[arg(long, default_value_t = 4)]
        workers: usize,
        #[command(flatten)]
        profile: ProfileArgs,
        #[arg(long)]
        json: bool,
    },
    /// Run full self-test suite across DDR, DMA, core scheduler, MXQ parser, vision, and LLM
    Selftest {
        #[arg(long, default_value = "/dev/aries0")]
        device: PathBuf,
        #[arg(long)]
        mock: bool,
    },
    /// Run Vision-Language Model (VLM) inference (auto-detects Qwen2-VL or dynamic Qwen3-VL 2B/4B/8B)
    Vlm {
        /// Path to Hugging Face VLM bundle directory (e.g. Qwen2-VL-2B-Instruct or Qwen3-VL-2B-Instruct)
        #[arg(long)]
        model: PathBuf,
        /// Input RGB image(s) (.ppm or uncompressed 24/32-bit .bmp); omit for synthetic 224x224 image
        #[arg(long)]
        image: Vec<PathBuf>,
        /// User question / prompt about the image(s)
        #[arg(long, default_value = "Describe this image concisely.")]
        prompt: String,
        /// Optional system prompt override
        #[arg(long)]
        system: Option<String>,
        #[arg(long, default_value = "/dev/aries0")]
        device: PathBuf,
        #[arg(long)]
        mock: bool,
        #[arg(long)]
        mode: Option<String>,
        #[arg(long, default_value_t = 32)]
        max_new: usize,
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        /// Keep decoding past end-of-sequence IDs until --max-new (fixed-length benchmarks)
        #[arg(long)]
        ignore_eos: bool,
        #[command(flatten)]
        profile: ProfileArgs,
        #[arg(long)]
        json: bool,
    },
    /// Run Audio-Language / ASR transcription (e.g. Qwen3-ASR-1.7B) on a WAV file
    Asr {
        /// Path to Hugging Face ASR bundle directory (e.g. Qwen3-ASR-1.7B)
        #[arg(long)]
        model: PathBuf,
        /// Input WAV audio file (PCM16 or F32); omit for a synthetic 1.0 s 440 Hz tone
        #[arg(long)]
        audio: Option<PathBuf>,
        /// Optional target language hint (e.g. Korean, English)
        #[arg(long)]
        language: Option<String>,
        #[arg(long, default_value = "/dev/aries0")]
        device: PathBuf,
        #[arg(long)]
        mock: bool,
        #[arg(long)]
        mode: Option<String>,
        #[arg(long, default_value_t = 64)]
        max_new: usize,
        #[command(flatten)]
        profile: ProfileArgs,
        #[arg(long)]
        json: bool,
    },
    /// Inspect @MMA xylo_ext metadata embedded inside an .mxq file
    ExtInspect {
        file: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Inspect and optionally verify a .mxqpack (MXQP v1) unified bundle
    BundleInspect {
        file: PathBuf,
        #[arg(long)]
        verify: bool,
        #[arg(long)]
        json: bool,
    },
    /// Load and execute a .mxqpack (MXQP v1) unified bundle on hardware or MockDevice
    BundleRun {
        file: PathBuf,
        #[arg(long, default_value = "/dev/aries0")]
        device: PathBuf,
        #[arg(long)]
        mock: bool,
        #[arg(long)]
        mode: Option<String>,
        #[arg(long, default_value_t = 5)]
        iters: usize,
        #[command(flatten)]
        profile: ProfileArgs,
        #[arg(long)]
        json: bool,
    },
    /// Check named .mxqpack projections against CpuSim, stopping at the first mismatch or
    /// error. Each run uses one batched dispatch by default.
    PackProbe {
        /// Path to the .mxqpack bundle
        pack: PathBuf,
        /// Comma-separated projection base names (e.g. layer_00_qkv_proj,layer_00_o_proj); not
        /// needed with --write-placement
        #[arg(long, required_unless_present = "write_placement", default_value = "")]
        names: String,
        /// Input rows per projection (selects the batched variant by default)
        #[arg(long, default_value_t = 128)]
        rows: usize,
        /// With --rows 1, run all decode waves of each projection (seq only).
        /// MockDevice computes from the staged input using CpuSim in this mode.
        #[arg(long, conflicts_with_all = ["dma_noise_bytes", "dma_noise_reps", "scratch_bank"])]
        m1_stages: bool,
        /// Sequential runs per projection and mode
        #[arg(long, default_value_t = 1)]
        repeats: usize,
        /// Bytes of each scratch-region DMA transfer issued while a dispatch runs (0 = none):
        /// host-to-device in split_dma, device-to-host in split_dma_read
        #[arg(long, default_value_t = 0)]
        dma_noise_bytes: usize,
        /// Scratch-region DMA transfers issued while each such dispatch runs
        #[arg(long, default_value_t = 0)]
        dma_noise_reps: usize,
        /// DDR bank of the scratch region (default: where the driver places it)
        #[arg(long)]
        scratch_bank: Option<usize>,
        /// Comma-separated modes per projection and repeat: seq, split, split_dma, split_dma_read
        #[arg(long, default_value = "seq")]
        modes: String,
        /// Directory of CPU reference outputs to read (or to write with --write-reference)
        #[arg(long)]
        reference_dir: Option<PathBuf>,
        /// Only compute CPU references into --reference-dir; no device is opened
        #[arg(long)]
        write_reference: bool,
        /// Write the raw device output of the first failed record (and the expected codes) here
        #[arg(long, value_name = "DIR")]
        dump_failed: Option<PathBuf>,
        /// pack-llm placement trace (JSON) to replay: same arena, allocator state and relocated
        /// streams as a pack-llm run; a projection whose digest differs is not dispatched
        #[arg(long)]
        placement: Option<PathBuf>,
        /// Only trace pack-llm's placement of the whole pack (default pack-llm options apart from
        /// --banks) on a MockDevice into this JSON file
        #[arg(long)]
        write_placement: Option<PathBuf>,
        /// Seed of the input rows
        #[arg(long, default_value_t = 20261219)]
        seed: u64,
        #[arg(long, default_value = "/dev/aries0")]
        device: PathBuf,
        /// Use MockDevice (batched runs check repeatability, m1 runs compare with CpuSim)
        #[arg(long)]
        mock: bool,
        #[arg(long, default_value_t = 4)]
        banks: usize,
        /// Dispatch timeout in milliseconds (5000 with --m1-stages, as in pack-llm)
        #[arg(
            long,
            default_value_t = 10_000,
            default_value_if("m1_stages", "true", "5000")
        )]
        timeout_ms: u32,
        #[arg(long)]
        json: bool,
    },
    /// Keep a chosen subset of the local cores busy with one projection, for a set time per step,
    /// to read the card's power per busy core. Prints one JSON line per step.
    PackCores {
        /// Path to a .mxqpack whose projection has one program per local core
        pack: PathBuf,
        /// Projection base name
        #[arg(long, default_value = "lm_head")]
        name: String,
        /// Steps, one per line: label|shard,shard,...|seconds (no shards = loaded idle)
        #[arg(long)]
        steps: PathBuf,
        #[arg(long, default_value = "/dev/aries0")]
        device: PathBuf,
        /// Use MockDevice, which computes from the staged input using CpuSim
        #[arg(long)]
        mock: bool,
        #[arg(long, default_value_t = 4)]
        banks: usize,
        #[arg(long, default_value_t = 5000)]
        timeout_ms: u32,
    },
    /// Run a compiled .mxqpack LLM (Gemma 4, Qwen2.5, Qwen3, Qwen3.5, Llama 3) on MLA100 silicon, --mock, or --cpu-sim
    PackLlm {
        /// Path to the .mxqpack bundle
        pack: PathBuf,
        /// Prompt text (encoded with embedded tokenizer.json)
        #[arg(
            long,
            default_value = "What is the capital of France? Answer in one word."
        )]
        prompt: String,
        /// Optional comma-separated raw prompt token IDs (overrides --prompt)
        #[arg(long)]
        prompt_ids: Option<String>,
        /// Write one vocabulary-ordered row of little-endian f32 logits per prompt token
        #[arg(long, value_name = "PATH", conflicts_with_all = ["prompts_file", "image", "audio"])]
        eval_logits_out: Option<PathBuf>,
        /// Optional JSON/text file of prompts for single-load batch evaluation
        #[arg(long)]
        prompts_file: Option<PathBuf>,
        /// Optional JSONL file for single-load logit-based MMLU evaluation (plain-completion Hendrycks A/B/C/D continuation argmax)
        #[arg(
            long,
            value_name = "PATH",
            conflicts_with_all = [
                "prompts_file",
                "eval_logits_out",
                "image",
                "audio",
                "chat",
                "chat_date",
                "thought_stub",
                "prompt_ids"
            ]
        )]
        mmlu_eval: Option<PathBuf>,
        /// Optional path to write full JSON MMLU evaluation results (summary + per-question items)
        #[arg(long, value_name = "PATH", requires = "mmlu_eval")]
        mmlu_out: Option<PathBuf>,
        /// Require --mmlu-eval JSONL to match the embedded pinned 1,000-question manifest (SHA-256 and ordered indices)
        #[arg(long, requires = "mmlu_eval")]
        mmlu_require_pinned: bool,
        /// Optional Gemma 4 vision/unified multimodal sidecar .mxqpack
        #[arg(long)]
        vision_pack: Option<PathBuf>,
        /// Optional input RGB image (.ppm or uncompressed 24/32-bit .bmp) for --vision-pack
        #[arg(long)]
        image: Option<PathBuf>,
        /// Optional Gemma 4 audio/unified multimodal sidecar .mxqpack
        #[arg(long)]
        audio_pack: Option<PathBuf>,
        /// Optional input 16 kHz mono PCM16 WAV file for --audio-pack
        #[arg(long)]
        audio: Option<PathBuf>,
        /// Optional vision soft-token budget override (e.g. 70, 140, 280)
        #[arg(long)]
        max_soft_tokens: Option<usize>,
        /// Wrap --prompt in the model family's chat template
        #[arg(long)]
        chat: bool,
        /// Pin the date used by --chat for Llama 3 Instruct (e.g. "26 Jul 2024") and Muse Glimmer (e.g. "2026-12-23")
        #[arg(long, value_name = "DATE")]
        chat_date: Option<String>,
        /// Override the model's default thought stub (true to suppress thinking where supported).
        /// Nemotron-H defaults to `false`, which leaves `<think>` open.
        #[arg(long)]
        thought_stub: Option<bool>,
        /// Maximum new tokens to generate
        #[arg(long, default_value_t = 32)]
        max_tokens: usize,
        /// Device node path
        #[arg(long, default_value = "/dev/aries0")]
        device: PathBuf,
        /// Run against MockDevice (validates DDR relocations & DMA without hardware)
        #[arg(long)]
        mock: bool,
        /// With --mock: simulated execution time of every NPU dispatch in microseconds
        #[arg(long, value_name = "US", requires = "mock", default_value_t = 0)]
        mock_npu_us: u32,
        /// Run standalone host CPU reference simulation of ARIES @WEG/@PRM (zero hardware)
        #[arg(long)]
        cpu_sim: bool,
        /// Batched prefill overlap: run one prompt chunk's host work while the NPU executes another chunk's projection. On by default (bit-identical logits); accepted for compatibility
        #[arg(long, conflicts_with = "no_prefill_overlap")]
        prefill_overlap: bool,
        /// Turn off the batched prefill overlap and prefill the chunks one after another
        #[arg(long)]
        no_prefill_overlap: bool,
        /// Add a per-phase breakdown of host time around NPU dispatches (dispatch count, quantization, DMA and IMEM uploads, dequantization) to the report; with --prompts-file --json, also the prefill overlap settings
        #[arg(long)]
        dispatch_stats: bool,
        /// Queue NPU dispatch timings for a new JSONL file. An existing path fails before device setup. Ignored with --cpu-sim.
        #[arg(long, value_name = "FILE.jsonl")]
        dispatch_trace: Option<PathBuf>,
        /// NPU phases the earlier prompt chunk runs ahead of the later one with the overlap on (selects which host work overlaps which projection; default 1 for Qwen/Llama packs, 0 for Gemma 4)
        #[arg(long, value_name = "PHASES", conflicts_with = "no_prefill_overlap")]
        prefill_overlap_lag: Option<usize>,
        /// Keep a bf16 copy of the host KV cache and read it when decoding generated tokens: half
        /// the KV memory traffic per token, at a small logit change for generated tokens. Prompt
        /// logits are unchanged. Adds half the f32 KV cache's host memory. Off by default
        #[arg(long)]
        kv_compact: bool,
        /// I/O slots for batched prefill: 2 asks for a second arena slot for projections that can be shown isolated; current Global8 packs start through an IMEM bootstrap handoff and keep one slot (logged)
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u8).range(1..=2))]
        prefill_slots: u8,
        /// Number of 4 GiB LPDDR4X banks to stripe across
        #[arg(long, default_value_t = 4)]
        banks: usize,
        /// Maximum KV sequence length
        #[arg(long, default_value_t = 2048)]
        max_seq_len: usize,
        /// Print JSON report
        #[arg(long)]
        json: bool,
        /// Verbose layer-by-layer loading logs
        #[arg(long)]
        verbose: bool,
    },
    /// Run the SmolVLA robot policy: camera frames, a task and joint positions in, 50 actions out
    Smolvla(smolvla::Args),
    /// Run a `compile-linears` bundle of independent projections for an external host loop
    PackLinears {
        /// Path to the `.mxqpack` bundle (`linears_manifest.json`)
        pack: PathBuf,
        /// Target ARIES device node
        #[arg(long, default_value = "/dev/aries0")]
        device: PathBuf,
        /// Run on MockDevice instead of hardware
        #[arg(long)]
        mock: bool,
        /// Run on exact host CPU simulator (matches device requantization)
        #[arg(long)]
        cpu_sim: bool,
        /// Number of 4 GiB LPDDR4X banks to stripe across
        #[arg(long, default_value_t = 4)]
        banks: usize,
        /// Per-dispatch timeout in milliseconds
        #[arg(long, default_value_t = 10_000)]
        timeout_ms: u32,
        /// Print the projections as JSON and exit
        #[arg(long)]
        list: bool,
        /// Answer framed requests on stdin/stdout until stdin ends (see `aries_ext::pack_linears`)
        #[arg(long)]
        serve: bool,
        /// Write every projection's CPU-simulator tables to this directory and exit (--cpu-sim)
        #[arg(long)]
        dump_tables: Option<PathBuf>,
        /// One-shot: projection name
        #[arg(long)]
        name: Option<String>,
        /// One-shot: raw little-endian f32 input rows `[rows, K]`
        #[arg(long)]
        input: Option<PathBuf>,
        /// One-shot: raw little-endian f32 output `[rows, N]`
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Run a compiled ONNX `.mxqpack` (`onnx_pack_v1`) multi-input graph on MLA100 silicon, --mock, or --cpu-sim
    PackOnnx {
        /// Path to the compiled ONNX `.mxqpack` bundle
        pack: PathBuf,
        /// Input tensor file(s) (.npy f32/u8, repeatable or comma-separated in model input order;
        /// stacked `(N, ...)` files run all N frames in one pass)
        #[arg(long = "inputs", value_delimiter = ',')]
        inputs: Vec<PathBuf>,
        /// Target ARIES device node
        #[arg(long, default_value = "/dev/aries0")]
        device: PathBuf,
        /// Run on MockDevice instead of hardware
        #[arg(long)]
        mock: bool,
        /// Run on exact host CPU simulator (matches device requantization)
        #[arg(long)]
        cpu_sim: bool,
        /// Number of 4 GiB LPDDR4X banks to stripe across
        #[arg(long, default_value_t = 4)]
        banks: usize,
        /// Per-dispatch timeout in milliseconds
        #[arg(long, default_value_t = 10_000)]
        timeout_ms: u32,
        /// Disable BAR4 mmap IMEM uploads
        #[arg(long)]
        no_mmap_imem: bool,
        /// Warmup passes before timing (uses frame 0)
        #[arg(long, default_value_t = 1)]
        warmup: usize,
        /// Timed iterations per frame (for single-frame benchmarks; set 1 for multi-frame eval)
        #[arg(long, default_value_t = 1)]
        iters: usize,
        /// Optional path to write output 0 as a float32 `.npy` array
        #[arg(long)]
        out_npy: Option<PathBuf>,
        /// Optional directory to write every output tensor as `<idx>_<name>.npy`
        #[arg(long)]
        out_dir: Option<PathBuf>,
        /// Print machine-readable JSON summary
        #[arg(long)]
        json: bool,
    },
    /// Analyze a Perfetto / Chrome Trace JSON file and report per-subgraph roofline & bottlenecks
    ProfileReport {
        /// Path to Chrome Trace JSON produced by --profile
        trace: PathBuf,
        /// Number of slowest subgraphs to display
        #[arg(long, default_value_t = 10)]
        top: usize,
        /// Emit machine-readable JSON summary to stdout
        #[arg(long)]
        json: bool,
        /// Optional path to write machine-readable JSON summary
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

fn open_runtime(device: &Path, mock: bool) -> Result<AriesRuntime, String> {
    if mock {
        Ok(AriesRuntime::open_mock())
    } else {
        AriesRuntime::open_device(device).map_err(|e| {
            format!(
                "failed to open {}: {e} (pass --mock to run without hardware)",
                device.display()
            )
        })
    }
}

fn parse_mode_opt(mode: &Option<String>) -> Result<Option<CoreMode>, String> {
    match mode {
        None => Ok(None),
        Some(s) => CoreMode::from_str_name(s).map(Some).ok_or_else(|| {
            format!("invalid core mode '{s}' (expected single|multi|global4|global8)")
        }),
    }
}

fn open_monitor(device: &Path, mock: bool) -> Result<AriesRuntime, String> {
    if mock {
        Ok(AriesRuntime::open_mock())
    } else {
        AriesRuntime::open_monitor(device).map_err(|e| {
            format!(
                "failed to open {} (monitor): {e} (pass --mock to run without hardware)",
                device.display()
            )
        })
    }
}

fn load_input_tensor(
    input_path: &Path,
    expected_elems: usize,
    runner: Option<&VisionRunner>,
) -> Result<Vec<f32>, String> {
    let bytes = std::fs::read(input_path)
        .map_err(|e| format!("failed to read input {}: {e}", input_path.display()))?;
    let ext = input_path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    if ext == "ppm" {
        let vr = runner.ok_or_else(|| "PPM input requires a 3-channel vision model".to_owned())?;
        // Parse binary P6 PPM header: P6 <w> <h> <maxval>\n<rgb bytes>
        let mut idx = 0usize;
        let mut tokens: Vec<String> = Vec::new();
        while tokens.len() < 4 && idx < bytes.len() {
            while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
                idx += 1;
            }
            if idx < bytes.len() && bytes[idx] == b'#' {
                while idx < bytes.len() && bytes[idx] != b'\n' {
                    idx += 1;
                }
                continue;
            }
            let start = idx;
            while idx < bytes.len() && !bytes[idx].is_ascii_whitespace() {
                idx += 1;
            }
            if start < idx {
                tokens.push(String::from_utf8_lossy(&bytes[start..idx]).into_owned());
            }
        }
        if tokens.len() != 4 || tokens[0] != "P6" {
            return Err("unsupported PPM header (expected binary P6)".into());
        }
        let w: usize = tokens[1]
            .parse()
            .map_err(|_| "invalid PPM width".to_owned())?;
        let h: usize = tokens[2]
            .parse()
            .map_err(|_| "invalid PPM height".to_owned())?;
        if idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
            idx += 1;
        }
        return vr
            .preprocess_rgb_u8(&bytes[idx..], w, h)
            .map_err(|e| e.to_string());
    }

    if ext == "npy" {
        if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
            return Err("invalid .npy magic".into());
        }
        let major = bytes[6];
        let (hdr_len, hdr_off) = if major == 1 {
            (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize)
        } else {
            if bytes.len() < 12 {
                return Err("truncated .npy v2 header".into());
            }
            (
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
                12usize,
            )
        };
        let data_off = hdr_off + hdr_len;
        if data_off > bytes.len() {
            return Err("truncated .npy payload".into());
        }
        let hdr = std::str::from_utf8(&bytes[hdr_off..data_off])
            .map_err(|_| "non-UTF8 .npy header".to_owned())?;
        let payload = &bytes[data_off..];
        if hdr.contains("'<f4'") || hdr.contains("\"<f4\"") || hdr.contains("'f4'") {
            if payload.len() < expected_elems * 4 {
                return Err(format!(
                    ".npy f32 payload too small: got {} bytes, need {}",
                    payload.len(),
                    expected_elems * 4
                ));
            }
            let mut out = Vec::with_capacity(expected_elems);
            for c in payload[..expected_elems * 4].as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(*c));
            }
            return Ok(out);
        }
        if hdr.contains("'|u1'") || hdr.contains("\"|u1\"") || hdr.contains("'u1'") {
            if payload.len() < expected_elems {
                return Err(format!(
                    ".npy u8 payload too small: got {} bytes, need {}",
                    payload.len(),
                    expected_elems
                ));
            }
            return Ok(payload[..expected_elems]
                .iter()
                .map(|&b| f32::from(b))
                .collect());
        }
        return Err(format!(
            "unsupported .npy dtype in header (expected float32 '<f4' or uint8 '|u1'): {hdr}"
        ));
    }

    // Raw little-endian float32 binary (.bin / .f32)
    if bytes.len() < expected_elems * 4 {
        return Err(format!(
            "raw f32 input too small: got {} bytes, need {}",
            bytes.len(),
            expected_elems * 4
        ));
    }
    let mut out = Vec::with_capacity(expected_elems);
    for c in bytes[..expected_elems * 4].as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(*c));
    }
    Ok(out)
}

fn cmd_info(device: &Path, mock: bool, json: bool) -> Result<(), String> {
    let rt = open_monitor(device, mock)?;
    let tel = rt.telemetry().map_err(|e| e.to_string())?;

    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&tel).map_err(|e| e.to_string())?
        );
        return Ok(());
    }

    println!("Backend:       {}", tel.backend);
    println!(
        "PCI ID:        {:04x}:{:04x} (Gen{} x{}, {} GiB DDR)",
        tel.driver.vendor_id,
        tel.driver.device_id,
        tel.driver.pcie_gen,
        tel.driver.pcie_lanes,
        tel.driver.dram_gb
    );
    println!("Driver:        {}", tel.driver.driver_version);
    if let Some(fi) = tel.fast_abi {
        println!(
            "FAST_ABI:      v{} (features=0x{:x}, poll_dma<={}B, max_dma={}MiB, msi={}, banks={}, free={:.2} GiB)",
            fi.abi_version,
            fi.feature_flags,
            fi.poll_dma_threshold,
            fi.max_dma_bytes / (1024 * 1024),
            fi.msi_vectors,
            fi.ddr_banks,
            fi.ddr_free_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }
    println!(
        "Telemetry:     {} C (misc {} C) | {:.2} W ({:.2} V, {:.2} A) | NPU {} MHz / NoC {} MHz | Fan {}%",
        tel.temp_c,
        tel.temp_misc_c,
        tel.power_w,
        tel.voltage_v,
        tel.current_a,
        tel.npu_clock_mhz,
        tel.noc_clock_mhz,
        tel.fan_duty_percent
    );
    Ok(())
}

fn cmd_inspect(path: &Path, verify_checksums: bool, json: bool) -> Result<(), String> {
    let (mxq_path, bundle_info) = if path.is_dir() {
        let pkg = MxqPackage::open(path).map_err(|e| e.to_string())?;
        let sha_count = if verify_checksums {
            Some(pkg.verify_manifest_sha256().map_err(|e| e.to_string())?)
        } else {
            None
        };
        (pkg.mxq_path.clone(), Some((pkg, sha_count)))
    } else {
        (path.to_path_buf(), None)
    };

    let file = MxqFile::open(&mxq_path).map_err(|e| e.to_string())?;
    let archive = file.parse().map_err(|e| e.to_string())?;
    let summary = archive.summary();
    let checksums_verified = if verify_checksums {
        Some(archive.verify_checksums().map_err(|e| e.to_string())?)
    } else {
        None
    };

    if json {
        let out = serde_json::json!({
            "path": mxq_path,
            "summary": summary,
            "checksums_verified": checksums_verified,
            "bundle_manifest_files_verified": bundle_info.as_ref().and_then(|(_, c)| *c),
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?
        );
        return Ok(());
    }

    println!(
        "File:          {} ({:.2} MiB)",
        mxq_path.display(),
        summary.file_size as f64 / (1024.0 * 1024.0)
    );
    println!(
        "Format:        MXQv{} | Target: {} | Compiler: {} | Source: {}",
        summary.format_version,
        summary.target_arch,
        summary.compiler_version,
        summary.source_framework
    );
    let modes: Vec<String> = summary
        .supported_modes
        .iter()
        .map(ToString::to_string)
        .collect();
    println!("Core modes:    {}", modes.join(", "));
    for (i, t) in summary.inputs.iter().enumerate() {
        println!(
            "Input[{i}]:      {} shape={:?} padded={:?} dynamic={} scales={}",
            t.name, t.shape, t.padded_shape, t.dynamic, t.scale_count
        );
    }
    for (i, t) in summary.outputs.iter().enumerate() {
        println!(
            "Output[{i}]:     {} shape={:?} padded={:?} scales={}",
            t.name, t.shape, t.padded_shape, t.scale_count
        );
    }
    println!(
        "Blobs:         @BIN={} ({:.2} MiB) | @INB={} ({:.2} MiB) | @RLC={}",
        summary.static_blob_count,
        summary.static_blob_bytes as f64 / (1024.0 * 1024.0),
        summary.instruction_blob_count,
        summary.instruction_blob_bytes as f64 / (1024.0 * 1024.0),
        summary.reloc_group_count
    );
    if summary.kv_cache_count > 0 {
        println!(
            "KV Cache:      {} buffers ({:.2} MiB) | @IVG variants: {}",
            summary.kv_cache_count,
            summary.kv_cache_total_bytes as f64 / (1024.0 * 1024.0),
            summary.variants.join(", ")
        );
    }
    println!(
        "NPU DDR span:  {:.2} MiB",
        summary.ddr_required_bytes as f64 / (1024.0 * 1024.0)
    );
    if let Some(n) = checksums_verified {
        println!("Checksums:     PASS ({n} sections verified)");
    }
    if let Some((pkg, sha_n)) = bundle_info {
        if let Some(m) = pkg.manifest {
            println!(
                "HF Bundle:     model={} scheme={}",
                m.model.unwrap_or_default(),
                m.compile_scheme.unwrap_or_default()
            );
        }
        if let Some(n) = sha_n {
            println!("SHA-256:       PASS ({n} bundle artifacts verified)");
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_run(
    model_path: &Path,
    device: &Path,
    mock: bool,
    mode: &Option<String>,
    input_path: Option<&Path>,
    input_paths: &[PathBuf],
    iters: usize,
    profile: &ProfileArgs,
    json: bool,
) -> Result<(), String> {
    let mut rt = open_runtime(device, mock)?;
    let prof_session = ProfileSession::start(profile, &mut rt);
    let core_mode = parse_mode_opt(mode)?;
    let loaded = rt
        .load_mxq(model_path, core_mode)
        .map_err(|e| e.to_string())?;
    let in_descs = loaded.input_descs();
    let in_desc = in_descs
        .first()
        .ok_or_else(|| "model has no input descriptors".to_owned())?;
    let mut all_paths: Vec<&Path> = input_paths.iter().map(PathBuf::as_path).collect();
    if all_paths.is_empty()
        && let Some(p) = input_path
    {
        all_paths.push(p);
    }
    if !all_paths.is_empty() && all_paths.len() != in_descs.len() {
        return Err(format!(
            "model expects {} input(s), got {}",
            in_descs.len(),
            all_paths.len()
        ));
    }
    let is_vision =
        in_descs.len() == 1 && in_desc.orig_shape[2] == 3 && in_desc.orig_shape[0] >= 16;
    let runner = is_vision.then(|| VisionRunner::new(loaded.clone()));
    let mut inputs: Vec<Vec<f32>> = Vec::with_capacity(in_descs.len());
    for (idx, desc) in in_descs.iter().enumerate() {
        let data = if let Some(&p) = all_paths.get(idx) {
            load_input_tensor(
                p,
                desc.logical_elements(),
                if idx == 0 { runner.as_ref() } else { None },
            )?
        } else {
            vec![0.25f32; desc.logical_elements()]
        };
        inputs.push(data);
    }

    let mut total_us = 0u64;
    let mut last_out_len = 0usize;
    let mut top5 = Vec::new();

    for _ in 0..iters.max(1) {
        if let Some(ref vr) = runner {
            let r = vr
                .classify_tensor(&inputs[0], 5)
                .map_err(|e| e.to_string())?;
            total_us += r.elapsed_us;
            last_out_len = r.num_classes;
            top5 = r.top_k;
        } else if inputs.len() > 1 {
            let refs: Vec<&[f32]> = inputs.iter().map(Vec::as_slice).collect();
            let r = loaded
                .infer_multi_f32_with_regs(&refs, None, None, &[], None)
                .map_err(|e| e.to_string())?;
            if let Some(ref session) = prof_session {
                session.record_frames(1);
            }
            total_us += r.elapsed_us;
            last_out_len = r.outputs.first().map(Vec::len).unwrap_or(0);
        } else {
            let r = loaded
                .infer_f32(&inputs[0], None, None)
                .map_err(|e| e.to_string())?;
            if let Some(ref session) = prof_session {
                session.record_frames(1);
            }
            total_us += r.elapsed_us;
            last_out_len = r.outputs.first().map(Vec::len).unwrap_or(0);
        }
    }

    let avg_us = total_us as f64 / (iters.max(1) as f64);
    if json {
        let out = serde_json::json!({
            "model": model_path,
            "mode": loaded.mode().to_string(),
            "iters": iters.max(1),
            "avg_us": avg_us,
            "output_elements": last_out_len,
            "memory": loaded.memory_stats(),
            "top5": top5,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "Ran {} in {} mode ({} iters): avg {:.1} us | DDR {:.2} MiB | output={} elems",
            model_path.display(),
            loaded.mode(),
            iters.max(1),
            avg_us,
            loaded.memory_stats().ddr_span_bytes as f64 / (1024.0 * 1024.0),
            last_out_len
        );
        if !top5.is_empty() {
            println!(
                "Top-1 class:   id={} prob={:.4}",
                top5[0].class_id, top5[0].probability
            );
        }
    }
    if let Some(session) = prof_session {
        session.finish(json)?;
    }
    Ok(())
}

mod llm;
mod profile;
mod smolvla;

#[allow(clippy::too_many_arguments)]
fn cmd_bench(
    model_path: Option<&Path>,
    device: &Path,
    mock: bool,
    mode: &Option<String>,
    iters: usize,
    workers: usize,
    profile: &ProfileArgs,
    json: bool,
) -> Result<(), String> {
    let mut rt = open_runtime(device, mock)?;
    let prof_session = ProfileSession::start(profile, &mut rt);
    let core_mode = parse_mode_opt(mode)?;

    if let Some(path) = model_path {
        let loaded = rt.load_mxq(path, core_mode).map_err(|e| e.to_string())?;
        let in_len = loaded
            .input_descs()
            .first()
            .map(|d| d.logical_elements())
            .unwrap_or(1024);
        let single_output_len = if loaded.output_descs().len() == 1 {
            Some(loaded.output_descs()[0].logical_elements())
        } else {
            None
        };
        let input: std::sync::Arc<[f32]> = std::sync::Arc::from(vec![0.1f32; in_len]);
        let worker_count = workers.clamp(1, 16);
        let next_iter = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let sum_us_acc = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let first_err: std::sync::Arc<std::sync::Mutex<Option<String>>> =
            std::sync::Arc::new(std::sync::Mutex::new(None));
        let warmup_barrier = std::sync::Arc::new(std::sync::Barrier::new(worker_count + 1));
        let start_barrier = std::sync::Arc::new(std::sync::Barrier::new(worker_count + 1));
        let end_barrier = std::sync::Arc::new(std::sync::Barrier::new(worker_count + 1));
        let warmup_per_worker = if mock { 1usize } else { 2usize };

        let use_pipelined = single_output_len.is_some()
            && loaded.supports_pipelined()
            && worker_count.saturating_mul(2) <= loaded.memory_stats().ping_pong_arenas
            && std::env::var_os("ARIES_NO_PIPELINE_BENCH").is_none();
        let mut handles = Vec::with_capacity(worker_count);
        for wi in 0..worker_count {
            let model = loaded.clone();
            let inp = input.clone();
            let next = next_iter.clone();
            let acc = sum_us_acc.clone();
            let err_slot = first_err.clone();
            let wb = warmup_barrier.clone();
            let sb = start_barrier.clone();
            let eb = end_barrier.clone();
            let h = std::thread::Builder::new()
                .name(format!("aries-bench-{wi}"))
                .spawn(move || {
                    let mut out_buf = single_output_len.map(|n| vec![0.0f32; n]);
                    for _ in 0..warmup_per_worker {
                        let wres = if let Some(ref mut buf) = out_buf {
                            model.infer_f32_into(&inp, buf).map(|_| ())
                        } else {
                            model.infer_f32(&inp, None, None).map(|_| ())
                        };
                        if let Err(e) = wres {
                            let mut g = err_slot.lock().expect("err lock");
                            if g.is_none() {
                                *g = Some(e.to_string());
                            }
                            break;
                        }
                    }
                    wb.wait();
                    sb.wait();
                    let mut local_us = 0u64;
                    if use_pipelined && let Some(ref mut buf) = out_buf {
                        // Depth-2 per-worker pipelining: submit frame k while frame k-1 runs on
                        // the NPU so all execution units (including 8 single cores) stay fed with
                        // zero DMA bubble.
                        let mut prev: Option<(aries_rt::PendingInfer, Instant)> = None;
                        loop {
                            let cur = if next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                                < iters
                            {
                                let jt = Instant::now();
                                match model.submit_f32_pipelined(&inp) {
                                    Ok(p) => Some((p, jt)),
                                    Err(e) => {
                                        let mut g = err_slot.lock().expect("err lock");
                                        if g.is_none() {
                                            *g = Some(e.to_string());
                                        }
                                        break;
                                    }
                                }
                            } else {
                                None
                            };
                            if let Some((pending, jt)) = prev.take() {
                                if let Err(e) = pending.wait_into(buf) {
                                    let mut g = err_slot.lock().expect("err lock");
                                    if g.is_none() {
                                        *g = Some(e.to_string());
                                    }
                                    break;
                                }
                                local_us += jt.elapsed().as_micros() as u64;
                            }
                            if cur.is_none() {
                                break;
                            }
                            prev = cur;
                        }
                        if let Some((pending, jt)) = prev {
                            if let Err(e) = pending.wait_into(buf) {
                                let mut g = err_slot.lock().expect("err lock");
                                if g.is_none() {
                                    *g = Some(e.to_string());
                                }
                            } else {
                                local_us += jt.elapsed().as_micros() as u64;
                            }
                        }
                    } else {
                        loop {
                            if next.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= iters {
                                break;
                            }
                            let jt = Instant::now();
                            let res = if let Some(ref mut buf) = out_buf {
                                model.infer_f32_into(&inp, buf).map(|_| ())
                            } else {
                                model.infer_f32(&inp, None, None).map(|_| ())
                            };
                            local_us += jt.elapsed().as_micros() as u64;
                            if let Err(e) = res {
                                let mut g = err_slot.lock().expect("err lock");
                                if g.is_none() {
                                    *g = Some(e.to_string());
                                }
                                break;
                            }
                        }
                    }
                    acc.fetch_add(local_us, std::sync::atomic::Ordering::Relaxed);
                    eb.wait();
                })
                .map_err(|e| e.to_string())?;
            handles.push(h);
        }

        warmup_barrier.wait();
        loaded.reset_stage_profile();
        if let Some(ref session) = prof_session {
            session.reset_after_warmup();
        }
        start_barrier.wait();
        let t0 = Instant::now();
        end_barrier.wait();
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if let Some(ref session) = prof_session {
            session.record_frames(iters as u64);
        }
        if aries_rt::stage_profiling_enabled() {
            let p = loaded.stage_profile_snapshot();
            eprintln!(
                "STAGE_PROFILE mode={} pp={} serial={} quant={:.1}us dma_w={:.1}us imem={:.1}us rmi={:.1}us npu={:.1}us (a0={:.1}us a1={:.1}us) dma_r={:.1}us deq={:.1}us bar4_imem={}/{} zb={}",
                loaded.mode(),
                p.pp_calls,
                p.serial_calls,
                p.quant_us,
                p.dma_w_us,
                p.imem_us,
                p.rmi_us,
                p.npu_us,
                p.arena0_npu_us,
                p.arena1_npu_us,
                p.dma_r_us,
                p.dequant_us,
                p.bar4_imem_hits,
                p.bar4_imem_fallbacks,
                p.zero_bubble_launches,
            );
        }
        for h in handles {
            let _ = h.join();
        }
        if let Some(e) = first_err.lock().expect("err lock").take() {
            return Err(e);
        }
        let sum_us = sum_us_acc.load(std::sync::atomic::Ordering::Relaxed);
        let ips = (iters as f64) / (wall_ms / 1000.0);
        let replicas = loaded.memory_stats().replica_count;
        let ping_pong = loaded.memory_stats().ping_pong_arenas;
        if json {
            let out = serde_json::json!({
                "model": path,
                "mode": loaded.mode().to_string(),
                "replicas": replicas,
                "ping_pong_arenas": ping_pong,
                "iters": iters,
                "workers": worker_count,
                "wall_ms": wall_ms,
                "inferences_per_sec": ips,
                "mean_job_us": sum_us as f64 / (iters.max(1) as f64),
            });
            println!(
                "{}",
                serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?
            );
        } else {
            println!(
                "Bench {} (mode={}, replicas={}, ping_pong={}, workers={}, iters={}): {:.2} ms wall | {:.1} inf/s | {:.1} us/job",
                path.display(),
                loaded.mode(),
                replicas,
                ping_pong,
                worker_count,
                iters,
                wall_ms,
                ips,
                sum_us as f64 / (iters.max(1) as f64)
            );
        }
        if let Some(session) = prof_session {
            session.finish(json)?;
        }
        return Ok(());
    }

    // Raw device DMA + batched CQ microbenchmark
    let dev = rt.device();
    let ddr_addr = dev.alloc_ddr(65_536, 16, None).map_err(|e| e.to_string())?;
    let payload = vec![0x5Au8; 16_384];
    let mut readback = vec![0u8; 16_384];
    let t0 = Instant::now();
    for _ in 0..iters {
        dev.dma_write_fast(ddr_addr, &payload, 20_000)
            .map_err(|e| e.to_string())?;
        dev.dma_read_fast(ddr_addr, &mut readback, 20_000)
            .map_err(|e| e.to_string())?;
    }
    let dma_ms = t0.elapsed().as_secs_f64() * 1000.0;
    dev.free_ddr(ddr_addr).map_err(|e| e.to_string())?;

    let grant = dev
        .lock_cores(CoreSelection::cluster(0), LockCoreMode::Cluster)
        .map_err(|e| e.to_string())?;
    let op = CqBatchOp {
        core_mask: CoreSelection::single_core(0).to_bitmask(),
        cq_value: 0,
        flags: ARIES_OPEN_OP_USE_CQ | ARIES_OPEN_OP_WAIT_DONE,
        timeout_ms: 5000,
    };
    let ops = [op; 8];
    let t1 = Instant::now();
    for _ in 0..iters {
        dev.submit_batch(&ops).map_err(|e| e.to_string())?;
    }
    let cq_ms = t1.elapsed().as_secs_f64() * 1000.0;
    dev.unlock_cores(grant.selection)
        .map_err(|e| e.to_string())?;

    if json {
        let out = serde_json::json!({
            "backend": dev.backend_name(),
            "iters": iters,
            "dma_16k_roundtrip_ms": dma_ms,
            "cq_batch8_ms": cq_ms,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "Microbench ({}, iters={}): 16KiB polled DMA RT={:.2} ms | 8-op CQ batch={:.2} ms",
            dev.backend_name(),
            iters,
            dma_ms,
            cq_ms
        );
    }
    if let Some(session) = prof_session {
        session.finish(json)?;
    }
    Ok(())
}

fn write_selftest_v8_bundle(dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;

    // Minimal MXQv8 decoder with @GCX, @CAD, @INB, @IVG
    let mut out = Vec::new();
    out.extend_from_slice(&MXQ_MAGIC);
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&8u16.to_le_bytes());
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.push(5);
    out.push(1);
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0xABCD1234u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());

    let mp = vec![0x81, 0xa4, b'i', b'n', b'f', b'o', 0x80];
    out.extend_from_slice(b"@MMA");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&0x1fe0u32.to_le_bytes());
    out.extend_from_slice(&(mp.len() as u32).to_le_bytes());
    out.extend_from_slice(&mp);
    out.extend_from_slice(&mxq_byte_sum(&mp).to_le_bytes());
    out.extend_from_slice(&MXQ_SENTINEL);
    out.extend_from_slice(&MXQ_SENTINEL);

    out.extend_from_slice(b"@GCX");
    out.extend_from_slice(&[0u8; 20]);
    out.extend_from_slice(&MXQ_SENTINEL);

    out.extend_from_slice(b"@BDY");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(b"@MTA");
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&MXQ_SENTINEL);

    out.extend_from_slice(b"@CRE");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(-2i16).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0x04u32.to_le_bytes()); // Global8
    out.extend_from_slice(&MXQ_SENTINEL);
    out.extend_from_slice(&MXQ_SENTINEL);

    // @IPT: [1, 1, 64] dynamic seq axis
    out.extend_from_slice(b"@IPT");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&6u32.to_le_bytes());
    out.extend_from_slice(b"embeds");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(-2i16).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0x04u32.to_le_bytes());
    out.extend_from_slice(&0x3fu32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&ARIES_DRAM_BASE_ADDR.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&0x89u32.to_le_bytes()); // per-channel, dynamic, no sg_map
    out.extend_from_slice(&7u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    for d in [1u32, 1, 64, 1, 1, 64, 1, 1, 64] {
        out.extend_from_slice(&d.to_le_bytes());
    }
    for d in [-1i32, 0, -1] {
        out.extend_from_slice(&d.to_le_bytes());
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    let in_scale_start = out.len();
    for _ in 0..64 {
        out.extend_from_slice(&0.01f32.to_le_bytes());
    }
    let in_scale_ck = aries_mxq::mxq_byte_sum(&out[in_scale_start..]);
    out.extend_from_slice(&in_scale_ck.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&MXQ_SENTINEL);
    out.extend_from_slice(&MXQ_SENTINEL);

    // @OPT: [1, 1, 128] vocab logits
    out.extend_from_slice(b"@OPT");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&6u32.to_le_bytes());
    out.extend_from_slice(b"logits");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(-2i16).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0x04u32.to_le_bytes());
    out.extend_from_slice(&0x3fu32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(ARIES_DRAM_BASE_ADDR + 0x4000).to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // per-tensor, no sg_map
    out.extend_from_slice(&7u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    for d in [1u32, 1, 128, 1, 1, 128, 1, 1, 128] {
        out.extend_from_slice(&d.to_le_bytes());
    }
    for d in [-1i32, -1, -1] {
        out.extend_from_slice(&d.to_le_bytes());
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    let out_scale_bytes = 0.25f32.to_le_bytes();
    out.extend_from_slice(&out_scale_bytes);
    out.extend_from_slice(&aries_mxq::mxq_byte_sum(&out_scale_bytes).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&MXQ_SENTINEL);
    out.extend_from_slice(&MXQ_SENTINEL);

    out.extend_from_slice(b"@SQL");
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&MXQ_SENTINEL);

    out.extend_from_slice(b"@BIN");
    out.extend_from_slice(&1u32.to_le_bytes());
    let w = vec![3u8; 256];
    out.extend_from_slice(&0xFF4Cu32.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(-2i16).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0x04u32.to_le_bytes());
    out.extend_from_slice(&0x3fu32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(ARIES_DRAM_BASE_ADDR + 0x8000).to_le_bytes());
    out.extend_from_slice(&(w.len() as u64).to_le_bytes());
    out.extend_from_slice(&w);
    out.extend_from_slice(&mxq_byte_sum(&w).to_le_bytes());
    out.extend_from_slice(&MXQ_SENTINEL);
    out.extend_from_slice(&MXQ_SENTINEL);

    out.extend_from_slice(b"@RMI");
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&MXQ_SENTINEL);

    // @CAD: 2 KV buffers (1 layer K + V)
    out.extend_from_slice(b"@CAD");
    out.extend_from_slice(&2u32.to_le_bytes());
    for (idx, name) in [(0u64, "layer0_k"), (1u64, "layer0_v")] {
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(name.len() as u32).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&0x10000u64.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&(-2i16).to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0x04u32.to_le_bytes());
        out.extend_from_slice(&0x3fu32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(ARIES_DRAM_BASE_ADDR + 0x10000 + idx * 0x10000).to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
    }
    out.extend_from_slice(&MXQ_SENTINEL);

    // Dummy DDR programs and distinguishable IMEM markers for both variants (MockDevice fixture).
    out.extend_from_slice(b"@INB");
    out.extend_from_slice(&6u32.to_le_bytes());
    for id in 0..=1u32 {
        for (kind, cluster, addr) in [
            (
                0xff40u32,
                1u16,
                ARIES_DRAM_BASE_ADDR + 0x40000 + u64::from(id) * 128,
            ),
            (0xff14, 1, 0x1_0880_0000),
            (0xff14, 2, 0x1_1880_0000),
        ] {
            let instr = [0x68 + id as u8; 128];
            out.extend_from_slice(&kind.to_le_bytes());
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&(-2i16).to_le_bytes());
            out.extend_from_slice(&cluster.to_le_bytes());
            out.extend_from_slice(&0x04u32.to_le_bytes());
            out.extend_from_slice(&0x3fu32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&addr.to_le_bytes());
            out.extend_from_slice(&(instr.len() as u64).to_le_bytes());
            out.extend_from_slice(&instr);
            out.extend_from_slice(&mxq_byte_sum(&instr).to_le_bytes());
            out.extend_from_slice(&MXQ_SENTINEL);
            out.extend_from_slice(&0u64.to_le_bytes()); // zero regions and patches
            out.extend_from_slice(&id.to_le_bytes());
        }
    }
    out.extend_from_slice(&MXQ_SENTINEL);

    // @IVG: Global8 with decode (seq==1) + dynamic prefill_cache_le_1024 (cache<=1024)
    out.extend_from_slice(b"@IVG");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&0x84u32.to_le_bytes()); // Global8
    out.extend_from_slice(&2u32.to_le_bytes()); // 2 variants
    for (vname, vidx, cond_type, axis, bound) in [
        ("decode", 0u32, 3u32, 0x2001u32, 1u64),
        ("prefill_cache_le_1024", 1u32, 8u32, 2u32, 1024u64),
    ] {
        out.extend_from_slice(&(vname.len() as u32).to_le_bytes());
        out.extend_from_slice(vname.as_bytes());
        out.extend_from_slice(&vidx.to_le_bytes());
        for _ in 0..4 {
            out.extend_from_slice(&0u32.to_le_bytes());
        }
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&cond_type.to_le_bytes());
        out.extend_from_slice(&axis.to_le_bytes());
        out.extend_from_slice(&5u32.to_le_bytes());
        out.extend_from_slice(&bound.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);
    }
    out.extend_from_slice(&MXQ_SENTINEL);
    out.extend_from_slice(&MXQ_SENTINEL);
    out.extend_from_slice(&MXQ_SENTINEL);

    let checksum = mxq_byte_sum(&out[..20]).wrapping_add(mxq_byte_sum(&out[24..]));
    out[20..24].copy_from_slice(&checksum.to_le_bytes());
    std::fs::write(dir.join("decoder.mxq"), out).map_err(|e| e.to_string())?;

    // Minimal ByteLevel vocabulary with explicit space marker.
    let mut vocab = serde_json::Map::new();
    for b in 33u8..=126 {
        vocab.insert(char::from(b).to_string(), serde_json::json!(b));
    }
    vocab.insert("Ġ".into(), serde_json::json!(32));
    let tokenizer = serde_json::json!({
        "pre_tokenizer": {"type":"ByteLevel", "add_prefix_space":false, "use_regex":false},
        "decoder":{"type":"ByteLevel"},
        "model":{"type":"BPE", "vocab":vocab, "merges":[]},
        "added_tokens":[{"id":1,"content":"<bos>"},{"id":2,"content":"<eos>"}]
    });
    std::fs::write(dir.join("tokenizer.json"), tokenizer.to_string()).map_err(|e| e.to_string())?;

    // Every embedding channel quantizes back to its row ID using the input scale (0.01).
    let header = serde_json::json!({"model.embed_tokens.weight":{
        "dtype":"F32","shape":[128,64],"data_offsets":[0,32768]
    }})
    .to_string();
    let mut table = (header.len() as u64).to_le_bytes().to_vec();
    table.extend_from_slice(header.as_bytes());
    for id in 0..128 {
        for _ in 0..64 {
            table.extend_from_slice(&(id as f32 * 0.01).to_le_bytes());
        }
    }
    std::fs::write(dir.join("model.safetensors"), table).map_err(|e| e.to_string())?;
    std::fs::write(
        dir.join("generation_config.json"),
        r#"{"eos_token_id":[2,33]}"#,
    )
    .map_err(|e| e.to_string())?;

    let cfg = serde_json::json!({
        "num_hidden_layers": 1,
        "num_key_value_heads": 1,
        "num_attention_heads": 1,
        "target_device": "aries-rb",
        "model_type": "mobilint-qwen2",
        "hidden_size": 64,
        "vocab_size": 128,
        "max_position_embeddings": 4096,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "mxq_path": "decoder.mxq",
        "core_mode": "global8",
        "npu_prefill_chunk_size": { "global8": 4 }
    });
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    Ok(())
}

/// Removes the self-test bundle directory when dropped.
struct SelftestDir(PathBuf);

impl Drop for SelftestDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn cmd_selftest(device: &Path, mock: bool) -> Result<(), String> {
    println!("[1/5] Opening device backend...");
    let rt = if mock {
        let mock_dev = Arc::new(MockDevice::new());
        mock_dev.set_compute_hook(Arc::new(|_sel, cq, mem| {
            let mut logits = [0u8; 128];
            let target = (65 + (cq.unwrap_or(0) % 26)) as usize;
            logits[target] = 120;
            mem.write(ARIES_DRAM_BASE_ADDR + 0x4000, &logits);
        }));
        AriesRuntime::from_device(mock_dev)
    } else {
        open_runtime(device, false)?
    };
    let tel = rt.telemetry().map_err(|e| e.to_string())?;
    println!(
        "      PASS: backend={} driver={} temp={}C power={:.2}W",
        tel.backend, tel.driver.driver_version, tel.temp_c, tel.power_w
    );

    println!("[2/5] Testing NPU DDR alloc/free, polled FAST_ABI DMA & IRQ SG-DMA round-trips...");
    let dev = rt.device();
    let addr = dev
        .alloc_ddr(262_144, 16, None)
        .map_err(|e| e.to_string())?;
    let tx_poll: Vec<u8> = (0..32_768).map(|i| ((i * 31) & 0xFF) as u8).collect();
    let mut rx_poll = vec![0u8; 32_768];
    dev.dma_write_fast(addr, &tx_poll, 20_000)
        .map_err(|e| e.to_string())?;
    dev.dma_read_fast(addr, &mut rx_poll, 20_000)
        .map_err(|e| e.to_string())?;
    if tx_poll != rx_poll {
        let _ = dev.free_ddr(addr);
        return Err("polled DMA round-trip mismatch".into());
    }
    let tx_irq: Vec<u8> = (0..131_072).map(|i| ((i * 17 + 5) & 0xFF) as u8).collect();
    let mut rx_irq = vec![0u8; 131_072];
    dev.dma_write(addr + 65_536, &tx_irq)
        .map_err(|e| e.to_string())?;
    dev.dma_read(addr + 65_536, &mut rx_irq)
        .map_err(|e| e.to_string())?;
    if tx_irq != rx_irq {
        let _ = dev.free_ddr(addr);
        return Err("IRQ SG-DMA round-trip mismatch".into());
    }
    dev.free_ddr(addr).map_err(|e| e.to_string())?;
    println!("      PASS: 32 KiB polled DMA + 128 KiB IRQ SG-DMA round-trips verified & DDR freed");

    println!("[3/5] Testing 2x5 cluster core locking & scheduler...");
    for (name, sel, mode) in [
        ("Single", CoreSelection::single_any(), LockCoreMode::Single),
        ("Cluster", CoreSelection::cluster(0), LockCoreMode::Cluster),
        ("All", CoreSelection::all(), LockCoreMode::All),
    ] {
        let grant = dev.lock_cores(sel, mode).map_err(|e| e.to_string())?;
        if mock {
            let batch = [CqBatchOp {
                core_mask: grant.selection.to_bitmask(),
                cq_value: 1,
                flags: ARIES_OPEN_OP_USE_CQ | ARIES_OPEN_OP_WAIT_DONE,
                timeout_ms: 5000,
            }];
            let submitted = dev.submit_batch(&batch).map_err(|e| e.to_string())?;
            if submitted != 1 {
                return Err(format!("{name}: expected 1 submitted op, got {submitted}"));
            }
        }
        dev.unlock_cores(grant.selection)
            .map_err(|e| e.to_string())?;
    }
    let snaps = dev.process_snapshots().map_err(|e| e.to_string())?;
    println!(
        "      PASS: Single, Cluster (Global4), and All (Global8) locks verified (snapshots={})",
        snaps.len()
    );

    println!("[4/5] Testing MXQv8 parser, checksums, and @IVG variant dispatch...");
    let tmp_dir = std::env::temp_dir().join(format!("aries_rt_selftest_{}", std::process::id()));
    // Declared before the bundle's mmaps and the runner so it drops after them, on success and
    // on every early return; removing the directory while its files are still mapped leaves an
    // empty directory behind on NFS.
    let _tmp_guard = SelftestDir(tmp_dir.clone());
    write_selftest_v8_bundle(&tmp_dir)?;
    let mxq = MxqFile::open(tmp_dir.join("decoder.mxq")).map_err(|e| e.to_string())?;
    let archive = mxq.parse().map_err(|e| e.to_string())?;
    let n_ck = archive.verify_checksums().map_err(|e| e.to_string())?;
    let v_dec = archive
        .select_variant(CoreMode::Global8, 1, 12)
        .map(|v| v.name.as_str());
    let v_pre = archive
        .select_variant(CoreMode::Global8, 32, 0)
        .map(|v| v.name.as_str());
    if v_dec != Some("decode") || v_pre != Some("prefill_cache_le_1024") {
        return Err(format!(
            "unexpected variant selection: decode={v_dec:?}, prefill={v_pre:?}"
        ));
    }
    println!(
        "      PASS: MXQv8 parsed, {n_ck} checksums valid, variants=(decode, prefill_cache_le_1024)"
    );

    println!("[5/5] Testing end-to-end LLM prefill + decode loop (mock compute hook)...");
    let llm_rt = if mock {
        rt
    } else {
        let mock_dev = Arc::new(MockDevice::new());
        mock_dev.set_compute_hook(Arc::new(|_sel, cq, mem| {
            let mut logits = [0u8; 128];
            let target = (65 + (cq.unwrap_or(0) % 26)) as usize;
            logits[target] = 120;
            mem.write(ARIES_DRAM_BASE_ADDR + 0x4000, &logits);
        }));
        AriesRuntime::from_device(mock_dev)
    };
    let mut llm =
        LlmRunner::load(&llm_rt, &tmp_dir, Some(CoreMode::Global8)).map_err(|e| e.to_string())?;
    let output = llm
        .generate(
            "selftest prompt",
            &GenerationParams {
                max_new_tokens: 4,
                temperature: 0.0,
                ..GenerationParams::default()
            },
        )
        .map_err(|e| e.to_string())?;
    if output.generated_tokens.len() != 4 {
        return Err(format!(
            "expected 4 generated tokens, got {}",
            output.generated_tokens.len()
        ));
    }
    println!(
        "      PASS: prefill={} steps, generated={} tokens ({:?}), kv_buffers={}",
        output.steps.iter().filter(|s| s.phase == "prefill").count(),
        output.generated_tokens.len(),
        output.generated_text,
        output.kv_cache_buffers
    );
    println!("ALL SELFTEST CHECKS PASSED.");
    Ok(())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let res = match cli.cmd {
        Command::Info { device, mock, json } => cmd_info(&device, mock, json),
        Command::Inspect {
            path,
            verify_checksums,
            json,
        } => cmd_inspect(&path, verify_checksums, json),
        Command::Run {
            model,
            device,
            mock,
            mode,
            input,
            inputs,
            iters,
            profile,
            json,
        } => cmd_run(
            &model,
            &device,
            mock,
            &mode,
            input.as_deref(),
            &inputs,
            iters,
            &profile,
            json,
        ),
        Command::Llm(args) => llm::run(args),
        Command::Vlm {
            model,
            image,
            prompt,
            system,
            device,
            mock,
            mode,
            max_new,
            temperature,
            ignore_eos,
            profile,
            json,
        } => cmd_vlm(
            &model,
            &image,
            &prompt,
            system.as_deref(),
            &device,
            mock,
            &mode,
            max_new,
            temperature,
            ignore_eos,
            &profile,
            json,
        ),
        Command::Asr {
            model,
            audio,
            language,
            device,
            mock,
            mode,
            max_new,
            profile,
            json,
        } => cmd_asr(
            &model,
            audio.as_deref(),
            language.as_deref(),
            &device,
            mock,
            &mode,
            max_new,
            &profile,
            json,
        ),
        Command::Bench {
            model,
            device,
            mock,
            mode,
            iters,
            workers,
            profile,
            json,
        } => cmd_bench(
            model.as_deref(),
            &device,
            mock,
            &mode,
            iters,
            workers,
            &profile,
            json,
        ),
        Command::Selftest { device, mock } => cmd_selftest(&device, mock),
        Command::ExtInspect { file, json } => cmd_ext_inspect(&file, json),
        Command::BundleInspect { file, verify, json } => cmd_bundle_inspect(&file, verify, json),
        Command::BundleRun {
            file,
            device,
            mock,
            mode,
            iters,
            profile,
            json,
        } => cmd_bundle_run(&file, &device, mock, &mode, iters, &profile, json),
        Command::PackProbe {
            pack,
            names,
            rows,
            m1_stages,
            repeats,
            dma_noise_bytes,
            dma_noise_reps,
            scratch_bank,
            modes,
            reference_dir,
            write_reference,
            dump_failed,
            placement,
            write_placement,
            seed,
            device,
            mock,
            banks,
            timeout_ms,
            json,
        } => cmd_pack_probe(
            &pack,
            &names,
            placement.as_deref(),
            write_placement.as_deref(),
            banks,
            aries_ext::ProbeOptions {
                backend: if mock {
                    aries_ext::PackBackend::Mock
                } else {
                    aries_ext::PackBackend::Device(device)
                },
                rows,
                m1_stages,
                timeout_ms,
                num_banks: banks,
                seed,
                repeats,
                dma_noise_bytes,
                dma_noise_reps,
                scratch_bank,
                modes: modes
                    .split(',')
                    .map(str::trim)
                    .filter(|m| !m.is_empty())
                    .map(String::from)
                    .collect(),
                reference_dir,
                write_reference,
                dump_failed_dir: dump_failed,
                placement: None,
            },
            json,
        ),
        Command::PackCores {
            pack,
            name,
            steps,
            device,
            mock,
            banks,
            timeout_ms,
        } => {
            let run = || -> Result<(), String> {
                let text = std::fs::read_to_string(&steps)
                    .map_err(|e| format!("reading {}: {e}", steps.display()))?;
                let steps = text
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty() && !l.starts_with('#'))
                    .map(aries_ext::CoreStep::parse)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| e.to_string())?;
                let backend = if mock {
                    aries_ext::PackBackend::Mock
                } else {
                    aries_ext::PackBackend::Device(device)
                };
                aries_ext::run_core_steps(&pack, &name, &backend, banks, timeout_ms, &steps, |r| {
                    println!(
                        "{}",
                        serde_json::json!({
                            "index": r.index, "label": r.label, "shards": r.shards,
                            "cores": r.cores, "weight_banks": r.weight_banks, "t_start": r.t_start, "t_end": r.t_end,
                            "dispatches": r.dispatches, "npu_s": r.npu_s,
                            "program_bytes": r.program_bytes, "checked": r.checked,
                        })
                    );
                    Ok(())
                })
                .map_err(|e| e.to_string())
            };
            run()
        }
        Command::PackLlm {
            pack,
            prompt,
            prompt_ids,
            eval_logits_out,
            prompts_file,
            mmlu_eval,
            mmlu_out,
            mmlu_require_pinned,
            vision_pack,
            image,
            audio_pack,
            audio,
            max_soft_tokens,
            chat,
            chat_date,
            thought_stub,
            max_tokens,
            device,
            mock,
            mock_npu_us,
            cpu_sim,
            prefill_overlap: _,
            no_prefill_overlap,
            prefill_overlap_lag,
            prefill_slots,
            dispatch_stats,
            kv_compact,
            dispatch_trace,
            banks,
            max_seq_len,
            json,
            verbose,
        } => {
            let run = || {
                cmd_pack_llm(
                    &pack,
                    &prompt,
                    prompt_ids.as_deref(),
                    eval_logits_out.as_deref(),
                    prompts_file.as_deref(),
                    mmlu_eval.as_deref(),
                    mmlu_out.as_deref(),
                    mmlu_require_pinned,
                    vision_pack.as_deref(),
                    image.as_deref(),
                    audio_pack.as_deref(),
                    audio.as_deref(),
                    max_soft_tokens,
                    chat,
                    chat_date.as_deref(),
                    thought_stub,
                    max_tokens,
                    &device,
                    mock,
                    mock_npu_us,
                    cpu_sim,
                    !no_prefill_overlap,
                    prefill_overlap_lag,
                    usize::from(prefill_slots),
                    dispatch_stats,
                    kv_compact,
                    dispatch_trace,
                    banks,
                    max_seq_len,
                    json,
                    verbose,
                )
            };
            if cpu_sim {
                aries_ext::with_cpu_sim_device_order(run)
            } else {
                run()
            }
        }
        Command::Smolvla(args) => smolvla::run(&args),
        Command::PackLinears {
            pack,
            device,
            mock,
            cpu_sim,
            banks,
            timeout_ms,
            list,
            serve,
            dump_tables,
            name,
            input,
            output,
        } => cmd_pack_linears(
            &pack,
            &device,
            mock,
            cpu_sim,
            banks,
            timeout_ms,
            list,
            serve,
            dump_tables.as_deref(),
            name.as_deref(),
            input.as_deref(),
            output.as_deref(),
        ),
        Command::PackOnnx {
            pack,
            inputs,
            device,
            mock,
            cpu_sim,
            banks,
            timeout_ms,
            no_mmap_imem,
            warmup,
            iters,
            out_npy,
            out_dir,
            json,
        } => {
            let run = || {
                cmd_pack_onnx(
                    &pack,
                    &inputs,
                    &device,
                    mock,
                    cpu_sim,
                    banks,
                    timeout_ms,
                    !no_mmap_imem,
                    warmup,
                    iters,
                    out_npy.as_deref(),
                    out_dir.as_deref(),
                    json,
                )
            };
            if cpu_sim {
                aries_ext::with_cpu_sim_device_order(run)
            } else {
                run()
            }
        }
        Command::ProfileReport {
            trace,
            top,
            json,
            out,
        } => cmd_profile_report(&trace, top, json, out.as_deref()),
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn cmd_ext_inspect(file: &Path, json: bool) -> Result<(), String> {
    let ext_opt = extract_xylo_ext_from_file(file).map_err(|e| e.to_string())?;
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&ext_opt).map_err(|e| e.to_string())?
        );
        return Ok(());
    }
    match ext_opt {
        Some(ext) => {
            println!("File:          {}", file.display());
            println!("Schema:        xylo_ext v{}", ext.schema_version);
            if let Some(ref arch) = ext.xylo_arch {
                println!(
                    "Architecture:  {:?} (model={:?}, layers={:?}, hidden={:?}, vocab={:?})",
                    arch.family,
                    arch.model_name,
                    arch.num_hidden_layers,
                    arch.hidden_size,
                    arch.vocab_size
                );
            }
            if let Some(ref dp) = ext.xylo_dyn_params {
                println!(
                    "DynParams:     {} clusters, {} BAR4 slots",
                    dp.clusters.len(),
                    dp.slots.len()
                );
            }
            if let Some(ref io) = ext.xylo_io_hints {
                println!(
                    "IO Hints:      in={:?} out={:?} rgb={} yolo={} cls={} mel={}",
                    io.input_layout,
                    io.output_layout,
                    io.rgb_normalize.is_some(),
                    io.yolo_decode.is_some(),
                    io.classification.is_some(),
                    io.audio_mel.is_some()
                );
            }
            if let Some(ref q) = ext.xylo_quant {
                println!(
                    "Quant:         {:?} (W{}A{}, group={}, {} layers)",
                    q.scheme,
                    q.default_weight_bits,
                    q.default_act_bits,
                    q.default_group_size,
                    q.layers.len()
                );
            }
            if let Some(ref m) = ext.xylo_mesh {
                println!(
                    "Mesh:          {} cards (TP={} x PP={}, {} collectives)",
                    m.cards,
                    m.tp,
                    m.pp,
                    m.collectives.len()
                );
            }
            if let Some(ref h) = ext.xylo_hybrid {
                println!(
                    "Hybrid DAG:    {} nodes (inputs={:?}, outputs={:?})",
                    h.nodes.len(),
                    h.inputs,
                    h.outputs
                );
            }
        }
        None => {
            println!("No @MMA xylo_ext metadata found in {}", file.display());
        }
    }
    Ok(())
}

fn cmd_bundle_inspect(file: &Path, verify: bool, json: bool) -> Result<(), String> {
    let archive = MxqPackArchive::open(file).map_err(|e| e.to_string())?;
    let report = if verify {
        Some(archive.verify_all().map_err(|e| e.to_string())?)
    } else {
        None
    };

    if json {
        let out = serde_json::json!({
            "path": file,
            "header": archive.header(),
            "manifest": archive.manifest(),
            "verified": report,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?
        );
        return Ok(());
    }

    let hdr = archive.header();
    let man = archive.manifest();
    println!(
        "Bundle:        {} ({:.2} MiB)",
        file.display(),
        hdr.total_size as f64 / (1024.0 * 1024.0)
    );
    println!(
        "Header:        MXQP v{} | flags=0x{:04x} | toc={} | payload_off=0x{:x} | crc32=0x{:08x}",
        hdr.version, hdr.flags, hdr.toc_count, hdr.payload_offset, hdr.header_crc32
    );
    println!(
        "Manifest:      name={:?} | max_chunk={} MiB | entries={} | chunks={} | experts={}",
        man.bundle_name,
        man.stream_chunks.max_chunk_bytes / (1024 * 1024),
        man.entries.len(),
        man.stream_chunks.chunks.len(),
        man.expert_table
            .as_ref()
            .map(|e| e.experts.len())
            .unwrap_or(0)
    );
    if !man.required_features.is_empty() {
        println!("Features:      {}", man.required_features.join(", "));
    }
    if let Some(ref arch) = man.xylo_ext.xylo_arch {
        println!(
            "Architecture:  {:?} (model={:?}, layers={:?}, hidden={:?})",
            arch.family, arch.model_name, arch.num_hidden_layers, arch.hidden_size
        );
    }
    for ent in &man.entries {
        println!(
            "  Entry {:?}: kind={:?} compress={:?} raw={}B stored={}B crc32=0x{:08x}",
            ent.name, ent.kind, ent.compression, ent.raw_len, ent.stored_len, ent.crc32
        );
    }
    if let Some(rep) = report {
        println!(
            "Verify:        PASS (toc={}, chunks={}, experts={}, entries={}, raw={}B, stored={}B)",
            rep.toc_entries_verified,
            rep.chunks_verified,
            rep.experts_verified,
            rep.entries_verified,
            rep.total_raw_bytes,
            rep.total_stored_bytes
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_bundle_run(
    file: &Path,
    device: &Path,
    mock: bool,
    mode: &Option<String>,
    iters: usize,
    profile: &ProfileArgs,
    json: bool,
) -> Result<(), String> {
    let archive = MxqPackArchive::open(file).map_err(|e| e.to_string())?;
    if archive.has_required_feature(aries_ext::FEATURE_HADAMARD_BLOCK_V1) {
        return Err(
            "bundle requires hadamard_block_v1 rotation; run with `aries-rt pack-llm` instead of `bundle-run`"
                .to_owned(),
        );
    }
    if archive.has_required_feature(aries_ext::FEATURE_A16_S8S8_V1) {
        return Err(
            "bundle requires a16_s8s8_v1 activations. Run it with `aries-rt pack-llm`.".into(),
        );
    }
    if archive.has_required_feature(aries_ext::FEATURE_BATCHED_GEMM_V1) {
        return Err(
            "bundle requires batched_gemm_v1 prefill variants. Run it with `aries-rt pack-llm`."
                .into(),
        );
    }
    let primary_name = archive
        .primary_mxq_name()
        .ok_or_else(|| "bundle contains no MxqSubgraph entry".to_owned())?
        .to_owned();
    let mxq_bytes = archive
        .read_mxq_subgraph(&primary_name)
        .map_err(|e| e.to_string())?;

    let tmp_path = std::env::temp_dir().join(format!(
        "aries_rt_bundle_run_{}_{}.mxq",
        std::process::id(),
        Instant::now().elapsed().as_nanos()
    ));
    std::fs::write(&tmp_path, &mxq_bytes).map_err(|e| e.to_string())?;
    let _guard = TempFileGuard(tmp_path.clone());

    let mut rt = open_runtime(device, mock)?;
    let prof_session = ProfileSession::start(profile, &mut rt);
    let core_mode = parse_mode_opt(mode)?;
    let loaded = rt
        .load_mxq(&tmp_path, core_mode)
        .map_err(|e| e.to_string())?;

    // Write declarative BAR4 dynamic parameters when present in xylo_ext.
    let dyn_writes = if let Some(ref dp) = archive.xylo_ext().xylo_dyn_params {
        let writer = DynParamWriter::new(dp.clone());
        let vals = DynParamValues::new(0, 0, 1, 0);
        writer
            .write_to_device(rt.device().as_ref(), &vals)
            .map(|w| w.len())
            .unwrap_or(0)
    } else {
        0
    };

    let inputs: Vec<Vec<f32>> = if loaded.input_descs().is_empty() {
        vec![vec![0.25f32; 64]]
    } else {
        loaded
            .input_descs()
            .iter()
            .map(|d| vec![0.25f32; d.logical_elements()])
            .collect()
    };
    let n_iters = iters.max(1);

    let mut total_us = 0u64;
    let mut last_out_len = 0usize;
    let mut used_hybrid = false;

    if let Some(ref hybrid) = archive.xylo_ext().xylo_hybrid
        && !hybrid.inputs.is_empty()
        && hybrid.inputs.len() == inputs.len()
        && hybrid.nodes.iter().all(|n| match &n.node {
            aries_ext::HybridNodeKind::NpuSubgraph { component, .. } => component == &primary_name,
            aries_ext::HybridNodeKind::HostOp { .. } => true,
        })
    {
        let mut runner = AriesSubgraphRunner::new();
        runner.register(primary_name.clone(), loaded.clone());
        let exec = HybridGraphExecutor::new(hybrid.clone());
        let prof_ref = prof_session.as_ref().map(|s| s.profiler().as_ref());
        for _ in 0..n_iters {
            let t0 = Instant::now();
            let mut init = std::collections::BTreeMap::new();
            for (k, v) in hybrid.inputs.iter().zip(inputs.iter()) {
                init.insert(k.clone(), v.clone());
            }
            let outs = exec
                .execute_profiled(&runner, init, prof_ref)
                .map_err(|e| e.to_string())?;
            if let Some(ref session) = prof_session {
                session.record_frames(1);
            }
            total_us += t0.elapsed().as_micros() as u64;
            last_out_len = outs.values().next().map(Vec::len).unwrap_or(0);
        }
        used_hybrid = true;
    } else if inputs.len() > 1 {
        let refs: Vec<&[f32]> = inputs.iter().map(Vec::as_slice).collect();
        for _ in 0..n_iters {
            let r = loaded
                .infer_multi_f32_with_regs(&refs, None, None, &[], None)
                .map_err(|e| e.to_string())?;
            if let Some(ref session) = prof_session {
                session.record_frames(1);
            }
            total_us += r.elapsed_us;
            last_out_len = r.outputs.first().map(Vec::len).unwrap_or(0);
        }
    } else {
        for _ in 0..n_iters {
            let r = loaded
                .infer_f32(&inputs[0], None, None)
                .map_err(|e| e.to_string())?;
            if let Some(ref session) = prof_session {
                session.record_frames(1);
            }
            total_us += r.elapsed_us;
            last_out_len = r.outputs.first().map(Vec::len).unwrap_or(0);
        }
    }

    let avg_us = total_us as f64 / (n_iters as f64);
    let arch_family = archive
        .xylo_ext()
        .xylo_arch
        .as_ref()
        .map(|a| format!("{:?}", a.family));

    if json {
        let out = serde_json::json!({
            "bundle": file,
            "subgraph": primary_name,
            "arch_family": arch_family,
            "mode": loaded.mode().to_string(),
            "iters": n_iters,
            "avg_us": avg_us,
            "output_elements": last_out_len,
            "dyn_param_writes": dyn_writes,
            "hybrid_dag": used_hybrid,
            "memory": loaded.memory_stats(),
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "Ran bundle {} [{}] in {} mode ({} iters, hybrid={}): avg {:.1} us | DDR {:.2} MiB | bar4_writes={} | output={} elems",
            file.display(),
            primary_name,
            loaded.mode(),
            n_iters,
            used_hybrid,
            avg_us,
            loaded.memory_stats().ddr_span_bytes as f64 / (1024.0 * 1024.0),
            dyn_writes,
            last_out_len
        );
    }
    if let Some(session) = prof_session {
        session.finish(json)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_vlm(
    model_dir: &Path,
    image_paths: &[PathBuf],
    prompt: &str,
    system: Option<&str>,
    device: &Path,
    mock: bool,
    mode: &Option<String>,
    max_new: usize,
    temperature: f32,
    ignore_eos: bool,
    profile: &ProfileArgs,
    json: bool,
) -> Result<(), String> {
    let mode_opt = parse_mode_opt(mode)?;
    let images: Vec<aries_rt::RgbImage> = if image_paths.is_empty() {
        vec![aries_rt::RgbImage::synthetic(256, 256)]
    } else {
        image_paths
            .iter()
            .map(|p| aries_rt::RgbImage::from_file(p).map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, _>>()?
    };

    let pkg = MxqPackage::open(model_dir).map_err(|e| e.to_string())?;
    let is_qwen3_vl = pkg.config.as_ref().is_some_and(|c| {
        c.dynamic_vision.unwrap_or(false)
            || c.model_type
                .as_deref()
                .is_some_and(|t| t.contains("qwen3_vl"))
    });
    let is_qwen25_vl = !is_qwen3_vl
        && pkg.config.as_ref().is_some_and(|c| {
            c.model_type
                .as_deref()
                .is_some_and(|t| t.contains("qwen2_5_vl") || t.contains("qwen25_vl"))
        });

    let mock_dev = mock.then(|| Arc::new(MockDevice::new()));
    let mut rt = if let Some(ref dev) = mock_dev {
        AriesRuntime::from_device(dev.clone())
    } else {
        open_runtime(device, false)?
    };
    let prof_session = ProfileSession::start(profile, &mut rt);

    let gen_params = GenerationParams {
        max_new_tokens: max_new,
        temperature,
        ..GenerationParams::default()
    };

    let res = if is_qwen3_vl {
        let mut runner =
            aries_rt::Qwen3VlRunner::load(&rt, model_dir, mode_opt).map_err(|e| e.to_string())?;
        runner.set_ignore_eos(ignore_eos);
        if let Some(dev) = mock_dev {
            let text_model = runner.text_model().clone();
            let out_desc = text_model
                .output_descs()
                .first()
                .ok_or("text model has no output")?;
            let out_addr = text_model.translate_addr(
                out_desc
                    .addr_for_mode(text_model.mode())
                    .unwrap_or(ARIES_DRAM_BASE_ADDR),
            );
            let n_imgs = images.len();
            let call_idx = std::sync::atomic::AtomicUsize::new(0);
            dev.set_compute_hook(Arc::new(move |_sel, _cq, mem| {
                let n = call_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if n < n_imgs {
                    return;
                }
                let mut buf = [0u8; 64];
                buf[32] = 90;
                mem.write(out_addr, &buf);
            }));
        }
        runner
            .generate_multi_image(&images, prompt, system, &gen_params)
            .map_err(|e| e.to_string())?
    } else if is_qwen25_vl {
        let mut runner =
            aries_rt::Qwen25VlRunner::load(&rt, model_dir, mode_opt).map_err(|e| e.to_string())?;
        runner.set_ignore_eos(ignore_eos);
        if let Some(dev) = mock_dev {
            let text_model = runner.llm().model().clone();
            let out_desc = text_model
                .output_descs()
                .first()
                .ok_or("text model has no output")?;
            let out_addr = text_model.translate_addr(
                out_desc
                    .addr_for_mode(text_model.mode())
                    .unwrap_or(ARIES_DRAM_BASE_ADDR),
            );
            let n_imgs = images.len();
            let call_idx = std::sync::atomic::AtomicUsize::new(0);
            dev.set_compute_hook(Arc::new(move |_sel, _cq, mem| {
                let n = call_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if n < n_imgs {
                    return;
                }
                let mut buf = [0u8; 64];
                buf[32] = 90;
                mem.write(out_addr, &buf);
            }));
        }
        runner
            .generate_multi_image(&images, prompt, system, &gen_params)
            .map_err(|e| e.to_string())?
    } else {
        let mut runner =
            aries_rt::VlmRunner::load(&rt, model_dir, mode_opt).map_err(|e| e.to_string())?;
        runner.set_ignore_eos(ignore_eos);
        if let Some(dev) = mock_dev {
            let text_model = runner.llm().model().clone();
            let out_desc = text_model
                .output_descs()
                .first()
                .ok_or("text model has no output")?;
            let out_addr = text_model.translate_addr(
                out_desc
                    .addr_for_mode(text_model.mode())
                    .unwrap_or(ARIES_DRAM_BASE_ADDR),
            );
            let prompt_len = runner
                .build_prompt_tokens(prompt, system)
                .map_err(|e| e.to_string())?
                .len();
            let target_tok = 32usize;
            let is_vision = std::sync::atomic::AtomicBool::new(true);
            dev.set_compute_hook(Arc::new(move |_sel, _cq, mem| {
                if is_vision.swap(false, std::sync::atomic::Ordering::Relaxed) {
                    return;
                }
                let mut buf = vec![0u8; prompt_len.max(1) * 64];
                buf[target_tok] = 90;
                buf[prompt_len.saturating_sub(1) * 64 + target_tok] = 90;
                mem.write(out_addr, &buf);
            }));
        }
        runner
            .generate(&images[0], prompt, system, &gen_params)
            .map_err(|e| e.to_string())?
    };

    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&res).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "VLM ({}, vision={} tokens in {:.2} ms | prefill {:.2} ms | TTFT {:.2} ms | decode {:.2} tokens/s):",
            res.llm.core_mode,
            res.num_vision_tokens,
            res.vision_ms,
            res.llm.prefill_ms,
            res.llm.ttft_ms,
            res.llm.decode_tok_per_sec,
        );
        println!("{}", res.llm.generated_text);
    }
    if let Some(session) = prof_session {
        session.finish(json)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_asr(
    model_dir: &Path,
    audio_path: Option<&Path>,
    language: Option<&str>,
    device: &Path,
    mock: bool,
    mode: &Option<String>,
    max_new: usize,
    profile: &ProfileArgs,
    json: bool,
) -> Result<(), String> {
    let mode_opt = parse_mode_opt(mode)?;
    let wf = match audio_path {
        Some(p) => aries_rt::AudioWaveform::from_wav_file(p).map_err(|e| e.to_string())?,
        None => aries_rt::AudioWaveform::synthetic_sine(1.0, 440.0),
    };
    let mock_dev = mock.then(|| Arc::new(MockDevice::new()));
    let mut rt = if let Some(ref dev) = mock_dev {
        AriesRuntime::from_device(dev.clone())
    } else {
        open_runtime(device, false)?
    };
    let prof_session = ProfileSession::start(profile, &mut rt);
    let mut runner =
        aries_rt::AsrRunner::load(&rt, model_dir, mode_opt).map_err(|e| e.to_string())?;
    if let Some(dev) = mock_dev {
        let text_model = runner.llm().model().clone();
        let out_desc = text_model
            .output_descs()
            .first()
            .ok_or("ASR decoder has no output")?;
        let out_addr = text_model.translate_addr(
            out_desc
                .addr_for_mode(text_model.mode())
                .unwrap_or(ARIES_DRAM_BASE_ADDR),
        );
        let call_idx = std::sync::atomic::AtomicUsize::new(0);
        dev.set_compute_hook(Arc::new(move |_sel, _cq, mem| {
            let n = call_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if n == 0 {
                return;
            }
            let mut buf = vec![0u8; 64 * 64];
            for t in 0..64 {
                buf[t * 64 + 32] = 90;
            }
            mem.write(out_addr, &buf);
        }));
    }
    let res = runner
        .transcribe(
            &wf,
            language,
            &GenerationParams {
                max_new_tokens: max_new,
                temperature: 0.0,
                ..GenerationParams::default()
            },
        )
        .map_err(|e| e.to_string())?;
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&res).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "ASR ({}, {:.2}s audio -> {} tokens in {:.2} ms | prefill {:.2} ms | decode {:.2} tokens/s):",
            res.llm.core_mode,
            res.audio_duration_secs,
            res.num_audio_tokens,
            res.encoder_ms,
            res.llm.prefill_ms,
            res.llm.decode_tok_per_sec,
        );
        println!("{}", res.llm.generated_text);
    }
    if let Some(session) = prof_session {
        session.finish(json)?;
    }
    Ok(())
}

#[cfg(test)]
mod llm_tests;

#[test]
fn pack_probe_m1_uses_decode_timeout_unless_overridden() {
    let parse = |extra: &[&str]| {
        let args = [
            "aries-rt",
            "pack-probe",
            "p.mxqpack",
            "--names",
            "proj",
            "--mock",
            "--rows",
            "1",
        ];
        let Command::PackProbe {
            m1_stages,
            timeout_ms,
            ..
        } = Cli::parse_from(args.into_iter().chain(extra.iter().copied())).cmd
        else {
            unreachable!()
        };
        (m1_stages, timeout_ms)
    };
    assert_eq!(parse(&[]), (false, 10_000));
    assert_eq!(
        parse(&["--m1-stages"]),
        (true, PackLlmOptions::default().timeout_ms)
    );
    assert_eq!(parse(&["--m1-stages", "--timeout-ms", "99"]), (true, 99));
}

#[test]
fn pack_probe_m1_rejects_scratch_options_even_when_zero() {
    for flag in ["--dma-noise-bytes", "--dma-noise-reps", "--scratch-bank"] {
        let args = [
            "aries-rt",
            "pack-probe",
            "p.mxqpack",
            "--mock",
            "--names",
            "p",
            "--rows",
            "1",
            "--m1-stages",
            flag,
            "0",
        ];
        let err = Cli::try_parse_from(args)
            .err()
            .expect("conflicting m1 option");
        assert_eq!(err.kind(), clap::error::ErrorKind::ArgumentConflict);
    }
}

fn load_batch_prompts(path: &Path) -> Result<Vec<(String, String)>, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("reading prompts file {}: {e}", path.display()))?;
    let trimmed = raw.trim();
    if trimmed.starts_with('[') {
        let val: serde_json::Value = serde_json::from_str(trimmed)
            .map_err(|e| format!("parsing JSON prompts file {}: {e}", path.display()))?;
        let arr = val
            .as_array()
            .ok_or_else(|| "JSON prompts file must be an array".to_string())?;
        let mut out = Vec::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            if let Some(s) = item.as_str() {
                out.push((format!("q{i}"), s.to_string()));
            } else if let Some(obj) = item.as_object() {
                let id = obj
                    .get("id")
                    .and_then(|v| v.as_str())
                    .map(String::from)
                    .unwrap_or_else(|| format!("q{i}"));
                let prompt = obj
                    .get("prompt")
                    .or_else(|| obj.get("q"))
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| format!("prompt entry {i} missing 'prompt' string"))?;
                out.push((id, prompt.to_string()));
            } else {
                return Err(format!("unsupported prompt entry at index {i}"));
            }
        }
        Ok(out)
    } else {
        Ok(raw
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .enumerate()
            .map(|(i, l)| (format!("q{i}"), l.to_string()))
            .collect())
    }
}

const PINNED_MMLU_1000_MANIFEST_JSON: &str = include_str!("../assets/mmlu_1000_manifest.json");

#[derive(Debug, Clone, serde::Deserialize)]
struct PinnedMmluManifest {
    #[allow(dead_code)]
    schema_version: String,
    subset_name: String,
    dataset_repo: String,
    dataset_config: String,
    dataset_split: String,
    dataset_revision: String,
    seed: u64,
    stratification: String,
    num_questions: usize,
    num_subjects: usize,
    prompt_policy: String,
    #[allow(dead_code)]
    prompt_template: String,
    answer_cue: String,
    option_strings: [String; 4],
    expected_jsonl_sha256: String,
    ordered_mmlu_indices: Vec<u64>,
}

fn load_pinned_mmlu_manifest() -> PinnedMmluManifest {
    serde_json::from_str(PINNED_MMLU_1000_MANIFEST_JSON)
        .expect("embedded assets/mmlu_1000_manifest.json must be valid")
}

struct MmluQuestion {
    id: String,
    mmlu_index: Option<u64>,
    subject: String,
    category: String,
    input_ids: Option<Vec<u32>>,
    prompt: Option<String>,
    option_token_ids: Option<[u32; 4]>,
    answer: usize,
}

struct MmluDataset {
    questions: Vec<MmluQuestion>,
    input_sha256: String,
}

fn validate_distinct_option_ids(ids: [u32; 4], context: &str) -> Result<(), String> {
    for i in 0..4 {
        for j in (i + 1)..4 {
            if ids[i] == ids[j] {
                return Err(format!(
                    "{context}: duplicate MMLU option token id {} at positions {i} and {j} (all four options must map to distinct tokens)",
                    ids[i]
                ));
            }
        }
    }
    Ok(())
}

fn derive_mmlu_prompt_continuations(
    p_text: &str,
    tok: &aries_rt::SimpleTokenizer,
    manifest: &PinnedMmluManifest,
    ctx: &str,
) -> Result<(Vec<u32>, [u32; 4]), String> {
    let mut full: [Vec<u32>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for (i, opt_str) in manifest.option_strings.iter().enumerate() {
        let combined = format!("{p_text}{opt_str}");
        full[i] = tok.encode(&combined).map_err(|e| e.to_string())?;
    }
    let min_len = full.iter().map(Vec::len).min().unwrap_or(0);
    let mut lcp_len = 0usize;
    while lcp_len < min_len {
        let t0 = full[0][lcp_len];
        if full[1][lcp_len] == t0 && full[2][lcp_len] == t0 && full[3][lcp_len] == t0 {
            lcp_len += 1;
        } else {
            break;
        }
    }
    if lcp_len == 0 {
        return Err(format!(
            "{ctx}: prompt continuations share no common token prefix"
        ));
    }
    let mut derived_opt_ids = [0u32; 4];
    for (i, seq) in full.iter().enumerate() {
        if seq.len() != lcp_len + 1 {
            return Err(format!(
                "{ctx}: option {:?} produces {} tokens after shared prefix (lcp={lcp_len}); expected a single distinguishing continuation token",
                manifest.option_strings[i],
                seq.len().saturating_sub(lcp_len)
            ));
        }
        derived_opt_ids[i] = seq[lcp_len];
    }
    validate_distinct_option_ids(derived_opt_ids, ctx)?;
    Ok((full[0][..lcp_len].to_vec(), derived_opt_ids))
}

fn resolve_mmlu_prompt_and_options(
    q: &MmluQuestion,
    tok: Option<&aries_rt::SimpleTokenizer>,
    bos_token_id: Option<u32>,
    manifest: &PinnedMmluManifest,
) -> Result<(Vec<u32>, [u32; 4]), String> {
    let ctx = format!("MMLU question {}", q.id);
    if let Some(ref pre) = q.input_ids {
        if pre.is_empty() {
            return Err(format!("{ctx}: input_ids must not be empty"));
        }
        if let Some(ref p_text) = q.prompt
            && !p_text.ends_with(&manifest.answer_cue)
        {
            return Err(format!(
                "{ctx}: prompt does not end with pinned answer cue {:?} (policy={})",
                manifest.answer_cue, manifest.prompt_policy
            ));
        }
        let opt_ids = q.option_token_ids.ok_or_else(|| {
            format!("{ctx}: pre-tokenized input_ids require explicit distinct option_token_ids")
        })?;
        validate_distinct_option_ids(opt_ids, &ctx)?;
        if let (Some(p_text), Some(tok)) = (q.prompt.as_deref(), tok) {
            let (derived_prefix, derived_opt_ids) =
                derive_mmlu_prompt_continuations(p_text, tok, manifest, &ctx)?;
            if opt_ids != derived_opt_ids {
                return Err(format!(
                    "{ctx}: pre-tokenized option_token_ids {opt_ids:?} do not match prompt continuation tokens {derived_opt_ids:?}"
                ));
            }
            let allowed_bos = bos_token_id.or_else(|| tok.declared_bos_token_id());
            let prefix_matches = pre.as_slice() == derived_prefix.as_slice()
                || allowed_bos.is_some_and(|bos| {
                    derived_prefix.first() != Some(&bos)
                        && pre.len() == derived_prefix.len() + 1
                        && pre[0] == bos
                        && pre[1..] == derived_prefix[..]
                });
            if !prefix_matches {
                return Err(format!(
                    "{ctx}: pre-tokenized input_ids (len={}) do not match prompt continuation prefix (len={}, bos={allowed_bos:?})",
                    pre.len(),
                    derived_prefix.len()
                ));
            }
        }
        return Ok((pre.clone(), opt_ids));
    }

    let p_text = q
        .prompt
        .as_deref()
        .ok_or_else(|| format!("{ctx}: missing prompt and input_ids"))?;
    if !p_text.ends_with(&manifest.answer_cue) {
        return Err(format!(
            "{ctx}: text prompt must end with pinned answer cue {:?} (policy={})",
            manifest.answer_cue, manifest.prompt_policy
        ));
    }
    let tok = tok.ok_or_else(|| "pack missing tokenizer.json for text MMLU prompts".to_string())?;
    let (derived_prefix, derived_opt_ids) =
        derive_mmlu_prompt_continuations(p_text, tok, manifest, &ctx)?;
    if let Some(explicit) = q.option_token_ids {
        validate_distinct_option_ids(explicit, &ctx)?;
        if explicit != derived_opt_ids {
            return Err(format!(
                "{ctx}: explicit option_token_ids {explicit:?} do not match continuation tokens {derived_opt_ids:?}"
            ));
        }
    }
    Ok((derived_prefix, derived_opt_ids))
}

fn build_pinned_manifest_report(
    manifest: &PinnedMmluManifest,
    manifest_sha256: &str,
    sha256_match: bool,
    ordered_indices_match: bool,
    pinned_verified: bool,
) -> serde_json::Value {
    serde_json::json!({
        "subset_name": manifest.subset_name,
        "manifest_sha256": manifest_sha256,
        "dataset_repo": manifest.dataset_repo,
        "dataset_config": manifest.dataset_config,
        "dataset_split": manifest.dataset_split,
        "dataset_revision": manifest.dataset_revision,
        "seed": manifest.seed,
        "stratification": manifest.stratification,
        "num_questions": manifest.num_questions,
        "num_subjects": manifest.num_subjects,
        "expected_jsonl_sha256": manifest.expected_jsonl_sha256,
        "sha256_match": sha256_match,
        "ordered_indices_match": ordered_indices_match,
        "verified": pinned_verified,
    })
}

fn load_mmlu_jsonl(path: &Path) -> Result<MmluDataset, String> {
    let raw_bytes =
        std::fs::read(path).map_err(|e| format!("reading MMLU file {}: {e}", path.display()))?;
    let input_sha256 = aries_ext::hex_encode(&aries_ext::sha256_bytes(&raw_bytes));
    let raw = String::from_utf8(raw_bytes)
        .map_err(|e| format!("MMLU file {} is not valid UTF-8: {e}", path.display()))?;
    let mut out = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: serde_json::Value = serde_json::from_str(trimmed)
            .map_err(|e| format!("parsing MMLU line {}: {e}", idx + 1))?;
        let obj = val
            .as_object()
            .ok_or_else(|| format!("MMLU line {} is not a JSON object", idx + 1))?;
        let id = match obj.get("id") {
            Some(serde_json::Value::String(s)) => s.clone(),
            Some(serde_json::Value::Number(n)) => n.to_string(),
            _ => format!("q{idx}"),
        };
        let mmlu_index = obj.get("mmlu_index").and_then(|v| v.as_u64());
        let subject = obj
            .get("subject")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_string();
        let category = obj
            .get("category")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_string();
        let parse_u32_vec = |key: &str| -> Result<Option<Vec<u32>>, String> {
            let Some(arr_val) = obj.get(key) else {
                return Ok(None);
            };
            let arr = arr_val
                .as_array()
                .ok_or_else(|| format!("MMLU line {} '{key}' must be an array", idx + 1))?;
            let mut ids = Vec::with_capacity(arr.len());
            for v in arr {
                let n = v
                    .as_u64()
                    .and_then(|u| u32::try_from(u).ok())
                    .ok_or_else(|| format!("MMLU line {} invalid u32 in '{key}'", idx + 1))?;
                ids.push(n);
            }
            Ok(Some(ids))
        };
        let input_ids = match parse_u32_vec("input_ids")? {
            Some(v) => {
                if v.is_empty() {
                    return Err(format!(
                        "MMLU line {} 'input_ids' must not be empty",
                        idx + 1
                    ));
                }
                Some(v)
            }
            None => match parse_u32_vec("prompt_ids")? {
                Some(v) => {
                    if v.is_empty() {
                        return Err(format!(
                            "MMLU line {} 'prompt_ids' must not be empty",
                            idx + 1
                        ));
                    }
                    Some(v)
                }
                None => None,
            },
        };
        let prompt = obj
            .get("prompt")
            .and_then(|v| v.as_str())
            .map(str::to_string);
        if input_ids.is_none() && prompt.is_none() {
            return Err(format!(
                "MMLU line {} must contain 'input_ids', 'prompt_ids', or 'prompt'",
                idx + 1
            ));
        }
        let option_token_ids =
            match parse_u32_vec("option_token_ids")?.or(parse_u32_vec("choice_token_ids")?) {
                Some(v) => {
                    if v.len() != 4 {
                        return Err(format!(
                            "MMLU line {} option_token_ids must have length 4, got {}",
                            idx + 1,
                            v.len()
                        ));
                    }
                    let ids = [v[0], v[1], v[2], v[3]];
                    validate_distinct_option_ids(ids, &format!("MMLU line {}", idx + 1))?;
                    Some(ids)
                }
                None => None,
            };
        let answer_val = obj
            .get("answer")
            .or_else(|| obj.get("gold"))
            .or_else(|| obj.get("label"))
            .ok_or_else(|| format!("MMLU line {} missing 'answer'", idx + 1))?;
        let answer = match answer_val {
            serde_json::Value::Number(n) => {
                let a = n
                    .as_u64()
                    .ok_or_else(|| format!("MMLU line {} invalid numeric answer", idx + 1))?
                    as usize;
                if a >= 4 {
                    return Err(format!(
                        "MMLU line {} answer {a} out of range 0..4",
                        idx + 1
                    ));
                }
                a
            }
            serde_json::Value::String(s) => match s.trim().to_ascii_uppercase().as_str() {
                "A" | "0" => 0,
                "B" | "1" => 1,
                "C" | "2" => 2,
                "D" | "3" => 3,
                other => {
                    return Err(format!(
                        "MMLU line {} unsupported answer {other:?}",
                        idx + 1
                    ));
                }
            },
            _ => return Err(format!("MMLU line {} unsupported answer type", idx + 1)),
        };
        out.push(MmluQuestion {
            id,
            mmlu_index,
            subject,
            category,
            input_ids,
            prompt,
            option_token_ids,
            answer,
        });
    }
    if out.is_empty() {
        return Err(format!(
            "MMLU file {} contains no questions",
            path.display()
        ));
    }
    Ok(MmluDataset {
        questions: out,
        input_sha256,
    })
}

#[allow(clippy::too_many_arguments)]
fn cmd_pack_llm(
    pack: &Path,
    prompt: &str,
    prompt_ids: Option<&str>,
    eval_logits_out: Option<&Path>,
    prompts_file: Option<&Path>,
    mmlu_eval: Option<&Path>,
    mmlu_out: Option<&Path>,
    mmlu_require_pinned: bool,
    vision_pack: Option<&Path>,
    image: Option<&Path>,
    audio_pack: Option<&Path>,
    audio: Option<&Path>,
    max_soft_tokens: Option<usize>,
    chat: bool,
    chat_date: Option<&str>,
    thought_stub: Option<bool>,
    max_tokens: usize,
    device: &Path,
    mock: bool,
    mock_npu_us: u32,
    cpu_sim: bool,
    prefill_overlap: bool,
    prefill_overlap_lag: Option<usize>,
    prefill_slots: usize,
    dispatch_stats: bool,
    kv_compact: bool,
    dispatch_trace: Option<PathBuf>,
    banks: usize,
    max_seq_len: usize,
    json: bool,
    verbose: bool,
) -> Result<(), String> {
    let backend = if cpu_sim {
        PackBackend::CpuSim
    } else if mock {
        PackBackend::Mock
    } else {
        PackBackend::Device(device.to_path_buf())
    };
    let opts = PackLlmOptions {
        backend,
        num_banks: banks,
        max_seq_len,
        verbose,
        prefill_overlap,
        prefill_overlap_lag,
        prefill_slots,
        // ARIES_PREFILL_SLOT_DEFER=1 also moves outputs through the second slot beside the other
        // chunk's dispatch; by default every output is read right after its own dispatch.
        prefill_slot_defer: std::env::var("ARIES_PREFILL_SLOT_DEFER").is_ok_and(|v| v == "1"),
        dispatch_stats,
        dispatch_trace,
        mock_exec_us: mock_npu_us,
        kv_compact,
        ..PackLlmOptions::default()
    };

    if image.is_some() && vision_pack.is_none() {
        return Err("--image requires --vision-pack <path>".into());
    }
    if audio.is_some() && audio_pack.is_none() {
        return Err("--audio requires --audio-pack <path>".into());
    }

    // An image or audio prompt is always a user turn, with or without --chat.
    let text_only = image.is_none() && audio.is_none();
    if chat && text_only && (prompt_ids.is_none() || prompts_file.is_some()) {
        let note = aries_ext::PackLlmRunner::validate_chat_template(pack)
            .map_err(|err| err.to_string())?;
        if let Some(note) = note {
            eprintln!("note: {note}");
        }
    }

    let mut image_embeds: Option<Vec<Vec<f32>>> = None;
    let mut vision_ms: Option<f64> = None;
    let mut vision_compiler: Option<String> = None;
    let mut audio_embeds: Option<Vec<Vec<f32>>> = None;
    let mut audio_ms: Option<f64> = None;
    let mut audio_compiler: Option<String> = None;

    let mut runner = aries_ext::PackLlmRunner::load_with_prepare(pack, opts, |opts| {
        // Encode vision/audio sidecars BEFORE loading the LLM so peak NPU DDR is max(mm, llm)
        // and core locks are released cleanly between phases.
        let same_mm_pack = matches!((vision_pack, audio_pack), (Some(vp), Some(ap)) if vp == ap);
        if same_mm_pack && let Some(mp) = vision_pack {
            let mut enc = Gemma4MmEncoder::load(mp, opts.clone())?;
            let mm_compiler = enc.pack_compiler().to_owned();
            if let Some(img_path) = image {
                let (embs, ms) = enc.encode_image_file(img_path, max_soft_tokens)?;
                if verbose && !json {
                    eprintln!(
                        "  [pack-mm] vision: {} soft tokens in {:.1} ms (load {:.1} ms, DDR {:.2} MiB, compiler={mm_compiler})",
                        embs.len(),
                        ms,
                        enc.load_ms(),
                        enc.ddr_allocated_bytes() as f64 / (1024.0 * 1024.0),
                    );
                }
                image_embeds = Some(embs);
                vision_ms = Some(ms);
                vision_compiler = Some(mm_compiler.clone());
            }
            if let Some(aud_path) = audio {
                let (embs, ms) = enc.encode_audio_file(aud_path)?;
                if verbose && !json {
                    eprintln!(
                        "  [pack-mm] audio: {} soft tokens in {:.1} ms (compiler={mm_compiler})",
                        embs.len(),
                        ms
                    );
                }
                audio_embeds = Some(embs);
                audio_ms = Some(ms);
                audio_compiler = Some(mm_compiler);
            }
            drop(enc);
        } else {
            if let (Some(vp), Some(img_path)) = (vision_pack, image) {
                let mut enc = Gemma4MmEncoder::load(vp, opts.clone())?;
                let mm_compiler = enc.pack_compiler().to_owned();
                let (embs, ms) = enc.encode_image_file(img_path, max_soft_tokens)?;
                if verbose && !json {
                    eprintln!(
                        "  [pack-mm] vision: {} soft tokens in {:.1} ms (load {:.1} ms, DDR {:.2} MiB, compiler={mm_compiler})",
                        embs.len(),
                        ms,
                        enc.load_ms(),
                        enc.ddr_allocated_bytes() as f64 / (1024.0 * 1024.0),
                    );
                }
                image_embeds = Some(embs);
                vision_ms = Some(ms);
                vision_compiler = Some(mm_compiler);
                drop(enc);
            }
            if let (Some(ap), Some(aud_path)) = (audio_pack, audio) {
                let mut enc = Gemma4MmEncoder::load(ap, opts.clone())?;
                let mm_compiler = enc.pack_compiler().to_owned();
                let (embs, ms) = enc.encode_audio_file(aud_path)?;
                if verbose && !json {
                    eprintln!(
                        "  [pack-mm] audio: {} soft tokens in {:.1} ms (load {:.1} ms, DDR {:.2} MiB, compiler={mm_compiler})",
                        embs.len(),
                        ms,
                        enc.load_ms(),
                        enc.ddr_allocated_bytes() as f64 / (1024.0 * 1024.0),
                    );
                }
                audio_embeds = Some(embs);
                audio_ms = Some(ms);
                audio_compiler = Some(mm_compiler);
                drop(enc);
            }
        }
        Ok(())
    })
    .map_err(|e| e.to_string())?;
    let has_mm = image_embeds.is_some() || audio_embeds.is_some();
    let batch = prompts_file.map(load_batch_prompts).transpose()?;
    let uses_chat_template = chat
        && batch
            .as_ref()
            .map_or(prompt_ids.is_none() && !has_mm, |items| !items.is_empty());
    let resolved_chat_date = if uses_chat_template && runner.uses_dated_chat_template() {
        chat_date
            .map(|date| date.trim().to_owned())
            .or_else(|| runner.default_chat_date())
    } else {
        None
    };
    let print_json_report = |mut report: serde_json::Value| -> Result<(), String> {
        if let Some(date) = &resolved_chat_date {
            report["chat_date"] = serde_json::json!(date);
        }
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
        Ok(())
    };
    let print_chat_date = || {
        if let Some(date) = &resolved_chat_date {
            println!("Chat date: {date}");
        }
    };
    if let Some(mmlu_path) = mmlu_eval {
        if chat {
            return Err(
                "--mmlu-eval uses plain-completion Hendrycks prompts and cannot be combined with --chat"
                    .to_string(),
            );
        }
        let manifest_sha256 = aries_ext::hex_encode(&aries_ext::sha256_bytes(
            PINNED_MMLU_1000_MANIFEST_JSON.as_bytes(),
        ));
        let dataset = load_mmlu_jsonl(mmlu_path)?;
        let manifest = load_pinned_mmlu_manifest();
        let sha256_match = dataset.input_sha256 == manifest.expected_jsonl_sha256;
        let ordered_indices_match = dataset.questions.len() == manifest.ordered_mmlu_indices.len()
            && dataset
                .questions
                .iter()
                .zip(manifest.ordered_mmlu_indices.iter())
                .all(|(q, &expected)| q.mmlu_index == Some(expected));
        let pinned_verified = sha256_match && ordered_indices_match;
        if mmlu_require_pinned && !pinned_verified {
            return Err(format!(
                "MMLU file {} does not match pinned subset '{}' (expected sha256={} and {} ordered indices; got sha256={}, questions={}, ordered_indices_match={})",
                mmlu_path.display(),
                manifest.subset_name,
                manifest.expected_jsonl_sha256,
                manifest.ordered_mmlu_indices.len(),
                dataset.input_sha256,
                dataset.questions.len(),
                ordered_indices_match,
            ));
        }
        let questions = dataset.questions;
        let letters = ["A", "B", "C", "D"];
        let mut correct = 0usize;
        let mut total_tokens = 0usize;
        let mut total_prefill_ms = 0.0f64;
        let mut total_npu_ms = 0.0f64;
        let mut by_category: std::collections::BTreeMap<String, (usize, usize)> =
            std::collections::BTreeMap::new();
        let mut by_subject: std::collections::BTreeMap<String, (usize, usize)> =
            std::collections::BTreeMap::new();
        let mut items_out = Vec::with_capacity(questions.len());
        let t_all = std::time::Instant::now();

        for (idx, q) in questions.iter().enumerate() {
            let (ids, opt_ids) = resolve_mmlu_prompt_and_options(
                q,
                runner.tokenizer(),
                runner.bos_token_id(),
                &manifest,
            )?;
            let (logits, prefill_ms, prefill_npu_ms) =
                runner.eval_last_logits(&ids).map_err(|e| e.to_string())?;
            let mut choice_logits = [f32::NEG_INFINITY; 4];
            let mut pred = 0usize;
            let mut best = f32::NEG_INFINITY;
            for (ci, &tid) in opt_ids.iter().enumerate() {
                let lv = logits.get(tid as usize).copied().ok_or_else(|| {
                    format!(
                        "MMLU option token id {tid} out of vocab range {}",
                        logits.len()
                    )
                })?;
                if !lv.is_finite() {
                    return Err(format!(
                        "MMLU question {} produced non-finite logit ({lv}) for option token {tid}",
                        q.id
                    ));
                }
                choice_logits[ci] = lv;
                if lv > best {
                    best = lv;
                    pred = ci;
                }
            }
            let is_ok = pred == q.answer;
            if is_ok {
                correct += 1;
            }
            total_tokens += ids.len();
            total_prefill_ms += prefill_ms;
            total_npu_ms += prefill_npu_ms;
            let cat = by_category.entry(q.category.clone()).or_insert((0, 0));
            cat.0 += usize::from(is_ok);
            cat.1 += 1;
            let subj = by_subject.entry(q.subject.clone()).or_insert((0, 0));
            subj.0 += usize::from(is_ok);
            subj.1 += 1;
            if verbose && ((idx + 1) % 50 == 0 || idx + 1 == questions.len()) {
                eprintln!(
                    "  [mmlu] {}/{} acc={:.2}% ({}/{}) elapsed={:.1}s",
                    idx + 1,
                    questions.len(),
                    100.0 * (correct as f64) / ((idx + 1) as f64),
                    correct,
                    idx + 1,
                    t_all.elapsed().as_secs_f64(),
                );
            }
            items_out.push(serde_json::json!({
                "id": q.id,
                "mmlu_index": q.mmlu_index,
                "subject": q.subject,
                "category": q.category,
                "prompt_tokens": ids.len(),
                "option_token_ids": opt_ids,
                "gold": q.answer,
                "gold_letter": letters[q.answer],
                "pred": pred,
                "pred_letter": letters[pred],
                "correct": is_ok,
                "choice_logits": choice_logits,
                "prefill_ms": prefill_ms,
                "prefill_npu_ms": prefill_npu_ms,
            }));
        }
        let total = questions.len();
        let accuracy = (correct as f64) / (total as f64);
        let wall_ms = t_all.elapsed().as_secs_f64() * 1000.0;
        let (rt_ver, rt_sha) = aries_ext::runtime_build_info();
        let cat_json: serde_json::Map<String, serde_json::Value> = by_category
            .iter()
            .map(|(k, &(c, t))| {
                (
                    k.clone(),
                    serde_json::json!({"correct": c, "total": t, "accuracy": (c as f64) / (t as f64)}),
                )
            })
            .collect();
        let subj_json: serde_json::Map<String, serde_json::Value> = by_subject
            .iter()
            .map(|(k, &(c, t))| {
                (
                    k.clone(),
                    serde_json::json!({"correct": c, "total": t, "accuracy": (c as f64) / (t as f64)}),
                )
            })
            .collect();
        let full_report = serde_json::json!({
            "pack": pack.display().to_string(),
            "mmlu_file": mmlu_path.display().to_string(),
            "input_sha256": dataset.input_sha256,
            "prompt_policy": manifest.prompt_policy,
            "answer_cue": manifest.answer_cue,
            "pinned_manifest": build_pinned_manifest_report(
                &manifest,
                &manifest_sha256,
                sha256_match,
                ordered_indices_match,
                pinned_verified,
            ),
            "runtime_version": rt_ver,
            "runtime_commit": rt_sha,
            "pack_compiler": runner.pack_compiler(),
            "load_ms": runner.load_ms(),
            "ddr_mib": (runner.ddr_allocated_bytes() as f64) / (1024.0 * 1024.0),
            "total": total,
            "correct": correct,
            "accuracy": accuracy,
            "total_prompt_tokens": total_tokens,
            "wall_ms": wall_ms,
            "total_prefill_ms": total_prefill_ms,
            "total_npu_ms": total_npu_ms,
            "total_host_ms": (total_prefill_ms - total_npu_ms).max(0.0),
            "by_category": cat_json,
            "by_subject": subj_json,
            "items": items_out,
        });
        if let Some(out_path) = mmlu_out {
            let s = serde_json::to_string_pretty(&full_report).map_err(|e| e.to_string())?;
            std::fs::write(out_path, s)
                .map_err(|e| format!("writing MMLU report to {}: {e}", out_path.display()))?;
        }
        if json {
            let mut summary = full_report;
            if mmlu_out.is_some()
                && let Some(obj) = summary.as_object_mut()
            {
                obj.remove("items");
            }
            print_json_report(summary)?;
        } else {
            println!(
                "MMLU ({}): {}/{} = {:.2}% | tokens={} | wall={:.1} ms (npu={:.1} ms, host={:.1} ms) | load={:.1} ms | DDR={:.2} MiB",
                mmlu_path.display(),
                correct,
                total,
                accuracy * 100.0,
                total_tokens,
                wall_ms,
                total_npu_ms,
                (total_prefill_ms - total_npu_ms).max(0.0),
                runner.load_ms(),
                (runner.ddr_allocated_bytes() as f64) / (1024.0 * 1024.0),
            );
        }
        return Ok(());
    }

    if let Some(items) = batch {
        let mut results = Vec::with_capacity(items.len());
        for (id, p_text) in &items {
            let ids = if chat {
                runner
                    .encode_chat_prompt_with_date(
                        p_text,
                        thought_stub,
                        resolved_chat_date.as_deref(),
                    )
                    .map_err(|e| e.to_string())?
            } else {
                runner
                    .tokenizer()
                    .ok_or_else(|| "pack missing tokenizer.json".to_string())?
                    .encode(p_text)
                    .map_err(|e| e.to_string())?
            };
            let rep = runner
                .generate_ids(&ids, max_tokens, true)
                .map_err(|e| e.to_string())?;
            if !json {
                println!(
                    "[{id}] ({} -> {} tok, prefill={:.1}ms, dec={:.2} tok/s, host={:.2}ms/tok): {}",
                    rep.prompt_tokens,
                    rep.generated_tokens,
                    rep.prefill_ms,
                    rep.decode_tok_s,
                    rep.host_ms_per_tok,
                    rep.generated_text.replace('\n', " ")
                );
            }
            let mut result = serde_json::json!({
                "id": id,
                "prompt": p_text,
                "prompt_tokens": rep.prompt_tokens,
                "generated_tokens": rep.generated_tokens,
                "generated_ids": rep.generated_ids,
                "generated_text": rep.generated_text,
                "prefill_ms": rep.prefill_ms,
                "prefill_npu_ms": rep.prefill_npu_ms,
                "prefill_host_ms": rep.prefill_host_ms,
                "decode_ms": rep.decode_ms,
                "decode_tok_s": rep.decode_tok_s,
                "npu_ms_per_tok": rep.npu_ms_per_tok,
                "host_ms_per_tok": rep.host_ms_per_tok,
            });
            if let (Some(dispatch), Some(obj)) = (&rep.dispatch, result.as_object_mut()) {
                obj.insert("dispatch".into(), serde_json::json!(dispatch));
            }
            if let (Some(timings), Some(obj)) = (&rep.phase_timings, result.as_object_mut()) {
                obj.insert("phase_timings".into(), serde_json::json!(timings));
            }
            results.push(result);
        }
        if json {
            let (rt_ver, rt_sha) = aries_ext::runtime_build_info();
            let mut report = serde_json::json!({
                "pack": pack.display().to_string(),
                "runtime_version": rt_ver,
                "runtime_commit": rt_sha,
                "pack_compiler": runner.pack_compiler(),
                "load_ms": runner.load_ms(),
                "ddr_mib": (runner.ddr_allocated_bytes() as f64) / (1024.0 * 1024.0),
                "results": results,
            });
            if dispatch_stats && let Some(obj) = report.as_object_mut() {
                let lag = runner.prefill_overlap_lag();
                obj.insert("prefill_overlap".into(), serde_json::json!(lag.is_some()));
                if let Some(lag) = lag {
                    obj.insert("prefill_overlap_lag".into(), serde_json::json!(lag));
                }
            }
            print_json_report(report)?;
        } else {
            let (rt_ver, rt_sha) = aries_ext::runtime_build_info();
            println!(
                "Runtime: aries-ext {rt_ver} ({rt_sha}) | Compiler: {}",
                runner.pack_compiler()
            );
            print_chat_date();
        }
        return Ok(());
    }
    let ids: Vec<u32> = if let Some(raw) = prompt_ids {
        raw.split(|c: char| c == ',' || c.is_ascii_whitespace())
            .filter(|s| !s.is_empty())
            .map(|s| {
                s.parse::<u32>()
                    .map_err(|e| format!("bad token id {s:?}: {e}"))
            })
            .collect::<Result<Vec<_>, _>>()?
    } else if has_mm {
        let aries_ext::PackLlmRunner::Gemma4(ref g4) = runner else {
            return Err("multimodal --vision-pack / --audio-pack requires a Gemma4 bundle".into());
        };
        g4.build_multimodal_prompt_ids(
            prompt,
            image_embeds.as_ref().map_or(0, Vec::len),
            audio_embeds.as_ref().map_or(0, Vec::len),
            thought_stub,
        )
        .map_err(|e| e.to_string())?
    } else if chat {
        runner
            .encode_chat_prompt_with_date(prompt, thought_stub, resolved_chat_date.as_deref())
            .map_err(|e| e.to_string())?
    } else {
        let tok = runner
            .tokenizer()
            .ok_or_else(|| "pack missing tokenizer.json; pass --prompt-ids".to_string())?;
        tok.encode(prompt).map_err(|e| e.to_string())?
    };

    if let Some(path) = eval_logits_out {
        let t_eval = std::time::Instant::now();
        let logits = runner.eval_prompt_logits(&ids).map_err(|e| e.to_string())?;
        let eval_ms = t_eval.elapsed().as_secs_f64() * 1000.0;
        let write_logits = || -> std::io::Result<()> {
            let mut out = BufWriter::new(std::fs::File::create(path)?);
            for logit in &logits {
                out.write_all(&logit.to_le_bytes())?;
            }
            out.flush()
        };
        write_logits().map_err(|e| format!("writing logits to {}: {e}", path.display()))?;
        if max_tokens == 0 {
            if json {
                print_json_report(serde_json::json!({
                    "prompt_tokens": ids.len(),
                    "logits_len": logits.len(),
                    "eval_ms": eval_ms,
                    "eval_logits_out": path.display().to_string(),
                }))?;
            } else {
                println!(
                    "Evaluated {} prompt tokens ({} logits) in {:.1} ms -> {}",
                    ids.len(),
                    logits.len(),
                    eval_ms,
                    path.display()
                );
                print_chat_date();
            }
            return Ok(());
        }
    }

    let rep = if has_mm {
        let aries_ext::PackLlmRunner::Gemma4(ref mut g4) = runner else {
            return Err("multimodal --vision-pack / --audio-pack requires a Gemma4 bundle".into());
        };
        g4.generate_multimodal(
            &ids,
            image_embeds.as_deref(),
            audio_embeds.as_deref(),
            max_tokens,
            true,
        )
        .map_err(|e| e.to_string())?
    } else {
        runner
            .generate_ids(&ids, max_tokens, true)
            .map_err(|e| e.to_string())?
    };
    if json {
        let mut val = serde_json::to_value(&rep).map_err(|e| e.to_string())?;
        if let Some(obj) = val.as_object_mut() {
            if let Some(ms) = vision_ms {
                obj.insert(
                    "vision_tokens".into(),
                    serde_json::json!(image_embeds.as_ref().map_or(0, Vec::len)),
                );
                obj.insert("vision_ms".into(), serde_json::json!(ms));
                if let Some(ref c) = vision_compiler {
                    obj.insert("vision_compiler".into(), serde_json::json!(c));
                }
            }
            if let Some(ms) = audio_ms {
                obj.insert(
                    "audio_tokens".into(),
                    serde_json::json!(audio_embeds.as_ref().map_or(0, Vec::len)),
                );
                obj.insert("audio_ms".into(), serde_json::json!(ms));
                if let Some(ref c) = audio_compiler {
                    obj.insert("audio_compiler".into(), serde_json::json!(c));
                }
            }
        }
        print_json_report(val)?;
    } else {
        println!(
            "Model: {} ({}, backend={})",
            rep.model_name, rep.arch_family, rep.backend
        );
        print_chat_date();
        if let Some(ms) = vision_ms {
            println!(
                "Vision: {} soft tokens in {:.1} ms",
                image_embeds.as_ref().map_or(0, Vec::len),
                ms
            );
        }
        if let Some(ms) = audio_ms {
            println!(
                "Audio: {} soft tokens in {:.1} ms",
                audio_embeds.as_ref().map_or(0, Vec::len),
                ms
            );
        }
        println!(
            "Runtime: aries-ext {} ({}) | Compiler: {}",
            rep.runtime_version, rep.runtime_commit, rep.pack_compiler
        );
        println!(
            "Load: {:.1} ms | DDR: {:.2} MiB | Prefill ({} tok): {:.1} ms (npu={:.1} ms, host={:.1} ms) | Decode ({} tok): {:.1} ms ({:.2} tok/s; npu={:.2} ms/tok, host={:.2} ms/tok)",
            rep.load_ms,
            rep.ddr_allocated_mib,
            rep.prompt_tokens,
            rep.prefill_ms,
            rep.prefill_npu_ms,
            rep.prefill_host_ms,
            rep.generated_tokens,
            rep.decode_ms,
            rep.decode_tok_s,
            rep.npu_ms_per_tok,
            rep.host_ms_per_tok,
        );
        println!("Top-5 next: {:?}", rep.last_logits_top5);
        println!("Generated IDs: {:?}", rep.generated_ids);
        println!("Output: {}", rep.generated_text);
    }
    Ok(())
}

fn load_npy_f32_all(path: &Path) -> Result<Vec<f32>, String> {
    let bytes =
        std::fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
        return Err(format!("{}: invalid .npy magic", path.display()));
    }
    let major = bytes[6];
    let (hdr_len, hdr_off) = if major == 1 {
        (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize)
    } else {
        if bytes.len() < 12 {
            return Err(format!("{}: truncated .npy v2 header", path.display()));
        }
        (
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            12usize,
        )
    };
    let data_off = hdr_off + hdr_len;
    if data_off > bytes.len() {
        return Err(format!("{}: truncated .npy payload", path.display()));
    }
    let hdr = std::str::from_utf8(&bytes[hdr_off..data_off])
        .map_err(|_| format!("{}: non-UTF8 .npy header", path.display()))?;
    let payload = &bytes[data_off..];
    if hdr.contains("'<f4'") || hdr.contains("\"<f4\"") || hdr.contains("'f4'") {
        if !payload.len().is_multiple_of(4) {
            return Err(format!(
                "{}: f32 .npy payload length not multiple of 4",
                path.display()
            ));
        }
        Ok(payload
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    } else if hdr.contains("'|u1'") || hdr.contains("\"|u1\"") || hdr.contains("'u1'") {
        Ok(payload.iter().map(|&b| f32::from(b)).collect())
    } else {
        Err(format!(
            "{}: unsupported .npy dtype (expected '<f4' or '|u1'): {hdr}",
            path.display()
        ))
    }
}

fn write_npy_f32_file(path: &Path, shape: &[usize], data: &[f32]) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("creating {}: {e}", parent.display()))?;
    }
    let shape_str = if shape.len() == 1 {
        format!("({},)", shape[0])
    } else {
        let parts: Vec<String> = shape.iter().map(usize::to_string).collect();
        format!("({})", parts.join(", "))
    };
    let mut header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {shape_str}, }}");
    // Pad header + 10-byte preamble to 64-byte alignment, ending in '\n'.
    while !(10 + header.len() + 1).is_multiple_of(64) {
        header.push(' ');
    }
    header.push('\n');
    let hdr_bytes = header.as_bytes();
    let hdr_len =
        u16::try_from(hdr_bytes.len()).map_err(|_| "npy header exceeds v1 u16 limit".to_owned())?;
    let file =
        std::fs::File::create(path).map_err(|e| format!("creating {}: {e}", path.display()))?;
    let mut w = BufWriter::new(file);
    w.write_all(b"\x93NUMPY\x01\x00")
        .map_err(|e| e.to_string())?;
    w.write_all(&hdr_len.to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(hdr_bytes).map_err(|e| e.to_string())?;
    for &v in data {
        w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())
}

#[allow(clippy::too_many_arguments)]
fn cmd_pack_linears(
    pack: &Path,
    device: &Path,
    mock: bool,
    cpu_sim: bool,
    banks: usize,
    timeout_ms: u32,
    list: bool,
    serve: bool,
    dump_tables: Option<&Path>,
    name: Option<&str>,
    input: Option<&Path>,
    output: Option<&Path>,
) -> Result<(), String> {
    let backend = if cpu_sim {
        PackBackend::CpuSim
    } else if mock {
        PackBackend::Mock
    } else {
        PackBackend::Device(device.to_path_buf())
    };
    let opts = PackLlmOptions {
        backend,
        num_banks: banks,
        timeout_ms,
        ..PackLlmOptions::default()
    };
    let mut lp = LinearsPack::load(pack, opts).map_err(|e| e.to_string())?;
    if list {
        let json = serde_json::to_string_pretty(&lp.infos()).map_err(|e| e.to_string())?;
        println!("{json}");
        eprintln!(
            "pack-linears: {} projections, {} B of device DDR allocated",
            lp.infos().len(),
            lp.ddr_allocated_bytes()
        );
        return Ok(());
    }
    if let Some(dir) = dump_tables {
        let n = lp.dump_cpu_sim_tables(dir).map_err(|e| e.to_string())?;
        eprintln!(
            "pack-linears: wrote the tables of {n} projections to {}",
            dir.display()
        );
        return Ok(());
    }
    if serve {
        let stdin = std::io::stdin();
        let stdout = std::io::stdout();
        let mut out = BufWriter::new(stdout.lock());
        let served = aries_ext::pack_linears::serve(&mut lp, &mut stdin.lock(), &mut out)
            .map_err(|e| e.to_string())?;
        eprintln!(
            "pack-linears: served {served} requests ({} NPU ms)",
            lp.npu_ns() / 1_000_000
        );
        return Ok(());
    }
    let (Some(name), Some(input), Some(output)) = (name, input, output) else {
        return Err(
            "pack-linears needs --list, --serve, or --name with --input and --output".into(),
        );
    };
    let info = lp
        .infos()
        .into_iter()
        .find(|i| i.name == name)
        .ok_or_else(|| format!("no projection {name}"))?;
    let raw = std::fs::read(input).map_err(|e| format!("reading {}: {e}", input.display()))?;
    if raw.len() % (4 * info.k) != 0 || raw.is_empty() {
        return Err(format!(
            "{}: not a whole number of K = {} rows",
            input.display(),
            info.k
        ));
    }
    let x: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    let rows = x.len() / info.k;
    let mut y = vec![0.0f32; rows * info.n];
    lp.run(name, rows, &x, &mut y).map_err(|e| e.to_string())?;
    let bytes: Vec<u8> = y.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(output, bytes).map_err(|e| format!("writing {}: {e}", output.display()))?;
    eprintln!(
        "pack-linears: {name} {rows} x {} -> {} x {}",
        info.k, rows, info.n
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_pack_onnx(
    pack: &Path,
    input_paths: &[PathBuf],
    device: &Path,
    mock: bool,
    cpu_sim: bool,
    banks: usize,
    timeout_ms: u32,
    use_mmap_imem: bool,
    warmup: usize,
    iters: usize,
    out_npy: Option<&Path>,
    out_dir: Option<&Path>,
    json: bool,
) -> Result<(), String> {
    let backend = if cpu_sim {
        PackBackend::CpuSim
    } else if mock {
        PackBackend::Mock
    } else {
        PackBackend::Device(device.to_path_buf())
    };
    let backend_name = match &backend {
        PackBackend::CpuSim => "cpu-sim",
        PackBackend::Mock => "mock",
        PackBackend::Device(_) => "device",
    };
    let opts = PackLlmOptions {
        backend,
        num_banks: banks,
        timeout_ms,
        use_mmap_imem,
        ..PackLlmOptions::default()
    };
    let mut runner = OnnxPackRunner::load(pack, opts).map_err(|e| e.to_string())?;
    let in_infos = runner.input_infos().to_vec();
    let out_infos = runner.output_infos().to_vec();

    // Load inputs (or synthesize deterministic non-zero tensors if omitted).
    let mut per_input_flat: Vec<Vec<f32>> = Vec::with_capacity(in_infos.len());
    let mut num_frames = 1usize;
    if input_paths.is_empty() {
        for (idx, info) in in_infos.iter().enumerate() {
            let n: usize = info.shape.iter().product();
            let mut v = Vec::with_capacity(n);
            let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ ((idx as u64 + 1) * 0xBF58_476D_1CE4_E5B9);
            for _ in 0..n {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
                v.push((u - 0.5) * 2.0);
            }
            per_input_flat.push(v);
        }
    } else {
        if input_paths.len() != in_infos.len() {
            return Err(format!(
                "pack expects {} input(s) ({:?}), got {}",
                in_infos.len(),
                in_infos.iter().map(|i| i.name.as_str()).collect::<Vec<_>>(),
                input_paths.len()
            ));
        }
        let mut inferred_frames: Option<usize> = None;
        for (p, info) in input_paths.iter().zip(in_infos.iter()) {
            let expected: usize = info.shape.iter().product();
            let all = load_npy_f32_all(p)?;
            if expected == 0 || !all.len().is_multiple_of(expected) {
                return Err(format!(
                    "{}: element count {} is not a multiple of input {:?} shape {:?} ({})",
                    p.display(),
                    all.len(),
                    info.name,
                    info.shape,
                    expected
                ));
            }
            let f = all.len() / expected;
            if let Some(prev) = inferred_frames {
                if prev != f {
                    return Err(format!(
                        "{}: frame count {f} mismatches previous input frame count {prev}",
                        p.display()
                    ));
                }
            } else {
                inferred_frames = Some(f);
            }
            per_input_flat.push(all);
        }
        num_frames = inferred_frames.unwrap_or(1).max(1);
    }

    let frame_slices = |f_idx: usize| -> Vec<&[f32]> {
        in_infos
            .iter()
            .zip(per_input_flat.iter())
            .map(|(info, buf)| {
                let n: usize = info.shape.iter().product();
                &buf[f_idx * n..(f_idx + 1) * n]
            })
            .collect()
    };

    // Warmup on frame 0
    for _ in 0..warmup {
        let refs = frame_slices(0);
        let _ = runner.infer(&refs).map_err(|e| e.to_string())?;
    }

    let mut total_us_samples: Vec<f64> = Vec::new();
    let mut npu_wait_us_sum = 0.0f64;
    let mut npu_call_us_sum = 0.0f64;
    let mut host_us_sum = 0.0f64;
    let mut stacked_outs: Vec<Vec<f32>> = vec![Vec::new(); out_infos.len()];

    let reps = iters.max(1);
    for f_idx in 0..num_frames {
        let refs = frame_slices(f_idx);
        let mut last_res = None;
        for _ in 0..reps {
            let res = runner.infer(&refs).map_err(|e| e.to_string())?;
            total_us_samples.push(res.total_us);
            npu_wait_us_sum += res.npu_wait_us;
            npu_call_us_sum += res.npu_call_us;
            host_us_sum += res.host_us;
            last_res = Some(res);
        }
        if let Some(res) = last_res
            && (out_npy.is_some() || out_dir.is_some())
        {
            for (oi, out) in res.outputs.iter().enumerate() {
                stacked_outs[oi].extend_from_slice(&out.data);
            }
        }
    }

    if let Some(p) = out_npy
        && let Some(first_info) = out_infos.first()
    {
        let mut shape = Vec::new();
        if num_frames > 1 {
            shape.push(num_frames);
        }
        shape.extend_from_slice(&first_info.shape);
        write_npy_f32_file(p, &shape, &stacked_outs[0])?;
    }
    if let Some(dir) = out_dir {
        std::fs::create_dir_all(dir).map_err(|e| format!("creating {}: {e}", dir.display()))?;
        for (oi, info) in out_infos.iter().enumerate() {
            let clean: String = info
                .name
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '_' {
                        c
                    } else {
                        '_'
                    }
                })
                .collect();
            let fname = format!("{oi}_{clean}.npy");
            let mut shape = Vec::new();
            if num_frames > 1 {
                shape.push(num_frames);
            }
            shape.extend_from_slice(&info.shape);
            write_npy_f32_file(&dir.join(fname), &shape, &stacked_outs[oi])?;
        }
    }

    let n_runs = total_us_samples.len().max(1);
    let mean_total_ms = (total_us_samples.iter().sum::<f64>() / n_runs as f64) * 1e-3;
    let mut sorted = total_us_samples.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let median_total_ms = sorted[sorted.len() / 2] * 1e-3;
    let p95_total_ms = sorted[((sorted.len() * 95) / 100).min(sorted.len() - 1)] * 1e-3;
    let fps = if mean_total_ms > 0.0 {
        1000.0 / mean_total_ms
    } else {
        0.0
    };
    let mean_npu_wait_ms = (npu_wait_us_sum / n_runs as f64) * 1e-3;
    let mean_npu_call_ms = (npu_call_us_sum / n_runs as f64) * 1e-3;
    let mean_host_ms = (host_us_sum / n_runs as f64) * 1e-3;
    let plan = runner.plan();
    let npu_mac_pct = if plan.total_macs > 0 {
        100.0 * (plan.npu_macs as f64) / (plan.total_macs as f64)
    } else {
        0.0
    };
    let ddr_mib = (runner.ddr_allocated_bytes() as f64) / (1024.0 * 1024.0);

    if json {
        let val = serde_json::json!({
            "pack": pack.display().to_string(),
            "model_name": plan.model_name,
            "backend": backend_name,
            "load_ms": runner.load_ms(),
            "ddr_allocated_mib": ddr_mib,
            "npu_subgraphs": plan.npu_subgraphs,
            "host_ops": plan.host_ops,
            "npu_macs": plan.npu_macs,
            "total_macs": plan.total_macs,
            "npu_mac_pct": npu_mac_pct,
            "frames": num_frames,
            "iters": reps,
            "runs": n_runs,
            "mean_total_ms": mean_total_ms,
            "median_total_ms": median_total_ms,
            "p95_total_ms": p95_total_ms,
            "fps": fps,
            "mean_npu_wait_ms": mean_npu_wait_ms,
            "mean_npu_call_ms": mean_npu_call_ms,
            "mean_host_ms": mean_host_ms,
            "input_shapes": in_infos.iter().map(|i| &i.shape).collect::<Vec<_>>(),
            "output_shapes": out_infos.iter().map(|i| &i.shape).collect::<Vec<_>>(),
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&val).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "PackOnnx {} (backend={}, load={:.1} ms, DDR={:.2} MiB)",
            plan.model_name,
            backend_name,
            runner.load_ms(),
            ddr_mib
        );
        println!(
            "  NPU subgraphs: {} | Host ops: {} | NPU MACs: {:.2}M / {:.2}M ({:.2}%)",
            plan.npu_subgraphs,
            plan.host_ops,
            plan.npu_macs as f64 / 1e6,
            plan.total_macs as f64 / 1e6,
            npu_mac_pct
        );
        println!(
            "  Runs: {} ({} frame(s) x {} iters) | {:.2} FPS | mean={:.2} ms (med={:.2} ms, p95={:.2} ms) | npu_call={:.2} ms (wait={:.2} ms), host={:.2} ms",
            n_runs,
            num_frames,
            reps,
            fps,
            mean_total_ms,
            median_total_ms,
            p95_total_ms,
            mean_npu_call_ms,
            mean_npu_wait_ms,
            mean_host_ms,
        );
    }
    Ok(())
}

fn cmd_pack_probe(
    pack: &Path,
    names: &str,
    placement: Option<&Path>,
    write_placement: Option<&Path>,
    banks: usize,
    mut opts: aries_ext::ProbeOptions,
    json: bool,
) -> Result<(), String> {
    if let Some(out) = write_placement {
        let trace = aries_ext::trace_pack_placement(pack, banks).map_err(|e| e.to_string())?;
        let text = serde_json::to_string_pretty(&trace).map_err(|e| e.to_string())?;
        std::fs::write(out, text).map_err(|e| e.to_string())?;
        println!(
            "PLACEMENT_WRITTEN loads={} file={}",
            trace.loads.len(),
            out.display()
        );
        return Ok(());
    }
    if let Some(path) = placement {
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        opts.placement = Some(serde_json::from_str(&text).map_err(|e| e.to_string())?);
    }
    let names: Vec<String> = names
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect();
    let references_only = opts.write_reference;
    if names.is_empty() {
        return Err("--names is empty".into());
    }
    let report =
        aries_ext::probe_pack_projections(pack, &names, &opts).map_err(|e| e.to_string())?;
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        if let Some((phy, len)) = report.scratch {
            println!("PROBE_SCRATCH phy=0x{phy:010x} bytes={len}");
        }
        for r in &report.records {
            println!(
                "PROBE {} mode={} r{} rows={} k={} n={} npu_us={:.1} host_work_us={:.1} wall_us={:.1} dma_noise_bytes={} exact={} mismatches={} max_abs={} raw_mismatches={}",
                r.name,
                r.mode,
                r.repeat,
                r.rows,
                r.k,
                r.n,
                r.npu_us,
                r.host_work_us,
                r.wall_us,
                r.dma_noise_bytes,
                r.exact,
                r.mismatches,
                r.max_abs,
                r.raw_mismatches
            );
        }
    }
    match &report.stopped {
        Some(why) => Err(format!("PROBE_STOPPED: {why}")),
        None => {
            if !json {
                if references_only {
                    // Nothing ran on a device: no success marker.
                    println!("PROBE_REFERENCES_WRITTEN projections={}", names.len());
                } else {
                    println!("PROBE_ALL_EXACT records={}", report.records.len());
                }
            }
            Ok(())
        }
    }
}
