// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use super::profile::{ProfileArgs, ProfileSession};
use super::{open_runtime, parse_mode_opt};
use aries_ext::{
    AudioPackEncoder, EncodedAudioOutput, EncodedVisionOutput, MultimodalSpecialTokens,
    VisionPackEncoder, splice_multimodal_prompt,
};
use aries_ioctl::MockDevice;
use aries_rt::{
    AriesRuntime, AudioWaveform, GenerationParams, KvCacheState, LlmGenerationResult, LlmRunner,
    LoadedMemoryStats, RgbImage,
};
use clap::Args;
use serde::Serialize;
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Args)]
pub(super) struct LlmArgs {
    /// Directory containing config.json, decoder.mxq, embeddings and tokenizer.json
    #[arg(
        long,
        required_unless_present = "bundle_dir",
        conflicts_with = "bundle_dir"
    )]
    model: Option<PathBuf>,
    #[arg(hide = true)]
    bundle_dir: Option<PathBuf>,
    #[arg(long, default_value = "/dev/aries0")]
    device: PathBuf,
    /// Simulate logits by echoing the last prompt ID. No NPU computation.
    #[arg(long)]
    mock: bool,
    #[arg(long)]
    mode: Option<String>,
    /// Raw text without chat formatting
    #[arg(long, default_value = "Hello from ARIES open runtime")]
    prompt: String,
    /// Text-only: feed these prompt IDs instead of tokenizing --prompt. A file holding either
    /// whitespace- or comma-separated integers, or JSON with an "ids" array.
    #[arg(long, value_name = "FILE", conflicts_with_all = ["vision_pack", "audio_pack"])]
    prompt_ids: Option<PathBuf>,
    /// Keep decoding past end-of-sequence IDs until --max-new (fixed-length benchmarks)
    #[arg(long)]
    ignore_eos: bool,
    /// Text-only scoring instead of generation: feed --prompt-ids one per step from an empty
    /// cache and write each step's logits to this new file as little-endian f32 rows [T, vocab]
    #[arg(long, value_name = "FILE", requires = "prompt_ids", conflicts_with_all = ["vision_pack", "audio_pack"])]
    eval_logits_out: Option<PathBuf>,
    /// Optional multimodal vision sidecar .mxqpack (Qwen3-VL, Qwen2.5-VL, Qwen2-VL)
    #[arg(long)]
    vision_pack: Option<PathBuf>,
    /// Input RGB image (.ppm or uncompressed 24/32-bit .bmp) for --vision-pack (synthetic if omitted)
    #[arg(long)]
    image: Option<PathBuf>,
    /// Optional multimodal audio sidecar .mxqpack (Qwen3-ASR / Whisper mel)
    #[arg(long)]
    audio_pack: Option<PathBuf>,
    /// Input WAV audio file (PCM16/F32) for --audio-pack (synthetic 1s tone if omitted)
    #[arg(long)]
    audio: Option<PathBuf>,
    /// Optional dynamic-vision max pixel budget override for --vision-pack
    #[arg(long)]
    max_pixels: Option<usize>,
    /// Maximum output IDs including EOS. Zero loads and tokenizes without dispatch.
    #[arg(long, visible_alias = "max-tokens", default_value_t = 16)]
    max_new: usize,
    /// Zero selects greedy decoding
    #[arg(long, default_value_t = 0.0)]
    temperature: f32,
    /// Read back the first two @CAD ranges after generation, outside the timers
    #[arg(long)]
    probe_kv: bool,
    #[command(flatten)]
    profile: ProfileArgs,
    #[arg(long)]
    json: bool,
}

#[derive(Serialize)]
pub(super) struct Report {
    backend: &'static str,
    #[serde(flatten)]
    generation: LlmGenerationResult,
    memory: LoadedMemoryStats,
    kv_cache: KvCacheState,
    kv_probe: Vec<CacheProbe>,
    #[serde(skip_serializing_if = "Option::is_none")]
    vision_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    vision_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    audio_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    audio_ms: Option<f64>,
}

#[derive(Debug, Serialize)]
struct CacheProbe {
    addr: u64,
    nonzero_bytes: u64,
    byte_sum: u32,
    first_nonzero: Option<u64>,
    last_nonzero: Option<u64>,
}

fn probe_cache(runner: &LlmRunner) -> aries_rt::Result<Vec<CacheProbe>> {
    let mut probes = Vec::new();
    let mut buf = vec![0; 1024 * 1024];
    for (index, region) in runner.kv_cache().regions.iter().take(2).enumerate() {
        let mut probe = CacheProbe {
            addr: region.addr,
            nonzero_bytes: 0,
            byte_sum: 0,
            first_nonzero: None,
            last_nonzero: None,
        };
        let mut offset = 0;
        while offset < region.byte_size {
            let len = (region.byte_size - offset).min(buf.len() as u64) as usize;
            runner.read_kv_cache(index, offset, &mut buf[..len])?;
            for (i, &byte) in buf[..len].iter().enumerate() {
                if byte != 0 {
                    probe.nonzero_bytes += 1;
                    probe.byte_sum = probe.byte_sum.wrapping_add(u32::from(byte));
                    probe.first_nonzero.get_or_insert(offset + i as u64);
                    probe.last_nonzero = Some(offset + i as u64);
                }
            }
            offset += len as u64;
        }
        probes.push(probe);
    }
    Ok(probes)
}

/// Prompt IDs from a file: JSON with an "ids" array, or integers separated by commas or whitespace.
pub(super) fn read_prompt_ids(path: &std::path::Path) -> Result<Vec<u32>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("reading prompt ids {}: {e}", path.display()))?;
    let ids: Vec<u32> = if text.trim_start().starts_with('{') {
        let v: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| format!("prompt ids {}: {e}", path.display()))?;
        v.get("ids")
            .and_then(|a| a.as_array())
            .ok_or_else(|| format!("prompt ids {}: no \"ids\" array", path.display()))?
            .iter()
            .map(|x| {
                x.as_u64()
                    .and_then(|n| u32::try_from(n).ok())
                    .ok_or_else(|| format!("prompt ids {}: bad id {x}", path.display()))
            })
            .collect::<Result<_, _>>()?
    } else {
        text.split(|c: char| c == ',' || c.is_whitespace())
            .filter(|t| !t.is_empty())
            .map(|t| {
                t.parse::<u32>()
                    .map_err(|e| format!("prompt ids {}: bad id {t:?}: {e}", path.display()))
            })
            .collect::<Result<_, _>>()?
    };
    if ids.is_empty() {
        return Err(format!("prompt ids {}: empty", path.display()));
    }
    Ok(ids)
}

/// Score `ids` teacher-forced and write the logits rows to `out` (created new, never overwritten).
/// The report carries the ids as prompt tokens, no generated tokens, and one "score" step per id.
fn score_ids_to_file(
    runner: &mut LlmRunner,
    prompt: &str,
    ids: Vec<u32>,
    out: &std::path::Path,
) -> Result<LlmGenerationResult, String> {
    use std::io::Write;
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(out)
        .map_err(|e| format!("eval logits {}: {e}", out.display()))?;
    let mut w = std::io::BufWriter::with_capacity(1 << 22, file);
    let start = std::time::Instant::now();
    let mut bytes = Vec::new();
    let steps = runner
        .score_ids(&ids, |_, logits| {
            bytes.clear();
            bytes.extend(logits.iter().flat_map(|v| v.to_le_bytes()));
            w.write_all(&bytes).map_err(aries_rt::RuntimeError::from)
        })
        .map_err(|e| {
            format!(
                "{} scoring after {} cached tokens, {e}",
                runner.model().mode(),
                runner.kv_cache().seen_tokens
            )
        })?;
    w.flush()
        .map_err(|e| format!("eval logits {}: {e}", out.display()))?;
    Ok(LlmGenerationResult {
        prompt: prompt.into(),
        prompt_tokens: ids,
        generated_tokens: Vec::new(),
        generated_text: String::new(),
        ttft_ms: 0.0,
        prefill_ms: start.elapsed().as_secs_f64() * 1000.0,
        decode_ms: 0.0,
        decode_tok_per_sec: 0.0,
        core_mode: runner.model().mode(),
        kv_cache_buffers: runner.kv_cache().num_buffers,
        steps,
    })
}

impl LlmArgs {
    pub(super) fn execute(&self) -> Result<Report, String> {
        let dir = self
            .model
            .as_ref()
            .or(self.bundle_dir.as_ref())
            .ok_or("missing model directory")?;
        let mode = parse_mode_opt(&self.mode)?;
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err("temperature must be finite and non-negative".into());
        }
        if self.image.is_some() && self.vision_pack.is_none() {
            return Err("--image requires --vision-pack <path>".into());
        }
        if self.audio.is_some() && self.audio_pack.is_none() {
            return Err("--audio requires --audio-pack <path>".into());
        }
        let mock = self.mock.then(|| Arc::new(MockDevice::new()));
        let mut rt = if let Some(dev) = &mock {
            AriesRuntime::from_device(dev.clone())
        } else {
            open_runtime(&self.device, false)?
        };
        let prof_session = ProfileSession::start(&self.profile, &mut rt);

        // Encode multimodal sidecars BEFORE loading the LLM so peak NPU DDR stays max(mm, llm).
        let encoded_vision: Option<EncodedVisionOutput> = if let Some(ref vp) = self.vision_pack {
            let enc = VisionPackEncoder::load(&rt, vp, mode).map_err(|e| e.to_string())?;
            let img = match &self.image {
                Some(p) => RgbImage::from_file(p).map_err(|e| e.to_string())?,
                None => RgbImage::synthetic(128, 128),
            };
            Some(
                enc.encode_image(&img, self.max_pixels)
                    .map_err(|e| e.to_string())?,
            )
        } else {
            None
        };
        let encoded_audio: Option<EncodedAudioOutput> = if let Some(ref ap) = self.audio_pack {
            let enc = AudioPackEncoder::load(&rt, ap, mode).map_err(|e| e.to_string())?;
            let wf = match &self.audio {
                Some(p) => AudioWaveform::from_wav_file(p).map_err(|e| e.to_string())?,
                None => AudioWaveform::synthetic_sine(1.0, 440.0),
            };
            Some(enc.encode_waveform(&wf).map_err(|e| e.to_string())?)
        } else {
            None
        };
        let prompt_ids = self
            .prompt_ids
            .as_deref()
            .map(read_prompt_ids)
            .transpose()?;
        let mut runner = LlmRunner::load(&rt, dir, mode).map_err(|e| e.to_string())?;
        runner.set_ignore_eos(self.ignore_eos);
        if let Some(dev) = mock {
            let ids = match &prompt_ids {
                Some(ids) => ids.clone(),
                None => runner
                    .encode_prompt(&self.prompt)
                    .map_err(|e| e.to_string())?,
            };
            let id = *ids.last().ok_or("empty prompt")? as usize;
            let model = runner.model();
            let desc = &model.output_descs()[0];
            let addr = model.translate_addr(
                desc.addr_for_mode(model.mode())
                    .ok_or("missing logits address")?,
            );
            let mut raw = vec![0u8; desc.padded_elements().max(desc.logical_elements())];
            if let Some(sg) = &desc.sg_map
                && (sg.src_offsets != sg.dst_offsets || sg.max_src_end() > raw.len())
            {
                return Err("mock echo requires an identity output gather".into());
            }
            raw[id] = 127;
            dev.set_compute_hook(Arc::new(move |_, _, mem| mem.write(addr, &raw)));
        }
        let params = GenerationParams {
            max_new_tokens: self.max_new,
            temperature: self.temperature,
            ..Default::default()
        };
        let memory = runner.model().memory_stats().clone();
        if self.probe_kv {
            eprintln!("Loaded {memory:?}");
        }
        let generation = if let Some(out) = &self.eval_logits_out {
            let ids = prompt_ids.ok_or("--eval-logits-out requires --prompt-ids")?;
            score_ids_to_file(&mut runner, &self.prompt, ids, out)?
        } else if encoded_vision.is_some() || encoded_audio.is_some() {
            let prompt_ids = runner
                .encode_prompt(&self.prompt)
                .map_err(|e| e.to_string())?;
            let hidden = runner.hidden_size();
            let vocab = runner.config().vocab_size.unwrap_or(151_936) as u32;
            let clamp_tok = |id: u32| if id < vocab { id } else { 0 };
            let special = MultimodalSpecialTokens {
                vision_start_id: clamp_tok(
                    runner.config().vision_start_token_id.unwrap_or(151_652),
                ),
                vision_end_id: clamp_tok(runner.config().vision_end_token_id.unwrap_or(151_653)),
                image_pad_id: clamp_tok(runner.config().image_token_id.unwrap_or(151_655)),
                audio_start_id: clamp_tok(151_669),
                audio_end_id: clamp_tok(151_670),
                audio_pad_id: clamp_tok(151_676),
            };
            let splice = splice_multimodal_prompt(
                &[],
                &prompt_ids,
                encoded_vision.as_ref(),
                encoded_audio.as_ref(),
                hidden,
                special,
                |ids| {
                    runner
                        .lookup_embeddings(ids)
                        .map_err(aries_ext::ExtRuntimeError::Runtime)
                },
            )
            .map_err(|e| e.to_string())?;
            runner
                .generate_from_embeddings(
                    &self.prompt,
                    splice.prompt_tokens,
                    &splice.embeddings,
                    &params,
                )
                .map_err(|e| {
                    format!(
                        "{} after {} cached tokens, {e}",
                        runner.model().mode(),
                        runner.kv_cache().seen_tokens
                    )
                })?
        } else if let Some(ids) = prompt_ids {
            runner
                .generate_ids(&self.prompt, ids, &params)
                .map_err(|e| {
                    format!(
                        "{} after {} cached tokens, {e}",
                        runner.model().mode(),
                        runner.kv_cache().seen_tokens
                    )
                })?
        } else {
            runner.generate(&self.prompt, &params).map_err(|e| {
                format!(
                    "{} after {} cached tokens, {e}",
                    runner.model().mode(),
                    runner.kv_cache().seen_tokens
                )
            })?
        };
        let kv_probe = if self.probe_kv {
            probe_cache(&runner).map_err(|e| e.to_string())?
        } else {
            Vec::new()
        };
        if let Some(session) = prof_session {
            session.finish(self.json)?;
        }
        Ok(Report {
            backend: rt.device().backend_name(),
            generation,
            memory,
            kv_cache: runner.kv_cache().clone(),
            kv_probe,
            vision_tokens: encoded_vision.as_ref().map(|v| v.num_tokens),
            vision_ms: encoded_vision.as_ref().map(|v| v.vision_ms),
            audio_tokens: encoded_audio.as_ref().map(|a| a.num_tokens),
            audio_ms: encoded_audio.as_ref().map(|a| a.audio_ms),
        })
    }
}

pub(super) fn run(args: LlmArgs) -> Result<(), String> {
    let report = args.execute()?;
    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        let result = &report.generation;
        println!(
            "{} {} | {} KV buffers, {} bytes",
            report.backend, result.core_mode, result.kv_cache_buffers, report.kv_cache.total_bytes
        );
        if let (Some(vt), Some(vms)) = (report.vision_tokens, report.vision_ms) {
            println!("Vision pack:    {vt} tokens in {vms:.2} ms");
        }
        if let (Some(at), Some(ams)) = (report.audio_tokens, report.audio_ms) {
            println!("Audio pack:     {at} tokens in {ams:.2} ms");
        }
        println!("Prompt IDs:     {:?}", result.prompt_tokens);
        println!("Generated IDs:  {:?}", result.generated_tokens);
        println!("Generated text: {:?}", result.generated_text);
        println!(
            "Timing:         TTFT {:.3} ms | prefill {:.3} ms | decode {:.3} ms ({:.2} tokens/s)",
            result.ttft_ms, result.prefill_ms, result.decode_ms, result.decode_tok_per_sec
        );
        for probe in report.kv_probe {
            println!("{probe:?}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm_tests::Fixture;

    #[test]
    fn dma_fault_kv_probe_reaches_the_model_guard() {
        let fixture = Fixture::new();
        for uncertain in [false, true] {
            let mock = Arc::new(MockDevice::with_strict_dma());
            let rt = AriesRuntime::from_device(mock.clone());
            let runner = LlmRunner::load(&rt, &fixture.0, None).unwrap();
            let before = mock.stats();
            if uncertain {
                mock.fail_dma_stop_after(1);
            } else {
                mock.timeout_dma_after(1);
            }
            let err = probe_cache(&runner).unwrap_err();
            assert!(
                matches!(&err, aries_rt::RuntimeError::Ioctl(e) if e.dma_uncertain() == uncertain)
            );
            let message = err.to_string();
            assert!(
                message.contains("KV cache region 1") && message.contains("DMA_TRANSACTION"),
                "{message}"
            );
            let stats = mock.stats();
            assert_eq!(stats.dma_reads, before.dma_reads + 1);
            assert_eq!(stats.dma_inflight, usize::from(uncertain));
            assert_eq!(
                stats.dma_host_releases,
                before.dma_host_releases + 1 + u64::from(!uncertain)
            );
            if uncertain {
                let err = probe_cache(&runner).unwrap_err();
                assert!(err.to_string().contains("poisoned"), "{err}");
                assert_eq!(mock.stats().dma_pin_attempts, stats.dma_pin_attempts);
            } else {
                assert_eq!(probe_cache(&runner).unwrap().len(), 2);
            }
            drop(runner);
            assert_eq!(
                mock.ddr_free_attempts(),
                if uncertain { 0 } else { stats.ddr_alloc_count }
            );
            assert_eq!(mock.stats().ddr_free_count, mock.ddr_free_attempts());
        }
    }
}
