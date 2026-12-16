// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use super::profile::{ProfileArgs, ProfileSession};
use super::{open_runtime, parse_mode_opt};
use aries_ioctl::MockDevice;
use aries_rt::{
    AriesRuntime, GenerationParams, KvCacheState, LlmGenerationResult, LlmRunner, LoadedMemoryStats,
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
}

#[derive(Debug, Serialize)]
struct CacheProbe {
    addr: u64,
    nonzero_bytes: u64,
    byte_sum: u32,
    first_nonzero: Option<u64>,
    last_nonzero: Option<u64>,
}

fn probe_cache(rt: &AriesRuntime, runner: &LlmRunner) -> Result<Vec<CacheProbe>, String> {
    let mut probes = Vec::new();
    let mut buf = vec![0; 1024 * 1024];
    for region in runner.kv_cache().regions.iter().take(2) {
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
            rt.device()
                .dma_read(region.addr + offset, &mut buf[..len])
                .map_err(|e| e.to_string())?;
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
        let mock = self.mock.then(|| Arc::new(MockDevice::new()));
        let mut rt = if let Some(dev) = &mock {
            AriesRuntime::from_device(dev.clone())
        } else {
            open_runtime(&self.device, false)?
        };
        let prof_session = ProfileSession::start(&self.profile, &mut rt);
        let mut runner = LlmRunner::load(&rt, dir, mode).map_err(|e| e.to_string())?;
        if let Some(dev) = mock {
            let ids = runner
                .encode_prompt(&self.prompt)
                .map_err(|e| e.to_string())?;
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
        let generation = runner.generate(&self.prompt, &params).map_err(|e| {
            format!(
                "{} after {} cached tokens, {e}",
                runner.model().mode(),
                runner.kv_cache().seen_tokens
            )
        })?;
        let kv_probe = if self.probe_kv {
            probe_cache(&rt, &runner)?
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
