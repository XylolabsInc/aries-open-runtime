// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Autoregressive LLM runner for Hugging Face `mobilint/*-aries-rb` bundles.

mod plan;

use crate::engine::{AriesRuntime, LoadedModel};
use crate::error::{Result, RuntimeError};
use crate::memory::PinnedHostBuffer;
use crate::safetensors::SafeTensorsReader;
use crate::scheduler::CoreLease;
use crate::tokenizer::SimpleTokenizer;
use aries_ioctl::{AriesDevice, DmaDirection};
use aries_mxq::{CoreMode, HfAriesConfig, MxqPackage, RmiEntry};
use plan::DecoderPlan;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

/// Pre-computed BAR4 dynamic register template avoiding per-token env lookups and heap allocs.
pub(crate) struct DynRegPlan {
    id2_is_cache_pos: bool,
    slots: Vec<(u64, u32)>, // (bar4_addr, rmi_id: 1=seq_len, 2=total_pos, other=0)
}

impl DynRegPlan {
    pub(crate) fn new(mode: CoreMode, rmi: &[RmiEntry]) -> Self {
        let id2_is_cache_pos = std::env::var_os("ARIES_ID2_IS_CACHE_POS").is_some();
        let legacy_extended = rmi.len() > 4;
        let mut slots = Vec::new();
        let push_base = |base: u64, out: &mut Vec<(u64, u32)>| {
            if rmi.is_empty() {
                out.extend_from_slice(&[(base, 0), (base + 4, 0), (base + 8, 1), (base + 12, 2)]);
                return;
            }
            for entry in rmi {
                if legacy_extended && !matches!(entry.id, 1 | 2 | 16 | 17) {
                    continue;
                }
                let kind = match entry.id {
                    1 => 1,
                    2 => 2,
                    _ => 0,
                };
                out.push((base + u64::from(entry.index) * 4, kind));
            }
        };

        if let Ok(raw) = std::env::var("ARIES_DYN_REG_BASE") {
            let s = raw.trim().trim_start_matches("0x").trim_start_matches("0X");
            if s.is_empty() || s == "0" || s.eq_ignore_ascii_case("none") {
                return Self {
                    id2_is_cache_pos,
                    slots,
                };
            }
            if let Ok(base) = u64::from_str_radix(s, 16) {
                push_base(base, &mut slots);
                return Self {
                    id2_is_cache_pos,
                    slots,
                };
            }
        }

        let bases: &[u64] = if legacy_extended {
            match mode {
                CoreMode::Single => &[0x1_00c0_0000],
                CoreMode::Global4 | CoreMode::Multi => &[
                    0x1_00c0_0000,
                    0x1_01c0_0000,
                    0x1_02c0_0000,
                    0x1_03c0_0000,
                    0x1_08c0_0000,
                ],
                CoreMode::Global8 => &[
                    0x1_00c0_0000,
                    0x1_01c0_0000,
                    0x1_02c0_0000,
                    0x1_03c0_0000,
                    0x1_08c0_0000,
                    0x1_10c0_0000,
                    0x1_11c0_0000,
                    0x1_12c0_0000,
                    0x1_13c0_0000,
                    0x1_18c0_0000,
                ],
            }
        } else {
            match mode {
                CoreMode::Single => &[0x1_00c0_0000],
                CoreMode::Global4 | CoreMode::Multi => &[0x1_08c0_0000],
                CoreMode::Global8 => &[0x1_08c0_0000, 0x1_18c0_0000],
            }
        };
        slots.reserve(bases.len() * 4);
        for &base in bases {
            push_base(base, &mut slots);
        }
        Self {
            id2_is_cache_pos,
            slots,
        }
    }

    #[inline]
    pub(crate) fn fill_into(&self, seq_len: u32, cache_pos: u32, out: &mut Vec<(u64, u32)>) {
        let total_pos = if self.id2_is_cache_pos {
            cache_pos
        } else {
            cache_pos.saturating_add(seq_len)
        };
        out.clear();
        out.reserve(self.slots.len());
        for &(addr, kind) in &self.slots {
            let val = match kind {
                1 => seq_len,
                2 => total_pos,
                _ => 0,
            };
            out.push((addr, val));
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationParams {
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
}

impl Default for GenerationParams {
    fn default() -> Self {
        Self {
            max_new_tokens: 32,
            temperature: 0.0,
            top_k: 40,
            top_p: 0.95,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmStepTrace {
    pub phase: String,
    pub seq_len: usize,
    pub cache_pos: usize,
    pub variant: Option<String>,
    pub variant_idx: u32,
    pub logits_min: f32,
    pub logits_max: f32,
    pub elapsed_us: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmGenerationResult {
    pub prompt: String,
    pub prompt_tokens: Vec<u32>,
    pub generated_tokens: Vec<u32>,
    pub generated_text: String,
    pub ttft_ms: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub decode_tok_per_sec: f64,
    pub core_mode: CoreMode,
    pub kv_cache_buffers: usize,
    pub steps: Vec<LlmStepTrace>,
}

/// Relocated `@CAD` KV-cache range owned by the loaded model's DDR allocation.
#[derive(Debug, Clone, Serialize)]
pub struct KvRegion {
    pub addr: u64,
    pub byte_size: u64,
}

pub(crate) const KV_CLEAR_CHUNK_BYTES: usize = 1024 * 1024;

impl KvRegion {
    pub(crate) fn clear(&self, model: &LoadedModel, zeros: &PinnedHostBuffer) -> Result<()> {
        model.guard_dma("clearing the KV cache", || {
            let mut offset = 0u64;
            while offset < self.byte_size {
                let len = (self.byte_size - offset).min(zeros.len() as u64) as usize;
                zeros.write_to_npu(self.addr + offset, len)?;
                offset += len as u64;
            }
            Ok(())
        })
    }
}

/// On-chip KV cache residency state tracked across `@CAD` buffers.
#[derive(Debug, Clone, Serialize)]
pub struct KvCacheState {
    pub num_buffers: usize,
    pub total_bytes: u64,
    pub max_seq_len: usize,
    pub seen_tokens: usize,
    pub regions: Vec<KvRegion>,
}

fn invalid(message: impl Into<String>) -> RuntimeError {
    RuntimeError::InvalidConfig(message.into())
}

fn parse_eos_value(value: Option<&serde_json::Value>) -> Result<Vec<u32>> {
    match value {
        None => Ok(Vec::new()),
        Some(v) if v.is_null() => Ok(Vec::new()),
        Some(v) if v.is_array() => Ok(serde_json::from_value(v.clone())?),
        Some(v) => Ok(vec![serde_json::from_value(v.clone())?]),
    }
}

fn eos_ids(package: &MxqPackage, config: &HfAriesConfig) -> Result<Vec<u32>> {
    // Union HF generation_config.json EOS IDs (e.g. <|im_end|>=27 on A.X-3.1-Light) with
    // config.json EOS IDs (e.g. <|endoftext|>=0) so both chat and base completions stop cleanly.
    let generation = match &package.generation_config {
        Some(path) => serde_json::from_slice(&std::fs::read(path)?)?,
        None => serde_json::Value::Null,
    };
    let mut ids = parse_eos_value(generation.get("eos_token_id"))?;
    for id in parse_eos_value(config.eos_token_id.as_ref())? {
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    Ok(ids)
}

/// Autoregressive batch-one LLM runner consuming `HF_RUNTIME_MANIFEST.json`, `config.json`,
/// `generation_config.json`, `decoder.mxq`, `model.safetensors`, and `tokenizer.json`.
pub struct LlmRunner {
    package: MxqPackage,
    config: HfAriesConfig,
    model: Arc<LoadedModel>,
    device: Arc<dyn AriesDevice>,
    embeddings: SafeTensorsReader,
    embedding_name: String,
    tokenizer: SimpleTokenizer,
    eos_ids: Vec<u32>,
    /// Keep decoding past an end-of-sequence id until `max_new_tokens` (benchmarks with a fixed length).
    ignore_eos: bool,
    plan: DecoderPlan,
    dyn_regs: DynRegPlan,
    reg_scratch: Vec<(u64, u32)>,
    embed_buf: Vec<f32>,
    logits_buf: Vec<f32>,
    zero_dma_buf: Option<PinnedHostBuffer>,
    cache_dirty: bool,
}

impl LlmRunner {
    pub fn load<P: AsRef<Path>>(
        runtime: &AriesRuntime,
        bundle_dir: P,
        mode_override: Option<CoreMode>,
    ) -> Result<Self> {
        let package = MxqPackage::open(bundle_dir)?;
        let config = package
            .config
            .as_ref()
            .ok_or_else(|| invalid("missing config.json"))?
            .effective_text_config();
        let manifest = package.manifest.as_ref();
        let profile = manifest.and_then(|m| m.profile.as_ref());
        let placement = manifest.and_then(|m| m.runtime_placement.as_ref());
        if config.max_batch_size.is_some_and(|n| n != 1)
            || config
                .target_device
                .as_deref()
                .is_some_and(|d| d != "aries-rb")
            || profile
                .and_then(|p| p.target_device.as_deref())
                .is_some_and(|d| d != "aries-rb")
        {
            return Err(invalid("expected a batch-one aries-rb package"));
        }

        let mode = match mode_override {
            Some(mode) => mode,
            None => {
                let name = config
                    .core_mode
                    .as_deref()
                    .or_else(|| placement.and_then(|p| p.core_mode.as_deref()))
                    .unwrap_or("global8");
                CoreMode::from_str_name(name)
                    .ok_or_else(|| invalid(format!("invalid core mode {name}")))?
            }
        };

        let hidden = config
            .hidden_size
            .filter(|&n| n > 0)
            .ok_or_else(|| invalid("invalid hidden_size"))?;
        let vocab = config
            .vocab_size
            .filter(|&n| n > 0)
            .ok_or_else(|| invalid("invalid vocab_size"))?;

        let embeddings = SafeTensorsReader::open(
            package
                .embedding_safetensors
                .as_ref()
                .ok_or_else(|| invalid("missing embedding safetensors"))?,
        )?;
        let embedding_name = embeddings
            .find_embedding_tensor()
            .ok_or_else(|| invalid("missing F32/F16/BF16 token embedding table"))?
            .to_owned();
        if !embeddings
            .tensor_meta(&embedding_name)
            .is_some_and(|m| m.shape == [vocab, hidden])
        {
            return Err(invalid("embedding shape must be [vocab_size, hidden_size]"));
        }

        let tokenizer = if let Some(ref tj) = package.tokenizer_json {
            SimpleTokenizer::from_hf_json(tj)?
        } else if let (Some(vj), Some(mt)) = (&package.vocab_json, &package.merges_txt) {
            SimpleTokenizer::from_vocab_and_merges(
                vj,
                mt,
                package.tokenizer_config_json.as_deref(),
            )?
        } else {
            return Err(invalid("missing tokenizer.json or vocab.json/merges.txt"));
        };
        let eos_ids = eos_ids(&package, &config)?;
        if tokenizer.max_id() as usize >= vocab
            || eos_ids
                .iter()
                .chain(&config.bos_token_id)
                .any(|&id| id as usize >= vocab)
        {
            return Err(invalid("tokenizer or special token ID exceeds vocabulary"));
        }

        let (model, mut plan) =
            runtime.load_checked(&package.mxq_path, Some(mode), |archive, mode| {
                let plan = DecoderPlan::validate(archive, &config, mode, hidden, vocab)?;
                Ok(plan)
            })?;
        for region in &mut plan.cache.regions {
            region.addr = model.translate_addr(region.addr);
        }

        let dyn_regs = DynRegPlan::new(model.mode(), model.rmi_entries());
        let reg_scratch = Vec::with_capacity(dyn_regs.slots.len());
        let mut runner = Self {
            package,
            config,
            model,
            device: runtime.device().clone(),
            embeddings,
            embedding_name,
            tokenizer,
            eos_ids,
            ignore_eos: false,
            plan,
            dyn_regs,
            reg_scratch,
            embed_buf: Vec::with_capacity(hidden),
            logits_buf: vec![0.0f32; vocab],
            zero_dma_buf: None,
            cache_dirty: true,
        };
        runner.reset_cache()?;
        Ok(runner)
    }

    pub fn package(&self) -> &MxqPackage {
        &self.package
    }

    pub fn config(&self) -> &HfAriesConfig {
        &self.config
    }

    pub fn model(&self) -> &Arc<LoadedModel> {
        &self.model
    }

    pub fn tokenizer(&self) -> &SimpleTokenizer {
        &self.tokenizer
    }

    pub fn hidden_size(&self) -> usize {
        self.config.hidden_size.unwrap_or(0)
    }

    pub fn lookup_embeddings(&self, token_ids: &[u32]) -> Result<Vec<f32>> {
        let _pg = aries_prof::TraceGuard::host_op(
            self.model.profiler().map(Arc::as_ref),
            self.model.model_name(),
            "embed_lookup",
            token_ids.len().saturating_mul(self.hidden_size()),
        );
        self.embeddings
            .read_embedding_rows(&self.embedding_name, token_ids)
    }

    pub fn kv_cache(&self) -> &KvCacheState {
        &self.plan.cache
    }

    /// Read bytes from one translated KV-cache region using the model's DMA fault guard.
    pub fn read_kv_cache(&self, region_index: usize, offset: u64, dst: &mut [u8]) -> Result<()> {
        let region = self
            .plan
            .cache
            .regions
            .get(region_index)
            .ok_or_else(|| invalid(format!("unknown KV cache region {region_index}")))?;
        let addr = region
            .addr
            .checked_add(offset)
            .filter(|_| offset <= region.byte_size && dst.len() as u64 <= region.byte_size - offset)
            .ok_or_else(|| invalid(format!("read exceeds KV cache region {region_index}")))?;
        self.model.guard_dma("reading the KV cache", || {
            self.device.dma_read(addr, dst).map_err(|e| {
                e.with_context(format!(
                    "reading KV cache region {region_index} at 0x{addr:x}"
                ))
                .into()
            })
        })
    }

    /// Clear only the active mode's translated `@CAD` ranges using one cached 1 MiB pre-pinned
    /// zero buffer (eliminating per-turn IOMMU pin/unpin churn).
    pub fn reset_cache(&mut self) -> Result<()> {
        self.model.check_device_fault("clearing the KV cache")?;
        if self.zero_dma_buf.is_none() {
            self.zero_dma_buf = Some(PinnedHostBuffer::new(
                self.device.clone(),
                KV_CLEAR_CHUNK_BYTES,
                DmaDirection::ToDevice,
            )?);
        }
        let total_clear_bytes: usize = self
            .plan
            .cache
            .regions
            .iter()
            .map(|r| r.byte_size as usize)
            .sum();
        let _pg = aries_prof::TraceGuard::dma_h2d(
            self.model.profiler().map(Arc::as_ref),
            self.model.model_name(),
            total_clear_bytes,
            aries_prof::DmaTransferKind::Pinned,
        );
        let zeros = self
            .zero_dma_buf
            .as_ref()
            .expect("zero_dma_buf initialized");
        for region in &self.plan.cache.regions {
            region.clear(&self.model, zeros)?;
        }
        self.plan.cache.seen_tokens = 0;
        self.cache_dirty = false;
        Ok(())
    }

    /// Encode raw prompt text with single-input `tokenizer.json` rules (no implicit chat template).
    pub fn encode_prompt(&self, prompt: &str) -> Result<Vec<u32>> {
        let mut ids = self.tokenizer.encode(prompt)?;
        if ids.is_empty() {
            ids.push(
                self.config
                    .bos_token_id
                    .ok_or_else(|| invalid("empty prompt without begin-of-sequence token"))?,
            );
        }
        Ok(ids)
    }

    fn select_variant_for(
        &self,
        seq_len: usize,
        cache_pos: usize,
    ) -> Result<(Option<u32>, u32, Option<String>)> {
        match &self.plan.variants {
            Some(table) => {
                if let Some(v) = table.select(seq_len as u64, cache_pos as u64) {
                    Ok((Some(v.variant_idx), v.variant_idx, Some(v.name.clone())))
                } else if self.plan.has_fallback_variant {
                    let tail = table.variants.len() as u32;
                    Ok((Some(tail), tail, Some("prefill_fallback".to_owned())))
                } else {
                    Err(invalid(format!(
                        "no @IVG match for seq={seq_len}, cache={cache_pos}"
                    )))
                }
            }
            None => Ok((None, 0, None)),
        }
    }

    fn acquire_session_lease(&mut self) -> Result<CoreLease> {
        self.dyn_regs.fill_into(1, 0, &mut self.reg_scratch);
        self.model.acquire_lease_for_registers(&self.reg_scratch)
    }

    fn dispatch_embeddings_leased(
        &mut self,
        lease: &CoreLease,
        phase: &str,
        seq_len: usize,
        embeddings: &[f32],
        greedy_fast: bool,
    ) -> Result<(LlmStepTrace, Option<u32>)> {
        let cache_pos = self.plan.cache.seen_tokens;
        let end = cache_pos
            .checked_add(seq_len)
            .filter(|&n| n <= self.plan.cache.max_seq_len)
            .ok_or_else(|| invalid("KV cache exhausted"))?;
        let (variant_id, variant_idx, variant_name) =
            self.select_variant_for(seq_len, cache_pos)?;
        self.cache_dirty = true;

        self.dyn_regs
            .fill_into(seq_len as u32, cache_pos as u32, &mut self.reg_scratch);

        if greedy_fast && self.model.supports_greedy_i8_output() {
            let out = self.model.infer_greedy_i8_with_regs_leased(
                lease,
                embeddings,
                variant_id,
                &self.reg_scratch,
            )?;
            self.plan.cache.seen_tokens = end;
            return Ok((
                LlmStepTrace {
                    phase: phase.into(),
                    seq_len,
                    cache_pos,
                    variant: variant_name,
                    variant_idx,
                    logits_min: out.logits_min,
                    logits_max: out.logits_max,
                    elapsed_us: out.elapsed_us,
                },
                Some(out.token_id),
            ));
        }

        let elapsed_us = self.model.infer_f32_with_regs_leased_into(
            lease,
            embeddings,
            variant_id,
            &self.reg_scratch,
            &mut self.logits_buf,
        )?;

        let (mut min, mut max) = (f32::INFINITY, f32::NEG_INFINITY);
        for &value in &self.logits_buf {
            if !value.is_finite() {
                return Err(invalid("non-finite decoder logits"));
            }
            min = min.min(value);
            max = max.max(value);
        }
        if min >= max {
            let label = variant_name.as_deref().unwrap_or("mxqv7-dynamic");
            return Err(invalid(format!(
                "constant or empty logits for {label} at cache position {cache_pos}"
            )));
        }

        self.plan.cache.seen_tokens = end;
        Ok((
            LlmStepTrace {
                phase: phase.into(),
                seq_len,
                cache_pos,
                variant: variant_name,
                variant_idx,
                logits_min: min,
                logits_max: max,
                elapsed_us,
            },
            None,
        ))
    }

    fn dispatch_step_leased(
        &mut self,
        lease: &CoreLease,
        phase: &str,
        tokens: &[u32],
        greedy_fast: bool,
    ) -> Result<(LlmStepTrace, Option<u32>)> {
        let mut buf = std::mem::take(&mut self.embed_buf);
        let read_res = {
            let _pg = aries_prof::TraceGuard::host_op(
                self.model.profiler().map(Arc::as_ref),
                self.model.model_name(),
                "embed_lookup",
                tokens.len().saturating_mul(self.hidden_size()),
            );
            self.embeddings
                .read_embedding_rows_into(&self.embedding_name, tokens, &mut buf)
        };
        if let Err(e) = read_res {
            self.embed_buf = buf;
            return Err(e);
        }
        let res = self.dispatch_embeddings_leased(lease, phase, tokens.len(), &buf, greedy_fast);
        self.embed_buf = buf;
        res
    }

    fn select_prefill_chunk(&self, remaining: usize, pos: usize) -> Result<usize> {
        let cap = remaining.min(self.plan.chunk_size);
        match &self.plan.variants {
            Some(table) => (1..=cap)
                .rev()
                .find(|&n| {
                    table.select(n as u64, pos as u64).is_some() || self.plan.has_fallback_variant
                })
                .ok_or_else(|| invalid(format!("no prefill variant at cache position {pos}"))),
            None => Ok(cap),
        }
    }

    /// Run chunked prefill from pre-computed `[seq_len, hidden_size]` FP32 prompt embeddings
    /// (for multimodal VLM/VLA runners that splice vision embeddings into text token embeddings),
    /// followed by standard autoregressive text decode.
    pub fn generate_from_embeddings(
        &mut self,
        prompt: &str,
        prompt_tokens: Vec<u32>,
        prompt_embeddings: &[f32],
        params: &GenerationParams,
    ) -> Result<LlmGenerationResult> {
        self.model
            .check_device_fault("generating from embeddings")?;
        let start = Instant::now();
        let hidden = self.hidden_size();
        let seq_total = prompt_tokens.len();
        if hidden == 0 || prompt_embeddings.len() != seq_total.saturating_mul(hidden) {
            return Err(invalid(format!(
                "prompt_embeddings len {} does not match {} tokens x hidden {}",
                prompt_embeddings.len(),
                seq_total,
                hidden
            )));
        }
        let limit = params.max_new_tokens;
        if seq_total
            .checked_add(limit.saturating_sub(1))
            .is_none_or(|n| n > self.plan.cache.max_seq_len)
        {
            return Err(invalid(format!(
                "requested sequence exceeds {} KV positions",
                self.plan.cache.max_seq_len
            )));
        }
        if self.cache_dirty {
            self.reset_cache()?;
        }

        let mut result = LlmGenerationResult {
            prompt: prompt.into(),
            prompt_tokens,
            generated_tokens: Vec::with_capacity(limit),
            generated_text: String::new(),
            ttft_ms: 0.0,
            prefill_ms: 0.0,
            decode_ms: 0.0,
            decode_tok_per_sec: 0.0,
            core_mode: self.model.mode(),
            kv_cache_buffers: self.plan.cache.num_buffers,
            steps: Vec::new(),
        };
        if limit == 0 {
            return Ok(result);
        }

        // Hold one session CoreLease across prefill + decode (eliminates LOCK/UNLOCK per token).
        let session_lease = self.acquire_session_lease()?;
        let greedy_fast = params.temperature <= 1e-5;

        // 1. Chunked prefill from pre-merged embeddings
        let prefill = Instant::now();
        let mut cursor = 0usize;
        let mut last_greedy = None;
        while cursor < seq_total {
            let pos = self.plan.cache.seen_tokens;
            let n = self.select_prefill_chunk(seq_total - cursor, pos)?;
            let slice = &prompt_embeddings[cursor * hidden..(cursor + n) * hidden];
            let is_last_chunk = cursor + n >= seq_total;
            let (trace, tok) = self.dispatch_embeddings_leased(
                &session_lease,
                "prefill",
                n,
                slice,
                greedy_fast || !is_last_chunk,
            )?;
            result.steps.push(trace);
            last_greedy = tok;
            cursor += n;
        }
        result.prefill_ms = prefill.elapsed().as_secs_f64() * 1000.0;

        let mut state = params.seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut next = last_greedy.unwrap_or_else(|| {
            let _pg = aries_prof::TraceGuard::host_op(
                self.model.profiler().map(Arc::as_ref),
                self.model.model_name(),
                "sampling",
                self.logits_buf.len(),
            );
            sample_next_token(
                &self.logits_buf,
                params.temperature,
                params.top_k,
                params.top_p,
                &mut state,
            )
        });
        result.generated_tokens.push(next);
        if let Some(p) = self.model.profiler() {
            p.record_tokens(1);
        }
        let first = Instant::now();
        result.ttft_ms = first.duration_since(start).as_secs_f64() * 1000.0;

        // 2. Autoregressive decode loop (zero heap allocation, zero LOCK/UNLOCK per token)
        while result.generated_tokens.len() < limit
            && (self.ignore_eos || !self.eos_ids.contains(&next))
        {
            let (trace, tok) =
                self.dispatch_step_leased(&session_lease, "decode", &[next], greedy_fast)?;
            result.steps.push(trace);
            next = tok.unwrap_or_else(|| {
                let _pg = aries_prof::TraceGuard::host_op(
                    self.model.profiler().map(Arc::as_ref),
                    self.model.model_name(),
                    "sampling",
                    self.logits_buf.len(),
                );
                sample_next_token(
                    &self.logits_buf,
                    params.temperature,
                    params.top_k,
                    params.top_p,
                    &mut state,
                )
            });
            result.generated_tokens.push(next);
            if let Some(p) = self.model.profiler() {
                p.record_tokens(1);
            }
        }
        drop(session_lease);

        let decoded = result.generated_tokens.len() - 1;
        if decoded > 0 {
            let seconds = first.elapsed().as_secs_f64();
            result.decode_ms = seconds * 1000.0;
            if seconds > 0.0 {
                result.decode_tok_per_sec = decoded as f64 / seconds;
            }
        }
        result.generated_text = self.tokenizer.decode(&result.generated_tokens)?;
        Ok(result)
    }

    /// Run chunked prefill followed by autoregressive token generation.
    ///
    /// TTFT measures from prompt encoding through the first sampled token; `decode_tok_per_sec`
    /// measures subsequent autoregressive steps after the first token. Model load, initial DDR
    /// clearing, and final string decoding are excluded.
    pub fn generate(
        &mut self,
        prompt: &str,
        params: &GenerationParams,
    ) -> Result<LlmGenerationResult> {
        let start = Instant::now();
        let prompt_tokens = self.encode_prompt(prompt)?;
        self.generate_tokens_since(start, prompt, prompt_tokens, params)
    }

    /// Generate from prompt ids the caller already tokenized (no tokenizer pass). `prompt` is
    /// only recorded in the result. TTFT starts at this call.
    pub fn generate_ids(
        &mut self,
        prompt: &str,
        prompt_tokens: Vec<u32>,
        params: &GenerationParams,
    ) -> Result<LlmGenerationResult> {
        if prompt_tokens.is_empty() {
            return Err(invalid("empty prompt ids"));
        }
        let vocab = self.config.vocab_size.map(|v| v as u64);
        if let Some(bad) = prompt_tokens
            .iter()
            .find(|&&t| vocab.is_some_and(|v| u64::from(t) >= v))
        {
            return Err(invalid(format!(
                "prompt id {bad} is outside the vocabulary"
            )));
        }
        self.generate_tokens_since(Instant::now(), prompt, prompt_tokens, params)
    }

    /// Decode past end-of-sequence ids until `max_new_tokens` (fixed-length benchmarks).
    pub fn set_ignore_eos(&mut self, on: bool) {
        self.ignore_eos = on;
    }

    /// Teacher-forced scoring: feed `ids` one per decode step from an empty cache and hand each
    /// step's f32 logits (the distribution over the id at the next position) to `sink`, in order.
    /// The greedy i8 output path is never used, so every row is the full dequantized logits.
    pub fn score_ids(
        &mut self,
        ids: &[u32],
        mut sink: impl FnMut(usize, &[f32]) -> Result<()>,
    ) -> Result<Vec<LlmStepTrace>> {
        if ids.is_empty() {
            return Err(invalid("empty ids to score"));
        }
        if ids.len() > self.plan.cache.max_seq_len {
            return Err(invalid(format!(
                "{} ids exceed {} KV positions",
                ids.len(),
                self.plan.cache.max_seq_len
            )));
        }
        let vocab = self.config.vocab_size.map(|v| v as u64);
        if let Some(bad) = ids
            .iter()
            .find(|&&t| vocab.is_some_and(|v| u64::from(t) >= v))
        {
            return Err(invalid(format!("id {bad} is outside the vocabulary")));
        }
        if self.cache_dirty {
            self.reset_cache()?;
        }
        let lease = self.acquire_session_lease()?;
        let mut steps = Vec::with_capacity(ids.len());
        for (i, id) in ids.iter().enumerate() {
            let (trace, _) =
                self.dispatch_step_leased(&lease, "score", std::slice::from_ref(id), false)?;
            steps.push(trace);
            sink(i, &self.logits_buf)?;
        }
        drop(lease);
        Ok(steps)
    }

    fn generate_tokens_since(
        &mut self,
        start: Instant,
        prompt: &str,
        prompt_tokens: Vec<u32>,
        params: &GenerationParams,
    ) -> Result<LlmGenerationResult> {
        self.model.check_device_fault("generating tokens")?;
        let limit = params.max_new_tokens;
        if prompt_tokens
            .len()
            .checked_add(limit.saturating_sub(1))
            .is_none_or(|n| n > self.plan.cache.max_seq_len)
        {
            return Err(invalid(format!(
                "requested sequence exceeds {} KV positions",
                self.plan.cache.max_seq_len
            )));
        }
        if self.cache_dirty {
            self.reset_cache()?;
        }

        let mut result = LlmGenerationResult {
            prompt: prompt.into(),
            prompt_tokens,
            generated_tokens: Vec::with_capacity(limit),
            generated_text: String::new(),
            ttft_ms: 0.0,
            prefill_ms: 0.0,
            decode_ms: 0.0,
            decode_tok_per_sec: 0.0,
            core_mode: self.model.mode(),
            kv_cache_buffers: self.plan.cache.num_buffers,
            steps: Vec::new(),
        };
        if limit == 0 {
            return Ok(result);
        }

        // Hold one session CoreLease across prefill + decode (eliminates LOCK/UNLOCK per token).
        let session_lease = self.acquire_session_lease()?;
        let greedy_fast = params.temperature <= 1e-5;

        // 1. Chunked prefill with automatic chunk shortening at high cache positions
        let prefill = Instant::now();
        let mut rest = result.prompt_tokens.as_slice();
        let mut last_greedy = None;
        while !rest.is_empty() {
            let pos = self.plan.cache.seen_tokens;
            let n = self.select_prefill_chunk(rest.len(), pos)?;
            let is_last_chunk = n >= rest.len();
            let (trace, tok) = self.dispatch_step_leased(
                &session_lease,
                "prefill",
                &rest[..n],
                greedy_fast || !is_last_chunk,
            )?;
            result.steps.push(trace);
            last_greedy = tok;
            rest = &rest[n..];
        }
        result.prefill_ms = prefill.elapsed().as_secs_f64() * 1000.0;

        let mut state = params.seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut next = last_greedy.unwrap_or_else(|| {
            let _pg = aries_prof::TraceGuard::host_op(
                self.model.profiler().map(Arc::as_ref),
                self.model.model_name(),
                "sampling",
                self.logits_buf.len(),
            );
            sample_next_token(
                &self.logits_buf,
                params.temperature,
                params.top_k,
                params.top_p,
                &mut state,
            )
        });
        result.generated_tokens.push(next);
        if let Some(p) = self.model.profiler() {
            p.record_tokens(1);
        }
        let first = Instant::now();
        result.ttft_ms = first.duration_since(start).as_secs_f64() * 1000.0;

        // 2. Autoregressive decode loop (zero heap allocation, zero LOCK/UNLOCK per token)
        while result.generated_tokens.len() < limit
            && (self.ignore_eos || !self.eos_ids.contains(&next))
        {
            let (trace, tok) =
                self.dispatch_step_leased(&session_lease, "decode", &[next], greedy_fast)?;
            result.steps.push(trace);
            next = tok.unwrap_or_else(|| {
                let _pg = aries_prof::TraceGuard::host_op(
                    self.model.profiler().map(Arc::as_ref),
                    self.model.model_name(),
                    "sampling",
                    self.logits_buf.len(),
                );
                sample_next_token(
                    &self.logits_buf,
                    params.temperature,
                    params.top_k,
                    params.top_p,
                    &mut state,
                )
            });
            result.generated_tokens.push(next);
            if let Some(p) = self.model.profiler() {
                p.record_tokens(1);
            }
        }
        drop(session_lease);

        let decoded = result.generated_tokens.len() - 1;
        if decoded > 0 {
            let seconds = first.elapsed().as_secs_f64();
            result.decode_ms = seconds * 1000.0;
            if seconds > 0.0 {
                result.decode_tok_per_sec = decoded as f64 / seconds;
            }
        }
        result.generated_text = self.tokenizer.decode(&result.generated_tokens)?;
        Ok(result)
    }
}

pub fn sample_next_token(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rng_state: &mut u64,
) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    if temperature <= 1e-5 {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        return best_idx as u32;
    }

    let k = top_k.clamp(1, logits.len());
    let mut pairs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, v / temperature))
        .collect();
    if k < pairs.len() {
        pairs.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
        pairs.truncate(k);
    }
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));

    let max_v = pairs[0].1;
    let mut probs: Vec<(usize, f32)> = Vec::with_capacity(pairs.len());
    let mut sum = 0.0f32;
    for (idx, val) in pairs {
        let p = (val - max_v).exp();
        sum += p;
        probs.push((idx, p));
    }
    if sum <= 0.0 {
        return probs[0].0 as u32;
    }
    for (_, p) in &mut probs {
        *p /= sum;
    }

    // Nucleus top-p cutoff
    let mut cum = 0.0f32;
    let mut keep = 0usize;
    for (_, p) in &probs {
        cum += *p;
        keep += 1;
        if cum >= top_p {
            break;
        }
    }
    probs.truncate(keep.max(1));
    let renorm: f32 = probs.iter().map(|(_, p)| *p).sum();

    // SplitMix64 deterministic PRNG step
    *rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *rng_state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let u = ((z >> 40) as f32) / ((1u32 << 24) as f32) * renorm;

    let mut acc = 0.0f32;
    for (idx, p) in &probs {
        acc += *p;
        if u <= acc {
            return *idx as u32;
        }
    }
    probs.last().map(|(i, _)| *i as u32).unwrap_or(0)
}

pub fn parse_dyn_reg_writes(
    mode: CoreMode,
    rmi: &[RmiEntry],
    seq_len: u32,
    cache_pos: u32,
) -> Vec<(u64, u32)> {
    let total_pos = if std::env::var_os("ARIES_ID2_IS_CACHE_POS").is_some() {
        cache_pos
    } else {
        cache_pos.saturating_add(seq_len)
    };
    let legacy_extended = rmi.len() > 4;
    let fill_base = |base: u64, out: &mut Vec<(u64, u32)>| {
        if rmi.is_empty() {
            out.extend_from_slice(&[
                (base, 0),
                (base + 4, 0),
                (base + 8, seq_len),
                (base + 12, total_pos),
            ]);
            return;
        }
        // Drive BAR4 dynamic parameter slots directly from the compiled @RMI table:
        //   id=1  -> active sequence length (e.g. slot 2)
        //   id=2  -> cumulative total sequence position (slot 3 on MXQv8 LLMs, slot 4 on Qwen2-VL/Qwen3-ASR)
        //   id=16, 17 -> 0 (only active 0x77 slots [0, 1, 2, 4] are read on extended 12-entry tables)
        for entry in rmi {
            if legacy_extended && !matches!(entry.id, 1 | 2 | 16 | 17) {
                continue;
            }
            let val = match entry.id {
                1 => seq_len,
                2 => total_pos,
                _ => 0,
            };
            out.push((base + u64::from(entry.index) * 4, val));
        }
    };

    if let Ok(raw) = std::env::var("ARIES_DYN_REG_BASE") {
        let s = raw.trim().trim_start_matches("0x").trim_start_matches("0X");
        if s.is_empty() || s == "0" || s.eq_ignore_ascii_case("none") {
            return Vec::new();
        }
        if let Ok(base) = u64::from_str_radix(s, 16) {
            let mut writes = Vec::with_capacity(rmi.len().max(4));
            fill_base(base, &mut writes);
            return writes;
        }
    }
    // Live-silicon verified BAR4 dynamic parameter table (`0x77` slots):
    // - Modern (>= 1.4, 4-entry @RMI): Global Core DMAs 0x08c0_0000 -> 0x0bc0_0000 to local cores.
    //   * Single (C0.Core0):   0x1_00c0_0000
    //   * Global4 (C0.Global): 0x1_08c0_0000
    //   * Global8 (C0+C1):     0x1_08c0_0000 + 0x1_18c0_0000
    // - Extended (> 4-entry @RMI, including compiler 1.1.512 Qwen2-VL-2B whose Global Core does
    //   not broadcast 0x08c0_0000 -> 0x0bc0_0000): populate all active cluster local + global cores.
    let bases: &[u64] = if legacy_extended {
        match mode {
            CoreMode::Single => &[0x1_00c0_0000],
            CoreMode::Global4 | CoreMode::Multi => &[
                0x1_00c0_0000,
                0x1_01c0_0000,
                0x1_02c0_0000,
                0x1_03c0_0000,
                0x1_08c0_0000,
            ],
            CoreMode::Global8 => &[
                0x1_00c0_0000,
                0x1_01c0_0000,
                0x1_02c0_0000,
                0x1_03c0_0000,
                0x1_08c0_0000,
                0x1_10c0_0000,
                0x1_11c0_0000,
                0x1_12c0_0000,
                0x1_13c0_0000,
                0x1_18c0_0000,
            ],
        }
    } else {
        match mode {
            CoreMode::Single => &[0x1_00c0_0000],
            CoreMode::Global4 | CoreMode::Multi => &[0x1_08c0_0000],
            CoreMode::Global8 => &[0x1_08c0_0000, 0x1_18c0_0000],
        }
    };
    let mut writes = Vec::with_capacity(bases.len() * 4);
    for &base in bases {
        fill_base(base, &mut writes);
    }
    writes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dma_fault_llm_reset_cache() {
        use crate::tests::{
            Ax31Fixture, DmaFault, assert_kv_reset_dma_fault, assert_kv_reset_teardown,
        };
        let fixture = Ax31Fixture::new();
        for fault in DmaFault::CASES {
            let mock = Arc::new(aries_ioctl::MockDevice::with_strict_dma());
            let rt = AriesRuntime::from_device(mock.clone());
            let mut runner = LlmRunner::load(&rt, &fixture.0, None).unwrap();
            assert_kv_reset_dma_fault(&mock, fault, || runner.reset_cache());
            assert_eq!(rt.try_quiesce_quarantine(1).is_err(), fault.uncertain());
            drop(runner);
            assert_kv_reset_teardown(&mock, fault);
        }
    }

    #[test]
    fn dma_fault_llm_initial_cache_clear() {
        use crate::tests::{Ax31Fixture, DmaFault, assert_kv_reset_teardown};
        let fixture = Ax31Fixture::new();
        let baseline = Arc::new(aries_ioctl::MockDevice::with_strict_dma());
        let rt = AriesRuntime::from_device(baseline.clone());
        let loaded = rt.load_mxq(fixture.0.join("decoder.mxq"), None).unwrap();
        let model_jobs = baseline.stats().dma_writes as usize;
        drop(loaded);
        for fault in DmaFault::CASES {
            let mock = Arc::new(aries_ioctl::MockDevice::with_strict_dma());
            let rt = AriesRuntime::from_device(mock.clone());
            fault.arm(&mock, model_jobs);
            fault.expect_failure(|| LlmRunner::load(&rt, &fixture.0, None));
            assert_eq!(mock.stats().dma_writes, model_jobs as u64);
            assert_eq!(mock.stats().dma_inflight, usize::from(fault.uncertain()));
            assert_eq!(rt.try_quiesce_quarantine(1).is_err(), fault.uncertain());
            assert_kv_reset_teardown(&mock, fault);
        }
    }

    #[test]
    fn dyn_reg_writes_broadcasts_to_local_cores_for_extended_rmi() {
        let mk = |id, index| RmiEntry {
            id,
            index,
            scale: 1.0,
            zero_point: 0,
        };
        let modern = vec![mk(1, 2), mk(2, 3), mk(16, 0), mk(17, 1)];
        let w_modern = parse_dyn_reg_writes(CoreMode::Global8, &modern, 7, 10);
        assert_eq!(w_modern.len(), 8);
        assert!(w_modern.contains(&(0x1_08c0_0008, 7)));
        assert!(w_modern.contains(&(0x1_18c0_000c, 17)));

        let extended = vec![mk(1, 2), mk(2, 4), mk(7, 5), mk(6, 6), mk(16, 0), mk(17, 1)];
        let w_ext = parse_dyn_reg_writes(CoreMode::Global8, &extended, 5, 12);
        // 10 cores (C0.0..3, C0.G, C1.0..3, C1.G) x 4 active slots (ids 1, 2, 16, 17)
        assert_eq!(w_ext.len(), 40);
        assert!(w_ext.contains(&(0x1_00c0_0008, 5)));
        assert!(w_ext.contains(&(0x1_03c0_0010, 17)));
        assert!(w_ext.contains(&(0x1_12c0_0008, 5)));
        assert!(w_ext.contains(&(0x1_18c0_0010, 17)));
    }
}
