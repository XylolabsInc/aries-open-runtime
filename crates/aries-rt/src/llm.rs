// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Autoregressive LLM runner for Hugging Face `mobilint/*-aries-rb` bundles.

use crate::engine::{AriesRuntime, LoadedModel};
use crate::error::{Result, RuntimeError};
use crate::safetensors::SafeTensorsReader;
use crate::tokenizer::SimpleTokenizer;
use aries_mxq::{CoreMode, HfAriesConfig, MxqPackage};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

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
    pub elapsed_us: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmGenerationResult {
    pub prompt: String,
    pub prompt_tokens: Vec<u32>,
    pub generated_tokens: Vec<u32>,
    pub generated_text: String,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub decode_tok_per_sec: f64,
    pub core_mode: CoreMode,
    pub kv_cache_buffers: usize,
    pub steps: Vec<LlmStepTrace>,
}

/// On-chip KV cache residency state tracked across `@CAD` buffers.
#[derive(Debug, Clone)]
pub struct KvCacheState {
    pub num_buffers: usize,
    pub total_bytes: u64,
    pub max_seq_len: usize,
    pub seen_tokens: usize,
}

impl KvCacheState {
    pub fn reset(&mut self) {
        self.seen_tokens = 0;
    }
}

/// Autoregressive LLM runner consuming `HF_RUNTIME_MANIFEST.json`, `config.json`, `decoder.mxq`,
/// `model.safetensors`, and `tokenizer.json`.
pub struct LlmRunner {
    package: MxqPackage,
    config: HfAriesConfig,
    model: Arc<LoadedModel>,
    embeddings: Option<(SafeTensorsReader, String)>,
    tokenizer: SimpleTokenizer,
    hidden_size: usize,
    vocab_size: usize,
    eos_ids: Vec<u32>,
    prefill_chunk_size: usize,
    kv_cache: KvCacheState,
}

impl LlmRunner {
    pub fn load<P: AsRef<Path>>(
        runtime: &AriesRuntime,
        bundle_dir: P,
        mode_override: Option<CoreMode>,
    ) -> Result<Self> {
        let package = MxqPackage::open(bundle_dir)?;
        let config = package.config.clone().unwrap_or(HfAriesConfig {
            model_type: Some("mobilint-llm".into()),
            architectures: Vec::new(),
            vocab_size: None,
            hidden_size: None,
            intermediate_size: None,
            num_hidden_layers: None,
            num_attention_heads: None,
            num_key_value_heads: None,
            max_position_embeddings: Some(4096),
            bos_token_id: None,
            eos_token_id: None,
            mxq_path: None,
            target_device: Some("aries-rb".into()),
            core_mode: None,
            dev_no: Some(0),
            max_batch_size: Some(1),
            npu_prefill_chunk_size: Default::default(),
            target_clusters: Vec::new(),
        });

        let requested_mode = mode_override.or_else(|| {
            config
                .core_mode
                .as_deref()
                .and_then(CoreMode::from_str_name)
        });
        let model = runtime.load_mxq(&package.mxq_path, requested_mode)?;
        let active_mode = model.mode();

        let hidden_size = config
            .hidden_size
            .or_else(|| model.input_descs().first().map(|d| d.orig_shape[2] as usize))
            .ok_or_else(|| RuntimeError::InvalidConfig("cannot determine hidden_size".into()))?;
        let vocab_size = config
            .vocab_size
            .or_else(|| model.output_descs().first().map(|d| d.orig_shape[2] as usize))
            .ok_or_else(|| RuntimeError::InvalidConfig("cannot determine vocab_size".into()))?;

        let embeddings = if let Some(st_path) = &package.embedding_safetensors {
            let reader = SafeTensorsReader::open(st_path)?;
            let name_opt = reader.find_embedding_tensor().map(ToOwned::to_owned);
            name_opt.map(|name| (reader, name))
        } else {
            None
        };

        let tokenizer = if let Some(tok_path) = &package.tokenizer_json {
            SimpleTokenizer::from_hf_json(tok_path)?
        } else {
            SimpleTokenizer::ascii_fallback()
        };

        let eos_ids = config.eos_token_ids();
        let prefill_chunk_size = config.prefill_chunk_size(active_mode).max(1);
        let summary = model.summary();
        let kv_cache = KvCacheState {
            num_buffers: summary.kv_cache_count,
            total_bytes: summary.kv_cache_total_bytes,
            max_seq_len: config.max_position_embeddings.unwrap_or(4096),
            seen_tokens: 0,
        };

        Ok(Self {
            package,
            config,
            model,
            embeddings,
            tokenizer,
            hidden_size,
            vocab_size,
            eos_ids,
            prefill_chunk_size,
            kv_cache,
        })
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

    pub fn kv_cache(&self) -> &KvCacheState {
        &self.kv_cache
    }

    pub fn reset_cache(&mut self) {
        self.kv_cache.reset();
    }

    fn embed_tokens(&self, token_ids: &[u32]) -> Result<Vec<f32>> {
        if let Some((reader, tensor_name)) = &self.embeddings {
            return reader.read_embedding_rows(tensor_name, token_ids);
        }
        // Deterministic trigonometric fallback embeddings for lightweight mock bundles without weights
        let mut out = Vec::with_capacity(token_ids.len() * self.hidden_size);
        for &tok in token_ids {
            let base = tok as f32 * 0.013;
            for d in 0..self.hidden_size {
                out.push(((base + d as f32 * 0.007).sin()) * 0.05);
            }
        }
        Ok(out)
    }

    fn dispatch_step(
        &mut self,
        phase: &str,
        tokens: &[u32],
    ) -> Result<(Vec<f32>, LlmStepTrace)> {
        let embeds = self.embed_tokens(tokens)?;
        let selected = self
            .model
            .select_variant(tokens.len() as u64, self.kv_cache.seen_tokens as u64);
        let variant_id = selected.as_ref().map(|(id, _)| *id);
        let variant_name = selected.map(|(_, name)| name);

        let cache_pos = self.kv_cache.seen_tokens;
        let reg_writes =
            parse_dyn_reg_writes(self.model.mode(), tokens.len() as u32, cache_pos as u32);

        let res = self
            .model
            .infer_f32_with_regs(&embeds, variant_id, variant_name.clone(), &reg_writes)?;
        let logits = res
            .outputs
            .into_iter()
            .next()
            .unwrap_or_else(|| vec![0.0; self.vocab_size]);

        self.kv_cache.seen_tokens += tokens.len();

        let trace = LlmStepTrace {
            phase: phase.to_owned(),
            seq_len: tokens.len(),
            cache_pos,
            variant: variant_name,
            elapsed_us: res.elapsed_us,
        };
        Ok((logits, trace))
    }

    /// Run chunked prefill followed by autoregressive token generation.
    pub fn generate(
        &mut self,
        prompt: &str,
        params: &GenerationParams,
    ) -> Result<LlmGenerationResult> {
        self.reset_cache();
        let mut prompt_tokens = self.tokenizer.encode(prompt);
        if prompt_tokens.is_empty() {
            prompt_tokens.push(self.config.bos_token_id.unwrap_or(1));
        }

        let mut steps = Vec::new();
        let mut rng_state = params.seed.wrapping_add(0x9E37_79B9_7F4A_7C15);

        // 1. Chunked prefill
        let prefill_start = Instant::now();
        let mut last_logits = vec![0.0f32; self.vocab_size];
        for chunk in prompt_tokens.chunks(self.prefill_chunk_size) {
            let (logits, trace) = self.dispatch_step("prefill", chunk)?;
            last_logits = logits;
            steps.push(trace);
        }
        let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;

        // 2. Autoregressive decode loop
        let decode_start = Instant::now();
        let mut generated_tokens = Vec::with_capacity(params.max_new_tokens);
        for _step in 0..params.max_new_tokens {
            let next_tok = sample_next_token(
                &last_logits,
                params.temperature,
                params.top_k,
                params.top_p,
                &mut rng_state,
            );
            generated_tokens.push(next_tok);
            if self.eos_ids.contains(&next_tok) {
                break;
            }
            if generated_tokens.len() >= params.max_new_tokens {
                break;
            }
            let (logits, trace) = self.dispatch_step("decode", &[next_tok])?;
            last_logits = logits;
            steps.push(trace);
        }
        let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
        let decode_tok_per_sec = if decode_ms > 0.0 && !generated_tokens.is_empty() {
            (generated_tokens.len() as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };

        let generated_text = self.tokenizer.decode(&generated_tokens);

        Ok(LlmGenerationResult {
            prompt: prompt.to_owned(),
            prompt_tokens,
            generated_tokens,
            generated_text,
            prefill_ms,
            decode_ms,
            decode_tok_per_sec,
            core_mode: self.model.mode(),
            kv_cache_buffers: self.kv_cache.num_buffers,
            steps,
        })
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
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
    pairs.truncate(k);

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

fn parse_dyn_reg_writes(mode: CoreMode, seq_len: u32, cache_pos: u32) -> Vec<(u64, u32)> {
    let total_pos = cache_pos.saturating_add(seq_len);
    if let Ok(raw) = std::env::var("ARIES_DYN_REG_BASE") {
        let s = raw.trim().trim_start_matches("0x").trim_start_matches("0X");
        if s.is_empty() || s == "0" || s.eq_ignore_ascii_case("none") {
            return Vec::new();
        }
        if let Ok(base) = u64::from_str_radix(s, 16) {
            return vec![
                (base, 0),
                (base + 4, 0),
                (base + 8, seq_len),
                (base + 12, total_pos),
            ];
        }
    }
    // Live-silicon verified BAR4 dynamic parameter table for ARIES MXQv8 (`0x77` slots 0..3):
    // Cluster 0: 0x1_08c0_0000, Cluster 1: 0x1_18c0_0000.
    let mut writes = vec![
        (0x1_08c0_0000, 0),
        (0x1_08c0_0004, 0),
        (0x1_08c0_0008, seq_len),
        (0x1_08c0_000c, total_pos),
    ];
    if mode == CoreMode::Global8 {
        writes.extend_from_slice(&[
            (0x1_18c0_0000, 0),
            (0x1_18c0_0004, 0),
            (0x1_18c0_0008, seq_len),
            (0x1_18c0_000c, total_pos),
        ]);
    }
    writes
}
