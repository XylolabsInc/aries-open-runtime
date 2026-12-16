// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust Audio-Language / ASR runner (`Qwen3-ASR-1.7B` and Whisper-mel multimodal models).
//!
//! Computes 128-bin Whisper log-mel spectrograms directly in Rust (zero external DSP crates),
//! runs the NPU audio encoder (`*_encoder.mxq`, `[128, 100, 1] -> [13, 2048]` INT16), splices
//! audio embeddings into `<|audio_pad|>` slots, and decodes transcription on the NPU LLM decoder.

use crate::engine::{AriesRuntime, LoadedModel};
use crate::error::{Result, RuntimeError};
use crate::llm::{GenerationParams, LlmGenerationResult, LlmRunner};
use aries_mxq::{CoreMode, MxqPackage};
use serde::{Deserialize, Serialize};
use std::f32::consts::PI;
use std::path::Path;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

fn invalid(msg: impl Into<String>) -> RuntimeError {
    RuntimeError::InvalidConfig(msg.into())
}

/// Mono 16 kHz floating-point audio waveform in `[-1.0, 1.0]`.
#[derive(Debug, Clone)]
pub struct AudioWaveform {
    pub sample_rate: u32,
    pub samples: Vec<f32>,
}

impl AudioWaveform {
    /// Generate a deterministic 16 kHz synthetic sine wave for testing.
    pub fn synthetic_sine(duration_secs: f32, freq_hz: f32) -> Self {
        let sample_rate = 16_000u32;
        let n = (duration_secs * sample_rate as f32).round().max(160.0) as usize;
        let samples = (0..n)
            .map(|i| 0.25 * (2.0 * PI * freq_hz * i as f32 / sample_rate as f32).sin())
            .collect();
        Self {
            sample_rate,
            samples,
        }
    }

    /// Load a standard RIFF WAVE (`.wav`) file (PCM 16-bit signed or IEEE float 32-bit),
    /// downmix to mono, and resample linearly to 16 kHz.
    pub fn from_wav_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let bytes = std::fs::read(path.as_ref())?;
        Self::from_wav_bytes(&bytes)
    }

    pub fn from_wav_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
            return Err(invalid("expected RIFF/WAVE audio file"));
        }
        let mut pos = 12usize;
        let mut fmt_tag = 0u16;
        let mut channels = 0u16;
        let mut sample_rate = 0u32;
        let mut bits_per_sample = 0u16;
        let mut data_slice: Option<&[u8]> = None;

        while pos + 8 <= bytes.len() {
            let chunk_id = &bytes[pos..pos + 4];
            let chunk_len =
                u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
            let body_start = pos + 8;
            let body_end = body_start.saturating_add(chunk_len).min(bytes.len());
            if chunk_id == b"fmt " && body_end >= body_start + 16 {
                fmt_tag = u16::from_le_bytes(bytes[body_start..body_start + 2].try_into().unwrap());
                channels =
                    u16::from_le_bytes(bytes[body_start + 2..body_start + 4].try_into().unwrap());
                sample_rate =
                    u32::from_le_bytes(bytes[body_start + 4..body_start + 8].try_into().unwrap());
                bits_per_sample =
                    u16::from_le_bytes(bytes[body_start + 14..body_start + 16].try_into().unwrap());
            } else if chunk_id == b"data" {
                data_slice = Some(&bytes[body_start..body_end]);
            }
            pos = body_start.saturating_add(chunk_len + (chunk_len & 1));
        }

        let raw = data_slice.ok_or_else(|| invalid("WAV file missing data chunk"))?;
        if channels == 0 || sample_rate == 0 {
            return Err(invalid("WAV file missing valid fmt chunk"));
        }
        let ch = channels as usize;
        let mut mono = Vec::new();
        match (fmt_tag, bits_per_sample) {
            (1, 16) => {
                let frame_bytes = ch * 2;
                let frames = raw.len() / frame_bytes;
                mono.reserve(frames);
                for f in 0..frames {
                    let mut sum = 0.0f32;
                    for c in 0..ch {
                        let o = f * frame_bytes + c * 2;
                        let s = i16::from_le_bytes([raw[o], raw[o + 1]]);
                        sum += s as f32 / 32768.0;
                    }
                    mono.push(sum / ch as f32);
                }
            }
            (3, 32) => {
                let frame_bytes = ch * 4;
                let frames = raw.len() / frame_bytes;
                mono.reserve(frames);
                for f in 0..frames {
                    let mut sum = 0.0f32;
                    for c in 0..ch {
                        let o = f * frame_bytes + c * 4;
                        let s = f32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
                        sum += s;
                    }
                    mono.push(sum / ch as f32);
                }
            }
            _ => {
                return Err(invalid(format!(
                    "unsupported WAV format tag={fmt_tag} bits={bits_per_sample} (need PCM16 or F32)"
                )));
            }
        }

        if sample_rate == 16_000 {
            return Ok(Self {
                sample_rate,
                samples: mono,
            });
        }
        // Linear resample to 16 kHz
        let ratio = sample_rate as f64 / 16_000.0;
        let out_len = ((mono.len() as f64) / ratio).round().max(1.0) as usize;
        let mut resampled = Vec::with_capacity(out_len);
        for i in 0..out_len {
            let src = i as f64 * ratio;
            let i0 = (src.floor() as usize).min(mono.len().saturating_sub(1));
            let i1 = (i0 + 1).min(mono.len().saturating_sub(1));
            let frac = (src - i0 as f64) as f32;
            resampled.push(mono[i0] * (1.0 - frac) + mono[i1] * frac);
        }
        Ok(Self {
            sample_rate: 16_000,
            samples: resampled,
        })
    }
}

fn hz_to_mel_slaney(hz: f32) -> f32 {
    let f_min = 0.0f32;
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0f32;
    let min_log_mel = (min_log_hz - f_min) / f_sp;
    let logstep = (6.4f32).ln() / 27.0;
    if hz >= min_log_hz {
        min_log_mel + (hz / min_log_hz).ln() / logstep
    } else {
        (hz - f_min) / f_sp
    }
}

fn mel_to_hz_slaney(mel: f32) -> f32 {
    let f_min = 0.0f32;
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0f32;
    let min_log_mel = (min_log_hz - f_min) / f_sp;
    let logstep = (6.4f32).ln() / 27.0;
    if mel >= min_log_mel {
        min_log_hz * ((mel - min_log_mel) * logstep).exp()
    } else {
        f_min + f_sp * mel
    }
}

/// Build Slaney-normalized triangular mel filterbank `[n_mels, n_fft / 2 + 1]` matching Whisper.
fn build_whisper_mel_filters(n_mels: usize, n_fft: usize, sample_rate: f32) -> Vec<f32> {
    let n_freqs = n_fft / 2 + 1;
    let fft_freqs: Vec<f32> = (0..n_freqs)
        .map(|k| k as f32 * (sample_rate * 0.5) / (n_freqs - 1) as f32)
        .collect();
    let mel_min = hz_to_mel_slaney(0.0);
    let mel_max = hz_to_mel_slaney(sample_rate * 0.5);
    let mel_pts: Vec<f32> = (0..n_mels + 2)
        .map(|i| mel_to_hz_slaney(mel_min + (mel_max - mel_min) * (i as f32) / (n_mels + 1) as f32))
        .collect();

    let mut bank = vec![0.0f32; n_mels * n_freqs];
    for m in 0..n_mels {
        let f_lo = mel_pts[m];
        let f_mid = mel_pts[m + 1];
        let f_hi = mel_pts[m + 2];
        let enorm = 2.0 / (f_hi - f_lo).max(1e-6);
        for (k, &f) in fft_freqs.iter().enumerate() {
            let w = if f >= f_lo && f <= f_mid {
                (f - f_lo) / (f_mid - f_lo).max(1e-6)
            } else if f > f_mid && f <= f_hi {
                (f_hi - f) / (f_hi - f_mid).max(1e-6)
            } else {
                0.0
            };
            bank[m * n_freqs + k] = w * enorm;
        }
    }
    bank
}

/// Compute the number of valid output audio tokens emitted by Qwen3-ASR's 3x stride-2
/// convolutional stem for a partial trailing mel chunk of `tail_frames` frames.
pub fn qwen3_asr_tail_tokens(tail_frames: usize) -> usize {
    if tail_frames == 0 {
        return 0;
    }
    let mut n = tail_frames;
    for _ in 0..3 {
        n = (n - 1) / 2 + 1;
    }
    n
}

struct WhisperMelTables {
    window: Vec<f32>,
    cos_tab: Vec<f32>,
    sin_tab: Vec<f32>,
    mel_bank: Vec<f32>,
    /// Compact non-zero `(start_k, end_k)` bin span per mel filter to skip zero-weight bins.
    mel_spans: Vec<(usize, usize)>,
}

impl WhisperMelTables {
    fn build(n_mels: usize, n_fft: usize, sample_rate: f32) -> Self {
        let n_freqs = n_fft / 2 + 1;
        let window: Vec<f32> = (0..n_fft)
            .map(|n| 0.5 * (1.0 - (2.0 * PI * n as f32 / n_fft as f32).cos()))
            .collect();
        let mut cos_tab = vec![0.0f32; n_freqs * n_fft];
        let mut sin_tab = vec![0.0f32; n_freqs * n_fft];
        for k in 0..n_freqs {
            let base = 2.0 * PI * k as f32 / n_fft as f32;
            for n in 0..n_fft {
                let a = base * n as f32;
                cos_tab[k * n_fft + n] = a.cos();
                sin_tab[k * n_fft + n] = -a.sin();
            }
        }
        let mel_bank = build_whisper_mel_filters(n_mels, n_fft, sample_rate);
        let mut mel_spans = Vec::with_capacity(n_mels);
        for m in 0..n_mels {
            let row = &mel_bank[m * n_freqs..(m + 1) * n_freqs];
            let first = row.iter().position(|&v| v != 0.0).unwrap_or(0);
            let last = row.iter().rposition(|&v| v != 0.0).map_or(first, |i| i + 1);
            mel_spans.push((first, last));
        }
        Self {
            window,
            cos_tab,
            sin_tab,
            mel_bank,
            mel_spans,
        }
    }
}

static WHISPER_128_400_TABLES: OnceLock<WhisperMelTables> = OnceLock::new();
static WHISPER_80_400_TABLES: OnceLock<WhisperMelTables> = OnceLock::new();

/// Extract Whisper-style 128-bin log-mel spectrogram chunks of shape `[n_mels, chunk_frames]`
/// (for `Qwen3-ASR-1.7B_encoder.mxq`: `[128, 100]` per 1-second chunk, `n_fft=400`, `hop=160`),
/// returning both the zero-padded chunks and the unpadded valid frame count.
///
/// Uses cached filterbank/DFT tables for standard Whisper geometries (`n_fft=400`, `n_mels=80|128`)
/// and sparse non-zero mel-bin ranges with exact sequential f32 accumulation (bit-identical to
/// `extract_whisper_log_mel_chunks_scalar`).
pub fn extract_whisper_log_mel_chunks_with_frames(
    samples_16k: &[f32],
    n_mels: usize,
    n_fft: usize,
    hop_length: usize,
    chunk_frames: usize,
) -> (Vec<Vec<f32>>, usize) {
    let owned_tables;
    let tables: &WhisperMelTables = if n_fft == 400 && n_mels == 128 {
        WHISPER_128_400_TABLES.get_or_init(|| WhisperMelTables::build(128, 400, 16_000.0))
    } else if n_fft == 400 && n_mels == 80 {
        WHISPER_80_400_TABLES.get_or_init(|| WhisperMelTables::build(80, 400, 16_000.0))
    } else {
        owned_tables = WhisperMelTables::build(n_mels, n_fft, 16_000.0);
        &owned_tables
    };

    let n_freqs = n_fft / 2 + 1;
    let pad = n_fft / 2;
    let total_frames = (samples_16k.len() / hop_length).max(1);

    let mut mel_spec = vec![0.0f32; n_mels * total_frames];
    let mut frame_buf = vec![0.0f32; n_fft];
    let mut power = vec![0.0f32; n_freqs];

    for t in 0..total_frames {
        let center = (t * hop_length) as isize;
        let start_idx = center - pad as isize;
        if start_idx >= 0 && (start_idx as usize) + n_fft <= samples_16k.len() {
            let s = start_idx as usize;
            let src = &samples_16k[s..s + n_fft];
            for n in 0..n_fft {
                frame_buf[n] = src[n] * tables.window[n];
            }
        } else {
            for (n, dst) in frame_buf.iter_mut().enumerate() {
                let idx = start_idx + n as isize;
                // Reflect-pad boundaries like torch.stft(center=True)
                let sample = if samples_16k.is_empty() {
                    0.0
                } else if idx < 0 {
                    let r = (-idx) as usize;
                    samples_16k[r.min(samples_16k.len() - 1)]
                } else if (idx as usize) >= samples_16k.len() {
                    let over = (idx as usize) - (samples_16k.len() - 1);
                    samples_16k[samples_16k.len().saturating_sub(1 + over)]
                } else {
                    samples_16k[idx as usize]
                };
                *dst = sample * tables.window[n];
            }
        }
        for (k, p_slot) in power.iter_mut().enumerate().take(n_freqs) {
            let row_off = k * n_fft;
            let cos_row = &tables.cos_tab[row_off..row_off + n_fft];
            let sin_row = &tables.sin_tab[row_off..row_off + n_fft];
            let mut re = 0.0f32;
            let mut im = 0.0f32;
            for n in 0..n_fft {
                let x = frame_buf[n];
                re += x * cos_row[n];
                im += x * sin_row[n];
            }
            *p_slot = re * re + im * im;
        }
        for m in 0..n_mels {
            let (lo, hi) = tables.mel_spans[m];
            let mut acc = 0.0f32;
            if hi > lo {
                let f_base = m * n_freqs;
                let filt = &tables.mel_bank[f_base + lo..f_base + hi];
                let pwr = &power[lo..hi];
                for i in 0..(hi - lo) {
                    acc += filt[i] * pwr[i];
                }
            }
            mel_spec[m * total_frames + t] = acc.max(1e-10).log10();
        }
    }

    // Whisper dynamic range clamp + normalization: (max(x, max_x - 8) + 4) / 4
    let max_val = mel_spec.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let floor_val = max_val - 8.0;
    for v in &mut mel_spec {
        *v = ((*v).max(floor_val) + 4.0) / 4.0;
    }

    let n_chunks = total_frames.div_ceil(chunk_frames);
    let mut chunks = Vec::with_capacity(n_chunks);
    for c in 0..n_chunks {
        let t0 = c * chunk_frames;
        let copy_len = (total_frames - t0).min(chunk_frames);
        let mut buf = vec![0.0f32; n_mels * chunk_frames];
        for m in 0..n_mels {
            let src_off = m * total_frames + t0;
            let dst_off = m * chunk_frames;
            buf[dst_off..dst_off + copy_len]
                .copy_from_slice(&mel_spec[src_off..src_off + copy_len]);
        }
        chunks.push(buf);
    }
    (chunks, total_frames)
}

/// Uncached scalar reference Whisper log-mel extractor (used by parity tests and microbenchmarks).
pub fn extract_whisper_log_mel_chunks_scalar(
    samples_16k: &[f32],
    n_mels: usize,
    n_fft: usize,
    hop_length: usize,
    chunk_frames: usize,
) -> (Vec<Vec<f32>>, usize) {
    let n_freqs = n_fft / 2 + 1;
    let pad = n_fft / 2;
    let total_frames = (samples_16k.len() / hop_length).max(1);
    let window: Vec<f32> = (0..n_fft)
        .map(|n| 0.5 * (1.0 - (2.0 * PI * n as f32 / n_fft as f32).cos()))
        .collect();
    let mut cos_tab = vec![0.0f32; n_freqs * n_fft];
    let mut sin_tab = vec![0.0f32; n_freqs * n_fft];
    for k in 0..n_freqs {
        let base = 2.0 * PI * k as f32 / n_fft as f32;
        for n in 0..n_fft {
            let a = base * n as f32;
            cos_tab[k * n_fft + n] = a.cos();
            sin_tab[k * n_fft + n] = -a.sin();
        }
    }
    let mel_bank = build_whisper_mel_filters(n_mels, n_fft, 16_000.0);
    let mut mel_spec = vec![0.0f32; n_mels * total_frames];
    let mut frame_buf = vec![0.0f32; n_fft];
    let mut power = vec![0.0f32; n_freqs];

    for t in 0..total_frames {
        let center = (t * hop_length) as isize;
        for (n, dst) in frame_buf.iter_mut().enumerate() {
            let idx = center - pad as isize + n as isize;
            let sample = if samples_16k.is_empty() {
                0.0
            } else if idx < 0 {
                let r = (-idx) as usize;
                samples_16k[r.min(samples_16k.len() - 1)]
            } else if (idx as usize) >= samples_16k.len() {
                let over = (idx as usize) - (samples_16k.len() - 1);
                samples_16k[samples_16k.len().saturating_sub(1 + over)]
            } else {
                samples_16k[idx as usize]
            };
            *dst = sample * window[n];
        }
        for k in 0..n_freqs {
            let mut re = 0.0f32;
            let mut im = 0.0f32;
            let c_row = &cos_tab[k * n_fft..(k + 1) * n_fft];
            let s_row = &sin_tab[k * n_fft..(k + 1) * n_fft];
            for n in 0..n_fft {
                re += frame_buf[n] * c_row[n];
                im += frame_buf[n] * s_row[n];
            }
            power[k] = re * re + im * im;
        }
        for m in 0..n_mels {
            let f_row = &mel_bank[m * n_freqs..(m + 1) * n_freqs];
            let mut acc = 0.0f32;
            for k in 0..n_freqs {
                acc += f_row[k] * power[k];
            }
            mel_spec[m * total_frames + t] = acc.max(1e-10).log10();
        }
    }
    let max_val = mel_spec.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let floor_val = max_val - 8.0;
    for v in &mut mel_spec {
        *v = ((*v).max(floor_val) + 4.0) / 4.0;
    }
    let n_chunks = total_frames.div_ceil(chunk_frames);
    let mut chunks = Vec::with_capacity(n_chunks);
    for c in 0..n_chunks {
        let t0 = c * chunk_frames;
        let mut buf = vec![0.0f32; n_mels * chunk_frames];
        for m in 0..n_mels {
            for dt in 0..chunk_frames {
                let t = t0 + dt;
                if t < total_frames {
                    buf[m * chunk_frames + dt] = mel_spec[m * total_frames + t];
                }
            }
        }
        chunks.push(buf);
    }
    (chunks, total_frames)
}

/// Extract Whisper-style 128-bin log-mel spectrogram chunks of shape `[n_mels, chunk_frames]`.
pub fn extract_whisper_log_mel_chunks(
    samples_16k: &[f32],
    n_mels: usize,
    n_fft: usize,
    hop_length: usize,
    chunk_frames: usize,
) -> Vec<Vec<f32>> {
    extract_whisper_log_mel_chunks_with_frames(samples_16k, n_mels, n_fft, hop_length, chunk_frames)
        .0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AsrTranscriptionResult {
    pub audio_duration_secs: f64,
    pub encoder_ms: f64,
    pub num_audio_chunks: usize,
    pub num_audio_tokens: usize,
    pub encoder_core_mode: CoreMode,
    pub llm: LlmGenerationResult,
}

/// End-to-end pure-Rust Audio-Language / ASR runner (`Qwen3-ASR-1.7B`) on ARIES NPU silicon.
pub struct AsrRunner {
    encoder_model: Arc<LoadedModel>,
    llm: LlmRunner,
    n_mels: usize,
    chunk_frames: usize,
    tokens_per_chunk: usize,
    audio_start_token_id: u32,
    audio_end_token_id: u32,
    audio_token_id: u32,
}

impl AsrRunner {
    pub fn load<P: AsRef<Path>>(
        runtime: &AriesRuntime,
        bundle_dir: P,
        mode_override: Option<CoreMode>,
    ) -> Result<Self> {
        let package = MxqPackage::open(bundle_dir.as_ref())?;
        let audio_path = package
            .audio_mxq_path
            .clone()
            .ok_or_else(|| invalid("bundle has no thinker_config.audio_config.mxq_path"))?;
        let cfg = package
            .config
            .clone()
            .ok_or_else(|| invalid("missing config.json"))?;
        let thinker = cfg.thinker_config.as_ref();
        let enc_mode = mode_override.or_else(|| {
            thinker
                .and_then(|t| t.audio_config.as_ref())
                .and_then(|a| a.core_mode.as_deref())
                .and_then(CoreMode::from_str_name)
        });

        let encoder_model = runtime.load_mxq(&audio_path, enc_mode)?;
        let enc_in = encoder_model
            .input_descs()
            .first()
            .ok_or_else(|| invalid("audio encoder has no inputs"))?;
        let enc_out = encoder_model
            .output_descs()
            .first()
            .ok_or_else(|| invalid("audio encoder has no outputs"))?;
        let n_mels = enc_in.logical_shape[0] as usize;
        let chunk_frames = enc_in.logical_shape[1] as usize;

        let llm = LlmRunner::load(runtime, bundle_dir, mode_override)?;
        let hidden = llm.hidden_size();
        if hidden == 0 || !enc_out.logical_elements().is_multiple_of(hidden) {
            return Err(invalid(
                "audio encoder output elements do not match decoder hidden_size",
            ));
        }
        let tokens_per_chunk = enc_out.logical_elements() / hidden;

        Ok(Self {
            encoder_model,
            llm,
            n_mels,
            chunk_frames,
            tokens_per_chunk,
            audio_start_token_id: thinker
                .and_then(|t| t.audio_start_token_id)
                .unwrap_or(151_669),
            audio_end_token_id: thinker
                .and_then(|t| t.audio_end_token_id)
                .unwrap_or(151_670),
            audio_token_id: thinker.and_then(|t| t.audio_token_id).unwrap_or(151_676),
        })
    }

    pub fn encoder_model(&self) -> &Arc<LoadedModel> {
        &self.encoder_model
    }

    pub fn llm(&self) -> &LlmRunner {
        &self.llm
    }

    /// Transcribe a 16 kHz mono waveform end-to-end on ARIES NPU silicon.
    pub fn transcribe(
        &mut self,
        audio: &AudioWaveform,
        language_hint: Option<&str>,
        params: &GenerationParams,
    ) -> Result<AsrTranscriptionResult> {
        let enc_t0 = Instant::now();
        let (mel_chunks, valid_frames) = extract_whisper_log_mel_chunks_with_frames(
            &audio.samples,
            self.n_mels,
            400,
            160,
            self.chunk_frames,
        );
        let hidden = self.llm.hidden_size();
        let tail_frames = valid_frames % self.chunk_frames;
        let tail_tokens = if tail_frames > 0 {
            qwen3_asr_tail_tokens(tail_frames).min(self.tokens_per_chunk)
        } else {
            self.tokens_per_chunk
        };
        let mut all_audio_embeds =
            Vec::with_capacity(mel_chunks.len() * self.tokens_per_chunk * hidden);
        let mut num_audio_tokens = 0usize;
        let last_idx = mel_chunks.len().saturating_sub(1);
        for (idx, chunk) in mel_chunks.iter().enumerate() {
            let res = self.encoder_model.infer_f32(chunk, None, None)?;
            let feat = res
                .outputs
                .into_iter()
                .next()
                .ok_or_else(|| invalid("audio encoder produced empty output"))?;
            let keep_tokens = if idx == last_idx {
                tail_tokens
            } else {
                self.tokens_per_chunk
            };
            let keep_elems = keep_tokens.saturating_mul(hidden).min(feat.len());
            all_audio_embeds.extend_from_slice(&feat[..keep_elems]);
            num_audio_tokens += keep_elems / hidden;
        }
        let encoder_ms = enc_t0.elapsed().as_secs_f64() * 1000.0;

        // Build Qwen3-ASR chat prompt with `<|audio_start|><|audio_pad|>...<|audio_end|>`
        let tok = self.llm.tokenizer();
        let mut prompt_tokens = tok.encode("<|im_start|>system\n<|im_end|>\n<|im_start|>user\n")?;
        prompt_tokens.push(self.audio_start_token_id);
        let audio_start_idx = prompt_tokens.len();
        prompt_tokens.extend(std::iter::repeat_n(self.audio_token_id, num_audio_tokens));
        prompt_tokens.push(self.audio_end_token_id);
        let suffix = match language_hint {
            Some(lang) if !lang.is_empty() => {
                format!("<|im_end|>\n<|im_start|>assistant\nlanguage {lang}<asr_text>")
            }
            _ => "<|im_end|>\n<|im_start|>assistant\n".to_owned(),
        };
        prompt_tokens.extend(tok.encode(&suffix)?);

        let mut prompt_embeds = self.llm.lookup_embeddings(&prompt_tokens)?;
        let dst_off = audio_start_idx * hidden;
        let dst_len = num_audio_tokens * hidden;
        prompt_embeds[dst_off..dst_off + dst_len].copy_from_slice(&all_audio_embeds[..dst_len]);

        let llm_res =
            self.llm
                .generate_from_embeddings("<audio>", prompt_tokens, &prompt_embeds, params)?;
        Ok(AsrTranscriptionResult {
            audio_duration_secs: audio.samples.len() as f64 / audio.sample_rate.max(1) as f64,
            encoder_ms,
            num_audio_chunks: mel_chunks.len(),
            num_audio_tokens,
            encoder_core_mode: self.encoder_model.mode(),
            llm: llm_res,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_pcm16_decode_and_whisper_128_log_mel() {
        // Synthesize a valid 16 kHz mono 16-bit PCM WAV buffer (0.5 s = 8000 samples)
        let sr = 16_000u32;
        let n = 8_000usize;
        let data_bytes = (n * 2) as u32;
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&1u16.to_le_bytes()); // mono
        wav.extend_from_slice(&sr.to_le_bytes());
        wav.extend_from_slice(&(sr * 2).to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..n {
            let s = (0.5 * (2.0 * PI * 440.0 * i as f32 / sr as f32).sin() * 32767.0) as i16;
            wav.extend_from_slice(&s.to_le_bytes());
        }

        let wf = AudioWaveform::from_wav_bytes(&wav).expect("decode wav");
        assert_eq!(wf.sample_rate, 16_000);
        assert_eq!(wf.samples.len(), n);

        let (chunks, valid_frames) =
            extract_whisper_log_mel_chunks_with_frames(&wf.samples, 128, 400, 160, 100);
        assert_eq!(valid_frames, 50);
        assert_eq!(qwen3_asr_tail_tokens(valid_frames), 7);
        assert_eq!(qwen3_asr_tail_tokens(100), 13);
        assert_eq!(qwen3_asr_tail_tokens(0), 0);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].len(), 128 * 100);
        assert!(chunks[0].iter().all(|v| v.is_finite()));

        // Verify cached sparse-mel path is bit-identical to the uncached scalar baseline.
        let (scalar_chunks, scalar_frames) =
            extract_whisper_log_mel_chunks_scalar(&wf.samples, 128, 400, 160, 100);
        assert_eq!(valid_frames, scalar_frames);
        assert_eq!(chunks.len(), scalar_chunks.len());
        for (idx, (&a, &b)) in chunks[0].iter().zip(scalar_chunks[0].iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "cached Whisper log-mel diverged at bin {idx}: cached={a} scalar={b}"
            );
        }
    }
}
