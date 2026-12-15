// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Hugging Face `.mxqpkg` / `*-aries-rb` runtime bundle manifest & config parser.

use crate::error::{MxqError, Result};
use crate::model::CoreMode;
use crate::parser::MxqFile;
use serde::{Deserialize, Deserializer, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

fn de_null_default<'de, D, T>(deserializer: D) -> std::result::Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfArtifact {
    pub destination: String,
    pub path: String,
    pub role: String,
    pub sha256: Option<String>,
    pub size_bytes: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfBundleProfile {
    pub name: Option<String>,
    pub target_device: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfRuntimePlacement {
    pub core_mode: Option<String>,
    #[serde(default, deserialize_with = "de_null_default")]
    pub target_clusters: Vec<serde_json::Value>,
    #[serde(default, deserialize_with = "de_null_default")]
    pub target_cores: Vec<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfRuntimeManifest {
    pub kind: Option<String>,
    pub model: Option<String>,
    pub compile_scheme: Option<String>,
    pub profile: Option<HfBundleProfile>,
    pub runtime_placement: Option<HfRuntimePlacement>,
    #[serde(default)]
    pub artifacts: Vec<HfArtifact>,
    #[serde(default)]
    pub files: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfVisionConfig {
    pub mxq_path: Option<String>,
    pub core_mode: Option<String>,
    pub patch_size: Option<usize>,
    pub spatial_merge_size: Option<usize>,
    pub temporal_patch_size: Option<usize>,
    pub hidden_size: Option<usize>,
    pub out_hidden_size: Option<usize>,
    pub embed_dim: Option<usize>,
    pub depth: Option<usize>,
    pub num_heads: Option<usize>,
    pub num_position_embeddings: Option<usize>,
    #[serde(default, deserialize_with = "de_null_default")]
    pub deepstack_visual_indexes: Vec<usize>,
    pub vision_output_order: Option<Vec<usize>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfAudioConfig {
    pub mxq_path: Option<String>,
    pub core_mode: Option<String>,
    pub d_model: Option<usize>,
    pub output_dim: Option<usize>,
    pub num_mel_bins: Option<usize>,
    pub n_window: Option<usize>,
    pub n_window_infer: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfThinkerConfig {
    pub model_type: Option<String>,
    pub audio_token_id: Option<u32>,
    pub audio_start_token_id: Option<u32>,
    pub audio_end_token_id: Option<u32>,
    pub audio_config: Option<HfAudioConfig>,
    pub text_config: Option<Box<HfAriesConfig>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfRopeScaling {
    #[serde(rename = "type")]
    pub scaling_type: Option<String>,
    pub rope_type: Option<String>,
    #[serde(default, deserialize_with = "de_null_default")]
    pub mrope_section: Vec<usize>,
    #[serde(default, deserialize_with = "de_null_default")]
    pub mrope_interleaved: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfPreprocessorConfig {
    pub patch_size: Option<usize>,
    pub temporal_patch_size: Option<usize>,
    pub merge_size: Option<usize>,
    pub image_mean: Option<[f32; 3]>,
    pub image_std: Option<[f32; 3]>,
    pub feature_size: Option<usize>,
    pub hop_length: Option<usize>,
    pub n_fft: Option<usize>,
    pub chunk_length: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfAriesConfig {
    pub model_type: Option<String>,
    #[serde(default, deserialize_with = "de_null_default")]
    pub architectures: Vec<String>,
    pub vocab_size: Option<usize>,
    pub hidden_size: Option<usize>,
    pub intermediate_size: Option<usize>,
    pub num_hidden_layers: Option<usize>,
    pub num_attention_heads: Option<usize>,
    pub head_dim: Option<usize>,
    pub num_key_value_heads: Option<usize>,
    pub max_position_embeddings: Option<usize>,
    pub rope_theta: Option<f64>,
    pub rope_scaling: Option<HfRopeScaling>,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<serde_json::Value>,
    pub vision_start_token_id: Option<u32>,
    pub vision_end_token_id: Option<u32>,
    pub image_token_id: Option<u32>,
    pub video_token_id: Option<u32>,
    pub dynamic_vision: Option<bool>,
    pub vision_config: Option<HfVisionConfig>,
    pub text_config: Option<Box<HfAriesConfig>>,
    pub thinker_config: Option<HfThinkerConfig>,
    pub mxq_path: Option<String>,
    pub target_device: Option<String>,
    pub core_mode: Option<String>,
    pub dev_no: Option<usize>,
    pub max_batch_size: Option<usize>,
    #[serde(default, deserialize_with = "de_null_default")]
    pub npu_prefill_chunk_size: BTreeMap<String, usize>,
    #[serde(default, deserialize_with = "de_null_default")]
    pub target_clusters: Vec<serde_json::Value>,
}

impl HfAriesConfig {
    /// Return the effective text-decoder configuration, flattening nested `text_config`
    /// (Qwen3-VL) or `thinker_config.text_config` (Qwen3-ASR) when present.
    pub fn effective_text_config(&self) -> Self {
        let nested = self
            .text_config
            .as_deref()
            .or_else(|| self.thinker_config.as_ref()?.text_config.as_deref());
        let Some(sub) = nested else {
            return self.clone();
        };
        let mut out = sub.clone();
        if out.max_batch_size.is_none() {
            out.max_batch_size = self.max_batch_size;
        }
        if out.target_device.is_none() {
            out.target_device = self.target_device.clone();
        }
        if out.core_mode.is_none() {
            out.core_mode = self.core_mode.clone();
        }
        if out.bos_token_id.is_none() {
            out.bos_token_id = self.bos_token_id;
        }
        if out.eos_token_id.is_none() {
            out.eos_token_id = self.eos_token_id.clone();
        }
        if out.npu_prefill_chunk_size.is_empty() {
            out.npu_prefill_chunk_size = self.npu_prefill_chunk_size.clone();
        }
        out
    }

    pub fn preferred_core_mode(&self) -> CoreMode {
        self.core_mode
            .as_deref()
            .and_then(CoreMode::from_str_name)
            .unwrap_or(CoreMode::Global8)
    }

    pub fn prefill_chunk_size(&self, mode: CoreMode) -> usize {
        let key = mode.to_string();
        self.npu_prefill_chunk_size
            .get(&key)
            .copied()
            .unwrap_or(128)
    }

    pub fn eos_token_ids(&self) -> Vec<u32> {
        match &self.eos_token_id {
            Some(serde_json::Value::Number(n)) => n
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .into_iter()
                .collect(),
            Some(serde_json::Value::Array(arr)) => arr
                .iter()
                .filter_map(|v| v.as_u64().and_then(|x| u32::try_from(x).ok()))
                .collect(),
            _ => Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct MxqPackage {
    pub root_dir: PathBuf,
    pub manifest: Option<HfRuntimeManifest>,
    pub config: Option<HfAriesConfig>,
    pub mxq_path: PathBuf,
    pub vision_mxq_path: Option<PathBuf>,
    pub audio_mxq_path: Option<PathBuf>,
    pub preprocessor_config: Option<PathBuf>,
    pub embedding_safetensors: Option<PathBuf>,
    pub tokenizer_json: Option<PathBuf>,
    pub vocab_json: Option<PathBuf>,
    pub merges_txt: Option<PathBuf>,
    pub tokenizer_config_json: Option<PathBuf>,
    pub generation_config: Option<PathBuf>,
}

impl MxqPackage {
    pub fn open<P: AsRef<Path>>(dir: P) -> Result<Self> {
        let root_dir = dir.as_ref().to_path_buf();

        let manifest_path = root_dir.join("HF_RUNTIME_MANIFEST.json");
        let manifest = if manifest_path.is_file() {
            let text = std::fs::read_to_string(&manifest_path)?;
            Some(serde_json::from_str::<HfRuntimeManifest>(&text)?)
        } else {
            None
        };

        let artifact = |role: &str, fallback: &str| {
            let name = manifest
                .as_ref()
                .and_then(|m| m.artifacts.iter().find(|entry| entry.role == role))
                .map_or(fallback, |entry| entry.destination.as_str());
            bundle_path(&root_dir, name)
        };

        let config_path = artifact("config", "config.json")?;
        let config = if config_path.is_file() {
            let text = std::fs::read_to_string(&config_path)?;
            Some(serde_json::from_str::<HfAriesConfig>(&text)?)
        } else {
            None
        };

        let text_mxq_name = config.as_ref().and_then(|c| {
            c.mxq_path
                .as_deref()
                .or_else(|| c.text_config.as_deref()?.mxq_path.as_deref())
                .or_else(|| {
                    c.thinker_config
                        .as_ref()?
                        .text_config
                        .as_deref()?
                        .mxq_path
                        .as_deref()
                })
        });
        let mxq_path = match text_mxq_name {
            Some(name) => bundle_path(&root_dir, name)?,
            None => artifact("mxq", "decoder.mxq")?,
        };
        if !mxq_path.is_file() {
            return Err(MxqError::MissingBundleFile(mxq_path.display().to_string()));
        }

        let existing = |p: PathBuf| p.is_file().then_some(p);
        let vision_mxq_path = match config
            .as_ref()
            .and_then(|c| c.vision_config.as_ref())
            .and_then(|vc| vc.mxq_path.as_deref())
        {
            Some(name) => existing(bundle_path(&root_dir, name)?),
            None => None,
        };
        let audio_mxq_path = match config
            .as_ref()
            .and_then(|c| c.thinker_config.as_ref())
            .and_then(|tc| tc.audio_config.as_ref())
            .and_then(|ac| ac.mxq_path.as_deref())
        {
            Some(name) => existing(bundle_path(&root_dir, name)?),
            None => None,
        };
        let preprocessor_config =
            existing(artifact("preprocessor_config", "preprocessor_config.json")?);
        let embedding_safetensors = existing(artifact("embedding", "model.safetensors")?);
        let tokenizer_json = existing(artifact("tokenizer", "tokenizer.json")?);
        let vocab_json = existing(artifact("vocab", "vocab.json")?);
        let merges_txt = existing(artifact("merges", "merges.txt")?);
        let tokenizer_config_json =
            existing(artifact("tokenizer_config", "tokenizer_config.json")?);
        let generation_config = existing(artifact("generation_config", "generation_config.json")?);

        Ok(Self {
            root_dir,
            manifest,
            config,
            mxq_path,
            vision_mxq_path,
            audio_mxq_path,
            preprocessor_config,
            embedding_safetensors,
            tokenizer_json,
            vocab_json,
            merges_txt,
            tokenizer_config_json,
            generation_config,
        })
    }

    pub fn open_mxq(&self) -> Result<MxqFile> {
        MxqFile::open(&self.mxq_path)
    }

    /// Verify SHA-256 digests of all locally present files listed in `HF_RUNTIME_MANIFEST.json`.
    pub fn verify_manifest_sha256(&self) -> Result<usize> {
        let Some(manifest) = &self.manifest else {
            return Ok(0);
        };
        let mut verified = 0usize;
        for (rel, expected) in &manifest.files {
            let path = bundle_path(&self.root_dir, rel)?;
            if !path.is_file() {
                continue;
            }
            let computed = sha256_file(&path)?;
            if !computed.eq_ignore_ascii_case(expected) {
                return Err(MxqError::Sha256Mismatch {
                    file: rel.clone(),
                    expected: expected.clone(),
                    computed,
                });
            }
            verified += 1;
        }
        Ok(verified)
    }
}

fn bundle_path(root: &Path, name: &str) -> Result<PathBuf> {
    use std::path::Component;
    if name.is_empty()
        || !Path::new(name)
            .components()
            .all(|c| matches!(c, Component::Normal(_) | Component::CurDir))
    {
        return Err(MxqError::MissingBundleFile(format!(
            "invalid relative artifact path {name:?}"
        )));
    }
    Ok(root.join(name))
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let mut f = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Ok(hex)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_qwen3_asr_null_architectures_and_numeric_clusters() {
        let raw = r#"{
            "architectures": ["MobilintQwen3ASRForConditionalGeneration"],
            "model_type": "mobilint-qwen3_asr",
            "thinker_config": {
                "audio_start_token_id": 151669,
                "audio_end_token_id": 151670,
                "audio_token_id": 151676,
                "audio_config": {
                    "core_mode": "global8",
                    "d_model": 1024,
                    "output_dim": 2048,
                    "num_mel_bins": 128,
                    "mxq_path": "Qwen3-ASR-1.7B_encoder.mxq"
                },
                "text_config": {
                    "architectures": null,
                    "core_mode": "global8",
                    "hidden_size": 2048,
                    "max_position_embeddings": 65536,
                    "mxq_path": "Qwen3-ASR-1.7B_decoder.mxq",
                    "target_clusters": [0, 1],
                    "rope_scaling": {
                        "mrope_interleaved": true,
                        "mrope_section": [24, 20, 20],
                        "rope_type": "default"
                    }
                }
            }
        }"#;
        let cfg: HfAriesConfig = serde_json::from_str(raw).expect("parse Qwen3-ASR config");
        let eff = cfg.effective_text_config();
        assert_eq!(eff.hidden_size, Some(2048));
        assert_eq!(eff.mxq_path.as_deref(), Some("Qwen3-ASR-1.7B_decoder.mxq"));
        assert!(eff.architectures.is_empty());
        assert_eq!(eff.target_clusters.len(), 2);
    }
}
