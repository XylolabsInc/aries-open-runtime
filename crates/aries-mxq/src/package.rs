// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Hugging Face `.mxqpkg` / `*-aries-rb` runtime bundle manifest & config parser.

use crate::error::{MxqError, Result};
use crate::model::CoreMode;
use crate::parser::MxqFile;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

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
    #[serde(default)]
    pub target_clusters: Vec<String>,
    #[serde(default)]
    pub target_cores: Vec<String>,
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
pub struct HfAriesConfig {
    pub model_type: Option<String>,
    #[serde(default)]
    pub architectures: Vec<String>,
    pub vocab_size: Option<usize>,
    pub hidden_size: Option<usize>,
    pub intermediate_size: Option<usize>,
    pub num_hidden_layers: Option<usize>,
    pub num_attention_heads: Option<usize>,
    pub num_key_value_heads: Option<usize>,
    pub max_position_embeddings: Option<usize>,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<serde_json::Value>,
    pub mxq_path: Option<String>,
    pub target_device: Option<String>,
    pub core_mode: Option<String>,
    pub dev_no: Option<usize>,
    pub max_batch_size: Option<usize>,
    #[serde(default)]
    pub npu_prefill_chunk_size: BTreeMap<String, usize>,
    #[serde(default)]
    pub target_clusters: Vec<String>,
}

impl HfAriesConfig {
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
    pub embedding_safetensors: Option<PathBuf>,
    pub tokenizer_json: Option<PathBuf>,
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

        let config_path = root_dir.join("config.json");
        let config = if config_path.is_file() {
            let text = std::fs::read_to_string(&config_path)?;
            Some(serde_json::from_str::<HfAriesConfig>(&text)?)
        } else {
            None
        };

        let mxq_rel = config
            .as_ref()
            .and_then(|c| c.mxq_path.clone())
            .or_else(|| {
                manifest.as_ref().and_then(|m| {
                    m.artifacts
                        .iter()
                        .find(|a| a.role == "mxq")
                        .map(|a| a.destination.clone())
                })
            })
            .unwrap_or_else(|| "decoder.mxq".to_owned());

        let mxq_path = root_dir.join(&mxq_rel);
        if !mxq_path.is_file() {
            return Err(MxqError::MissingBundleFile(mxq_path.display().to_string()));
        }

        let emb_rel = manifest
            .as_ref()
            .and_then(|m| {
                m.artifacts
                    .iter()
                    .find(|a| a.role == "embedding")
                    .map(|a| a.destination.clone())
            })
            .unwrap_or_else(|| "model.safetensors".to_owned());
        let emb_candidate = root_dir.join(&emb_rel);
        let embedding_safetensors = emb_candidate.is_file().then_some(emb_candidate);

        let tok_candidate = root_dir.join("tokenizer.json");
        let tokenizer_json = tok_candidate.is_file().then_some(tok_candidate);

        Ok(Self {
            root_dir,
            manifest,
            config,
            mxq_path,
            embedding_safetensors,
            tokenizer_json,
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
            let path = self.root_dir.join(rel);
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
