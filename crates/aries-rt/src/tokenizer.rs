// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure-Rust Hugging Face `tokenizer.json` loader and lightweight greedy-vocab tokenizer.

use crate::error::{Result, RuntimeError};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Deserialize)]
struct RawTokenizerJson {
    #[serde(default)]
    added_tokens: Vec<RawAddedToken>,
    model: Option<RawTokenizerModel>,
}

#[derive(Debug, Deserialize)]
struct RawAddedToken {
    id: u32,
    content: String,
}

#[derive(Debug, Deserialize)]
struct RawTokenizerModel {
    #[serde(default)]
    vocab: HashMap<String, u32>,
}

/// Pure-Rust tokenizer supporting Hugging Face `tokenizer.json` vocabularies and ASCII fallback.
#[derive(Debug, Clone)]
pub struct SimpleTokenizer {
    token_to_id: HashMap<String, u32>,
    id_to_token: HashMap<u32, String>,
    max_token_bytes: usize,
    byte_fallback: bool,
}

impl SimpleTokenizer {
    pub fn from_hf_json<P: AsRef<Path>>(path: P) -> Result<Self> {
        let text = std::fs::read_to_string(path)?;
        let raw: RawTokenizerJson = serde_json::from_str(&text)
            .map_err(|e| RuntimeError::Tokenizer(format!("invalid tokenizer.json: {e}")))?;

        let mut token_to_id = HashMap::new();
        let mut id_to_token = HashMap::new();
        let mut max_token_bytes = 1usize;

        if let Some(model) = raw.model {
            for (tok, id) in model.vocab {
                max_token_bytes = max_token_bytes.max(tok.len());
                id_to_token.insert(id, tok.clone());
                token_to_id.insert(tok, id);
            }
        }
        for added in raw.added_tokens {
            max_token_bytes = max_token_bytes.max(added.content.len());
            id_to_token.insert(added.id, added.content.clone());
            token_to_id.insert(added.content, added.id);
        }

        if token_to_id.is_empty() {
            return Ok(Self::ascii_fallback());
        }

        Ok(Self {
            token_to_id,
            id_to_token,
            max_token_bytes: max_token_bytes.min(64),
            byte_fallback: false,
        })
    }

    pub fn ascii_fallback() -> Self {
        let mut token_to_id = HashMap::with_capacity(256);
        let mut id_to_token = HashMap::with_capacity(256);
        for b in 0u8..=127u8 {
            let s = (b as char).to_string();
            token_to_id.insert(s.clone(), u32::from(b));
            id_to_token.insert(u32::from(b), s);
        }
        Self {
            token_to_id,
            id_to_token,
            max_token_bytes: 1,
            byte_fallback: true,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    /// Encode text into token IDs using greedy longest-match with GPT-2/BPE space (`Ġ`) handling.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        if self.byte_fallback {
            return text.bytes().map(|b| u32::from(b & 0x7f)).collect();
        }
        // Normalize spaces to GPT-2 BPE marker `Ġ` when present in vocab
        let uses_gpt2_space = self.token_to_id.contains_key("Ġthe")
            || self.token_to_id.contains_key("Ġ")
            || self.token_to_id.contains_key("Ġa");
        let normalized = if uses_gpt2_space {
            text.replace(' ', "Ġ").replace('\n', "Ċ")
        } else {
            text.to_owned()
        };

        let mut ids = Vec::new();
        let bytes = normalized.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            let max_end = (i + self.max_token_bytes).min(bytes.len());
            let mut matched = None;
            let mut end = max_end;
            while end > i {
                if normalized.is_char_boundary(end)
                    && let Some(&id) = self.token_to_id.get(&normalized[i..end])
                {
                    matched = Some((id, end));
                    break;
                }
                end -= 1;
            }
            if let Some((id, next_i)) = matched {
                ids.push(id);
                i = next_i;
            } else {
                // Single UTF-8 char fallback
                let ch_len = normalized[i..]
                    .chars()
                    .next()
                    .map(char::len_utf8)
                    .unwrap_or(1);
                ids.push(u32::from(bytes[i]));
                i += ch_len;
            }
        }
        ids
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut raw = String::new();
        for &id in ids {
            if let Some(tok) = self.id_to_token.get(&id) {
                raw.push_str(tok);
            } else if id < 128 {
                raw.push(id as u8 as char);
            }
        }
        if self.byte_fallback {
            return raw;
        }
        let uses_gpt2_bpe = self.token_to_id.contains_key("Ġthe")
            || self.token_to_id.contains_key("Ġ")
            || self.token_to_id.contains_key("Ġa");
        if uses_gpt2_bpe {
            decode_gpt2_byte_bpe(&raw)
        } else {
            raw.replace('▁', " ")
        }
    }
}

/// Invert the GPT-2/Qwen byte-level BPE Unicode table back to valid UTF-8.
fn decode_gpt2_byte_bpe(s: &str) -> String {
    let mut table = [0u8; 324];
    let mut valid = [false; 324];
    let mut n = 0usize;
    for b in 0u16..=255u16 {
        let is_direct = (33..=126).contains(&b)
            || (161..=172).contains(&b)
            || (174..=255).contains(&b);
        let cp = if is_direct {
            b as usize
        } else {
            let c = 256 + n;
            n += 1;
            c
        };
        if cp < table.len() {
            table[cp] = b as u8;
            valid[cp] = true;
        }
    }

    let mut bytes = Vec::with_capacity(s.len());
    for ch in s.chars() {
        let cp = ch as usize;
        if cp < table.len() && valid[cp] {
            bytes.push(table[cp]);
        } else {
            let mut tmp = [0u8; 4];
            bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}
