// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust ByteLevel BPE tokenizer for Qwen2.5, Qwen3, Qwen2-VL, Llama-3, and GPT-2 HF bundles.

use crate::error::{Result, RuntimeError};
use serde::Deserialize;
use serde_json::Value;
use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::path::Path;
use unicode_normalization_alignments::UnicodeNormalization;

const QWEN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN35: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const LLAMA: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const LLAMA_PLUS: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const DIGITS_1_3: &str = r"\p{N}{1,3}";
const O200K: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const NEMOTRON_H: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const RAON: &str = " ?[\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+| ?(?:(?:(?![\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}])\\p{L})\\p{M}*)+(?: (?:(?:(?![\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}])\\p{L})\\p{M}*)+)*|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SplitMode {
    None,
    /// Qwen2.5/Qwen3/Qwen2-VL (`digits = 1, include_marks = false`), Qwen3.5 (`digits = 1,
    /// include_marks = true`), and Llama-3 (`digits = 3, include_marks = false`) Split regexes.
    Tiktoken(usize, bool),
    /// Two-stage Split: isolate `\p{N}{1,digits}` first, then apply Tiktoken Split on each
    /// non-digit span (e.g. MiniCPM5 `Sequence[Split("\p{N}{1,3}"), Split(LLAMA_PLUS), ByteLevel]`).
    DigitsThenTiktoken(usize, bool),
    /// Shared word alternatives of `o200k_base` and Nemotron-H.
    O200k {
        digits: usize,
        contractions: bool,
    },
    /// KRAFTON `Raon-1-nano` Split regex (CJK/Kana spans, multi-word non-CJK letter spans,
    /// right-aligned 1..3 digit groups).
    Raon,
    /// Standard GPT-2 `ByteLevel { use_regex: true }`.
    Gpt2,
    /// `Sequence[Digits { individual_digits: true }, ByteLevel { use_regex: true }]` (SmolLM2,
    /// SmolVLM2): every number character alone, then the GPT-2 split on each span between them.
    DigitsThenGpt2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BpeMode {
    ByteLevel,
    /// SentencePiece-style BPE (Gemma 4): Replace(" " -> "\u{2581}") + UTF-8 char/byte_fallback `<0xHH>`.
    SentencePieceBpe,
}

#[derive(Deserialize)]
struct TokenizerFile {
    model: Model,
    #[serde(default)]
    added_tokens: Vec<AddedToken>,
    #[serde(default)]
    normalizer: Value,
    #[serde(default)]
    pre_tokenizer: Value,
    #[serde(default)]
    post_processor: Value,
    #[serde(default)]
    decoder: Value,
}

#[derive(Deserialize)]
struct AddedToken {
    id: u32,
    content: String,
    #[serde(default)]
    single_word: bool,
    #[serde(default)]
    lstrip: bool,
    #[serde(default)]
    rstrip: bool,
    #[serde(default)]
    normalized: bool,
    #[serde(default)]
    special: bool,
}

#[derive(Deserialize)]
struct Model {
    #[serde(rename = "type")]
    kind: String,
    vocab: HashMap<String, u32>,
    merges: Vec<Merge>,
    #[serde(default)]
    ignore_merges: Option<bool>,
    #[serde(default)]
    byte_fallback: Option<bool>,
    dropout: Option<f32>,
    continuing_subword_prefix: Option<String>,
    end_of_word_suffix: Option<String>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Merge {
    Pair([String; 2]),
    Text(String),
}

fn unsupported(detail: &str) -> RuntimeError {
    RuntimeError::Tokenizer(format!(
        "{detail}. Full HF pipelines need the tokenizers crate"
    ))
}

/// Reversible ByteLevel alphabet mapping whitespace and control bytes above U+00FF.
fn byte_alphabet() -> [char; 256] {
    let mut extra = 256;
    std::array::from_fn(|byte| {
        let cp = match byte {
            33..=126 | 161..=172 | 174..=255 => byte as u32,
            _ => {
                extra += 1;
                extra - 1
            }
        };
        char::from_u32(cp).expect("valid unicode scalar")
    })
}

fn split_profile(pre: &Value) -> Result<SplitMode> {
    let (mode, byte_level) = match pre["type"].as_str() {
        Some("Sequence") => {
            let parts = pre["pretokenizers"].as_array().map(Vec::as_slice);
            let (mode, bytes) = match parts {
                Some([digits, bytes])
                    if digits["type"] == "Digits"
                        && digits["individual_digits"] == true
                        && bytes["use_regex"] == true =>
                {
                    if bytes["type"] != "ByteLevel" || bytes["add_prefix_space"] != false {
                        return Err(unsupported("unsupported ByteLevel settings"));
                    }
                    return Ok(SplitMode::DigitsThenGpt2);
                }
                Some([split, bytes]) => {
                    if split["type"] != "Split"
                        || split["behavior"] != "Isolated"
                        || split["invert"] != false
                    {
                        return Err(unsupported("unsupported Split settings"));
                    }
                    let mode = match split["pattern"]["Regex"].as_str() {
                        Some(QWEN) => SplitMode::Tiktoken(1, false),
                        Some(QWEN35) => SplitMode::Tiktoken(1, true),
                        Some(LLAMA) => SplitMode::Tiktoken(3, false),
                        Some(O200K) => SplitMode::O200k {
                            digits: 3,
                            contractions: true,
                        },
                        Some(NEMOTRON_H) => SplitMode::O200k {
                            digits: 1,
                            contractions: false,
                        },
                        Some(RAON) => SplitMode::Raon,
                        _ => return Err(unsupported("unsupported Split expression")),
                    };
                    (mode, bytes)
                }
                Some([digit_split, split, bytes]) => {
                    if digit_split["type"] != "Split"
                        || digit_split["behavior"] != "Isolated"
                        || digit_split["invert"] != false
                        || digit_split["pattern"]["Regex"].as_str() != Some(DIGITS_1_3)
                        || split["type"] != "Split"
                        || split["behavior"] != "Isolated"
                        || split["invert"] != false
                    {
                        return Err(unsupported("unsupported Split settings"));
                    }
                    let include_marks = match split["pattern"]["Regex"].as_str() {
                        Some(LLAMA_PLUS) | Some(LLAMA) => false,
                        _ => return Err(unsupported("unsupported Split expression")),
                    };
                    (SplitMode::DigitsThenTiktoken(3, include_marks), bytes)
                }
                _ => return Err(unsupported("unsupported pre-tokenizer sequence")),
            };
            if bytes["type"] != "ByteLevel"
                || bytes["add_prefix_space"] != false
                || bytes["use_regex"] != false
            {
                return Err(unsupported("unsupported ByteLevel settings"));
            }
            (mode, bytes)
        }
        Some("ByteLevel") => {
            if pre["add_prefix_space"] != false {
                return Err(unsupported("unsupported ByteLevel add_prefix_space"));
            }
            let mode = if pre["use_regex"].as_bool().unwrap_or(false) {
                SplitMode::Gpt2
            } else {
                SplitMode::None
            };
            (mode, pre)
        }
        _ => return Err(unsupported("expected a ByteLevel pre-tokenizer")),
    };
    let _ = byte_level;
    Ok(mode)
}

const GEMMA4_BOS_TOKEN: &str = "<bos>";
const GEMMA4_BOS_ID: u32 = 2;

fn template_type_id_zero(obj: &Value) -> bool {
    obj.get("type_id").is_none_or(|v| v == 0)
}

fn template_is_sequence_a(post: &Value) -> bool {
    let Some([only]) = post["single"].as_array().map(Vec::as_slice) else {
        return false;
    };
    only.as_object().is_some_and(|m| m.len() == 1)
        && only["Sequence"]["id"] == "A"
        && template_type_id_zero(&only["Sequence"])
        && post
            .get("special_tokens")
            .is_none_or(|st| st.is_null() || st.as_object().is_some_and(serde_json::Map::is_empty))
}

fn gemma4_template_bos_prefix(
    post: &Value,
    vocab: &HashMap<String, u32>,
    gemma4_special_bos: Option<u32>,
) -> Result<Option<u32>> {
    if template_is_sequence_a(post) {
        return Ok(None);
    }
    if let Some([prefix, body]) = post["single"].as_array().map(Vec::as_slice)
        && prefix.as_object().is_some_and(|m| m.len() == 1)
        && body.as_object().is_some_and(|m| m.len() == 1)
        && prefix["SpecialToken"]["id"] == GEMMA4_BOS_TOKEN
        && template_type_id_zero(&prefix["SpecialToken"])
        && body["Sequence"]["id"] == "A"
        && template_type_id_zero(&body["Sequence"])
        && vocab.get(GEMMA4_BOS_TOKEN) == Some(&GEMMA4_BOS_ID)
        && gemma4_special_bos == Some(GEMMA4_BOS_ID)
        && let Some(specials) = post["special_tokens"].as_object()
        && specials.len() == 1
        && let Some(entry) = specials.get(GEMMA4_BOS_TOKEN).and_then(Value::as_object)
        && entry.get("id") == Some(&Value::String(GEMMA4_BOS_TOKEN.to_string()))
        && entry.get("ids") == Some(&serde_json::json!([GEMMA4_BOS_ID]))
        && entry.get("tokens") == Some(&serde_json::json!([GEMMA4_BOS_TOKEN]))
    {
        return Ok(Some(GEMMA4_BOS_ID));
    }
    Err(unsupported("unsupported post-processor"))
}

fn llama_template_bos_prefix(post: &Value, vocab: &HashMap<String, u32>) -> Result<Option<u32>> {
    if let Some([prefix, body]) = post["single"].as_array().map(Vec::as_slice)
        && body["Sequence"]["id"] == "A"
        && let Some(name) = prefix["SpecialToken"]["id"].as_str()
        && let Some(&id) = vocab.get(name)
        && post["special_tokens"][name]["ids"] == serde_json::json!([id])
    {
        return Ok(Some(id));
    }
    Err(unsupported("unsupported post-processor"))
}

fn bos_prefix(
    post: &Value,
    vocab: &HashMap<String, u32>,
    bpe_mode: BpeMode,
    gemma4_special_bos: Option<u32>,
) -> Result<Option<u32>> {
    if post.is_null() {
        return Ok(None);
    }
    match bpe_mode {
        BpeMode::SentencePieceBpe => {
            // Gemma 4 (`[A]` or `[<bos>, A]`) and Metaspace SentencePiece BPE (`[<|im_start|>, A]` / `[<s>, A]`).
            if post["type"] == "TemplateProcessing" {
                if let Ok(bos) = gemma4_template_bos_prefix(post, vocab, gemma4_special_bos) {
                    return Ok(bos);
                }
                if let Some([prefix, body]) = post["single"].as_array().map(Vec::as_slice)
                    && matches!(
                        prefix["SpecialToken"]["id"].as_str(),
                        Some("<s>" | "<|im_start|>" | "<|begin_of_text|>")
                    )
                    && template_type_id_zero(&prefix["SpecialToken"])
                    && body["Sequence"]["id"] == "A"
                    && template_type_id_zero(&body["Sequence"])
                {
                    return llama_template_bos_prefix(post, vocab);
                }
            }
        }
        BpeMode::ByteLevel => {
            if post["type"] == "ByteLevel" {
                return Ok(None);
            }
            if post["type"] == "TemplateProcessing" {
                if template_is_sequence_a(post) {
                    return Ok(None);
                }
                if let Some([prefix, body]) = post["single"].as_array().map(Vec::as_slice)
                    && matches!(
                        prefix["SpecialToken"]["id"].as_str(),
                        Some("<s>" | "<|begin_of_text|>" | "<|startoftext|>")
                    )
                    && template_type_id_zero(&prefix["SpecialToken"])
                    && body["Sequence"]["id"] == "A"
                    && template_type_id_zero(&body["Sequence"])
                {
                    return llama_template_bos_prefix(post, vocab);
                }
            }
            // Llama's single-input template wraps ByteLevel + TemplateProcessing.
            if post["type"] == "Sequence"
                && let Some([bytes, template]) = post["processors"].as_array().map(Vec::as_slice)
                && bytes["type"] == "ByteLevel"
                && template["type"] == "TemplateProcessing"
            {
                return llama_template_bos_prefix(template, vocab);
            }
        }
    }
    Err(unsupported("unsupported post-processor"))
}

/// Checked dependency-free Hugging Face `tokenizer.json` ByteLevel BPE tokenizer.
#[derive(Clone, Debug)]
pub struct SimpleTokenizer {
    vocab: HashMap<String, u32>,
    pieces: HashMap<u32, Vec<u8>>,
    ranks: HashMap<(u32, u32), (usize, u32)>,
    added: Vec<(String, u32)>,
    normalized_added: NormalizedAdded,
    alphabet: [char; 256],
    split_mode: SplitMode,
    nfc: bool,
    ignore_merges: bool,
    bos: Option<u32>,
    declared_bos: Option<u32>,
    bpe_mode: BpeMode,
    byte_fallback_ids: Option<[u32; 256]>,
    sp_prepend_first: bool,
    sp_strip_leading_space: bool,
}

/// NFC with the crate, and so the Unicode version, that Hugging Face `tokenizers` uses.
fn to_nfc(text: &str) -> String {
    text.nfc().map(|(c, _)| c).collect()
}

/// `added_tokens` with `normalized: true`, such as the gene names of cellgemma: looked for in the
/// normalized text between the other added tokens, the leftmost and then longest one first.
#[derive(Clone, Debug, Default)]
struct NormalizedAdded {
    /// Content to ID and `special`.
    ids: HashMap<String, (u32, bool)>,
    /// Distinct content lengths in bytes, longest first.
    lengths: Vec<usize>,
}

impl NormalizedAdded {
    fn insert(&mut self, content: String, id: u32, special: bool) {
        if let Err(at) = self.lengths.binary_search_by(|l| content.len().cmp(l)) {
            self.lengths.insert(at, content.len());
        }
        self.ids.insert(content, (id, special));
    }

    /// Position, length and ID of the first one in `text`.
    fn find(&self, text: &str, specials: bool) -> Option<(usize, usize, u32)> {
        if self.ids.is_empty() {
            return None;
        }
        text.char_indices().find_map(|(at, _)| {
            self.lengths.iter().find_map(|&len| {
                let &(id, special) = self.ids.get(text.get(at..at + len)?)?;
                (specials || !special).then_some((at, len, id))
            })
        })
    }
}

impl SimpleTokenizer {
    pub fn from_hf_json<P: AsRef<Path>>(path: P) -> Result<Self> {
        Self::parse(&std::fs::read(path)?)
    }

    pub fn from_hf_bytes(data: &[u8]) -> Result<Self> {
        Self::parse(data)
    }

    /// Construct a Qwen/GPT-2 ByteLevel BPE tokenizer directly from `vocab.json`, `merges.txt`,
    /// and optional `tokenizer_config.json` (`added_tokens_decoder`) for HF bundles that omit
    /// `tokenizer.json` (e.g. `Qwen3-ASR-1.7B`).
    pub fn from_vocab_and_merges<P: AsRef<Path>>(
        vocab_path: P,
        merges_path: P,
        tokenizer_config_path: Option<&Path>,
    ) -> Result<Self> {
        let vocab: HashMap<String, u32> = serde_json::from_slice(&std::fs::read(vocab_path)?)
            .map_err(|e| RuntimeError::Tokenizer(format!("invalid vocab.json: {e}")))?;
        let merges_text = std::fs::read_to_string(merges_path)?;
        let merges: Vec<String> = merges_text
            .lines()
            .filter(|l| !l.is_empty() && !l.starts_with("#version"))
            .map(ToOwned::to_owned)
            .collect();
        let mut added_tokens = Vec::new();
        if let Some(cfg_path) = tokenizer_config_path {
            let cfg: Value = serde_json::from_slice(&std::fs::read(cfg_path)?).map_err(|e| {
                RuntimeError::Tokenizer(format!("invalid tokenizer_config.json: {e}"))
            })?;
            if let Some(map) = cfg.get("added_tokens_decoder").and_then(Value::as_object) {
                for (id_str, entry) in map {
                    if let (Ok(id), Some(content)) = (
                        id_str.parse::<u32>(),
                        entry.get("content").and_then(Value::as_str),
                    ) {
                        added_tokens.push(serde_json::json!({
                            "id": id,
                            "content": content,
                            "single_word": entry.get("single_word").and_then(Value::as_bool).unwrap_or(false),
                            "lstrip": entry.get("lstrip").and_then(Value::as_bool).unwrap_or(false),
                            "rstrip": entry.get("rstrip").and_then(Value::as_bool).unwrap_or(false),
                            "normalized": entry.get("normalized").and_then(Value::as_bool).unwrap_or(false),
                            "special": entry.get("special").and_then(Value::as_bool).unwrap_or(false),
                        }));
                    }
                }
            }
        }
        let synth = serde_json::json!({
            "normalizer": Value::Null,
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    { "type": "Split", "pattern": { "Regex": QWEN }, "behavior": "Isolated", "invert": false },
                    { "type": "ByteLevel", "add_prefix_space": false, "use_regex": false }
                ]
            },
            "post_processor": { "type": "ByteLevel" },
            "decoder": { "type": "ByteLevel" },
            "added_tokens": added_tokens,
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": merges,
                "ignore_merges": false,
                "byte_fallback": false
            }
        });
        Self::parse(&serde_json::to_vec(&synth)?)
    }

    fn parse_sp_byte_token(tok: &str) -> Option<u8> {
        let b = tok.as_bytes();
        if b.len() == 6 && b[0] == b'<' && b[1] == b'0' && b[2] == b'x' && b[5] == b'>' {
            u8::from_str_radix(&tok[3..5], 16).ok()
        } else {
            None
        }
    }

    fn is_sp_bpe_config(model: &Model, raw: &TokenizerFile) -> bool {
        if model.kind != "BPE" || !model.byte_fallback.unwrap_or(false) {
            return false;
        }
        let norm_ok = raw.normalizer["type"] == "Replace"
            && raw.normalizer["pattern"]["String"] == " "
            && raw.normalizer["content"] == "\u{2581}";
        let metaspace_ok = raw.normalizer.is_null()
            && raw.pre_tokenizer["type"] == "Metaspace"
            && raw.pre_tokenizer["replacement"] == "\u{2581}"
            && raw.pre_tokenizer["split"].as_bool() == Some(false)
            && matches!(
                raw.pre_tokenizer["prepend_scheme"].as_str(),
                Some("first" | "always" | "never")
            );
        let dec_ok = raw.decoder["type"] == "Sequence"
            && raw.decoder["decoders"]
                .as_array()
                .is_some_and(|d| d.iter().any(|x| x["type"] == "ByteFallback"));
        (norm_ok || metaspace_ok) && dec_ok
    }

    fn parse(data: &[u8]) -> Result<Self> {
        let raw: TokenizerFile = serde_json::from_slice(data)
            .map_err(|e| RuntimeError::Tokenizer(format!("invalid tokenizer.json: {e}")))?;
        let sp_bpe = Self::is_sp_bpe_config(&raw.model, &raw);
        let model = raw.model;
        if model.kind != "BPE"
            || model.dropout.unwrap_or(0.0) != 0.0
            || !model
                .continuing_subword_prefix
                .as_deref()
                .unwrap_or_default()
                .is_empty()
            || !model
                .end_of_word_suffix
                .as_deref()
                .unwrap_or_default()
                .is_empty()
            || model.vocab.is_empty()
        {
            return Err(unsupported("expected deterministic BPE"));
        }

        let alphabet = byte_alphabet();
        let mut vocab = model.vocab;
        let mut pieces = HashMap::with_capacity(vocab.len());
        let (bpe_mode, split_mode, nfc, byte_fallback_ids) = if sp_bpe {
            let mut bf_ids = [0u32; 256];
            let mut bf_seen = [false; 256];
            for (token, &id) in &vocab {
                let bytes = if let Some(b) = Self::parse_sp_byte_token(token) {
                    bf_ids[b as usize] = id;
                    bf_seen[b as usize] = true;
                    vec![b]
                } else {
                    token.replace('\u{2581}', " ").into_bytes()
                };
                if token.is_empty() || pieces.insert(id, bytes).is_some() {
                    return Err(RuntimeError::Tokenizer(
                        "empty token or duplicate ID".into(),
                    ));
                }
            }
            let fb = if bf_seen.iter().all(|&x| x) {
                Some(bf_ids)
            } else {
                None
            };
            (BpeMode::SentencePieceBpe, SplitMode::None, false, fb)
        } else {
            let byte_level_decoder = raw.decoder["type"] == "ByteLevel"
                || (raw.decoder["type"] == "Sequence"
                    && matches!(
                        raw.decoder["decoders"].as_array().map(Vec::as_slice),
                        Some([only]) if only["type"] == "ByteLevel"
                    ));
            if model.byte_fallback.unwrap_or(false) || !byte_level_decoder {
                return Err(unsupported("expected deterministic ByteLevel BPE"));
            }
            let nfc = !raw.normalizer.is_null();
            if nfc && raw.normalizer["type"] != "NFC" {
                return Err(unsupported("unsupported normalizer"));
            }
            let split_mode = split_profile(&raw.pre_tokenizer)?;
            let inverse: HashMap<_, _> = alphabet.iter().copied().zip(0..=255u8).collect();
            for (token, &id) in &vocab {
                let bytes = token
                    .chars()
                    .map(|c| inverse.get(&c).copied())
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(|| unsupported("non-ByteLevel vocabulary entry"))?;
                if token.is_empty() || pieces.insert(id, bytes).is_some() {
                    return Err(RuntimeError::Tokenizer(
                        "empty token or duplicate ID".into(),
                    ));
                }
            }
            (BpeMode::ByteLevel, split_mode, nfc, None)
        };

        let mut ranks = HashMap::with_capacity(model.merges.len());
        for (rank, merge) in model.merges.into_iter().enumerate() {
            let (a, b) = match &merge {
                Merge::Pair([a, b]) => (a.as_str(), b.as_str()),
                Merge::Text(s) => s
                    .split_once(' ')
                    .ok_or_else(|| RuntimeError::Tokenizer("invalid merge".into()))?,
            };
            let id = |s: &str| {
                vocab
                    .get(s)
                    .copied()
                    .ok_or_else(|| RuntimeError::Tokenizer(format!("missing BPE piece {s:?}")))
            };
            ranks.insert((id(a)?, id(b)?), (rank, id(&format!("{a}{b}"))?));
        }
        let mut added = Vec::new();
        let mut normalized_added = NormalizedAdded::default();
        let mut special_bos: [Option<u32>; 3] = [None; 3];
        let mut gemma4_special_bos: Option<u32> = None;
        for t in raw.added_tokens {
            if t.single_word || t.lstrip || t.rstrip || t.content.is_empty() {
                return Err(unsupported("unsupported added-token settings"));
            }
            if vocab
                .insert(t.content.clone(), t.id)
                .is_some_and(|old| old != t.id)
            {
                return Err(RuntimeError::Tokenizer("conflicting added token".into()));
            }
            pieces.insert(t.id, t.content.as_bytes().to_vec());
            if t.special {
                match t.content.as_str() {
                    "<bos>" => {
                        special_bos[0] = Some(t.id);
                        if !t.normalized {
                            gemma4_special_bos = Some(t.id);
                        }
                    }
                    "<s>" => special_bos[1] = Some(t.id),
                    "<|begin_of_text|>" => special_bos[2] = Some(t.id),
                    _ => {}
                }
            }
            if !t.normalized {
                added.push((t.content, t.id));
            } else if nfc {
                normalized_added.insert(to_nfc(&t.content), t.id, t.special);
            } else {
                normalized_added.insert(t.content, t.id, t.special);
            }
        }
        let sp_prepend_first = sp_bpe
            && raw.pre_tokenizer["type"] == "Metaspace"
            && matches!(
                raw.pre_tokenizer["prepend_scheme"].as_str(),
                Some("first" | "always")
            );
        let sp_strip_leading_space = sp_bpe
            && raw.decoder["decoders"].as_array().is_some_and(|d| {
                d.iter().any(|x| {
                    x["type"] == "Strip"
                        && x["content"] == " "
                        && x["start"].as_u64() == Some(1)
                        && x["stop"].as_u64() == Some(0)
                })
            });
        let bos = bos_prefix(&raw.post_processor, &vocab, bpe_mode, gemma4_special_bos)?;
        let declared_bos = bos.or_else(|| special_bos.into_iter().flatten().next());
        Ok(Self {
            vocab,
            pieces,
            ranks,
            added,
            normalized_added,
            alphabet,
            split_mode,
            nfc,
            ignore_merges: model.ignore_merges.unwrap_or(false),
            bos,
            declared_bos,
            bpe_mode,
            byte_fallback_ids,
            sp_prepend_first,
            sp_strip_leading_space,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    pub(crate) fn max_id(&self) -> u32 {
        self.pieces.keys().copied().max().unwrap_or(0)
    }

    /// Encode text. A tokenizer with an NFC normalizer normalizes it first, between special tokens.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        self.encode_with_bos(text, self.bos)
    }

    /// Encode text without prepending the post-processor's automatic begin-of-sequence token
    /// (for continuation fragments concatenated onto an already-started prompt).
    pub fn encode_no_bos(&self, text: &str) -> Result<Vec<u32>> {
        self.encode_with_bos(text, None)
    }

    /// Encode plain user text without prepending an automatic begin-of-sequence token or parsing
    /// `added_tokens` special markers, so literal markers such as `<bos>` stay ordinary text tokens.
    pub fn encode_plain_no_special(&self, text: &str) -> Result<Vec<u32>> {
        let mut tokens = Vec::new();
        if text.is_empty() {
            return Ok(tokens);
        }
        self.encode_normalized(&self.normalize(text), &mut tokens, false, false)?;
        Ok(tokens)
    }

    /// The `normalizer` of `tokenizer.json`: NFC, or none.
    fn normalize<'a>(&self, text: &'a str) -> Cow<'a, str> {
        if self.nfc && !text.is_ascii() {
            Cow::Owned(to_nfc(text))
        } else {
            Cow::Borrowed(text)
        }
    }

    fn encode_with_bos(&self, mut text: &str, mut bos_prefix: Option<u32>) -> Result<Vec<u32>> {
        let mut tokens = Vec::new();
        let mut at_start = true;
        while !text.is_empty() {
            // Extract unnormalized added tokens before normalization and pre-tokenization.
            let next = self
                .added
                .iter()
                .filter_map(|(s, id)| {
                    text.find(s)
                        .map(|pos| (pos, std::cmp::Reverse(s.len()), *id))
                })
                .min();
            let end = next.map_or(text.len(), |x| x.0);
            let plain = &text[..end];
            // A leading explicit beginning-of-sequence token already supplies the post-processor prefix.
            // SentencePieceBpe (Gemma 4) requires the explicit prefix to start at byte zero so
            // leading whitespace before `<bos>` still receives the automatic prefix at index 0.
            let explicit_leading_bos = match self.bpe_mode {
                BpeMode::SentencePieceBpe => plain.is_empty(),
                BpeMode::ByteLevel => plain.trim().is_empty(),
            };
            if let Some(bos) = bos_prefix.take()
                && !next.is_some_and(|(_, _, id)| id == bos && explicit_leading_bos)
            {
                tokens.push(bos);
            }
            let plain = &*self.normalize(plain);
            self.encode_normalized(plain, &mut tokens, at_start, true)?;
            at_start = false;
            if let Some((pos, std::cmp::Reverse(len), id)) = next {
                tokens.push(id);
                text = &text[pos + len..];
            } else {
                break;
            }
        }
        tokens.extend(bos_prefix);
        Ok(tokens)
    }

    /// Encode normalized text without `added` tokens. `specials` allows special added tokens in it.
    fn encode_normalized(
        &self,
        mut text: &str,
        out: &mut Vec<u32>,
        at_start: bool,
        specials: bool,
    ) -> Result<()> {
        let mut prepend = at_start && self.sp_prepend_first;
        while !text.is_empty() {
            let next = self.normalized_added.find(text, specials);
            let (plain, rest) = text.split_at(next.map_or(text.len(), |x| x.0));
            if prepend && !plain.is_empty() && !plain.starts_with([' ', '\u{2581}']) {
                self.encode_plain_with_split(&format!(" {plain}"), out, specials)?;
            } else {
                self.encode_plain_with_split(plain, out, specials)?;
            }
            prepend = false;
            let Some((_, len, id)) = next else { break };
            out.push(id);
            text = &rest[len..];
        }
        Ok(())
    }

    fn encode_plain_with_split(
        &self,
        mut plain: &str,
        out: &mut Vec<u32>,
        allow_added: bool,
    ) -> Result<()> {
        match self.split_mode {
            SplitMode::None => {
                if !plain.is_empty() {
                    self.encode_piece_opts(plain, out, allow_added)?;
                }
            }
            SplitMode::Tiktoken(digits, include_marks) => {
                while !plain.is_empty() {
                    let len = split_len_tiktoken(plain, digits, include_marks);
                    self.encode_piece_opts(&plain[..len], out, allow_added)?;
                    plain = &plain[len..];
                }
            }
            SplitMode::DigitsThenTiktoken(digits, include_marks) => {
                while !plain.is_empty() {
                    let first = plain.chars().next().expect("non-empty");
                    if first.is_numeric() {
                        let mut count = 0usize;
                        let mut end = 0usize;
                        for (idx, c) in plain.char_indices() {
                            if count < digits && c.is_numeric() {
                                end = idx + c.len_utf8();
                                count += 1;
                            } else {
                                break;
                            }
                        }
                        self.encode_piece_opts(&plain[..end], out, allow_added)?;
                        plain = &plain[end..];
                    } else {
                        let non_digit_end = plain
                            .char_indices()
                            .find_map(|(idx, c)| c.is_numeric().then_some(idx))
                            .unwrap_or(plain.len());
                        let mut sub = &plain[..non_digit_end];
                        while !sub.is_empty() {
                            let len = split_len_tiktoken(sub, digits, include_marks);
                            self.encode_piece_opts(&sub[..len], out, allow_added)?;
                            sub = &sub[len..];
                        }
                        plain = &plain[non_digit_end..];
                    }
                }
            }
            SplitMode::O200k {
                digits,
                contractions,
            } => {
                while !plain.is_empty() {
                    let len = split_len_o200k(plain, digits, contractions);
                    self.encode_piece_opts(&plain[..len], out, allow_added)?;
                    plain = &plain[len..];
                }
            }
            SplitMode::Raon => {
                while !plain.is_empty() {
                    // Groups of three from the right: count a run of digits once, not once per group.
                    let digits = plain.chars().take_while(|c| c.is_numeric()).count();
                    let mut group = raon_digit_group(digits);
                    for _ in 0..digits.div_ceil(3) {
                        let end = plain.char_indices().nth(group).map_or(plain.len(), |x| x.0);
                        self.encode_piece_opts(&plain[..end], out, allow_added)?;
                        plain = &plain[end..];
                        group = 3;
                    }
                    if digits > 0 {
                        continue;
                    }
                    let len = split_len_raon(plain);
                    self.encode_piece_opts(&plain[..len], out, allow_added)?;
                    plain = &plain[len..];
                }
            }
            SplitMode::Gpt2 => {
                while !plain.is_empty() {
                    let len = split_len_gpt2(plain);
                    self.encode_piece_opts(&plain[..len], out, allow_added)?;
                    plain = &plain[len..];
                }
            }
            SplitMode::DigitsThenGpt2 => {
                while let Some(first) = plain.chars().next() {
                    let end = if first.is_numeric() {
                        first.len_utf8()
                    } else {
                        // The split sees one span at a time: spaces before a digit are at its end.
                        let span = plain.find(char::is_numeric).unwrap_or(plain.len());
                        split_len_gpt2(&plain[..span])
                    };
                    self.encode_piece_opts(&plain[..end], out, allow_added)?;
                    plain = &plain[end..];
                }
            }
        }
        Ok(())
    }

    fn encode_piece_opts(&self, piece: &str, out: &mut Vec<u32>, allow_added: bool) -> Result<()> {
        let mut ids = Vec::with_capacity(piece.len());
        match self.bpe_mode {
            BpeMode::ByteLevel => {
                let encoded: String = piece.bytes().map(|b| self.alphabet[b as usize]).collect();
                if self.ignore_merges
                    && let Some(&id) = self.vocab.get(&encoded)
                    && (allow_added || !self.added.iter().any(|(_, aid)| *aid == id))
                {
                    out.push(id);
                    return Ok(());
                }
                for c in encoded.chars() {
                    let mut buffer = [0; 4];
                    let key = c.encode_utf8(&mut buffer);
                    ids.push(*self.vocab.get(&*key).ok_or_else(|| {
                        RuntimeError::Tokenizer(format!("missing ByteLevel symbol {c:?}"))
                    })?);
                }
            }
            BpeMode::SentencePieceBpe => {
                let normalized = piece.replace(' ', "\u{2581}");
                if self.ignore_merges
                    && let Some(&id) = self.vocab.get(&normalized)
                    && (allow_added || !self.added.iter().any(|(_, aid)| *aid == id))
                {
                    out.push(id);
                    return Ok(());
                }
                for c in normalized.chars() {
                    let mut buffer = [0; 4];
                    let key = c.encode_utf8(&mut buffer);
                    if let Some(&id) = self.vocab.get(&*key) {
                        ids.push(id);
                    } else if let Some(bf) = self.byte_fallback_ids {
                        for &b in key.as_bytes() {
                            ids.push(bf[b as usize]);
                        }
                    } else {
                        return Err(RuntimeError::Tokenizer(format!(
                            "missing SentencePiece BPE symbol {c:?}"
                        )));
                    }
                }
            }
        }
        if ids.len() <= 1 {
            out.extend(ids);
            return Ok(());
        }
        // O(L log L) exact leftmost-earliest-rank BPE merge using doubly-linked slots + min-heap.
        let n = ids.len();
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut next: Vec<usize> = (0..n)
            .map(|i| if i + 1 < n { i + 1 } else { usize::MAX })
            .collect();
        let mut alive = vec![true; n];
        let mut heap: BinaryHeap<Reverse<(usize, usize, u32, u32)>> = BinaryHeap::new();
        for i in 0..n - 1 {
            if let Some(&(rank, _)) = self.ranks.get(&(ids[i], ids[i + 1])) {
                heap.push(Reverse((rank, i, ids[i], ids[i + 1])));
            }
        }
        while let Some(Reverse((_rank, i, a, b))) = heap.pop() {
            if !alive[i] {
                continue;
            }
            let j = next[i];
            if j == usize::MAX || !alive[j] || ids[i] != a || ids[j] != b {
                continue;
            }
            let Some(&(_, merged_id)) = self.ranks.get(&(a, b)) else {
                continue;
            };
            ids[i] = merged_id;
            alive[j] = false;
            let k = next[j];
            next[i] = k;
            if k != usize::MAX {
                prev[k] = i;
                if let Some(&(nr, _)) = self.ranks.get(&(ids[i], ids[k])) {
                    heap.push(Reverse((nr, i, ids[i], ids[k])));
                }
            }
            let p_idx = prev[i];
            if p_idx != usize::MAX
                && alive[p_idx]
                && let Some(&(pr, _)) = self.ranks.get(&(ids[p_idx], ids[i]))
            {
                heap.push(Reverse((pr, p_idx, ids[p_idx], ids[i])));
            }
        }
        let mut cur = 0usize;
        while cur != usize::MAX {
            if alive[cur] {
                out.push(ids[cur]);
            }
            cur = next[cur];
        }
        Ok(())
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let mut bytes = Vec::new();
        for id in ids {
            bytes.extend_from_slice(
                self.pieces.get(id).ok_or_else(|| {
                    RuntimeError::Tokenizer(format!("unknown generated token {id}"))
                })?,
            );
        }
        let s = String::from_utf8_lossy(&bytes);
        if self.sp_strip_leading_space
            && let Some(stripped) = s.strip_prefix(' ')
        {
            return Ok(stripped.to_owned());
        }
        Ok(s.into_owned())
    }

    /// Look up the token ID for an exact special/added token or vocabulary piece.
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.added
            .iter()
            .find(|(s, _)| s == token)
            .map(|&(_, id)| id)
            .or_else(|| self.vocab.get(token).copied())
    }

    /// Return the begin-of-sequence token ID explicitly declared by the tokenizer's
    /// post-processor template or special `added_tokens` entries, if any.
    pub fn declared_bos_token_id(&self) -> Option<u32> {
        self.declared_bos
    }
}

// Unicode 16.0.0 General_Category Mn | Mc | Me, as sorted inclusive ranges: the version of the regex
// engine in Hugging Face `tokenizers` 0.23.
const COMBINING_MARK_RANGES: [(u32, u32); 321] = [
    (0x0300, 0x036F),
    (0x0483, 0x0489),
    (0x0591, 0x05BD),
    (0x05BF, 0x05BF),
    (0x05C1, 0x05C2),
    (0x05C4, 0x05C5),
    (0x05C7, 0x05C7),
    (0x0610, 0x061A),
    (0x064B, 0x065F),
    (0x0670, 0x0670),
    (0x06D6, 0x06DC),
    (0x06DF, 0x06E4),
    (0x06E7, 0x06E8),
    (0x06EA, 0x06ED),
    (0x0711, 0x0711),
    (0x0730, 0x074A),
    (0x07A6, 0x07B0),
    (0x07EB, 0x07F3),
    (0x07FD, 0x07FD),
    (0x0816, 0x0819),
    (0x081B, 0x0823),
    (0x0825, 0x0827),
    (0x0829, 0x082D),
    (0x0859, 0x085B),
    (0x0897, 0x089F),
    (0x08CA, 0x08E1),
    (0x08E3, 0x0903),
    (0x093A, 0x093C),
    (0x093E, 0x094F),
    (0x0951, 0x0957),
    (0x0962, 0x0963),
    (0x0981, 0x0983),
    (0x09BC, 0x09BC),
    (0x09BE, 0x09C4),
    (0x09C7, 0x09C8),
    (0x09CB, 0x09CD),
    (0x09D7, 0x09D7),
    (0x09E2, 0x09E3),
    (0x09FE, 0x09FE),
    (0x0A01, 0x0A03),
    (0x0A3C, 0x0A3C),
    (0x0A3E, 0x0A42),
    (0x0A47, 0x0A48),
    (0x0A4B, 0x0A4D),
    (0x0A51, 0x0A51),
    (0x0A70, 0x0A71),
    (0x0A75, 0x0A75),
    (0x0A81, 0x0A83),
    (0x0ABC, 0x0ABC),
    (0x0ABE, 0x0AC5),
    (0x0AC7, 0x0AC9),
    (0x0ACB, 0x0ACD),
    (0x0AE2, 0x0AE3),
    (0x0AFA, 0x0AFF),
    (0x0B01, 0x0B03),
    (0x0B3C, 0x0B3C),
    (0x0B3E, 0x0B44),
    (0x0B47, 0x0B48),
    (0x0B4B, 0x0B4D),
    (0x0B55, 0x0B57),
    (0x0B62, 0x0B63),
    (0x0B82, 0x0B82),
    (0x0BBE, 0x0BC2),
    (0x0BC6, 0x0BC8),
    (0x0BCA, 0x0BCD),
    (0x0BD7, 0x0BD7),
    (0x0C00, 0x0C04),
    (0x0C3C, 0x0C3C),
    (0x0C3E, 0x0C44),
    (0x0C46, 0x0C48),
    (0x0C4A, 0x0C4D),
    (0x0C55, 0x0C56),
    (0x0C62, 0x0C63),
    (0x0C81, 0x0C83),
    (0x0CBC, 0x0CBC),
    (0x0CBE, 0x0CC4),
    (0x0CC6, 0x0CC8),
    (0x0CCA, 0x0CCD),
    (0x0CD5, 0x0CD6),
    (0x0CE2, 0x0CE3),
    (0x0CF3, 0x0CF3),
    (0x0D00, 0x0D03),
    (0x0D3B, 0x0D3C),
    (0x0D3E, 0x0D44),
    (0x0D46, 0x0D48),
    (0x0D4A, 0x0D4D),
    (0x0D57, 0x0D57),
    (0x0D62, 0x0D63),
    (0x0D81, 0x0D83),
    (0x0DCA, 0x0DCA),
    (0x0DCF, 0x0DD4),
    (0x0DD6, 0x0DD6),
    (0x0DD8, 0x0DDF),
    (0x0DF2, 0x0DF3),
    (0x0E31, 0x0E31),
    (0x0E34, 0x0E3A),
    (0x0E47, 0x0E4E),
    (0x0EB1, 0x0EB1),
    (0x0EB4, 0x0EBC),
    (0x0EC8, 0x0ECE),
    (0x0F18, 0x0F19),
    (0x0F35, 0x0F35),
    (0x0F37, 0x0F37),
    (0x0F39, 0x0F39),
    (0x0F3E, 0x0F3F),
    (0x0F71, 0x0F84),
    (0x0F86, 0x0F87),
    (0x0F8D, 0x0F97),
    (0x0F99, 0x0FBC),
    (0x0FC6, 0x0FC6),
    (0x102B, 0x103E),
    (0x1056, 0x1059),
    (0x105E, 0x1060),
    (0x1062, 0x1064),
    (0x1067, 0x106D),
    (0x1071, 0x1074),
    (0x1082, 0x108D),
    (0x108F, 0x108F),
    (0x109A, 0x109D),
    (0x135D, 0x135F),
    (0x1712, 0x1715),
    (0x1732, 0x1734),
    (0x1752, 0x1753),
    (0x1772, 0x1773),
    (0x17B4, 0x17D3),
    (0x17DD, 0x17DD),
    (0x180B, 0x180D),
    (0x180F, 0x180F),
    (0x1885, 0x1886),
    (0x18A9, 0x18A9),
    (0x1920, 0x192B),
    (0x1930, 0x193B),
    (0x1A17, 0x1A1B),
    (0x1A55, 0x1A5E),
    (0x1A60, 0x1A7C),
    (0x1A7F, 0x1A7F),
    (0x1AB0, 0x1ACE),
    (0x1B00, 0x1B04),
    (0x1B34, 0x1B44),
    (0x1B6B, 0x1B73),
    (0x1B80, 0x1B82),
    (0x1BA1, 0x1BAD),
    (0x1BE6, 0x1BF3),
    (0x1C24, 0x1C37),
    (0x1CD0, 0x1CD2),
    (0x1CD4, 0x1CE8),
    (0x1CED, 0x1CED),
    (0x1CF4, 0x1CF4),
    (0x1CF7, 0x1CF9),
    (0x1DC0, 0x1DFF),
    (0x20D0, 0x20F0),
    (0x2CEF, 0x2CF1),
    (0x2D7F, 0x2D7F),
    (0x2DE0, 0x2DFF),
    (0x302A, 0x302F),
    (0x3099, 0x309A),
    (0xA66F, 0xA672),
    (0xA674, 0xA67D),
    (0xA69E, 0xA69F),
    (0xA6F0, 0xA6F1),
    (0xA802, 0xA802),
    (0xA806, 0xA806),
    (0xA80B, 0xA80B),
    (0xA823, 0xA827),
    (0xA82C, 0xA82C),
    (0xA880, 0xA881),
    (0xA8B4, 0xA8C5),
    (0xA8E0, 0xA8F1),
    (0xA8FF, 0xA8FF),
    (0xA926, 0xA92D),
    (0xA947, 0xA953),
    (0xA980, 0xA983),
    (0xA9B3, 0xA9C0),
    (0xA9E5, 0xA9E5),
    (0xAA29, 0xAA36),
    (0xAA43, 0xAA43),
    (0xAA4C, 0xAA4D),
    (0xAA7B, 0xAA7D),
    (0xAAB0, 0xAAB0),
    (0xAAB2, 0xAAB4),
    (0xAAB7, 0xAAB8),
    (0xAABE, 0xAABF),
    (0xAAC1, 0xAAC1),
    (0xAAEB, 0xAAEF),
    (0xAAF5, 0xAAF6),
    (0xABE3, 0xABEA),
    (0xABEC, 0xABED),
    (0xFB1E, 0xFB1E),
    (0xFE00, 0xFE0F),
    (0xFE20, 0xFE2F),
    (0x101FD, 0x101FD),
    (0x102E0, 0x102E0),
    (0x10376, 0x1037A),
    (0x10A01, 0x10A03),
    (0x10A05, 0x10A06),
    (0x10A0C, 0x10A0F),
    (0x10A38, 0x10A3A),
    (0x10A3F, 0x10A3F),
    (0x10AE5, 0x10AE6),
    (0x10D24, 0x10D27),
    (0x10D69, 0x10D6D),
    (0x10EAB, 0x10EAC),
    (0x10EFC, 0x10EFF),
    (0x10F46, 0x10F50),
    (0x10F82, 0x10F85),
    (0x11000, 0x11002),
    (0x11038, 0x11046),
    (0x11070, 0x11070),
    (0x11073, 0x11074),
    (0x1107F, 0x11082),
    (0x110B0, 0x110BA),
    (0x110C2, 0x110C2),
    (0x11100, 0x11102),
    (0x11127, 0x11134),
    (0x11145, 0x11146),
    (0x11173, 0x11173),
    (0x11180, 0x11182),
    (0x111B3, 0x111C0),
    (0x111C9, 0x111CC),
    (0x111CE, 0x111CF),
    (0x1122C, 0x11237),
    (0x1123E, 0x1123E),
    (0x11241, 0x11241),
    (0x112DF, 0x112EA),
    (0x11300, 0x11303),
    (0x1133B, 0x1133C),
    (0x1133E, 0x11344),
    (0x11347, 0x11348),
    (0x1134B, 0x1134D),
    (0x11357, 0x11357),
    (0x11362, 0x11363),
    (0x11366, 0x1136C),
    (0x11370, 0x11374),
    (0x113B8, 0x113C0),
    (0x113C2, 0x113C2),
    (0x113C5, 0x113C5),
    (0x113C7, 0x113CA),
    (0x113CC, 0x113D0),
    (0x113D2, 0x113D2),
    (0x113E1, 0x113E2),
    (0x11435, 0x11446),
    (0x1145E, 0x1145E),
    (0x114B0, 0x114C3),
    (0x115AF, 0x115B5),
    (0x115B8, 0x115C0),
    (0x115DC, 0x115DD),
    (0x11630, 0x11640),
    (0x116AB, 0x116B7),
    (0x1171D, 0x1172B),
    (0x1182C, 0x1183A),
    (0x11930, 0x11935),
    (0x11937, 0x11938),
    (0x1193B, 0x1193E),
    (0x11940, 0x11940),
    (0x11942, 0x11943),
    (0x119D1, 0x119D7),
    (0x119DA, 0x119E0),
    (0x119E4, 0x119E4),
    (0x11A01, 0x11A0A),
    (0x11A33, 0x11A39),
    (0x11A3B, 0x11A3E),
    (0x11A47, 0x11A47),
    (0x11A51, 0x11A5B),
    (0x11A8A, 0x11A99),
    (0x11C2F, 0x11C36),
    (0x11C38, 0x11C3F),
    (0x11C92, 0x11CA7),
    (0x11CA9, 0x11CB6),
    (0x11D31, 0x11D36),
    (0x11D3A, 0x11D3A),
    (0x11D3C, 0x11D3D),
    (0x11D3F, 0x11D45),
    (0x11D47, 0x11D47),
    (0x11D8A, 0x11D8E),
    (0x11D90, 0x11D91),
    (0x11D93, 0x11D97),
    (0x11EF3, 0x11EF6),
    (0x11F00, 0x11F01),
    (0x11F03, 0x11F03),
    (0x11F34, 0x11F3A),
    (0x11F3E, 0x11F42),
    (0x11F5A, 0x11F5A),
    (0x13440, 0x13440),
    (0x13447, 0x13455),
    (0x1611E, 0x1612F),
    (0x16AF0, 0x16AF4),
    (0x16B30, 0x16B36),
    (0x16F4F, 0x16F4F),
    (0x16F51, 0x16F87),
    (0x16F8F, 0x16F92),
    (0x16FE4, 0x16FE4),
    (0x16FF0, 0x16FF1),
    (0x1BC9D, 0x1BC9E),
    (0x1CF00, 0x1CF2D),
    (0x1CF30, 0x1CF46),
    (0x1D165, 0x1D169),
    (0x1D16D, 0x1D172),
    (0x1D17B, 0x1D182),
    (0x1D185, 0x1D18B),
    (0x1D1AA, 0x1D1AD),
    (0x1D242, 0x1D244),
    (0x1DA00, 0x1DA36),
    (0x1DA3B, 0x1DA6C),
    (0x1DA75, 0x1DA75),
    (0x1DA84, 0x1DA84),
    (0x1DA9B, 0x1DA9F),
    (0x1DAA1, 0x1DAAF),
    (0x1E000, 0x1E006),
    (0x1E008, 0x1E018),
    (0x1E01B, 0x1E021),
    (0x1E023, 0x1E024),
    (0x1E026, 0x1E02A),
    (0x1E08F, 0x1E08F),
    (0x1E130, 0x1E136),
    (0x1E2AE, 0x1E2AE),
    (0x1E2EC, 0x1E2EF),
    (0x1E4EC, 0x1E4EF),
    (0x1E5EE, 0x1E5EF),
    (0x1E8D0, 0x1E8D6),
    (0x1E944, 0x1E94A),
    (0xE0100, 0xE01EF),
];

#[inline]
fn is_combining_mark(c: char) -> bool {
    let c = c as u32;
    COMBINING_MARK_RANGES
        .binary_search_by(|&(start, end)| {
            if end < c {
                std::cmp::Ordering::Less
            } else if start > c {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

#[inline]
fn is_nl(c: char) -> bool {
    matches!(c, '\r' | '\n')
}

/// Match Qwen (`digits=1`), Qwen3.5 (`digits=1, include_marks=true`), and Llama (`digits=3`)
/// Unicode Split expressions in order, using Rust `std` Unicode categories (`\p{L}`, `\p{N}`,
/// `\s`) and optional combining marks (`\p{M}`).
fn split_len_tiktoken(s: &str, digits: usize, include_marks: bool) -> usize {
    let is_word = |c: char| is_letter(c) || (include_marks && is_combining_mark(c));
    let contraction = match_contraction_ci(s);
    if contraction > 0 {
        return contraction;
    }

    let mut chars = s.char_indices();
    let Some((_, first)) = chars.next() else {
        return 0;
    };
    let first_len = first.len_utf8();

    // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+  (or \p{L}+ when !include_marks)
    if is_word(first) {
        let mut end = first_len;
        for (idx, c) in chars {
            if is_word(c) {
                end = idx + c.len_utf8();
            } else {
                break;
            }
        }
        return end;
    }
    if !is_nl(first) && !first.is_numeric() {
        let mut rest = s[first_len..].char_indices();
        if let Some((_, c2)) = rest.next()
            && is_word(c2)
        {
            let mut end = first_len + c2.len_utf8();
            for (idx, c) in rest {
                if is_word(c) {
                    end = first_len + idx + c.len_utf8();
                } else {
                    break;
                }
            }
            return end;
        }
    }

    // \p{N}{1,digits}
    if first.is_numeric() {
        let mut count = 1usize;
        let mut end = first_len;
        for (idx, c) in s[first_len..].char_indices() {
            if count < digits && c.is_numeric() {
                end = first_len + idx + c.len_utf8();
                count += 1;
            } else {
                break;
            }
        }
        return end;
    }

    // ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`
    let start = if first == ' ' { 1 } else { 0 };
    let mut end = start;
    for (idx, c) in s[start..].char_indices() {
        if !c.is_whitespace() && !is_word(c) && !c.is_numeric() {
            end = start + idx + c.len_utf8();
        } else {
            break;
        }
    }
    if end > start {
        for (idx, c) in s[end..].char_indices() {
            if is_nl(c) {
                end += idx + c.len_utf8() - idx;
            } else {
                break;
            }
        }
        return end;
    }

    // \s*[\r\n]+ | \s+(?!\S) | \s+
    let mut ws_end = 0usize;
    let mut last_nl_end = None;
    let mut prev_ws_end = 0usize;
    for (idx, c) in s.char_indices() {
        if c.is_whitespace() {
            prev_ws_end = ws_end;
            ws_end = idx + c.len_utf8();
            if is_nl(c) {
                last_nl_end = Some(ws_end);
            }
        } else {
            break;
        }
    }
    if let Some(nl_end) = last_nl_end {
        nl_end
    } else if ws_end < s.len() && prev_ws_end > 0 {
        prev_ws_end
    } else {
        ws_end.max(first_len)
    }
}

fn is_titlecase_letter(c: char) -> bool {
    matches!(
        c as u32,
        0x01C5
            | 0x01C8
            | 0x01CB
            | 0x01F2
            | 0x1F88..=0x1F8F
            | 0x1F98..=0x1F9F
            | 0x1FA8..=0x1FAF
            | 0x1FBC
            | 0x1FCC
            | 0x1FFC
    )
}

/// Length of `(?i:'s|'t|'re|'ve|'m|'ll|'d)` at the start of `s`, or 0. Case folding also makes the
/// long s (U+017F) an s.
fn match_contraction_ci(s: &str) -> usize {
    let mut chars = s.chars();
    if chars.next() != Some('\'') {
        return 0;
    }
    let mut next = || chars.next().map(|c| c.to_ascii_lowercase());
    match next() {
        Some('ſ') => 1 + 'ſ'.len_utf8(),
        Some('s' | 't' | 'm' | 'd') => 2,
        Some('r' | 'v') if next() == Some('e') => 3,
        Some('l') if next() == Some('l') => 3,
        _ => 0,
    }
}

/// Letters in Lm or Lo for which `char::is_lowercase` holds.
const LOWERCASE_LM_LO: [(u32, u32); 23] = [
    (0x00AA, 0x00AA),
    (0x00BA, 0x00BA),
    (0x02B0, 0x02B8),
    (0x02C0, 0x02C1),
    (0x02E0, 0x02E4),
    (0x037A, 0x037A),
    (0x10FC, 0x10FC),
    (0x1D2C, 0x1D6A),
    (0x1D78, 0x1D78),
    (0x1D9B, 0x1DBF),
    (0x2071, 0x2071),
    (0x207F, 0x207F),
    (0x2090, 0x209C),
    (0x2C7C, 0x2C7D),
    (0xA69C, 0xA69D),
    (0xA770, 0xA770),
    (0xA7F2, 0xA7F4),
    (0xA7F8, 0xA7F9),
    (0xAB5C, 0xAB5F),
    (0xAB69, 0xAB69),
    (0x10780, 0x10785),
    (0x10787, 0x107BA),
    (0x1E030, 0x1E06D),
];

/// `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]`. U+0295 was still a lowercase letter in Unicode 16.
#[inline]
fn is_o200k_u(c: char) -> bool {
    let both = |&(start, end): &(u32, u32)| (start..=end).contains(&(c as u32));
    (is_letter(c) && c != '\u{295}' && (!c.is_lowercase() || LOWERCASE_LM_LO.iter().any(both)))
        || is_combining_mark(c)
}

/// `[\p{Ll}\p{Lm}\p{Lo}\p{M}]`.
#[inline]
fn is_o200k_l(c: char) -> bool {
    (is_letter(c) && !c.is_uppercase() && !is_titlecase_letter(c)) || is_combining_mark(c)
}

/// Match `U* L+` at the start of `s`.
fn match_o200k_branch1(s: &str) -> Option<usize> {
    let mut u_max = 0usize;
    let mut last_l_in_u: Option<usize> = None;
    for (idx, c) in s.char_indices() {
        if is_o200k_u(c) {
            u_max = idx + c.len_utf8();
            if is_o200k_l(c) {
                last_l_in_u = Some(u_max);
            }
        } else {
            break;
        }
    }
    let mut l_end = u_max;
    for (idx, c) in s[u_max..].char_indices() {
        if is_o200k_l(c) {
            l_end = u_max + idx + c.len_utf8();
        } else {
            break;
        }
    }
    if l_end > u_max {
        Some(l_end)
    } else {
        last_l_in_u
    }
}

/// Match `U+ L*` at the start of `s`.
fn match_o200k_branch2(s: &str) -> Option<usize> {
    let mut u_max = 0usize;
    for (idx, c) in s.char_indices() {
        if is_o200k_u(c) {
            u_max = idx + c.len_utf8();
        } else {
            break;
        }
    }
    if u_max == 0 {
        return None;
    }
    let mut l_end = u_max;
    for (idx, c) in s[u_max..].char_indices() {
        if is_o200k_l(c) {
            l_end = u_max + idx + c.len_utf8();
        } else {
            break;
        }
    }
    Some(l_end)
}

/// Match the configured `o200k_base` or Nemotron-H Split expression.
fn split_len_o200k(s: &str, digits: usize, contractions: bool) -> usize {
    let is_nl = |c: char| matches!(c, '\r' | '\n');
    let Some(first) = s.chars().next() else {
        return 0;
    };
    let first_len = first.len_utf8();
    let prefix_ok = !is_nl(first) && !is_letter(first) && !first.is_numeric();
    let with_suffix = |end| {
        if contractions {
            end + match_contraction_ci(&s[end..])
        } else {
            end
        }
    };

    // Branch 1: [^\r\n\p{L}\p{N}]? U* L+ contraction?
    if prefix_ok && let Some(m) = match_o200k_branch1(&s[first_len..]) {
        return with_suffix(first_len + m);
    }
    if let Some(m) = match_o200k_branch1(s) {
        return with_suffix(m);
    }

    // Branch 2: [^\r\n\p{L}\p{N}]? U+ L* contraction?
    if prefix_ok && let Some(m) = match_o200k_branch2(&s[first_len..]) {
        return with_suffix(first_len + m);
    }
    if let Some(m) = match_o200k_branch2(s) {
        return with_suffix(m);
    }

    // Branch 3: a run of at most `digits` numeric characters.
    if first.is_numeric() {
        let mut count = 1usize;
        let mut end = first_len;
        for (idx, c) in s[first_len..].char_indices() {
            if count < digits && c.is_numeric() {
                end = first_len + idx + c.len_utf8();
                count += 1;
            } else {
                break;
            }
        }
        return end;
    }

    // Branch 4: ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
    let start = if first == ' ' { 1 } else { 0 };
    let mut end = start;
    for (idx, c) in s[start..].char_indices() {
        if !c.is_whitespace() && !is_letter(c) && !c.is_numeric() {
            end = start + idx + c.len_utf8();
        } else {
            break;
        }
    }
    if end > start {
        for (_, c) in s[end..].char_indices() {
            if is_nl(c) || c == '/' {
                end += c.len_utf8();
            } else {
                break;
            }
        }
        return end;
    }

    // Branches 5-7: \s*[\r\n]+ | \s+(?!\S) | \s+
    let mut ws_end = 0usize;
    let mut last_nl_end = None;
    let mut prev_ws_end = 0usize;
    for (idx, c) in s.char_indices() {
        if c.is_whitespace() {
            prev_ws_end = ws_end;
            ws_end = idx + c.len_utf8();
            if is_nl(c) {
                last_nl_end = Some(ws_end);
            }
        } else {
            break;
        }
    }
    if let Some(nl_end) = last_nl_end {
        nl_end
    } else if ws_end < s.len() && prev_ws_end > 0 {
        prev_ws_end
    } else {
        ws_end.max(first_len)
    }
}

#[inline]
fn is_raon_cjk(c: char) -> bool {
    matches!(
        c as u32,
        0x4E00..=0x9FA5 | 0x3040..=0x309F | 0x30A0..=0x30FF
    )
}

#[inline]
fn is_raon_non_cjk_letter(c: char) -> bool {
    is_letter(c) && !is_raon_cjk(c)
}

fn scan_raon_word(s: &str) -> usize {
    let mut end = 0usize;
    let mut iter = s.char_indices().peekable();
    while let Some(&(idx, c)) = iter.peek() {
        if is_raon_non_cjk_letter(c) {
            end = idx + c.len_utf8();
            iter.next();
            while let Some(&(midx, mc)) = iter.peek() {
                if is_combining_mark(mc) {
                    end = midx + mc.len_utf8();
                    iter.next();
                } else {
                    break;
                }
            }
        } else {
            break;
        }
    }
    end
}

/// Digits in the first group of a run of `digits`: 1 to 3, so that the rest divides by 3.
fn raon_digit_group(digits: usize) -> usize {
    if digits.is_multiple_of(3) {
        3
    } else {
        digits % 3
    }
}

/// Match KRAFTON `Raon-1-nano` Split regex.
fn split_len_raon(s: &str) -> usize {
    let is_nl = |c: char| matches!(c, '\r' | '\n');
    let Some(first) = s.chars().next() else {
        return 0;
    };
    let first_len = first.len_utf8();
    let start = if first == ' ' { 1 } else { 0 };

    // Branch 1: ` ?[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+`
    if let Some(c0) = s[start..].chars().next()
        && is_raon_cjk(c0)
    {
        let mut end = start;
        for (idx, c) in s[start..].char_indices() {
            if is_raon_cjk(c) {
                end = start + idx + c.len_utf8();
            } else {
                break;
            }
        }
        return end;
    }

    // Branch 2: ` ?(?:(?:(?!CJK)\p{L})\p{M}*)+(?: (?:(?:(?!CJK)\p{L})\p{M}*)+)*`
    let w0 = scan_raon_word(&s[start..]);
    if w0 > 0 {
        let mut end = start + w0;
        while s[end..].starts_with(' ') {
            let w_next = scan_raon_word(&s[end + 1..]);
            if w_next > 0 {
                end += 1 + w_next;
            } else {
                break;
            }
        }
        return end;
    }

    // Branch 3: `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))`
    if first.is_numeric() {
        let mut ends = Vec::new();
        for (idx, c) in s.char_indices() {
            if c.is_numeric() {
                ends.push(idx + c.len_utf8());
            } else {
                break;
            }
        }
        return ends[raon_digit_group(ends.len()) - 1];
    }

    // Branch 4: ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
    let mut end = start;
    for (idx, c) in s[start..].char_indices() {
        if !c.is_whitespace() && !is_letter(c) && !c.is_numeric() {
            end = start + idx + c.len_utf8();
        } else {
            break;
        }
    }
    if end > start {
        for (_, c) in s[end..].char_indices() {
            if is_nl(c) || c == '/' {
                end += c.len_utf8();
            } else {
                break;
            }
        }
        return end;
    }

    // Branches 5-7: `\s*[\r\n]+ | \s+(?!\S) | \s+`
    let mut ws_end = 0usize;
    let mut last_nl_end = None;
    let mut prev_ws_end = 0usize;
    for (idx, c) in s.char_indices() {
        if c.is_whitespace() {
            prev_ws_end = ws_end;
            ws_end = idx + c.len_utf8();
            if is_nl(c) {
                last_nl_end = Some(ws_end);
            }
        } else {
            break;
        }
    }
    if let Some(nl_end) = last_nl_end {
        nl_end
    } else if ws_end < s.len() && prev_ws_end > 0 {
        prev_ws_end
    } else {
        ws_end.max(first_len)
    }
}

/// `\p{L}`. `char::is_alphabetic` also holds for vowel signs, letter numbers and circled letters.
/// `char` knows Unicode 18, Hugging Face's regex engine 16: letters added since then differ.
fn is_letter(c: char) -> bool {
    c.is_alphabetic()
        && !c.is_numeric()
        && !is_combining_mark(c)
        && !matches!(c, '\u{24B6}'..='\u{24E9}' | '\u{1F130}'..='\u{1F189}')
}

/// Match standard GPT-2 `ByteLevel { use_regex: true }` pre-tokenization:
/// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
fn split_len_gpt2(s: &str) -> usize {
    let bytes = s.as_bytes();
    for suffix in ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"] {
        if bytes.starts_with(suffix.as_bytes()) {
            return suffix.len();
        }
    }
    let Some(first) = s.chars().next() else {
        return 0;
    };
    let start = if first == ' ' { 1 } else { 0 };
    if let Some(c0) = s[start..].chars().next() {
        if is_letter(c0) {
            let mut end = start;
            for (idx, c) in s[start..].char_indices() {
                if is_letter(c) {
                    end = start + idx + c.len_utf8();
                } else {
                    break;
                }
            }
            return end;
        }
        if c0.is_numeric() {
            let mut end = start;
            for (idx, c) in s[start..].char_indices() {
                if c.is_numeric() {
                    end = start + idx + c.len_utf8();
                } else {
                    break;
                }
            }
            return end;
        }
        if !c0.is_whitespace() {
            let mut end = start;
            for (idx, c) in s[start..].char_indices() {
                if !c.is_whitespace() && !is_letter(c) && !c.is_numeric() {
                    end = start + idx + c.len_utf8();
                } else {
                    break;
                }
            }
            return end;
        }
    }
    // \s+(?!\S) | \s+
    let mut ws_end = 0usize;
    let mut prev_ws_end = 0usize;
    for (idx, c) in s.char_indices() {
        if c.is_whitespace() {
            prev_ws_end = ws_end;
            ws_end = idx + c.len_utf8();
        } else {
            break;
        }
    }
    if ws_end < s.len() && prev_ws_end > 0 {
        prev_ws_end
    } else {
        ws_end.max(first.len_utf8())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn fixture() -> Value {
        json!({
            "model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"ab":3,"bc":4,"abc":5,
                "Ġ":6,"Ċ":7,"Ã":8,"©":9,"1":10,"11":11},
                "merges":[["b","c"],"a b","1 1"]},
            "added_tokens":[{"id":12,"content":"<end>"}],
            "normalizer":{"type":"NFC"},
            "pre_tokenizer":{"type":"Sequence","pretokenizers":[
                {"type":"Split","pattern":{"Regex":QWEN},"behavior":"Isolated","invert":false},
                {"type":"ByteLevel","add_prefix_space":false,"use_regex":false}
            ]},
            "decoder":{"type":"ByteLevel"}
        })
    }

    fn tokenizer(json: Value) -> SimpleTokenizer {
        SimpleTokenizer::parse(&serde_json::to_vec(&json).unwrap()).unwrap()
    }

    #[test]
    fn ranked_merges_boundaries_and_byte_decoding() {
        let tok = tokenizer(fixture());
        // Longest match would emit 5. The rank of b+c wins over a+b.
        assert_eq!(
            tok.encode("abc 11\n<end>").unwrap(),
            [0, 4, 6, 10, 10, 7, 12]
        );
        assert_eq!(tok.decode(&[0, 4, 6, 8, 9, 7, 12]).unwrap(), "abc é\n<end>");
        assert!(tok.encode("z").is_err());
        assert!(tok.decode(&[13]).is_err());
        assert!(SimpleTokenizer::parse(br#"{"model":{"type":"WordPiece","vocab":{}}}"#).is_err());
    }

    #[test]
    fn llama_template_and_whole_piece_lookup() {
        let mut file = fixture();
        file["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = json!(LLAMA);
        file["model"]["ignore_merges"] = json!(true);
        file["post_processor"] = json!({"type":"Sequence","processors":[
            {"type":"ByteLevel"},
            {"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<end>"}},{"Sequence":{"id":"A"}}],
            "special_tokens":{"<end>":{"ids":[12]}}}
        ]});
        assert_eq!(tokenizer(file).encode("abc11").unwrap(), [12, 5, 11]);
    }

    #[test]
    fn llama_template_inserts_bos_once() {
        let mut file = fixture();
        file["added_tokens"] = json!([{"id": 12, "content": "<|begin_of_text|>"}]);
        file["post_processor"] = json!({
            "type": "Sequence",
            "processors": [
                {"type": "ByteLevel"},
                {
                    "type": "TemplateProcessing",
                    "single": [
                        {"SpecialToken": {"id": "<|begin_of_text|>"}},
                        {"Sequence": {"id": "A"}}
                    ],
                    "special_tokens": {"<|begin_of_text|>": {"ids": [12]}}
                }
            ]
        });
        let tok = tokenizer(file.clone());
        assert_eq!(tok.encode("").unwrap(), [12]);
        assert_eq!(tok.encode("a").unwrap(), [12, 0]);
        assert_eq!(tok.encode(" a ").unwrap(), [12, 6, 0, 6]);
        assert_eq!(tok.encode("<|begin_of_text|>a").unwrap(), [12, 0]);
        assert_eq!(tok.encode(" <|begin_of_text|>a ").unwrap(), [6, 12, 0, 6]);
        assert_eq!(tok.encode("a<|begin_of_text|>").unwrap(), [12, 0, 12]);
        let two_markers = "<|begin_of_text|><|begin_of_text|>a";
        assert_eq!(tok.encode(two_markers).unwrap(), [12, 12, 0]);
        file["post_processor"] = Value::Null;
        assert_eq!(tokenizer(file).encode(two_markers).unwrap(), [12, 12, 0]);
    }

    #[test]
    fn unicode_15_combining_marks_across_scripts() {
        for mark in [
            '\u{0301}',
            '\u{093e}',
            '\u{0e48}',
            '\u{064e}',
            '\u{20dd}',
            '\u{e0100}',
        ] {
            assert!(is_combining_mark(mark), "U+{:04X}", mark as u32);
            let word = format!("a{mark}b");
            assert_eq!(split_len_tiktoken(&word, 1, true), word.len());
        }
        for other in ['a', '\u{20f1}', '\u{e00ff}', '\u{e01f0}'] {
            assert!(!is_combining_mark(other), "U+{:04X}", other as u32);
        }
        assert!(
            COMBINING_MARK_RANGES
                .windows(2)
                .all(|pair| pair[0].1 < pair[1].0)
        );
    }

    #[test]
    fn gpt2_regex_and_unicode_splitting() {
        let mut file = fixture();
        file["normalizer"] = Value::Null;
        file["pre_tokenizer"] =
            json!({"type":"ByteLevel","add_prefix_space":false,"use_regex":true});
        let tok = tokenizer(file);
        assert_eq!(tok.encode("abc 11").unwrap(), [0, 4, 6, 11]);

        // Unicode Hangul word stays grouped as a single alphabetic piece
        let kr = "안녕 세계!";
        let len1 = split_len_tiktoken(kr, 1, false);
        assert_eq!(&kr[..len1], "안녕");
        let len2 = split_len_tiktoken(&kr[len1..], 1, false);
        assert_eq!(&kr[len1..len1 + len2], " 세계");
    }

    #[test]
    fn single_digits_then_gpt2_split() {
        let mut file = fixture();
        file["normalizer"] = Value::Null;
        file["pre_tokenizer"] = json!({"type": "Sequence", "pretokenizers": [
            {"type": "Digits", "individual_digits": true},
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true}
        ]});
        assert!(matches!(
            split_profile(&file["pre_tokenizer"]),
            Ok(SplitMode::DigitsThenGpt2)
        ));
        // "11" is one token under the plain GPT-2 split, two here.
        let tok = tokenizer(file.clone());
        assert_eq!(tok.encode("abc 11").unwrap(), [0, 4, 6, 10, 10]);
        for (part, key) in [(0, "individual_digits"), (1, "use_regex")] {
            let mut other = file["pre_tokenizer"].clone();
            other["pretokenizers"][part][key] = json!(false);
            assert!(split_profile(&other).is_err(), "{key}");
        }
    }

    #[test]
    fn gpt2_letters_leave_out_marks_and_letter_numbers() {
        // A Devanagari vowel sign ends the word and takes the apostrophe with it.
        for (text, expected) in [
            ("की's", vec!["क", "ी'", "s"]),
            ("xⅣ", vec!["x", "Ⅳ"]),
            ("aⒶ", vec!["a", "Ⓐ"]),
            ("don't", vec!["don", "'t"]),
        ] {
            let (mut rest, mut pieces) = (text, Vec::new());
            while !rest.is_empty() {
                let (piece, tail) = rest.split_at(split_len_gpt2(rest));
                pieces.push(piece);
                rest = tail;
            }
            assert_eq!(pieces, expected);
        }
    }

    #[test]
    fn qwen_and_llama_letters_leave_out_marks_and_letter_numbers() {
        // `\p{L}+` ends at a vowel sign, which then starts the next word; `[\p{L}\p{M}]+` (Qwen3.5) goes on.
        for (text, marks, expected) in [
            ("कीर", false, vec!["क", "ीर"]),
            ("कीर", true, vec!["कीर"]),
            ("ที่", false, vec!["ท", "ี่"]),
            ("ที่", true, vec!["ที่"]),
            ("xⅣ", false, vec!["x", "Ⅳ"]),
            ("aⒶ", true, vec!["a", "Ⓐ"]),
        ] {
            let (mut rest, mut pieces) = (text, Vec::new());
            while !rest.is_empty() {
                let (piece, tail) = rest.split_at(split_len_tiktoken(rest, 1, marks));
                pieces.push(piece);
                rest = tail;
            }
            assert_eq!(pieces, expected, "{text} include_marks={marks}");
        }
    }

    #[test]
    fn raon_long_digit_runs_take_linear_time() {
        let mut file = fixture();
        let vocab: serde_json::Map<_, _> = byte_alphabet()
            .into_iter()
            .enumerate()
            .map(|(byte, symbol)| (symbol.to_string(), json!(byte)))
            .chain([("12".into(), json!(256)), ("23".into(), json!(257))])
            .collect();
        file["model"] = json!({"type": "BPE", "vocab": vocab, "merges": [["1", "2"], ["2", "3"]]});
        file["added_tokens"] = json!([]);
        file["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = json!(RAON);
        let tok = tokenizer(file);
        // Groups 1|231|231: the merges show where they end.
        assert_eq!(tok.encode("1231231").unwrap(), [49, 257, 49, 257, 49]);
        assert_eq!(tok.encode("12a123").unwrap(), [256, 97, 256, 51]);
        let start = std::time::Instant::now();
        // When every group counted the rest of the run again, a release build took 18 s.
        assert_eq!(tok.encode(&"7".repeat(200_000)).unwrap().len(), 200_000);
        assert!(start.elapsed() < std::time::Duration::from_secs(10));
    }

    #[test]
    fn contractions_fold_case_and_the_long_s() {
        for (text, len) in [
            ("'s", 2),
            ("'S!", 2),
            ("'ſres", 3),
            ("'t", 2),
            ("'RE", 3),
            ("'vE1", 3),
            ("'m", 2),
            ("'lL", 3),
            ("'D", 2),
            ("'l", 0),
            ("'r", 0),
            ("'x", 0),
            ("'", 0),
            ("s", 0),
            ("", 0),
        ] {
            assert_eq!(match_contraction_ci(text), len, "{text:?}");
        }
        assert_eq!(split_len_tiktoken("'ſres", 1, false), 3);
        assert_eq!(split_len_o200k("A'ſ'res", 3, true), 4);
    }

    #[test]
    fn contractions_spaces_and_newlines() {
        let mut s = "I'M  a  !\r\n  \nb1234 ";
        for expected in [
            "I", "'M", " ", " a", " ", " !\r\n", "  \n", "b", "123", "4", " ",
        ] {
            let (piece, rest) = s.split_at(split_len_tiktoken(s, 3, false));
            assert_eq!(piece, expected);
            s = rest;
        }
        assert!(s.is_empty());
    }

    #[test]
    fn nemotron_h_isolates_digits_and_contractions() {
        let mut file = fixture();
        file["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = json!(NEMOTRON_H);
        let tok = tokenizer(file);
        assert_eq!(tok.encode("abc 11").unwrap(), [0, 4, 6, 10, 10]);

        let text = "NASA's 2048\n한글!";
        let mut rest = text;
        for expected in ["NASA", "'s", " ", "2", "0", "4", "8", "\n", "한글", "!"] {
            let (piece, remaining) = rest.split_at(split_len_o200k(rest, 1, false));
            assert_eq!(piece, expected);
            rest = remaining;
        }
        assert!(rest.is_empty());
        assert_eq!(split_len_o200k(text, 3, true), "NASA's".len());
    }

    #[test]
    fn qwen35_split_regex_and_token_id_lookup() {
        let file = json!({
            "model": {
                "type": "BPE",
                "vocab": {
                    "h": 0, "i": 1, "hi": 2, "Ġ": 3, "Ġhi": 4, "!": 5
                },
                "merges": [["h", "i"], ["Ġ", "hi"]]
            },
            "added_tokens": [
                {"id": 248044, "content": "<|endoftext|>", "normalized": false},
                {"id": 248045, "content": "<|im_start|>", "normalized": false},
                {"id": 248046, "content": "<|im_end|>", "normalized": false}
            ],
            "normalizer": {"type": "NFC"},
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": QWEN35}, "behavior": "Isolated", "invert": false},
                    {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}
                ]
            },
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
        });
        let tok = tokenizer(file);
        assert_eq!(tok.token_id("<|endoftext|>"), Some(248_044));
        assert_eq!(tok.token_id("<|im_end|>"), Some(248_046));
        assert_eq!(tok.token_id("hi"), Some(2));
        let ids = tok.encode("<|im_start|>hi hi!<|im_end|>").unwrap();
        assert_eq!(ids, vec![248_045, 2, 4, 5, 248_046]);
        assert_eq!(tok.decode(&ids).unwrap(), "<|im_start|>hi hi!<|im_end|>");
    }

    #[test]
    fn nfc_normalizer_composes_marks_and_jamo() {
        let mut file = fixture();
        let vocab: serde_json::Map<_, _> = byte_alphabet()
            .into_iter()
            .enumerate()
            .map(|(byte, symbol)| (symbol.to_string(), json!(byte)))
            .collect();
        file["model"] = json!({"type": "BPE", "vocab": vocab, "merges": []});
        file["added_tokens"] = json!([]);
        file["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = json!(QWEN35);
        let tok = tokenizer(file);

        for word in ["कि", "ก่", "بَ", "q\u{0301}", "e\u{030b}\u{0301}", "é", "각"] {
            let text = format!("{word} 1");
            assert_eq!(&text[..split_len_tiktoken(&text, 1, true)], word);
            let ids = tok.encode(word).unwrap();
            assert_eq!(tok.decode(&ids).unwrap(), word);
        }
        for (text, composed) in [
            ("e\u{0301}", "é"),
            ("\u{212b}", "Å"),
            ("é\u{0323}", "ẹ\u{0301}"),
            ("ก\u{0e48}\u{0e38}", "ก\u{0e38}\u{0e48}"),
            ("\u{1100}\u{1161}", "가"),
            ("가\u{11a8}", "각"),
            ("\u{09df}", "\u{09af}\u{09bc}"),
            // newer than the normalizer of Hugging Face `tokenizers`: left as it is
            ("\u{105d2}\u{0307}", "\u{105d2}\u{0307}"),
        ] {
            assert_eq!(tok.encode(text).unwrap(), tok.encode(composed).unwrap());
            let plain = tok.encode_plain_no_special(text).unwrap();
            assert_eq!(tok.decode(&plain).unwrap(), composed);
        }
    }

    /// Texts in many scripts, IDs from Hugging Face `tokenizers`: one small vocabulary under the
    /// normalizer, pre-tokenizer and added tokens of each model family.
    #[test]
    fn unicode_texts_match_hugging_face_in_every_family() {
        let data: Value =
            serde_json::from_str(include_str!("../testdata/unicode_ids.json")).unwrap();
        let texts = data["texts"].as_array().unwrap();
        for (family, case) in data["families"].as_object().unwrap() {
            let mut file = data["tokenizer"].clone();
            file["normalizer"] = case["normalizer"].clone();
            file["pre_tokenizer"] = case["pre_tokenizer"].clone();
            file["added_tokens"] = case["added_tokens"].clone();
            let tok = tokenizer(file);
            for (text, ids) in texts.iter().zip(case["ids"].as_array().unwrap()) {
                let text = text.as_str().unwrap();
                assert_eq!(json!(tok.encode(text).unwrap()), *ids, "{family}: {text:?}");
            }
        }
    }

    #[test]
    fn sentencepiece_bpe_gemma4_mode_and_byte_fallback() {
        let mut vocab = serde_json::Map::new();
        for b in 0..=255u16 {
            vocab.insert(format!("<0x{b:02X}>"), json!(b));
        }
        vocab.insert("<bos>".into(), json!(256));
        vocab.insert("<turn|>".into(), json!(257));
        vocab.insert("\u{2581}".into(), json!(258));
        vocab.insert("h".into(), json!(259));
        vocab.insert("i".into(), json!(260));
        vocab.insert("hi".into(), json!(261));
        vocab.insert("\u{2581}hi".into(), json!(262));
        let file = json!({
            "model": {
                "type": "BPE",
                "byte_fallback": true,
                "vocab": vocab,
                "merges": [["h", "i"], ["\u{2581}", "hi"]]
            },
            "added_tokens": [
                {"id": 256, "content": "<bos>", "normalized": false},
                {"id": 257, "content": "<turn|>", "normalized": false}
            ],
            "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"},
            "pre_tokenizer": {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": false},
            "post_processor": {"type": "TemplateProcessing", "single": [{"Sequence": {"id": "A", "type_id": 0}}], "special_tokens": {}},
            "decoder": {"type": "Sequence", "decoders": [
                {"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "},
                {"type": "ByteFallback"},
                {"type": "Fuse"}
            ]}
        });
        let tok = tokenizer(file);
        let ids = tok.encode("<bos>hi hi!<turn|>").unwrap();
        assert_eq!(ids, vec![256, 261, 262, 0x21, 257]);
        assert_eq!(tok.decode(&ids).unwrap(), "<bos>hi hi!<turn|>");
    }

    #[test]
    fn sentencepiece_bpe_gemma4_base_template_bos_prefix() {
        let mut vocab = serde_json::Map::new();
        vocab.insert("<bos>".into(), json!(2));
        vocab.insert("<turn|>".into(), json!(106));
        for b in 0..=255u16 {
            vocab.insert(format!("<0x{b:02X}>"), json!(300 + b));
        }
        vocab.insert("\u{2581}".into(), json!(600));
        vocab.insert("h".into(), json!(601));
        vocab.insert("i".into(), json!(602));
        vocab.insert("hi".into(), json!(603));
        vocab.insert("\u{2581}hi".into(), json!(604));
        let file = json!({
            "model": {
                "type": "BPE",
                "byte_fallback": true,
                "vocab": vocab,
                "merges": [["h", "i"], ["\u{2581}", "hi"]]
            },
            "added_tokens": [
                {"id": 2, "content": "<bos>", "normalized": false, "special": true},
                {"id": 106, "content": "<turn|>", "normalized": false, "special": true}
            ],
            "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"},
            "pre_tokenizer": {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": false},
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [
                    {"SpecialToken": {"id": "<bos>", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}}
                ],
                "special_tokens": {
                    "<bos>": {"id": "<bos>", "ids": [2], "tokens": ["<bos>"]}
                }
            },
            "decoder": {"type": "Sequence", "decoders": [
                {"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "},
                {"type": "ByteFallback"},
                {"type": "Fuse"}
            ]}
        });
        let tok = tokenizer(file.clone());
        assert_eq!(tok.declared_bos_token_id(), Some(2));
        assert_eq!(tok.encode("").unwrap(), vec![2]);
        assert_eq!(tok.encode("hi hi!").unwrap(), vec![2, 603, 604, 300 + 0x21]);
        assert_eq!(
            tok.encode("<bos>hi hi!<turn|>").unwrap(),
            vec![2, 603, 604, 300 + 0x21, 106]
        );
        // Leading whitespace before `<bos>` must still keep the automatic prefix at index 0.
        assert_eq!(tok.encode(" <bos>hi").unwrap(), vec![2, 600, 2, 603]);
        assert_eq!(
            tok.encode_no_bos("hi hi!").unwrap(),
            vec![603, 604, 300 + 0x21]
        );
        // Plain user text must not parse `<bos>` or `<turn|>` as special tokens.
        let plain_bos = tok.encode_plain_no_special("<bos>hi<turn|>").unwrap();
        assert!(!plain_bos.contains(&2));
        assert!(!plain_bos.contains(&106));
        assert_eq!(tok.decode(&plain_bos).unwrap(), "<bos>hi<turn|>");

        // Malformed `tokens` field must fail closed.
        let mut bad_tokens = file.clone();
        bad_tokens["post_processor"]["special_tokens"]["<bos>"]["tokens"] = json!(false);
        assert!(SimpleTokenizer::parse(&serde_json::to_vec(&bad_tokens).unwrap()).is_err());

        // Non-`<bos>` special token prefix (e.g. `<turn|>`) must fail closed even with consistent mapping.
        let mut bad_name = file.clone();
        bad_name["post_processor"] = json!({
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<turn|>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}}
            ],
            "special_tokens": {
                "<turn|>": {"id": "<turn|>", "ids": [106], "tokens": ["<turn|>"]}
            }
        });
        assert!(SimpleTokenizer::parse(&serde_json::to_vec(&bad_name).unwrap()).is_err());

        // `<bos>` mapped to an ID other than 2 must fail closed.
        let mut bad_bos_id = file.clone();
        bad_bos_id["model"]["vocab"]["<bos>"] = json!(256);
        bad_bos_id["added_tokens"][0]["id"] = json!(256);
        bad_bos_id["post_processor"]["special_tokens"]["<bos>"]["ids"] = json!([256]);
        assert!(SimpleTokenizer::parse(&serde_json::to_vec(&bad_bos_id).unwrap()).is_err());

        // `<bos>` not declared `special: true` in `added_tokens` must fail closed.
        let mut non_special = file.clone();
        non_special["added_tokens"][0]["special"] = json!(false);
        assert!(SimpleTokenizer::parse(&serde_json::to_vec(&non_special).unwrap()).is_err());

        // Mismatched special_tokens ID or trailing special token must fail closed.
        let mut bad_id = file.clone();
        bad_id["post_processor"]["special_tokens"]["<bos>"]["ids"] = json!([999]);
        assert!(SimpleTokenizer::parse(&serde_json::to_vec(&bad_id).unwrap()).is_err());

        let mut trailing = file.clone();
        trailing["post_processor"]["single"] = json!([
            {"Sequence": {"id": "A", "type_id": 0}},
            {"SpecialToken": {"id": "<bos>", "type_id": 0}}
        ]);
        assert!(SimpleTokenizer::parse(&serde_json::to_vec(&trailing).unwrap()).is_err());

        // Top-level TemplateProcessing begin-of-sequence prefix must be rejected for ByteLevel BPE.
        let mut qwen_like = fixture();
        qwen_like["post_processor"] = json!({
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<end>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}}
            ],
            "special_tokens": {
                "<end>": {"id": "<end>", "ids": [12], "tokens": ["<end>"]}
            }
        });
        assert!(SimpleTokenizer::parse(&serde_json::to_vec(&qwen_like).unwrap()).is_err());
    }

    #[test]
    fn minicpm5_three_stage_split_and_bos_template() {
        let mut f = fixture();
        f["added_tokens"] = json!([
            {"id": 100, "content": "<s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ]);
        f["pre_tokenizer"] = json!({
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": DIGITS_1_3}, "behavior": "Isolated", "invert": false},
                {"type": "Split", "pattern": {"Regex": LLAMA_PLUS}, "behavior": "Isolated", "invert": false},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}
            ]
        });
        f["post_processor"] = json!({
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<s>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}}
            ],
            "special_tokens": {
                "<s>": {"id": "<s>", "ids": [100], "tokens": ["<s>"]}
            }
        });
        let tok = SimpleTokenizer::parse(&serde_json::to_vec(&f).unwrap()).unwrap();
        assert_eq!(tok.declared_bos_token_id(), Some(100));
        let ids = tok.encode("ab").unwrap();
        assert_eq!(ids[0], 100);
        assert_eq!(tok.decode(&ids[1..]).unwrap(), "ab");
    }

    #[test]
    fn normalized_added_tokens_at_the_start_and_in_plain_text() {
        let mut vocab = serde_json::Map::new();
        for (id, piece) in ["<unk>", "a", "\u{2581}", "\u{2581}a", "<", "x", ">"]
            .iter()
            .enumerate()
        {
            vocab.insert((*piece).into(), json!(id));
        }
        let tok = tokenizer(json!({
            "added_tokens": [
                {"id": 10, "content": "<x>", "normalized": true, "special": true},
                {"id": 11, "content": "xa", "normalized": true, "special": false}
            ],
            "normalizer": null,
            "pre_tokenizer": {
                "type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "first", "split": false
            },
            "post_processor": null,
            "decoder": {"type": "Sequence", "decoders": [
                {"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "},
                {"type": "ByteFallback"}, {"type": "Fuse"},
                {"type": "Strip", "content": " ", "start": 1, "stop": 0}
            ]},
            "model": {"type": "BPE", "byte_fallback": true, "vocab": vocab,
                "merges": [["\u{2581}", "a"]], "unk_token": "<unk>", "fuse_unk": true}
        }));
        // Only text at the very start gets the leading space, not text after a leading added token.
        assert_eq!(tok.encode("a<x>a").unwrap(), [3, 10, 1]);
        assert_eq!(tok.encode("<x>a").unwrap(), [10, 1]);
        assert_eq!(tok.encode("xaa a").unwrap(), [11, 1, 3]);
        // In plain text a special one stays text, the other one does not.
        assert_eq!(
            tok.encode_plain_no_special("<x>xaa").unwrap(),
            [4, 5, 6, 11, 1]
        );
    }

    #[test]
    fn nanbeige_metaspace_sentencepiece_bpe_roundtrip() {
        let mut vocab = serde_json::Map::new();
        vocab.insert("<unk>".into(), json!(0));
        vocab.insert("a".into(), json!(1));
        vocab.insert("b".into(), json!(2));
        vocab.insert("\u{2581}".into(), json!(3));
        vocab.insert("\u{2581}a".into(), json!(4));
        vocab.insert("\u{2581}ab".into(), json!(5));
        vocab.insert("<|im_start|>".into(), json!(10));
        let f = json!({
            "added_tokens": [
                {"id": 10, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {
                "type": "Metaspace",
                "replacement": "\u{2581}",
                "prepend_scheme": "first",
                "split": false
            },
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [
                    {"SpecialToken": {"id": "<|im_start|>", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}}
                ],
                "special_tokens": {
                    "<|im_start|>": {"id": "<|im_start|>", "ids": [10], "tokens": ["<|im_start|>"]}
                }
            },
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "},
                    {"type": "ByteFallback"},
                    {"type": "Fuse"},
                    {"type": "Strip", "content": " ", "start": 1, "stop": 0}
                ]
            },
            "model": {
                "type": "BPE",
                "byte_fallback": true,
                "vocab": vocab,
                "merges": [["\u{2581}", "a"], ["\u{2581}a", "b"]]
            }
        });
        let tok = SimpleTokenizer::parse(&serde_json::to_vec(&f).unwrap()).unwrap();
        assert_eq!(tok.declared_bos_token_id(), Some(10));
        assert_eq!(tok.encode("ab").unwrap(), vec![10, 5]);
        assert_eq!(tok.encode(" ab").unwrap(), vec![10, 5]);
        assert_eq!(tok.decode(&[5]).unwrap(), "ab");
        assert_eq!(tok.encode("<|im_start|>a").unwrap(), vec![10, 1]);
    }
}
