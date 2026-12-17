// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust ByteLevel BPE tokenizer for Qwen2.5, Qwen3, Qwen2-VL, Llama-3, and GPT-2 HF bundles.

use crate::error::{Result, RuntimeError};
use serde::Deserialize;
use serde_json::Value;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::path::Path;

const QWEN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN35: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const LLAMA: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SplitMode {
    None,
    /// Qwen2.5/Qwen3/Qwen2-VL (`digits = 1, include_marks = false`), Qwen3.5 (`digits = 1,
    /// include_marks = true`), and Llama-3 (`digits = 3, include_marks = false`) Split regexes.
    Tiktoken(usize, bool),
    /// Standard GPT-2 `ByteLevel { use_regex: true }`.
    Gpt2,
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
            let Some([split, bytes]) = parts else {
                return Err(unsupported("unsupported pre-tokenizer sequence"));
            };
            if split["type"] != "Split"
                || split["behavior"] != "Isolated"
                || split["invert"] != false
            {
                return Err(unsupported("unsupported Split settings"));
            }
            let (digits, include_marks) = match split["pattern"]["Regex"].as_str() {
                Some(QWEN) => (1, false),
                Some(QWEN35) => (1, true),
                Some(LLAMA) => (3, false),
                _ => return Err(unsupported("unsupported Split expression")),
            };
            if bytes["type"] != "ByteLevel"
                || bytes["add_prefix_space"] != false
                || bytes["use_regex"] != false
            {
                return Err(unsupported("unsupported ByteLevel settings"));
            }
            (SplitMode::Tiktoken(digits, include_marks), bytes)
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

fn bos_prefix(post: &Value, vocab: &HashMap<String, u32>) -> Result<Option<u32>> {
    if post.is_null() || post["type"] == "ByteLevel" {
        return Ok(None);
    }
    if post["type"] == "TemplateProcessing"
        && let Some([only]) = post["single"].as_array().map(Vec::as_slice)
        && only["Sequence"]["id"] == "A"
    {
        return Ok(None);
    }
    // Llama's single-input template prepends the begin-of-sequence token before sequence A.
    if post["type"] == "Sequence"
        && let Some([bytes, template]) = post["processors"].as_array().map(Vec::as_slice)
        && bytes["type"] == "ByteLevel"
        && template["type"] == "TemplateProcessing"
        && let Some([prefix, body]) = template["single"].as_array().map(Vec::as_slice)
        && body["Sequence"]["id"] == "A"
        && let Some(name) = prefix["SpecialToken"]["id"].as_str()
        && let Some(&id) = vocab.get(name)
        && template["special_tokens"][name]["ids"] == serde_json::json!([id])
    {
        return Ok(Some(id));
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
    alphabet: [char; 256],
    split_mode: SplitMode,
    nfc: bool,
    ignore_merges: bool,
    bos: Option<u32>,
    bpe_mode: BpeMode,
    byte_fallback_ids: Option<[u32; 256]>,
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
        let dec_ok = raw.decoder["type"] == "Sequence"
            && raw.decoder["decoders"]
                .as_array()
                .is_some_and(|d| d.iter().any(|x| x["type"] == "ByteFallback"));
        norm_ok && dec_ok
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
            if model.byte_fallback.unwrap_or(false) || raw.decoder["type"] != "ByteLevel" {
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
            if !t.normalized {
                added.push((t.content, t.id));
            }
        }
        let bos = bos_prefix(&raw.post_processor, &vocab)?;
        Ok(Self {
            vocab,
            pieces,
            ranks,
            added,
            alphabet,
            split_mode,
            nfc,
            ignore_merges: model.ignore_merges.unwrap_or(false),
            bos,
            bpe_mode,
            byte_fallback_ids,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    pub(crate) fn max_id(&self) -> u32 {
        self.pieces.keys().copied().max().unwrap_or(0)
    }

    pub fn encode(&self, mut text: &str) -> Result<Vec<u32>> {
        let mut tokens: Vec<u32> = self.bos.into_iter().collect();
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
            let mut plain = &text[..end];
            if self.nfc && has_combining_marks(plain) {
                return Err(unsupported(
                    "decomposed Unicode combining marks require NFC normalization",
                ));
            }
            while !plain.is_empty() {
                let len = match self.split_mode {
                    SplitMode::None => plain.len(),
                    SplitMode::Tiktoken(digits, include_marks) => {
                        split_len_tiktoken(plain, digits, include_marks)
                    }
                    SplitMode::Gpt2 => split_len_gpt2(plain),
                };
                self.encode_piece(&plain[..len], &mut tokens)?;
                plain = &plain[len..];
            }
            if let Some((pos, std::cmp::Reverse(len), id)) = next {
                tokens.push(id);
                text = &text[pos + len..];
            } else {
                break;
            }
        }
        Ok(tokens)
    }

    fn encode_piece(&self, piece: &str, out: &mut Vec<u32>) -> Result<()> {
        let mut ids = Vec::with_capacity(piece.len());
        match self.bpe_mode {
            BpeMode::ByteLevel => {
                let encoded: String = piece.bytes().map(|b| self.alphabet[b as usize]).collect();
                if self.ignore_merges
                    && let Some(&id) = self.vocab.get(&encoded)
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
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    /// Look up the token ID for an exact special/added token or vocabulary piece.
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.added
            .iter()
            .find(|(s, _)| s == token)
            .map(|&(_, id)| id)
            .or_else(|| self.vocab.get(token).copied())
    }
}

#[inline]
fn is_combining_mark(c: char) -> bool {
    matches!(
        c as u32,
        0x0300..=0x036F
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20FF
            | 0xFE20..=0xFE2F
    )
}

fn has_combining_marks(s: &str) -> bool {
    s.chars().any(is_combining_mark)
}

#[inline]
fn is_nl(c: char) -> bool {
    matches!(c, '\r' | '\n')
}

/// Match Qwen (`digits=1`), Qwen3.5 (`digits=1, include_marks=true`), and Llama (`digits=3`)
/// Unicode Split expressions in order, using Rust `std` Unicode categories (`\p{L}`, `\p{N}`,
/// `\s`) and optional combining marks (`\p{M}`).
fn split_len_tiktoken(s: &str, digits: usize, include_marks: bool) -> usize {
    let is_word = |c: char| c.is_alphabetic() || (include_marks && is_combining_mark(c));
    let bytes = s.as_bytes();
    for suffix in ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"] {
        if bytes
            .get(..suffix.len())
            .is_some_and(|p| p.eq_ignore_ascii_case(suffix.as_bytes()))
        {
            return suffix.len();
        }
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
        if c0.is_alphabetic() {
            let mut end = start;
            for (idx, c) in s[start..].char_indices() {
                if c.is_alphabetic() {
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
                if !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric() {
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
        assert!(tok.encode("e\u{301}").is_err());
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
}
