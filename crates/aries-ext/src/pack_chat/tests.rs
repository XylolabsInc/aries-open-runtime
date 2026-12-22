// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use serde::Deserialize;
use serde_json::json;

use super::*;
use crate::pack_llm::{PackLlmRunner, encode_gemma4_chat};
use crate::pack_qwen::tests::{SynthEntry, write_synthetic_pack};

#[derive(Deserialize)]
struct Fixture {
    arch: ArchFamily,
    model_name: Option<String>,
    model_type: Option<String>,
    ple: Option<u32>,
    pack_eos: Vec<u32>,
    embedded_eos: Option<Vec<u32>>,
    source_eos: Option<Vec<u32>>,
    #[serde(default)]
    embedded_tokenizer_config: bool,
    template_sha256: Option<String>,
    embedded_sha256: Option<String>,
    runtime_default_off: bool,
    date: Option<String>,
    prompts: Vec<Prompt>,
    tokenizer: Option<Value>,
}

#[derive(Deserialize)]
struct Prompt {
    question: String,
    default: Option<Case>,
    thinking_off: Option<Case>,
    thinking_on: Option<Case>,
}

#[derive(Deserialize)]
struct Case {
    text: String,
    ids: Vec<u32>,
}

fn check_fixture(fixture: &str) {
    let f: Fixture = serde_json::from_str(fixture).unwrap();
    let config = json!({
        "model_name": f.model_name,
        "model_type": f.model_type,
        "hidden_size_per_layer_input": f.ple,
        "eos_token_ids": f.pack_eos,
    });
    let mut entries = Vec::new();
    if f.embedded_tokenizer_config {
        entries.push(SynthEntry::config_json("tokenizer_config.json", &json!({})));
    }
    if let Some(ids) = f.embedded_eos {
        entries.push(SynthEntry::config_json(
            "generation_config.json",
            &json!({"eos_token_id": ids}),
        ));
    }
    let pack = write_synthetic_pack(f.arch, config, 0, &entries);
    let reader = MxqPackArchive::open(&pack.0).unwrap();
    let mut eos = f.pack_eos;
    extend_generation_eos(&reader, &mut eos).unwrap();

    let Some(hash) = f.template_sha256.as_deref() else {
        assert!(PackLlmRunner::validate_chat_template(&pack.0).is_err());
        assert_eq!(Some(eos), f.source_eos);
        return;
    };
    let built_in = ChatTemplate::require(&ChatTemplate::for_pack(&reader)).unwrap();
    let reference = ChatTemplate::from_digest(hash).expect("unrecognized reference template");
    assert_eq!(built_in, reference);
    if let Some(embedded) = f.embedded_sha256 {
        assert_eq!(ChatTemplate::from_digest(&embedded), Some(reference));
    }

    let tok = SimpleTokenizer::from_hf_bytes(&serde_json::to_vec(&f.tokenizer.unwrap()).unwrap())
        .unwrap();
    if matches!(
        f.arch,
        ArchFamily::Qwen2_5 | ArchFamily::Qwen3 | ArchFamily::Qwen3_5 | ArchFamily::Llama3
    ) {
        extend_text_eos(&tok, &mut eos);
    }
    for id in f.source_eos.into_iter().flatten() {
        assert!(eos.contains(&id), "missing stop token {id}");
    }

    assert_eq!(f.prompts.len(), 2);
    for prompt in f.prompts {
        let default = prompt.default.unwrap();
        let off = prompt.thinking_off.unwrap();
        let check = |case: &Case, stub| {
            let text = built_in.render(&prompt.question, stub, f.date.as_deref());
            assert_eq!(text, case.text);
            let ids = match built_in {
                ChatTemplate::Gemma4 { default_stub } => encode_gemma4_chat(
                    &tok,
                    &prompt.question,
                    0,
                    0,
                    stub.unwrap_or(default_stub),
                    None,
                )
                .unwrap(),
                _ => tok.encode_no_bos(&text).unwrap(),
            };
            assert_eq!(ids, case.ids);
        };
        if f.runtime_default_off {
            check(&off, None);
            check(&default, Some(false));
        } else {
            check(&default, None);
        }
        // Gemma's legacy CLI flag overrides the stub. On the PLE models the
        // checkpoint's thinking-off rendering has no stub, just like the default.
        let off_stub = !matches!(
            built_in,
            ChatTemplate::Gemma4 {
                default_stub: false
            }
        );
        check(&off, Some(off_stub));
        if let Some(on) = prompt.thinking_on {
            check(&on, Some(false));
        }
    }
}

macro_rules! chat_fixtures {
    ($($test:ident : $name:literal),+ $(,)?) => {
        $(
            #[test]
            fn $test() {
                check_fixture(include_str!(concat!("fixtures/", $name, ".json")));
            }
        )+
    };
}

chat_fixtures! {
    hf_a_x_3_1_light: "A.X-3.1-Light",
    hf_lfm2_5_1_2b_instruct: "LFM2.5-1.2B-Instruct",
    hf_lfm2_5_1_2b_thinking: "LFM2.5-1.2B-Thinking",
    hf_lfm2_5_2_6b: "LFM2.5-2.6B",
    hf_lfm3_1_7b: "LFM3-1.7B",
    hf_llama_3_1_8b_instruct: "Llama-3.1-8B-Instruct",
    hf_llama_3_2_1b_instruct: "Llama-3.2-1B-Instruct",
    hf_llama_3_2_3b_instruct: "Llama-3.2-3B-Instruct",
    hf_mimo_v2_6_distill_qwen_9b: "MiMo-V2.6-Distill-Qwen-9B",
    hf_minicpm5_1b: "MiniCPM5-1B",
    hf_minicpm5_2b: "MiniCPM5-2B",
    hf_qwen2_5_7b_instruct: "Qwen2.5-7B-Instruct",
    hf_qwen3_1_7b: "Qwen3-1.7B",
    hf_qwen3_4b: "Qwen3-4B",
    hf_qwen3_8b: "Qwen3-8B",
    hf_qwen3_5_0_8b: "Qwen3.5-0.8B",
    hf_qwen3_5_2b: "Qwen3.5-2B",
    hf_qwen3_5_4b: "Qwen3.5-4B",
    hf_qwen3_5_9b: "Qwen3.5-9B",
    hf_raon_1_nano: "Raon-1-nano",
    hf_cellgemma_e4b: "cellgemma-e4b",
    hf_gemma_4_12b_it: "gemma-4-12B-it",
    hf_gemma_4_12b: "gemma-4-12B",
    hf_gemma_4_e2b_it: "gemma-4-E2B-it",
    hf_gemma_4_e2b: "gemma-4-E2B",
    hf_gemma_4_e4b_it: "gemma-4-E4B-it",
    hf_gemma_4_e4b: "gemma-4-E4B",
    hf_granite_4_2_8b: "granite-4.2-8b",
    hf_kanana_2_1_3b_instruct: "kanana-2-1.3b-instruct",
    hf_kanana_2_3b_instruct: "kanana-2-3b-instruct",
    hf_medgemma_2_e4b_it: "medgemma-2-E4B-it",
}

#[test]
fn unknown_declared_template_rejects_chat_for_a_known_model() {
    let config = json!({"model_type": "qwen3", "model_name": "Qwen/Qwen3-4B"});
    for (name, data) in [
        (
            "chat_template.jinja",
            b"{{ messages[0].content }}".as_slice(),
        ),
        (
            "tokenizer_config.json",
            br#"{"chat_template":"{{ messages[0].content }}"}"#,
        ),
    ] {
        let pack = write_synthetic_pack(
            ArchFamily::Qwen3,
            config.clone(),
            0,
            &[SynthEntry::raw_bytes(name, data.to_vec())],
        );
        let err = PackLlmRunner::validate_chat_template(&pack.0)
            .unwrap_err()
            .to_string();
        assert!(err.contains(name), "{err}");
        assert!(err.contains("unsupported chat template"), "{err}");
        assert!(err.contains("--prompt-ids"), "{err}");
    }
}

#[test]
fn unpublished_model_names_reject_chat() {
    for (arch, model_type, name) in [
        (ArchFamily::Qwen3, "qwen3", "Qwen/Qwen3-4B-Instruct-2507"),
        (ArchFamily::Qwen3, "qwen3", "Qwen/Qwen3-4B-Base"),
        (ArchFamily::Qwen3, "qwen3", "kakaocorp/kanana-2-1.3b-base"),
        (ArchFamily::Qwen3, "lfm3", "LiquidAI/LFM3-1.7B-Base"),
        (ArchFamily::Qwen3, "lfm2", "LiquidAI/LFM2.5-1.2B-Base"),
        (ArchFamily::Llama3, "llama", "openbmb/MiniCPM5-1B-Base"),
        (
            ArchFamily::Llama3,
            "granite",
            "ibm-granite/granite-4.2-8b-base",
        ),
    ] {
        let config = json!({"model_type": model_type, "model_name": name});
        let pack = write_synthetic_pack(arch, config, 0, &[]);
        let err = PackLlmRunner::validate_chat_template(&pack.0)
            .unwrap_err()
            .to_string();
        assert!(err.contains("no known template"), "{name}: {err}");
    }
}

#[test]
fn llama3_without_model_name_needs_the_header_token() {
    let config = json!({"model_type": "llama", "rope_scaling": {"factor": 32.0}});
    for (fixture, expected) in [
        (include_str!("fixtures/Llama-3.2-1B-Instruct.json"), true),
        (include_str!("fixtures/MiniCPM5-1B.json"), false),
    ] {
        let fixture: Value = serde_json::from_str(fixture).unwrap();
        let tokenizer = serde_json::to_vec(&fixture["tokenizer"]).unwrap();
        let pack = write_synthetic_pack(
            ArchFamily::Llama3,
            config.clone(),
            0,
            &[SynthEntry::tokenizer(tokenizer)],
        );
        let reader = MxqPackArchive::open(&pack.0).unwrap();
        assert_eq!(
            ChatTemplate::for_pack(&reader).ok(),
            expected.then_some(ChatTemplate::Llama3 { local_date: true })
        );
    }
}

#[test]
fn gemma4_without_template_needs_the_end_of_turn_stop() {
    // Neither pack has a tokenizer config, like the 4-core W4A8 IT packs.
    for (eos, chat) in [(json!([1]), false), (json!([1, 106]), true)] {
        let config = json!({"eos_token_ids": eos, "hidden_size_per_layer_input": 256});
        let pack = write_synthetic_pack(ArchFamily::Gemma4, config, 0, &[]);
        let reader = MxqPackArchive::open(&pack.0).unwrap();
        assert_eq!(ChatTemplate::for_pack(&reader).is_ok(), chat, "{eos}");
    }
}

#[test]
fn invalid_generation_config_is_ignored() {
    for data in [b"{".as_slice(), b"[1]"] {
        let pack = write_synthetic_pack(
            ArchFamily::Qwen3,
            json!({}),
            0,
            &[SynthEntry::raw_bytes(
                "generation_config.json",
                data.to_vec(),
            )],
        );
        let reader = MxqPackArchive::open(&pack.0).unwrap();
        let mut eos = vec![7];
        extend_generation_eos(&reader, &mut eos).unwrap();
        assert_eq!(eos, [7]);
    }
}
