// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use aries_ioctl::AriesDevice;
use std::fs;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

pub(super) struct Fixture(pub(super) PathBuf);

impl Fixture {
    pub(super) fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "aries-llm-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        let fixture = Self(dir);
        write_selftest_v8_bundle(&fixture.0).unwrap();
        fixture
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn settings(n: usize) -> GenerationParams {
    GenerationParams {
        max_new_tokens: n,
        ..Default::default()
    }
}

#[test]
fn relocated_kv_prefill_then_feedback_and_eos() {
    let dir = Fixture::new();
    fs::rename(dir.0.join("tokenizer.json"), dir.0.join("tokens.json")).unwrap();
    fs::write(
        dir.0.join("HF_RUNTIME_MANIFEST.json"),
        r#"{"artifacts":[
        {"role":"tokenizer","path":"tokenizer.json","destination":"tokens.json"}
    ]}"#,
    )
    .unwrap();
    let mock = Arc::new(MockDevice::new());
    let blocker = mock.alloc_ddr(65536, 16, None).unwrap();
    let rt = AriesRuntime::from_device(mock.clone());
    let mut llm = LlmRunner::load(&rt, &dir.0, None).unwrap();
    let base = llm.model().memory_stats().ddr_base_addr;
    assert_ne!(base, ARIES_DRAM_BASE_ADDR);
    assert_eq!(llm.kv_cache().max_seq_len, 1024);
    assert_eq!(llm.kv_cache().total_bytes, 131072);
    let k = llm.kv_cache().regions[0].addr;
    let v = llm.kv_cache().regions[1].addr;
    assert_eq!((k, v), (base + 0x10000, base + 0x20000));

    let observed = Arc::new(Mutex::new(Vec::new()));
    let hook_log = observed.clone();
    mock.set_compute_hook(Arc::new(move |sel, cq, mem| {
        let mut log = hook_log.lock().unwrap();
        let (pos, n, next) = match log.len() {
            0 => (0, 4, b'X'),
            1 => (4, 2, b'A'),
            2 => (6, 1, b'B'),
            _ => (7, 1, b'!'),
        };
        let mut prefix = [0; 8];
        mem.read(k, &mut prefix);
        let mut values = Vec::new();
        for i in 0..n {
            let mut id = [0];
            mem.read(base + 64 * i, &mut id);
            values.push(id[0]);
        }
        mem.write(k + pos, &values);
        mem.write(v + pos, &values);
        let mut marker = [0];
        mem.read(0x1_1880_0000, &mut marker);
        log.push((sel.to_bitmask(), cq, marker[0], prefix, values));
        let mut logits = [0; 128];
        logits[next as usize] = 100;
        mem.write(base + 0x4000, &logits);
    }));
    let output = llm.generate("abcdef", &settings(10)).unwrap();
    assert_eq!(output.prompt_tokens, [97, 98, 99, 100, 101, 102]);
    assert_eq!(output.generated_tokens, [65, 66, 33]);
    assert_eq!(output.generated_text, "AB!");
    assert_eq!(
        output
            .steps
            .iter()
            .map(|s| (s.phase.as_str(), s.seq_len, s.cache_pos, s.variant_idx))
            .collect::<Vec<_>>(),
        [
            ("prefill", 4, 0, 1),
            ("prefill", 2, 4, 1),
            ("decode", 1, 6, 0),
            ("decode", 1, 7, 0)
        ]
    );
    assert!(output.ttft_ms >= output.prefill_ms);
    assert!((output.decode_ms * output.decode_tok_per_sec / 1000.0 - 2.0).abs() < 1e-6);
    assert_eq!(llm.kv_cache().seen_tokens, 8);
    let log = observed.lock().unwrap();
    assert_eq!(log.len(), 4);
    for (index, (mask, cq, marker, prefix, values)) in log.iter().enumerate() {
        let id = u32::from(index < 2);
        // Live-silicon verified POST_INFER (cq == None) with pre-pinned IMEM switch to variant id
        assert_eq!((*mask, *cq, *marker), (0x21, None, 0x68 + id as u8));
        let pos = output.steps[index].cache_pos;
        assert_eq!(&prefix[..pos], &b"abcdefAB"[..pos]);
        assert_eq!(&prefix[pos..], vec![0; 8 - pos]);
        assert_eq!(values.as_slice(), &b"abcdefAB"[pos..pos + values.len()]);
    }
    let mut bytes = [0; 8];
    mock.dma_read(v, &mut bytes).unwrap();
    assert_eq!(&bytes, b"abcdefAB");
    llm.reset_cache().unwrap();
    for addr in [k, v] {
        mock.dma_read(addr, &mut bytes).unwrap();
        assert_eq!(bytes, [0; 8]);
    }
    mock.dma_read(base + 0x8000, &mut bytes).unwrap();
    assert_eq!(bytes, [3; 8]); // reset did not touch static weights
    assert_eq!(mock.stats().infer_count, 4);
    drop(llm);
    mock.free_ddr(blocker).unwrap();
    assert_eq!(mock.active_ddr_allocations(), 0);
}

#[test]
fn zero_one_overflow_and_failed_dispatch() {
    let dir = Fixture::new();
    let mock = Arc::new(MockDevice::new());
    let rt = AriesRuntime::from_device(mock.clone());
    let mut llm = LlmRunner::load(&rt, &dir.0, None).unwrap();
    let empty = llm.generate("", &settings(0)).unwrap();
    assert_eq!(empty.prompt_tokens, [1]);
    assert_eq!((empty.ttft_ms, empty.decode_tok_per_sec), (0.0, 0.0));
    assert!(empty.steps.is_empty());
    assert!(llm.generate("AA", &settings(1024)).is_err());
    assert!(llm.generate("A", &settings(usize::MAX)).is_err());
    assert_eq!(mock.stats().infer_count, 0);
    let k = llm.kv_cache().regions[0].addr;
    mock.set_compute_hook(Arc::new(move |_, _, mem| mem.write(k, &[99])));
    assert!(
        llm.generate("A", &settings(1))
            .unwrap_err()
            .to_string()
            .contains("constant")
    );
    assert_eq!(llm.kv_cache().seen_tokens, 0);
    mock.set_compute_hook(Arc::new(move |_, _, mem| {
        let mut stale = [0];
        mem.read(k, &mut stale);
        let mut logits = [0; 128];
        logits[if stale == [0] { 65 } else { 66 }] = 100;
        mem.write(k, &[99]);
        mem.write(ARIES_DRAM_BASE_ADDR + 0x4000, &logits);
    }));
    for _ in 0..2 {
        let one = llm.generate("A", &settings(1)).unwrap();
        assert_eq!(one.generated_tokens, [65]);
        assert_eq!(one.steps.len(), 1);
        assert_eq!(one.steps[0].variant.as_deref(), Some("decode"));
        assert_eq!((one.decode_ms, one.decode_tok_per_sec), (0.0, 0.0));
    }
    assert_eq!(mock.stats().infer_count, 3);
}

#[test]
fn malformed_packages_fail_before_allocating() {
    let dir = Fixture::new();
    let mock = Arc::new(MockDevice::new());
    let rt = AriesRuntime::from_device(mock.clone());
    let path = dir.0.join("decoder.mxq");
    let original = fs::read(&path).unwrap();
    for (from, to) in [(0x20000, 0x10000), (0x20000, 0x4000), (0x20000, 0x8000)] {
        let mut raw = original.clone();
        let offset = raw
            .windows(8)
            .position(|s| s == (ARIES_DRAM_BASE_ADDR + from).to_le_bytes())
            .unwrap();
        raw[offset..offset + 8].copy_from_slice(&(ARIES_DRAM_BASE_ADDR + to).to_le_bytes());
        fs::write(&path, raw).unwrap();
        assert!(
            matches!(LlmRunner::load(&rt, &dir.0, None), Err(e) if e.to_string().contains("overlapping"))
        );
    }
    fs::write(&path, original).unwrap();
    assert!(LlmRunner::load(&rt, &dir.0, Some(CoreMode::Single)).is_err());
    fs::remove_file(dir.0.join("tokenizer.json")).unwrap();
    assert!(LlmRunner::load(&rt, &dir.0, None).is_err());
    write_selftest_v8_bundle(&dir.0).unwrap();
    let table = dir.0.join("model.safetensors");
    fs::OpenOptions::new()
        .write(true)
        .open(&table)
        .unwrap()
        .set_len(512)
        .unwrap();
    assert!(LlmRunner::load(&rt, &dir.0, None).is_err());
    fs::remove_file(table).unwrap();
    assert!(LlmRunner::load(&rt, &dir.0, None).is_err());
    assert_eq!(mock.stats().ddr_alloc_count, 0);
    assert_eq!(mock.stats().dma_writes, 0);
}

#[test]
fn cli_flags_mock_report_and_legacy_aliases() {
    let dir = Fixture::new();
    let path = dir.0.to_str().unwrap();
    for args in [
        vec!["--model", path, "--max-new", "3"],
        vec![path, "--max-tokens", "3"],
    ] {
        let cli = Cli::try_parse_from(
            [
                "aries-rt",
                "llm",
                "--mock",
                "--prompt",
                "AB",
                "--probe-kv",
                "--json",
            ]
            .into_iter()
            .chain(args),
        )
        .unwrap();
        let Command::Llm(args) = cli.cmd else {
            unreachable!()
        };
        let report = serde_json::to_value(args.execute().unwrap()).unwrap();
        assert_eq!(report["backend"], "mock-aries-mla100");
        assert_eq!(report["prompt_tokens"], serde_json::json!([65, 66]));
        assert_eq!(report["generated_tokens"], serde_json::json!([66, 66, 66]));
        assert_eq!(report["kv_probe"][0]["nonzero_bytes"], 0);
        assert_eq!(report["kv_cache"]["seen_tokens"], 4);
        assert_eq!(report["memory"]["kv_cache_bytes"], 131072);
        assert!(report["ttft_ms"].is_number() && report["decode_tok_per_sec"].is_number());
    }
    assert!(Cli::try_parse_from(["aries-rt", "llm"]).is_err());
}

#[test]
fn selftest_mock_passes_end_to_end() {
    super::cmd_selftest(std::path::Path::new("/dev/aries0"), true).expect("selftest --mock");
}

#[test]
fn cli_llm_mock_accepts_vision_pack_and_audio_pack() {
    use aries_ext::{
        ArchFamily, AudioMelHint, BundleEntryMeta, CompressionKind, EntryKind, FLAG_HAS_XYLO_EXT,
        MXQP_HEADER_SIZE, MXQP_MAGIC, MXQP_VERSION, MxqPackManifest, PAYLOAD_ALIGN,
        StreamChunkTable, TOC_ENTRY_SIZE, XyloArch, XyloExt, XyloIoHints, crc32_hash, hex_encode,
        sha256_bytes,
    };

    let build_one_entry_pack = |bundle: &str, name: &str, ext: XyloExt, mxq: &[u8]| -> Vec<u8> {
        let align_up = |v: u64| v.div_ceil(PAYLOAD_ALIGN) * PAYLOAD_ALIGN;
        let sha = sha256_bytes(mxq);
        let ent = BundleEntryMeta {
            toc_index: 0,
            name: name.into(),
            kind: EntryKind::MxqSubgraph,
            compression: CompressionKind::None,
            raw_len: mxq.len() as u64,
            stored_len: mxq.len() as u64,
            crc32: crc32_hash(mxq),
            sha256: hex_encode(&sha),
            dtype: None,
            shape: Vec::new(),
            chunk_range: None,
            npu_ddr_addr: None,
        };
        let mb = serde_json::to_vec(&MxqPackManifest {
            format_version: MXQP_VERSION,
            bundle_name: bundle.into(),
            default_chunk_bytes: 64 * 1024 * 1024,
            xylo_ext: ext,
            entries: vec![ent.clone()],
            stream_chunks: StreamChunkTable {
                max_chunk_bytes: 64 * 1024 * 1024,
                chunks: Vec::new(),
            },
            expert_table: None,
            required_features: Vec::new(),
        })
        .unwrap();
        let m_off = MXQP_HEADER_SIZE as u64;
        let m_len = mb.len() as u64;
        let toc_off = align_up(m_off + m_len);
        let p_off = align_up(toc_off + TOC_ENTRY_SIZE as u64);
        let total = align_up(p_off + ent.stored_len);
        let mut out = vec![0u8; total as usize];
        out[m_off as usize..(m_off + m_len) as usize].copy_from_slice(&mb);
        let mut toc = Vec::with_capacity(TOC_ENTRY_SIZE);
        toc.extend_from_slice(&0u32.to_le_bytes());
        toc.extend_from_slice(&0u16.to_le_bytes()); // EntryKind::MxqSubgraph
        toc.extend_from_slice(&0u16.to_le_bytes()); // CompressionKind::None
        toc.extend_from_slice(&p_off.to_le_bytes());
        toc.extend_from_slice(&ent.stored_len.to_le_bytes());
        toc.extend_from_slice(&ent.raw_len.to_le_bytes());
        toc.extend_from_slice(&ent.crc32.to_le_bytes());
        toc.extend_from_slice(&ent.crc32.to_le_bytes());
        toc.extend_from_slice(&sha);
        out[toc_off as usize..toc_off as usize + TOC_ENTRY_SIZE].copy_from_slice(&toc);
        out[p_off as usize..p_off as usize + mxq.len()].copy_from_slice(mxq);
        let mut hdr = Vec::with_capacity(MXQP_HEADER_SIZE);
        hdr.extend_from_slice(&MXQP_MAGIC);
        hdr.extend_from_slice(&MXQP_VERSION.to_le_bytes());
        hdr.extend_from_slice(&FLAG_HAS_XYLO_EXT.to_le_bytes());
        hdr.extend_from_slice(&m_off.to_le_bytes());
        hdr.extend_from_slice(&m_len.to_le_bytes());
        hdr.extend_from_slice(&crc32_hash(&mb).to_le_bytes());
        hdr.extend_from_slice(&1u32.to_le_bytes());
        hdr.extend_from_slice(&toc_off.to_le_bytes());
        hdr.extend_from_slice(&p_off.to_le_bytes());
        hdr.extend_from_slice(&total.to_le_bytes());
        hdr.extend_from_slice(&0u32.to_le_bytes());
        let hcrc = crc32_hash(&hdr);
        hdr.extend_from_slice(&hcrc.to_le_bytes());
        out[..MXQP_HEADER_SIZE].copy_from_slice(&hdr);
        out
    };

    let build_io_mxq = |in_shape: [u32; 3], out_shape: [u32; 3]| -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&MXQ_MAGIC);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&7u16.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.push(4);
        out.push(1);
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        let mp = vec![0x81, 0xa4, b'i', b'n', b'f', b'o', 0x80];
        out.extend_from_slice(b"@MMA");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&0x1fe0u32.to_le_bytes());
        out.extend_from_slice(&(mp.len() as u32).to_le_bytes());
        out.extend_from_slice(&mp);
        out.extend_from_slice(&mxq_byte_sum(&mp).to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(b"@BDY");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(b"@MTA");
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(b"@CRE");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&(-2i16).to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0x04u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);
        for (tag, nm, addr, sh) in [
            (b"@IPT", "in", ARIES_DRAM_BASE_ADDR, in_shape),
            (b"@OPT", "out", ARIES_DRAM_BASE_ADDR + 0x20_000, out_shape),
        ] {
            out.extend_from_slice(tag);
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&(nm.len() as u32).to_le_bytes());
            out.extend_from_slice(nm.as_bytes());
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&(-2i16).to_le_bytes());
            out.extend_from_slice(&1u16.to_le_bytes());
            out.extend_from_slice(&0x04u32.to_le_bytes());
            out.extend_from_slice(&0x3fu32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&addr.to_le_bytes());
            out.extend_from_slice(&0u64.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&7u16.to_le_bytes());
            out.extend_from_slice(&1u16.to_le_bytes());
            for d in [
                sh[0], sh[1], sh[2], sh[0], sh[1], sh[2], sh[0], sh[1], sh[2],
            ] {
                out.extend_from_slice(&d.to_le_bytes());
            }
            for d in [-1i32, -1, -1] {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&0u32.to_le_bytes());
            let sc = 0.05f32.to_le_bytes();
            out.extend_from_slice(&sc);
            out.extend_from_slice(&mxq_byte_sum(&sc).to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&MXQ_SENTINEL);
            out.extend_from_slice(&MXQ_SENTINEL);
        }
        for tag in [b"@SQL", b"@BIN", b"@RMI", b"@CAD", b"@RLC"] {
            out.extend_from_slice(tag);
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&MXQ_SENTINEL);
        }
        out.extend_from_slice(&MXQ_SENTINEL);
        let csum = mxq_byte_sum(&out[..0x14]).wrapping_add(mxq_byte_sum(&out[0x18..]));
        out[0x14..0x18].copy_from_slice(&csum.to_le_bytes());
        out
    };

    let dir = Fixture::new();
    // Fixture LLM has hidden=64, vocab=128.
    let vis_mxq = build_io_mxq([1, 16, 1536], [1, 4, 64]);
    let mut vis_arch = XyloArch::new(ArchFamily::Vlm);
    vis_arch.model_name = Some("Qwen3-VL-2B-Instruct".into());
    vis_arch.num_hidden_layers = Some(24);
    vis_arch.hidden_size = Some(64);
    vis_arch.head_dim = Some(64);
    vis_arch.extra = std::collections::BTreeMap::from([
        ("patch_size".into(), serde_json::json!(16)),
        ("spatial_merge_size".into(), serde_json::json!(2)),
        ("max_pixels".into(), serde_json::json!(4096)),
    ]);
    let vis_pack = build_one_entry_pack(
        "Qwen3-VL-2B-Instruct-vision",
        "vision_encoder.mxq",
        XyloExt {
            schema_version: 1,
            xylo_arch: Some(vis_arch),
            ..XyloExt::default()
        },
        &vis_mxq,
    );
    let vis_path = dir.0.join("qwen3_vl_vision.mxqpack");
    fs::write(&vis_path, &vis_pack).unwrap();

    let aud_mxq = build_io_mxq([128, 100, 1], [1, 13, 64]);
    let mut aud_arch = XyloArch::new(ArchFamily::Whisper);
    aud_arch.model_name = Some("Qwen3-ASR-1.7B".into());
    aud_arch.hidden_size = Some(64);
    let aud_pack = build_one_entry_pack(
        "Qwen3-ASR-1.7B-audio",
        "audio_encoder.mxq",
        XyloExt {
            schema_version: 1,
            xylo_arch: Some(aud_arch),
            xylo_io_hints: Some(XyloIoHints {
                audio_mel: Some(AudioMelHint {
                    sample_rate: 16_000,
                    n_fft: 400,
                    hop_length: 160,
                    n_mels: 128,
                    f_min: 0.0,
                    f_max: 8000.0,
                    log_mel: true,
                }),
                ..XyloIoHints::default()
            }),
            ..XyloExt::default()
        },
        &aud_mxq,
    );
    let aud_path = dir.0.join("qwen3_asr_audio.mxqpack");
    fs::write(&aud_path, &aud_pack).unwrap();

    let cli = Cli::try_parse_from([
        "aries-rt",
        "llm",
        "--mock",
        "--model",
        dir.0.to_str().unwrap(),
        "--vision-pack",
        vis_path.to_str().unwrap(),
        "--audio-pack",
        aud_path.to_str().unwrap(),
        "--max-pixels",
        "4096",
        "--prompt",
        "AB",
        "--max-new",
        "2",
        "--json",
    ])
    .unwrap();
    let Command::Llm(args) = cli.cmd else {
        unreachable!()
    };
    let report = serde_json::to_value(args.execute().unwrap()).unwrap();
    assert_eq!(report["vision_tokens"], 4);
    assert_eq!(report["audio_tokens"], 13);
    assert_eq!(report["generated_tokens"], serde_json::json!([66, 66]));
}

#[test]
fn cli_llm_mock_profile_captures_tokens_telemetry_and_host_ops() {
    let dir = Fixture::new();
    let trace_path = dir.0.join("llm_trace.json");
    let summary_path = dir.0.join("llm_summary.json");
    let cli = Cli::try_parse_from([
        "aries-rt",
        "llm",
        "--mock",
        "--model",
        dir.0.to_str().unwrap(),
        "--prompt",
        "ABCD",
        "--max-new",
        "4",
        "--profile",
        trace_path.to_str().unwrap(),
        "--profile-json",
        summary_path.to_str().unwrap(),
        "--profile-interval-ms",
        "5",
    ])
    .unwrap();
    let Command::Llm(args) = cli.cmd else {
        unreachable!()
    };
    let report = serde_json::to_value(args.execute().expect("llm --mock --profile")).unwrap();
    assert_eq!(report["generated_tokens"].as_array().unwrap().len(), 4);

    let summary = aries_prof::ProfileSummary::from_trace_file(&trace_path, 10).unwrap();
    assert_eq!(summary.tokens_generated, 4);
    assert!(summary.aggregate_latency.count >= 4);
    assert!(
        summary
            .host_op_breakdown
            .iter()
            .any(|h| h.op == "embed_lookup")
    );
    assert!(
        summary
            .host_op_breakdown
            .iter()
            .any(|h| h.op == "quantize_pack")
    );
    assert!(summary.telemetry.is_some());
    assert!(summary_path.exists());
}

#[test]
fn pack_llm_mmlu_eval_jsonl_schema_and_cli_flags() {
    let dir = Fixture::new();
    let jsonl = dir.0.join("mmlu_sample.jsonl");
    let out_json = dir.0.join("mmlu_out.json");
    let content = concat!(
        r#"{"id": 0, "mmlu_index": 1, "subject": "abstract_algebra", "category": "STEM", "prompt": "Q0\nA. 1\nB. 2\nC. 3\nD. 4\nAnswer:", "input_ids": [2, 818, 2269], "option_token_ids": [562, 603, 565, 622], "answer": 2, "answer_letter": "C"}"#,
        "\n",
        r#"{"id": "q1", "subject": "philosophy", "category": "Humanities", "prompt": "Q?\nAnswer:", "choice_token_ids": [1, 2, 3, 4], "answer": "B"}"#,
        "\n",
    );
    fs::write(&jsonl, content).unwrap();
    let dataset = load_mmlu_jsonl(&jsonl).expect("parse frozen MMLU schema");
    let qs = &dataset.questions;
    assert_eq!(qs.len(), 2);
    assert_eq!(qs[0].id, "0");
    assert_eq!(qs[0].mmlu_index, Some(1));
    assert_eq!(qs[0].subject, "abstract_algebra");
    assert_eq!(qs[0].category, "STEM");
    assert_eq!(qs[0].input_ids.as_deref(), Some(&[2u32, 818, 2269][..]));
    assert_eq!(qs[0].option_token_ids, Some([562, 603, 565, 622]));
    assert_eq!(qs[0].answer, 2);
    assert_eq!(qs[1].id, "q1");
    assert_eq!(qs[1].answer, 1);
    assert_eq!(
        dataset.input_sha256,
        aries_ext::hex_encode(&aries_ext::sha256_bytes(content.as_bytes()))
    );

    let cli = Cli::try_parse_from([
        "aries-rt",
        "pack-llm",
        "model.mxqpack",
        "--cpu-sim",
        "--mmlu-eval",
        jsonl.to_str().unwrap(),
        "--mmlu-out",
        out_json.to_str().unwrap(),
        "--mmlu-require-pinned",
        "--json",
    ])
    .expect("parse pack-llm --mmlu-eval");
    let Command::PackLlm {
        mmlu_eval,
        mmlu_out,
        mmlu_require_pinned,
        json,
        ..
    } = cli.cmd
    else {
        unreachable!()
    };
    assert_eq!(mmlu_eval.as_deref(), Some(jsonl.as_path()));
    assert_eq!(mmlu_out.as_deref(), Some(out_json.as_path()));
    assert!(mmlu_require_pinned);
    assert!(json);

    // Reject --chat combined with --mmlu-eval (pins Hendrycks plain-completion prompt policy).
    assert!(
        Cli::try_parse_from([
            "aries-rt",
            "pack-llm",
            "model.mxqpack",
            "--cpu-sim",
            "--chat",
            "--mmlu-eval",
            jsonl.to_str().unwrap(),
        ])
        .is_err()
    );

    // Reject out-of-range answer index.
    let bad = dir.0.join("bad.jsonl");
    fs::write(
        &bad,
        r#"{"id": 0, "input_ids": [2], "option_token_ids": [1,2,3,4], "answer": 5}"#,
    )
    .unwrap();
    assert!(load_mmlu_jsonl(&bad).is_err());

    // Reject duplicate explicit option_token_ids.
    let dup = dir.0.join("dup.jsonl");
    fs::write(
        &dup,
        r#"{"id": 0, "input_ids": [2], "option_token_ids": [10,10,11,12], "answer": 0}"#,
    )
    .unwrap();
    assert!(load_mmlu_jsonl(&dup).is_err());
}

#[test]
fn pack_llm_mmlu_continuation_scoring_and_pinned_manifest_provenance() {
    // 1. Embedded pinned 1,000-question manifest invariants.
    let manifest = load_pinned_mmlu_manifest();
    assert_eq!(manifest.num_questions, 1000);
    assert_eq!(manifest.ordered_mmlu_indices.len(), 1000);
    assert_eq!(manifest.num_subjects, 57);
    assert_eq!(
        manifest.prompt_policy,
        "zero_shot_plain_completion_hendrycks"
    );
    assert_eq!(manifest.answer_cue, "Answer:");
    assert_eq!(manifest.expected_jsonl_sha256.len(), 64);
    let manifest_sha256 = aries_ext::hex_encode(&aries_ext::sha256_bytes(
        PINNED_MMLU_1000_MANIFEST_JSON.as_bytes(),
    ));
    assert_eq!(
        manifest_sha256,
        "fe8ded239d60549079e63efe4864ac02a06b61f1a87e935bd22a37070485b1fa"
    );
    let pinned_report = build_pinned_manifest_report(&manifest, &manifest_sha256, true, true, true);
    assert_eq!(
        pinned_report["manifest_sha256"].as_str(),
        Some("fe8ded239d60549079e63efe4864ac02a06b61f1a87e935bd22a37070485b1fa")
    );
    assert_eq!(
        pinned_report["expected_jsonl_sha256"].as_str(),
        Some(manifest.expected_jsonl_sha256.as_str())
    );
    assert_eq!(pinned_report["verified"].as_bool(), Some(true));
    assert!(
        manifest
            .ordered_mmlu_indices
            .windows(2)
            .all(|w| w[0] < w[1]),
        "ordered_mmlu_indices must be strictly increasing"
    );

    // 2. Byte-level tokenizer counterexample where " A" encodes to [32, 65]:
    //    continuation scoring MUST advance the prefix past the shared space token (32)
    //    and score [65, 66, 67, 68] on the post-space row.
    let mut vocab = serde_json::Map::new();
    for b in 33u8..=126u8 {
        let ch = (b as char).to_string();
        vocab.insert(ch, serde_json::json!(b as u32));
    }
    vocab.insert("\u{0120}".into(), serde_json::json!(32u32));
    vocab.insert("\u{010a}".into(), serde_json::json!(10u32));
    let tok_json = serde_json::json!({
        "normalizer": serde_json::Value::Null,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "use_regex": false
        },
        "post_processor": { "type": "ByteLevel" },
        "decoder": { "type": "ByteLevel" },
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": [],
            "ignore_merges": false,
            "byte_fallback": false
        },
        "added_tokens": []
    });
    let tok =
        aries_rt::SimpleTokenizer::from_hf_bytes(serde_json::to_vec(&tok_json).unwrap().as_slice())
            .expect("build byte-level tokenizer");
    assert_eq!(tok.encode(" A").unwrap(), vec![32, 65]);

    let q_byte = MmluQuestion {
        id: "byte0".into(),
        mmlu_index: Some(1),
        subject: "math".into(),
        category: "STEM".into(),
        input_ids: None,
        prompt: Some("2+2?\nA. 3\nB. 4\nC. 5\nD. 6\nAnswer:".into()),
        option_token_ids: None,
        answer: 1,
    };
    let base_ids = tok.encode(q_byte.prompt.as_deref().unwrap()).unwrap();
    let (prefix, opt_ids) =
        resolve_mmlu_prompt_and_options(&q_byte, Some(&tok), None, &manifest).unwrap();
    assert_eq!(
        prefix.len(),
        base_ids.len() + 1,
        "byte-level tokenizer must include shared leading space token in evaluated prefix"
    );
    assert_eq!(*prefix.last().unwrap(), 32u32);
    assert_eq!(opt_ids, [65, 66, 67, 68]);

    // 2b. Mixed row (prompt + input_ids) on byte-level tokenizer:
    //     pre-space input_ids with [65,66,67,68] scores one token early and MUST be rejected;
    //     post-space input_ids matching derived prefix + [65,66,67,68] MUST be accepted.
    let q_byte_mixed_early = MmluQuestion {
        id: "byte_mixed_early".into(),
        mmlu_index: Some(1),
        subject: "math".into(),
        category: "STEM".into(),
        input_ids: Some(base_ids.clone()),
        prompt: q_byte.prompt.clone(),
        option_token_ids: Some([65, 66, 67, 68]),
        answer: 1,
    };
    assert!(
        resolve_mmlu_prompt_and_options(&q_byte_mixed_early, Some(&tok), None, &manifest).is_err(),
        "mixed byte-level row missing trailing shared space token must be rejected"
    );
    let q_byte_mixed_ok = MmluQuestion {
        id: "byte_mixed_ok".into(),
        mmlu_index: Some(1),
        subject: "math".into(),
        category: "STEM".into(),
        input_ids: Some(prefix.clone()),
        prompt: q_byte.prompt.clone(),
        option_token_ids: Some([65, 66, 67, 68]),
        answer: 1,
    };
    assert_eq!(
        resolve_mmlu_prompt_and_options(&q_byte_mixed_ok, Some(&tok), None, &manifest).unwrap(),
        (prefix, [65, 66, 67, 68])
    );

    // 2c. Space-prefixed Gemma-style tokenizer with explicit bos_token_id=2:
    //     " A".." D" merge into single option tokens [562, 603, 565, 622], while bare
    //     "A".."D" have distinct IDs [65, 66, 67, 68]. Mixed rows MUST reject bare-letter IDs
    //     and wrong/double leading tokens, while accepting frozen explicit <bos>=2 + [562..622].
    let mut g_vocab = serde_json::Map::new();
    g_vocab.insert("<bos>".into(), serde_json::json!(2u32));
    for b in 33u8..=126u8 {
        g_vocab.insert((b as char).to_string(), serde_json::json!(b as u32));
    }
    g_vocab.insert("\u{0120}".into(), serde_json::json!(32u32));
    g_vocab.insert("\u{010a}".into(), serde_json::json!(10u32));
    g_vocab.insert("\u{0120}A".into(), serde_json::json!(562u32));
    g_vocab.insert("\u{0120}B".into(), serde_json::json!(603u32));
    g_vocab.insert("\u{0120}C".into(), serde_json::json!(565u32));
    g_vocab.insert("\u{0120}D".into(), serde_json::json!(622u32));
    let g_tok_json = serde_json::json!({
        "normalizer": serde_json::Value::Null,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "use_regex": false
        },
        "post_processor": { "type": "ByteLevel" },
        "decoder": { "type": "ByteLevel" },
        "model": {
            "type": "BPE",
            "vocab": g_vocab,
            "merges": ["\u{0120} A", "\u{0120} B", "\u{0120} C", "\u{0120} D"],
            "ignore_merges": false,
            "byte_fallback": false
        },
        "added_tokens": [
            { "id": 2, "content": "<bos>", "special": true, "normalized": false }
        ]
    });
    let g_tok = aries_rt::SimpleTokenizer::from_hf_bytes(
        serde_json::to_vec(&g_tok_json).unwrap().as_slice(),
    )
    .expect("build gemma-style tokenizer");
    let g_prompt = "2+2?\nA. 3\nB. 4\nC. 5\nD. 6\nAnswer:";
    let g_base = g_tok.encode(g_prompt).unwrap();
    let mut g_with_bos = Vec::with_capacity(g_base.len() + 1);
    g_with_bos.push(2u32);
    g_with_bos.extend_from_slice(&g_base);

    let q_gemma_frozen = MmluQuestion {
        id: "gemma_frozen".into(),
        mmlu_index: Some(1),
        subject: "math".into(),
        category: "STEM".into(),
        input_ids: Some(g_with_bos.clone()),
        prompt: Some(g_prompt.into()),
        option_token_ids: Some([562, 603, 565, 622]),
        answer: 1,
    };
    assert_eq!(
        resolve_mmlu_prompt_and_options(&q_gemma_frozen, Some(&g_tok), Some(2), &manifest).unwrap(),
        (g_with_bos.clone(), [562, 603, 565, 622]),
        "frozen Gemma 4 row with explicit leading <bos> must be accepted and preserve <bos>"
    );
    assert_eq!(
        resolve_mmlu_prompt_and_options(&q_gemma_frozen, Some(&g_tok), None, &manifest).unwrap(),
        (g_with_bos.clone(), [562, 603, 565, 622]),
        "frozen Gemma 4 row must also preserve tokenizer <bos> when runner bos_token_id is None"
    );

    // Gemma 4 base checkpoints use SentencePieceBpe with top-level TemplateProcessing `[<bos>, A]`.
    let mut sp_vocab = serde_json::Map::new();
    sp_vocab.insert("<bos>".into(), serde_json::json!(2u32));
    for b in 0u32..=255u32 {
        sp_vocab.insert(format!("<0x{b:02X}>"), serde_json::json!(1000u32 + b));
    }
    for b in 33u8..=126u8 {
        sp_vocab.insert((b as char).to_string(), serde_json::json!(b as u32));
    }
    sp_vocab.insert("\u{2581}".into(), serde_json::json!(32u32));
    sp_vocab.insert("\n".into(), serde_json::json!(10u32));
    sp_vocab.insert("\u{2581}A".into(), serde_json::json!(562u32));
    sp_vocab.insert("\u{2581}B".into(), serde_json::json!(603u32));
    sp_vocab.insert("\u{2581}C".into(), serde_json::json!(565u32));
    sp_vocab.insert("\u{2581}D".into(), serde_json::json!(622u32));
    let g_base_tok_json = serde_json::json!({
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"},
        "pre_tokenizer": {
            "type": "Split",
            "pattern": {"String": " "},
            "behavior": "MergedWithPrevious",
            "invert": false
        },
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
        "decoder": {
            "type": "Sequence",
            "decoders": [
                {"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "},
                {"type": "ByteFallback"},
                {"type": "Fuse"}
            ]
        },
        "model": {
            "type": "BPE",
            "vocab": sp_vocab,
            "merges": [["\u{2581}", "A"], ["\u{2581}", "B"], ["\u{2581}", "C"], ["\u{2581}", "D"]],
            "byte_fallback": true
        },
        "added_tokens": [
            { "id": 2, "content": "<bos>", "special": true, "normalized": false }
        ]
    });
    let g_base_tok = aries_rt::SimpleTokenizer::from_hf_bytes(
        serde_json::to_vec(&g_base_tok_json).unwrap().as_slice(),
    )
    .expect("build gemma4-base SentencePieceBpe tokenizer");
    assert_eq!(
        resolve_mmlu_prompt_and_options(&q_gemma_frozen, Some(&g_base_tok), Some(2), &manifest)
            .unwrap(),
        (g_with_bos.clone(), [562, 603, 565, 622]),
        "frozen Gemma 4 row must match Gemma 4 base SentencePieceBpe TemplateProcessing <bos> prefix"
    );

    // Reject bare-letter option_token_ids on a mixed row (Codex counterexample).
    let q_gemma_bare = MmluQuestion {
        id: "gemma_bare".into(),
        mmlu_index: Some(1),
        subject: "math".into(),
        category: "STEM".into(),
        input_ids: Some(g_with_bos.clone()),
        prompt: Some(g_prompt.into()),
        option_token_ids: Some([65, 66, 67, 68]),
        answer: 1,
    };
    assert!(
        resolve_mmlu_prompt_and_options(&q_gemma_bare, Some(&g_tok), Some(2), &manifest).is_err(),
        "mixed row supplying bare-letter option IDs must be rejected"
    );

    // Reject wrong leading token and duplicate <bos> on a mixed row.
    let mut g_bad_bos = Vec::with_capacity(g_base.len() + 1);
    g_bad_bos.push(999u32);
    g_bad_bos.extend_from_slice(&g_base);
    let q_gemma_bad_bos = MmluQuestion {
        id: "gemma_bad_bos".into(),
        mmlu_index: Some(1),
        subject: "math".into(),
        category: "STEM".into(),
        input_ids: Some(g_bad_bos),
        prompt: Some(g_prompt.into()),
        option_token_ids: Some([562, 603, 565, 622]),
        answer: 1,
    };
    assert!(
        resolve_mmlu_prompt_and_options(&q_gemma_bad_bos, Some(&g_tok), Some(2), &manifest)
            .is_err(),
        "mixed row with wrong leading token must be rejected"
    );
    let mut g_double_bos = Vec::with_capacity(g_base.len() + 2);
    g_double_bos.push(2u32);
    g_double_bos.push(2u32);
    g_double_bos.extend_from_slice(&g_base);
    let q_gemma_double_bos = MmluQuestion {
        id: "gemma_double_bos".into(),
        mmlu_index: Some(1),
        subject: "math".into(),
        category: "STEM".into(),
        input_ids: Some(g_double_bos),
        prompt: Some(g_prompt.into()),
        option_token_ids: Some([562, 603, 565, 622]),
        answer: 1,
    };
    assert!(
        resolve_mmlu_prompt_and_options(&q_gemma_double_bos, Some(&g_tok), Some(2), &manifest)
            .is_err(),
        "mixed row with duplicate leading <bos> token must be rejected"
    );

    // 2d. ByteLevel BPE tokenizer where ordinary BPE merges form "<bos>" at ID 259 with
    //     bos_token_id=None, no added tokens, and no begin-of-sequence post-processor:
    //     prepending ID 259 to a mixed row MUST be rejected, as must a non-special added "<bos>".
    let mut merged_vocab = serde_json::Map::new();
    for b in 33u8..=126u8 {
        merged_vocab.insert((b as char).to_string(), serde_json::json!(b as u32));
    }
    merged_vocab.insert("\u{0120}".into(), serde_json::json!(32u32));
    merged_vocab.insert("\u{010a}".into(), serde_json::json!(10u32));
    merged_vocab.insert("<b".into(), serde_json::json!(256u32));
    merged_vocab.insert("<bo".into(), serde_json::json!(257u32));
    merged_vocab.insert("<bos".into(), serde_json::json!(258u32));
    merged_vocab.insert("<bos>".into(), serde_json::json!(259u32));
    let merged_tok_json = serde_json::json!({
        "normalizer": serde_json::Value::Null,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "use_regex": false
        },
        "post_processor": { "type": "ByteLevel" },
        "decoder": { "type": "ByteLevel" },
        "model": {
            "type": "BPE",
            "vocab": merged_vocab,
            "merges": ["< b", "<b o", "<bo s", "<bos >"],
            "ignore_merges": false,
            "byte_fallback": false
        },
        "added_tokens": []
    });
    let merged_tok = aries_rt::SimpleTokenizer::from_hf_bytes(
        serde_json::to_vec(&merged_tok_json).unwrap().as_slice(),
    )
    .expect("build merged-bos ByteLevel BPE tokenizer");
    assert_eq!(merged_tok.encode("<bos>").unwrap(), vec![259]);
    assert_eq!(merged_tok.declared_bos_token_id(), None);
    let (merged_prefix, merged_opts) =
        resolve_mmlu_prompt_and_options(&q_byte, Some(&merged_tok), None, &manifest).unwrap();
    assert_eq!(merged_opts, [65, 66, 67, 68]);
    let mut merged_with_259 = Vec::with_capacity(merged_prefix.len() + 1);
    merged_with_259.push(259u32);
    merged_with_259.extend_from_slice(&merged_prefix);
    let q_merged_bad = MmluQuestion {
        id: "merged_ordinary_bos".into(),
        mmlu_index: Some(1),
        subject: "math".into(),
        category: "STEM".into(),
        input_ids: Some(merged_with_259.clone()),
        prompt: q_byte.prompt.clone(),
        option_token_ids: Some(merged_opts),
        answer: 1,
    };
    assert!(
        resolve_mmlu_prompt_and_options(&q_merged_bad, Some(&merged_tok), None, &manifest).is_err(),
        "ordinary BPE-merged <bos> token ID 259 must not be accepted as a leading begin-of-sequence token"
    );
    let mut nonspecial_tok_json = merged_tok_json;
    nonspecial_tok_json["added_tokens"] = serde_json::json!([
        { "id": 259, "content": "<bos>", "special": false, "normalized": false }
    ]);
    let nonspecial_tok = aries_rt::SimpleTokenizer::from_hf_bytes(
        serde_json::to_vec(&nonspecial_tok_json).unwrap().as_slice(),
    )
    .expect("build non-special added-token tokenizer");
    assert_eq!(nonspecial_tok.declared_bos_token_id(), None);
    assert!(
        resolve_mmlu_prompt_and_options(&q_merged_bad, Some(&nonspecial_tok), None, &manifest)
            .is_err(),
        "non-special added <bos> token must not be accepted as a leading begin-of-sequence token"
    );

    // 3. Reject text prompt missing pinned "Answer:" cue.
    let q_bad_cue = MmluQuestion {
        id: "badcue".into(),
        mmlu_index: None,
        subject: "math".into(),
        category: "STEM".into(),
        input_ids: None,
        prompt: Some("2+2?".into()),
        option_token_ids: None,
        answer: 1,
    };
    assert!(resolve_mmlu_prompt_and_options(&q_bad_cue, Some(&tok), None, &manifest).is_err());

    // 4. Reject pre-tokenized input_ids without explicit option_token_ids.
    let q_missing_opts = MmluQuestion {
        id: "noopt".into(),
        mmlu_index: None,
        subject: "math".into(),
        category: "STEM".into(),
        input_ids: Some(vec![2, 65, 66]),
        prompt: None,
        option_token_ids: None,
        answer: 0,
    };
    assert!(resolve_mmlu_prompt_and_options(&q_missing_opts, Some(&tok), None, &manifest).is_err());

    // 5. Reject explicit option_token_ids that do not match prompt continuations.
    let q_mismatch_opts = MmluQuestion {
        id: "mismatch".into(),
        mmlu_index: None,
        subject: "math".into(),
        category: "STEM".into(),
        input_ids: None,
        prompt: Some("2+2?\nAnswer:".into()),
        option_token_ids: Some([48, 49, 50, 51]),
        answer: 0,
    };
    assert!(
        resolve_mmlu_prompt_and_options(&q_mismatch_opts, Some(&tok), None, &manifest).is_err()
    );
}

#[test]
fn prompt_ids_and_ignore_eos_give_a_fixed_length() {
    let dir = Fixture::new();
    let mock = Arc::new(MockDevice::new());
    let rt = AriesRuntime::from_device(mock.clone());
    let mut llm = LlmRunner::load(&rt, &dir.0, None).unwrap();
    let base = llm.model().memory_stats().ddr_base_addr;
    // Every step predicts '!' (33), the fixture's end-of-sequence id.
    mock.set_compute_hook(Arc::new(move |_, _, mem| {
        let mut logits = [0; 128];
        logits[b'!' as usize] = 100;
        mem.write(base + 0x4000, &logits);
    }));
    let stop = llm.generate_ids("ab", vec![97, 98], &settings(4)).unwrap();
    assert_eq!(stop.prompt_tokens, [97, 98]);
    assert_eq!(stop.generated_tokens, [33]);
    llm.set_ignore_eos(true);
    let fixed = llm.generate_ids("ab", vec![97, 98], &settings(4)).unwrap();
    assert_eq!(fixed.prompt_tokens, [97, 98]);
    assert_eq!(fixed.generated_tokens, [33, 33, 33, 33]);
    assert!(llm.generate_ids("", Vec::new(), &settings(1)).is_err());
    assert!(llm.generate_ids("x", vec![128], &settings(1)).is_err());
}

#[test]
fn prompt_ids_file_formats() {
    let dir = std::env::temp_dir().join(format!("aries-ids-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let plain = dir.join("ids.txt");
    fs::write(&plain, "1, 2 3\n4").unwrap();
    assert_eq!(super::llm::read_prompt_ids(&plain).unwrap(), [1, 2, 3, 4]);
    let json = dir.join("ids.json");
    fs::write(&json, r#"{"ids":[5,6],"ids_sha256":"x"}"#).unwrap();
    assert_eq!(super::llm::read_prompt_ids(&json).unwrap(), [5, 6]);
    fs::write(&plain, "").unwrap();
    assert!(super::llm::read_prompt_ids(&plain).is_err());
    fs::write(&plain, "1 -2").unwrap();
    assert!(super::llm::read_prompt_ids(&plain).is_err());
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn score_ids_feeds_one_id_per_step_and_writes_every_row() {
    let dir = Fixture::new();
    let mock = Arc::new(MockDevice::new());
    let rt = AriesRuntime::from_device(mock.clone());
    let mut llm = LlmRunner::load(&rt, &dir.0, None).unwrap();
    let base = llm.model().memory_stats().ddr_base_addr;
    // Step n predicts id 40 + n, so each row's argmax names its step.
    let calls = Arc::new(AtomicUsize::new(0));
    let seen = calls.clone();
    mock.set_compute_hook(Arc::new(move |_, _, mem| {
        let n = seen.fetch_add(1, Ordering::Relaxed);
        let mut logits = [0; 128];
        logits[40 + n % 64] = 100;
        mem.write(base + 0x4000, &logits);
    }));
    let mut rows = Vec::new();
    let steps = llm
        .score_ids(&[97, 98, 99], |i, logits| {
            assert_eq!(logits.len(), 128);
            let argmax = (0..logits.len())
                .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
                .unwrap();
            rows.push((i, argmax));
            Ok(())
        })
        .unwrap();
    assert_eq!(rows, [(0, 40), (1, 41), (2, 42)]);
    assert_eq!(
        steps
            .iter()
            .map(|s| (s.phase.as_str(), s.seq_len, s.cache_pos))
            .collect::<Vec<_>>(),
        [("score", 1, 0), ("score", 1, 1), ("score", 1, 2)]
    );
    assert_eq!(llm.kv_cache().seen_tokens, 3);
    // A second call starts from an empty cache again.
    let again = llm.score_ids(&[97], |_, _| Ok(())).unwrap();
    assert_eq!(again[0].cache_pos, 0);
    assert!(llm.score_ids(&[], |_, _| Ok(())).is_err());
    assert!(llm.score_ids(&[128], |_, _| Ok(())).is_err());
}

#[test]
fn cli_eval_logits_out_writes_t_rows_once() {
    let dir = Fixture::new();
    let ids = dir.0.join("ids.txt");
    fs::write(&ids, "65 66 67").unwrap();
    let out = dir.0.join("logits.f32");
    let run = || {
        let cli = Cli::try_parse_from([
            "aries-rt",
            "llm",
            "--mock",
            "--model",
            dir.0.to_str().unwrap(),
            "--prompt-ids",
            ids.to_str().unwrap(),
            "--eval-logits-out",
            out.to_str().unwrap(),
        ])
        .unwrap();
        let Command::Llm(args) = cli.cmd else {
            unreachable!()
        };
        args.execute()
    };
    let report = serde_json::to_value(run().unwrap()).unwrap();
    assert_eq!(report["prompt_tokens"], serde_json::json!([65, 66, 67]));
    assert_eq!(report["generated_tokens"], serde_json::json!([]));
    assert_eq!(report["steps"].as_array().unwrap().len(), 3);
    let bytes = fs::read(&out).unwrap();
    assert_eq!(bytes.len(), 3 * 128 * 4);
    // The mock echoes the last prompt id (67) on every step.
    for row in bytes.chunks(128 * 4) {
        let v: Vec<f32> = row
            .chunks(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let argmax = (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap();
        assert_eq!(argmax, 67);
    }
    assert!(
        run().is_err(),
        "an existing logits file is never overwritten"
    );
    assert!(Cli::try_parse_from(["aries-rt", "llm", "--mock", "--eval-logits-out", "x"]).is_err());
}
