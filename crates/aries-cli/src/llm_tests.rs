// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use aries_ioctl::AriesDevice;
use std::fs;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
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
