// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end CLI tests for the `aries-rt` extension commands.

use std::process::Command;

use aries_ext::npu_offload::NPU_OFFLOAD_ENV;
use aries_ext::{
    ArchFamily, BundleEntryMeta, CompressionKind, EntryKind, FEATURE_A16_S8S8_V1,
    FEATURE_BATCHED_GEMM_V1, FLAG_HAS_A16_ACTIVATIONS, FLAG_HAS_BATCHED_PREFILL,
    FLAG_HAS_STREAM_CHUNKS, FLAG_HAS_XYLO_EXT, MXQP_HEADER_SIZE, MXQP_MAGIC, MXQP_VERSION,
    MXQP_VERSION_EXTENDED, MxqPackArchive, MxqPackManifest, NPU_OFFLOAD_FEATURE, PAYLOAD_ALIGN,
    StreamChunkDesc, StreamChunkTable, TOC_ENTRY_SIZE, XyloArch, XyloDynParams, XyloExt,
    crc32_hash, hex_encode, sha256_bytes,
};
use aries_ioctl::ARIES_DRAM_BASE_ADDR;
use aries_mxq::{MXQ_MAGIC, MXQ_SENTINEL, mxq_byte_sum};

fn aries_rt_bin() -> &'static str {
    env!("CARGO_BIN_EXE_aries-rt")
}

fn build_min_mxq_with_ext(a16: bool) -> Vec<u8> {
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

    // MsgPack: {"info": {}, "xylo_ext": {"schema_version": 1, "xylo_arch": {"family": "Yolo"}}}
    let mut mp = Vec::new();
    mp.push(if a16 { 0x83 } else { 0x82 });
    mp.push(0xa4);
    mp.extend_from_slice(b"info");
    mp.push(0x80); // {}
    mp.push(0xa8);
    mp.extend_from_slice(b"xylo_ext");
    mp.push(0x82); // fixmap(2)
    mp.push(0xae);
    mp.extend_from_slice(b"schema_version");
    mp.push(0x01);
    mp.push(0xa9);
    mp.extend_from_slice(b"xylo_arch");
    mp.push(0x81); // fixmap(1)
    mp.push(0xa6);
    mp.extend_from_slice(b"family");
    mp.push(0xa4);
    mp.extend_from_slice(b"Yolo");
    if a16 {
        mp.extend_from_slice(b"\xa8mxcc_sim\x82\xabin_act_bits\x10\xacout_act_bits\x10");
    }
    let padded_channels = if a16 { 128 } else { 8 };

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
    out.extend_from_slice(&0x04u32.to_le_bytes()); // Global8
    out.extend_from_slice(&MXQ_SENTINEL);
    out.extend_from_slice(&MXQ_SENTINEL);

    // @IPT 1x1x8
    out.extend_from_slice(b"@IPT");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(b"in");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(-2i16).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0x04u32.to_le_bytes());
    out.extend_from_slice(&0x3fu32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&ARIES_DRAM_BASE_ADDR.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&7u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    for d in [1u32, 1, 8, 1, 1, 8, 1, 1, padded_channels] {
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

    // @OPT 1x1x8
    out.extend_from_slice(b"@OPT");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(b"out");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(-2i16).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0x04u32.to_le_bytes());
    out.extend_from_slice(&0x3fu32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(ARIES_DRAM_BASE_ADDR + 0x1000).to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&7u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    for d in [1u32, 1, 8, 1, 1, 8, 1, 1, padded_channels] {
        out.extend_from_slice(&d.to_le_bytes());
    }
    for d in [-1i32, -1, -1] {
        out.extend_from_slice(&d.to_le_bytes());
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    let osc = 0.25f32.to_le_bytes();
    out.extend_from_slice(&osc);
    out.extend_from_slice(&mxq_byte_sum(&osc).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&MXQ_SENTINEL);
    out.extend_from_slice(&MXQ_SENTINEL);

    out.extend_from_slice(b"@SQL");
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&MXQ_SENTINEL);

    out.extend_from_slice(b"@BIN");
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&MXQ_SENTINEL);
    out.extend_from_slice(b"@RMI");
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&MXQ_SENTINEL);
    out.extend_from_slice(b"@CAD");
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&MXQ_SENTINEL);
    out.extend_from_slice(b"@RLC");
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&MXQ_SENTINEL);
    out.extend_from_slice(&MXQ_SENTINEL);

    let csum = mxq_byte_sum(&out[..0x14]).wrapping_add(mxq_byte_sum(&out[0x18..]));
    out[0x14..0x18].copy_from_slice(&csum.to_le_bytes());
    out
}

fn build_min_mxqpack(mxq: &[u8], declare_a16: bool) -> Vec<u8> {
    if declare_a16 {
        build_min_mxqpack_with(mxq, FLAG_HAS_A16_ACTIVATIONS, &[FEATURE_A16_S8S8_V1])
    } else {
        build_min_mxqpack_with(mxq, 0, &[])
    }
}

/// [`build_min_mxqpack`] with extra header flags and `required_features` (MXQP v2 when any).
fn build_min_mxqpack_with(mxq: &[u8], extra_flags: u16, features: &[&str]) -> Vec<u8> {
    let align = |v: u64, a: u64| (v + (a - 1)) & !(a - 1);
    let sha = sha256_bytes(mxq);
    let crc = crc32_hash(mxq);
    let flags = FLAG_HAS_STREAM_CHUNKS | FLAG_HAS_XYLO_EXT | extra_flags;
    let version = if features.is_empty() {
        MXQP_VERSION
    } else {
        MXQP_VERSION_EXTENDED
    };
    let required_features = features.iter().map(|f| f.to_string()).collect();
    let mut manifest = MxqPackManifest {
        format_version: version,
        bundle_name: "cli-test".into(),
        default_chunk_bytes: 64 * 1024 * 1024,
        xylo_ext: XyloExt {
            xylo_dyn_params: Some(XyloDynParams::aries_mla100_default()),
            xylo_arch: Some(XyloArch::new(ArchFamily::Yolo)),
            ..XyloExt::default()
        },
        entries: vec![BundleEntryMeta {
            toc_index: 0,
            name: "yolo.mxq".into(),
            kind: EntryKind::MxqSubgraph,
            dtype: None,
            shape: Vec::new(),
            compression: CompressionKind::None,
            raw_len: mxq.len() as u64,
            stored_len: mxq.len() as u64,
            crc32: crc,
            sha256: hex_encode(&sha),
            chunk_range: Some([0, 1]),
            npu_ddr_addr: None,
        }],
        stream_chunks: StreamChunkTable {
            max_chunk_bytes: 64 * 1024 * 1024,
            chunks: vec![StreamChunkDesc {
                chunk_index: 0,
                toc_index: 0,
                entry_name: "yolo.mxq".into(),
                logical_offset: 0,
                file_offset: 0,
                comp_len: mxq.len() as u64,
                raw_len: mxq.len() as u64,
                compression: CompressionKind::None,
                crc32: crc,
                sha256: hex_encode(&sha),
            }],
        },
        expert_table: None,
        required_features,
    };

    let toc_bytes = TOC_ENTRY_SIZE as u64;
    let mut payload_off = align(64 + 512 + toc_bytes, PAYLOAD_ALIGN);
    let (mb, toc_off) = loop {
        manifest.stream_chunks.chunks[0].file_offset = payload_off;
        let mb = serde_json::to_vec(&manifest).unwrap();
        let to = align(64 + mb.len() as u64, 8);
        let po = align(to + toc_bytes, PAYLOAD_ALIGN);
        if po == payload_off {
            break (mb, to);
        }
        payload_off = po;
    };

    let total_size = payload_off + mxq.len() as u64;
    let mut hdr = [0u8; MXQP_HEADER_SIZE];
    hdr[0..4].copy_from_slice(&MXQP_MAGIC);
    hdr[4..6].copy_from_slice(&version.to_le_bytes());
    hdr[6..8].copy_from_slice(&flags.to_le_bytes());
    hdr[0x08..0x10].copy_from_slice(&64u64.to_le_bytes());
    hdr[0x10..0x18].copy_from_slice(&(mb.len() as u64).to_le_bytes());
    hdr[0x18..0x1C].copy_from_slice(&crc32_hash(&mb).to_le_bytes());
    hdr[0x1C..0x20].copy_from_slice(&1u32.to_le_bytes());
    hdr[0x20..0x28].copy_from_slice(&toc_off.to_le_bytes());
    hdr[0x28..0x30].copy_from_slice(&payload_off.to_le_bytes());
    hdr[0x30..0x38].copy_from_slice(&total_size.to_le_bytes());
    let hcrc = crc32_hash(&hdr[0..0x3C]);
    hdr[0x3C..0x40].copy_from_slice(&hcrc.to_le_bytes());

    let mut toc = [0u8; TOC_ENTRY_SIZE];
    toc[0x00..0x04].copy_from_slice(&0u32.to_le_bytes());
    toc[0x04..0x06].copy_from_slice(&0u16.to_le_bytes());
    toc[0x06..0x08].copy_from_slice(&0u16.to_le_bytes());
    toc[0x08..0x10].copy_from_slice(&payload_off.to_le_bytes());
    toc[0x10..0x18].copy_from_slice(&(mxq.len() as u64).to_le_bytes());
    toc[0x18..0x20].copy_from_slice(&(mxq.len() as u64).to_le_bytes());
    toc[0x20..0x24].copy_from_slice(&crc.to_le_bytes());
    toc[0x24..0x28].copy_from_slice(&crc.to_le_bytes());
    toc[0x28..0x48].copy_from_slice(&sha);

    let mut out = Vec::with_capacity(total_size as usize);
    out.extend_from_slice(&hdr);
    out.extend_from_slice(&mb);
    out.resize(toc_off as usize, 0);
    out.extend_from_slice(&toc);
    out.resize(payload_off as usize, 0);
    out.extend_from_slice(mxq);
    out
}

#[test]
fn cli_ext_inspect_bundle_inspect_and_bundle_run_mock() {
    let base = std::env::temp_dir().join(format!("aries_cli_ext_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).expect("mkdir");

    let mxq_path = base.join("yolo_ext.mxq");
    let pack_path = base.join("yolo.mxqpack");
    let mxq_bytes = build_min_mxq_with_ext(false);
    std::fs::write(&mxq_path, &mxq_bytes).expect("write mxq");
    std::fs::write(&pack_path, build_min_mxqpack(&mxq_bytes, false)).expect("write pack");

    // Standard `aries-rt inspect --verify-checksums` still works unchanged on enriched .mxq!
    let st = Command::new(aries_rt_bin())
        .args(["inspect"])
        .arg(&mxq_path)
        .args(["--verify-checksums"])
        .status()
        .expect("inspect");
    assert!(st.success(), "standard inspect failed");

    // `aries-rt ext-inspect` displays Yolo architecture from @MMA xylo_ext
    let out = Command::new(aries_rt_bin())
        .args(["ext-inspect"])
        .arg(&mxq_path)
        .output()
        .expect("ext-inspect");
    assert!(out.status.success(), "ext-inspect failed");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("Yolo"), "stdout: {stdout}");

    // `aries-rt bundle-inspect --verify` passes CRC-32 + SHA-256 verification
    let out = Command::new(aries_rt_bin())
        .args(["bundle-inspect"])
        .arg(&pack_path)
        .args(["--verify"])
        .output()
        .expect("bundle-inspect");
    assert!(out.status.success(), "bundle-inspect --verify failed");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("Verify:        PASS"), "stdout: {stdout}");

    // `aries-rt bundle-run --mock --mode global8 --iters 5` runs cleanly on MockDevice
    let out = Command::new(aries_rt_bin())
        .args(["bundle-run"])
        .arg(&pack_path)
        .args(["--mock", "--mode", "global8", "--iters", "5"])
        .output()
        .expect("bundle-run");
    assert!(out.status.success(), "bundle-run failed");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("5 iters"), "stdout: {stdout}");
    assert!(stdout.contains("bar4_writes=8"), "stdout: {stdout}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn pack_llm_rejects_existing_trace_before_multimodal_setup() {
    let prompts = std::env::temp_dir().join(format!(
        "aries_cli_trace_prompts_{}.txt",
        std::process::id()
    ));
    let input = "Keep this prompt.\n";
    std::fs::write(&prompts, input).unwrap();
    let output = Command::new(aries_rt_bin())
        .arg("pack-llm")
        .arg(prompts.with_extension("mxqpack"))
        .args(["--mock", "--prompts-file"])
        .arg(&prompts)
        .arg("--dispatch-trace")
        .arg(&prompts)
        .arg("--vision-pack")
        .arg(prompts.with_extension("vision.mxqpack"))
        .arg("--image")
        .arg(prompts.with_extension("ppm"))
        .output()
        .unwrap();
    let after = std::fs::read_to_string(&prompts).unwrap();
    std::fs::remove_file(&prompts).unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "{stderr}");
    assert!(
        stderr.contains("cannot create new dispatch trace"),
        "{stderr}"
    );
    assert!(stderr.contains(&prompts.display().to_string()), "{stderr}");
    assert_eq!(after, input);
}

fn pack_llm_offload(pack: &std::path::Path, flag: bool, env: Option<&str>) -> (bool, String) {
    let mut cmd = Command::new(aries_rt_bin());
    cmd.arg("pack-llm")
        .arg(pack)
        .args(["--device", "/nonexistent/aries-npu-offload-test"]);
    if flag {
        cmd.arg("--npu-offload");
    }
    match env {
        Some(v) => cmd.env(NPU_OFFLOAD_ENV, v),
        None => cmd.env_remove(NPU_OFFLOAD_ENV),
    };
    let out = cmd.output().expect("pack-llm");
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn pack_llm_npu_offload_refuses_before_device_open() {
    let base = std::env::temp_dir().join(format!("aries_cli_npu_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let mxq = build_min_mxq_with_ext(false);
    let hybrid = base.join("hybrid.mxqpack");
    std::fs::write(&hybrid, build_min_mxqpack(&mxq, false)).unwrap();
    let offload = base.join("offload.mxqpack");
    std::fs::write(
        &offload,
        build_min_mxqpack_with(&mxq, 0, &[NPU_OFFLOAD_FEATURE]),
    )
    .unwrap();

    let flag = pack_llm_offload(&hybrid, true, None);
    let env = pack_llm_offload(&hybrid, false, Some("1"));
    let env_bad = pack_llm_offload(&hybrid, false, Some("0"));
    let flag_wins = pack_llm_offload(&hybrid, true, Some("0"));
    let off = pack_llm_offload(&hybrid, false, None);
    let offload_flag = pack_llm_offload(&offload, true, None);
    let offload_hybrid = pack_llm_offload(&offload, false, None);
    let _ = std::fs::remove_dir_all(&base);

    for (ok, stderr) in [&flag, &env, &flag_wins] {
        assert!(!ok, "{stderr}");
        assert!(stderr.contains("no NPU offload streams"), "{stderr}");
        assert!(stderr.contains("(rule 5)"), "{stderr}");
        assert!(
            stderr.contains("kv_append, attention_qk, softmax, attention_pv"),
            "{stderr}"
        );
        assert!(!stderr.contains("rmsnorm"), "{stderr}");
        assert!(stderr.contains("without --npu-offload"), "{stderr}");
        assert!(!stderr.contains("failed to open"), "{stderr}");
    }
    assert!(!env_bad.0);
    assert!(
        env_bad.1.contains("ARIES_NPU_OFFLOAD must be unset or 1"),
        "{}",
        env_bad.1
    );
    // Without the flag or the variable the hybrid loader runs as before (and refuses this
    // non-LLM pack on its own terms).
    assert!(!off.0);
    assert!(
        off.1.contains("unsupported pack-llm ArchFamily"),
        "{}",
        off.1
    );
    assert!(!off.1.contains("rule 5"), "{}", off.1);
    assert!(!offload_flag.0);
    assert!(
        offload_flag.1.contains("no NPU offload executor"),
        "{}",
        offload_flag.1
    );
    assert!(!offload_hybrid.0);
    assert!(
        offload_hybrid
            .1
            .contains("unsupported MXQP required_feature 'npu_offload_v1'"),
        "{}",
        offload_hybrid.1
    );
}

#[test]
fn bundle_run_mock_rejects_valid_a16_v2_pack() {
    let path = std::env::temp_dir().join(format!("aries_cli_a16_{}.mxqpack", std::process::id()));
    let pack = build_min_mxqpack(&build_min_mxq_with_ext(true), true);
    let archive = MxqPackArchive::from_bytes(pack.clone()).unwrap();
    assert_eq!(archive.header().version, MXQP_VERSION_EXTENDED);
    archive.verify_all().expect("verify A16 v2 fixture");
    std::fs::write(&path, pack).unwrap();

    let result = Command::new(aries_rt_bin())
        .arg("bundle-run")
        .arg(&path)
        .arg("--mock")
        .output();
    std::fs::remove_file(&path).unwrap();

    let result = result.expect("bundle-run");
    assert!(!result.status.success());
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(stderr.contains(FEATURE_A16_S8S8_V1), "{stderr}");
    assert!(stderr.contains("aries-rt pack-llm"), "{stderr}");
}

#[test]
fn bundle_run_mock_rejects_batched_gemm_v1_v2_pack() {
    let path =
        std::env::temp_dir().join(format!("aries_cli_batched_{}.mxqpack", std::process::id()));
    let mxq_bytes = build_min_mxq_with_ext(false);
    let raw_crc = crc32_hash(&mxq_bytes);
    let raw_sha = sha256_bytes(&mxq_bytes);
    let manifest = MxqPackManifest {
        format_version: MXQP_VERSION_EXTENDED,
        bundle_name: "batched-bundle-run-test".into(),
        default_chunk_bytes: 1024 * 1024,
        xylo_ext: XyloExt::default(),
        required_features: vec![FEATURE_BATCHED_GEMM_V1.into()],
        entries: vec![BundleEntryMeta {
            toc_index: 0,
            name: "model.mxq".into(),
            kind: EntryKind::MxqSubgraph,
            dtype: None,
            shape: vec![],
            compression: CompressionKind::None,
            raw_len: mxq_bytes.len() as u64,
            stored_len: mxq_bytes.len() as u64,
            crc32: raw_crc,
            sha256: hex_encode(&raw_sha),
            chunk_range: None,
            npu_ddr_addr: None,
        }],
        stream_chunks: StreamChunkTable {
            max_chunk_bytes: 1024 * 1024,
            chunks: vec![],
        },
        expert_table: None,
    };
    let manifest_bytes = serde_json::to_vec(&manifest).unwrap();
    let manifest_crc = crc32_hash(&manifest_bytes);
    let manifest_offset = MXQP_HEADER_SIZE as u64;
    let toc_offset = manifest_offset + manifest_bytes.len() as u64;
    let payload_offset =
        (toc_offset + TOC_ENTRY_SIZE as u64).div_ceil(PAYLOAD_ALIGN) * PAYLOAD_ALIGN;
    let total_size = payload_offset + mxq_bytes.len() as u64;
    let mut pack = vec![0u8; total_size as usize];
    pack[manifest_offset as usize..manifest_offset as usize + manifest_bytes.len()]
        .copy_from_slice(&manifest_bytes);
    let t = toc_offset as usize;
    pack[t..t + 4].copy_from_slice(&0u32.to_le_bytes());
    pack[t + 4..t + 6].copy_from_slice(&0u16.to_le_bytes());
    pack[t + 6..t + 8].copy_from_slice(&0u16.to_le_bytes());
    pack[t + 8..t + 16].copy_from_slice(&payload_offset.to_le_bytes());
    pack[t + 16..t + 24].copy_from_slice(&(mxq_bytes.len() as u64).to_le_bytes());
    pack[t + 24..t + 32].copy_from_slice(&(mxq_bytes.len() as u64).to_le_bytes());
    pack[t + 32..t + 36].copy_from_slice(&raw_crc.to_le_bytes());
    pack[t + 36..t + 40].copy_from_slice(&raw_crc.to_le_bytes());
    pack[t + 40..t + 72].copy_from_slice(&raw_sha);
    pack[payload_offset as usize..payload_offset as usize + mxq_bytes.len()]
        .copy_from_slice(&mxq_bytes);
    let flags = FLAG_HAS_XYLO_EXT | FLAG_HAS_BATCHED_PREFILL;
    let mut hdr = [0u8; MXQP_HEADER_SIZE];
    hdr[0..4].copy_from_slice(&MXQP_MAGIC);
    hdr[4..6].copy_from_slice(&MXQP_VERSION_EXTENDED.to_le_bytes());
    hdr[6..8].copy_from_slice(&flags.to_le_bytes());
    hdr[0x08..0x10].copy_from_slice(&manifest_offset.to_le_bytes());
    hdr[0x10..0x18].copy_from_slice(&(manifest_bytes.len() as u64).to_le_bytes());
    hdr[0x18..0x1C].copy_from_slice(&manifest_crc.to_le_bytes());
    hdr[0x1C..0x20].copy_from_slice(&1u32.to_le_bytes());
    hdr[0x20..0x28].copy_from_slice(&toc_offset.to_le_bytes());
    hdr[0x28..0x30].copy_from_slice(&payload_offset.to_le_bytes());
    hdr[0x30..0x38].copy_from_slice(&total_size.to_le_bytes());
    let hcrc = crc32_hash(&hdr[0..0x3C]);
    hdr[0x3C..0x40].copy_from_slice(&hcrc.to_le_bytes());
    pack[0..MXQP_HEADER_SIZE].copy_from_slice(&hdr);

    std::fs::write(&path, pack).unwrap();
    let result = Command::new(aries_rt_bin())
        .arg("bundle-run")
        .arg(&path)
        .arg("--mock")
        .output();
    std::fs::remove_file(&path).unwrap();

    let result = result.expect("bundle-run");
    assert!(!result.status.success());
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(stderr.contains(FEATURE_BATCHED_GEMM_V1), "{stderr}");
    assert!(stderr.contains("aries-rt pack-llm"), "{stderr}");
}
