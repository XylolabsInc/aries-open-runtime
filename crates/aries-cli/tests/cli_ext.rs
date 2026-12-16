// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end CLI tests for `aries-rt ext-inspect`, `bundle-inspect`, and `bundle-run`.

use std::process::Command;

use aries_ext::{
    ArchFamily, BundleEntryMeta, CompressionKind, EntryKind, FLAG_HAS_STREAM_CHUNKS,
    FLAG_HAS_XYLO_EXT, MXQP_HEADER_SIZE, MXQP_MAGIC, MXQP_VERSION, MxqPackManifest, PAYLOAD_ALIGN,
    StreamChunkDesc, StreamChunkTable, TOC_ENTRY_SIZE, XyloArch, XyloDynParams, XyloExt,
    crc32_hash, hex_encode, sha256_bytes,
};
use aries_ioctl::ARIES_DRAM_BASE_ADDR;
use aries_mxq::{MXQ_MAGIC, MXQ_SENTINEL, mxq_byte_sum};

fn aries_rt_bin() -> &'static str {
    env!("CARGO_BIN_EXE_aries-rt")
}

fn build_min_mxq_with_ext() -> Vec<u8> {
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
    mp.push(0x82); // fixmap(2)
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
    for d in [1u32, 1, 8, 1, 1, 8, 1, 1, 8] {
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
    for d in [1u32, 1, 8, 1, 1, 8, 1, 1, 8] {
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

fn build_min_mxqpack(mxq: &[u8]) -> Vec<u8> {
    let align = |v: u64, a: u64| (v + (a - 1)) & !(a - 1);
    let sha = sha256_bytes(mxq);
    let crc = crc32_hash(mxq);
    let mut manifest = MxqPackManifest {
        format_version: MXQP_VERSION,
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
        required_features: Vec::new(),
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
    hdr[4..6].copy_from_slice(&MXQP_VERSION.to_le_bytes());
    let flags = FLAG_HAS_STREAM_CHUNKS | FLAG_HAS_XYLO_EXT;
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
    let mxq_bytes = build_min_mxq_with_ext();
    std::fs::write(&mxq_path, &mxq_bytes).expect("write mxq");
    std::fs::write(&pack_path, build_min_mxqpack(&mxq_bytes)).expect("write pack");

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
