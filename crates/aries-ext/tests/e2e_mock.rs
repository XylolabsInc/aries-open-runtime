// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end integration tests: `@MMA xylo_ext` extraction on MXQv8, zero-copy `mmap`
//! `.mxqpack` reading/verification, chunk streaming, and `HybridGraphExecutor` on `MockDevice`.

use std::collections::BTreeMap;
use std::sync::Arc;

use aries_ext::{
    ARIES_C0_DYN_PARAM_BASE, ARIES_C1_DYN_PARAM_BASE, ArchFamily, AriesSubgraphRunner,
    BundleEntryMeta, CompressionKind, DynParamValues, DynParamWriter, EntryKind,
    FLAG_COMPRESSED_CHUNKS, FLAG_HAS_STREAM_CHUNKS, FLAG_HAS_XYLO_EXT, HostOpKind,
    HybridGraphExecutor, HybridNode, HybridNodeKind, MXQP_HEADER_SIZE, MXQP_MAGIC, MXQP_VERSION,
    MxqPackArchive, MxqPackManifest, PAYLOAD_ALIGN, StreamChunkDesc, StreamChunkTable,
    StreamingChunkUploader, TOC_ENTRY_SIZE, XyloArch, XyloDynParams, XyloExt, XyloHybridGraph,
    extract_xylo_ext_from_archive, hex_encode, sha256_bytes,
};
use aries_ioctl::{ARIES_DRAM_BASE_ADDR, AriesDevice, MockDevice};
use aries_mxq::{CoreMode, MXQ_MAGIC, MXQ_SENTINEL, MxqArchive, mxq_byte_sum};
use aries_rt::AriesRuntime;

/// Minimal MsgPack encoder matching `mxcc-container::msgpack` for JSON objects.
fn encode_msgpack(val: &serde_json::Value, out: &mut Vec<u8>) {
    match val {
        serde_json::Value::Null => out.push(0xc0),
        serde_json::Value::Bool(false) => out.push(0xc2),
        serde_json::Value::Bool(true) => out.push(0xc3),
        serde_json::Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                if u <= 0x7f {
                    out.push(u as u8);
                } else if u <= u8::MAX as u64 {
                    out.push(0xcc);
                    out.push(u as u8);
                } else if u <= u16::MAX as u64 {
                    out.push(0xcd);
                    out.extend_from_slice(&(u as u16).to_be_bytes());
                } else if u <= u32::MAX as u64 {
                    out.push(0xce);
                    out.extend_from_slice(&(u as u32).to_be_bytes());
                } else {
                    out.push(0xcf);
                    out.extend_from_slice(&u.to_be_bytes());
                }
            } else if let Some(i) = n.as_i64() {
                if (-32..0).contains(&i) {
                    out.push(i as i8 as u8);
                } else if i >= i32::MIN as i64 && i <= i32::MAX as i64 {
                    out.push(0xd2);
                    out.extend_from_slice(&(i as i32).to_be_bytes());
                } else {
                    out.push(0xd3);
                    out.extend_from_slice(&i.to_be_bytes());
                }
            } else if let Some(f) = n.as_f64() {
                out.push(0xcb);
                out.extend_from_slice(&f.to_bits().to_be_bytes());
            }
        }
        serde_json::Value::String(s) => {
            let b = s.as_bytes();
            if b.len() <= 31 {
                out.push(0xa0 | b.len() as u8);
            } else if b.len() <= u8::MAX as usize {
                out.push(0xd9);
                out.push(b.len() as u8);
            } else {
                out.push(0xda);
                out.extend_from_slice(&(b.len() as u16).to_be_bytes());
            }
            out.extend_from_slice(b);
        }
        serde_json::Value::Array(arr) => {
            if arr.len() <= 15 {
                out.push(0x90 | arr.len() as u8);
            } else {
                out.push(0xdc);
                out.extend_from_slice(&(arr.len() as u16).to_be_bytes());
            }
            for item in arr {
                encode_msgpack(item, out);
            }
        }
        serde_json::Value::Object(map) => {
            if map.len() <= 15 {
                out.push(0x80 | map.len() as u8);
            } else {
                out.push(0xde);
                out.extend_from_slice(&(map.len() as u16).to_be_bytes());
            }
            for (k, v) in map {
                encode_msgpack(&serde_json::Value::String(k.clone()), out);
                encode_msgpack(v, out);
            }
        }
    }
}

/// Build a valid MXQv8 container carrying `@MMA["xylo_ext"]` and Global8 support.
fn build_v8_mxq_with_xylo_ext(ext: &XyloExt) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&MXQ_MAGIC);
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&8u16.to_le_bytes()); // MXQv8
    out.extend_from_slice(&3u32.to_le_bytes()); // aries-rb
    out.extend_from_slice(&0u16.to_le_bytes());
    out.push(5);
    out.push(1);
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // whole-file checksum patched at end
    out.extend_from_slice(&0u32.to_le_bytes()); // 0 components

    let mma_json = serde_json::json!({
        "info": {
            "source": "onnx",
            "opset": 17,
            "layerOrder": ["sg1"],
            "modelInputList": ["hidden"],
            "modelOutputList": ["logits"]
        },
        "xylo_ext": ext,
    });
    let mut mp = Vec::new();
    encode_msgpack(&mma_json, &mut mp);

    out.extend_from_slice(b"@MMA");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&0x1fe0u32.to_le_bytes());
    out.extend_from_slice(&(mp.len() as u32).to_le_bytes());
    out.extend_from_slice(&mp);
    out.extend_from_slice(&mxq_byte_sum(&mp).to_le_bytes());
    out.extend_from_slice(&MXQ_SENTINEL);
    out.extend_from_slice(&MXQ_SENTINEL);

    out.extend_from_slice(b"@GCX");
    out.extend_from_slice(&[0u8; 20]);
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

    // @IPT: [1, 1, 8]
    out.extend_from_slice(b"@IPT");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&6u32.to_le_bytes());
    out.extend_from_slice(b"hidden");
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

    // @OPT: [1, 1, 8] at DDR + 0x1000
    out.extend_from_slice(b"@OPT");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&6u32.to_le_bytes());
    out.extend_from_slice(b"logits");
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
    out.extend_from_slice(&1u32.to_le_bytes());
    let w = vec![0x5Au8; 128];
    out.extend_from_slice(&0xFF4Cu32.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(-2i16).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0x04u32.to_le_bytes());
    out.extend_from_slice(&0x3fu32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(ARIES_DRAM_BASE_ADDR + 0x2000).to_le_bytes());
    out.extend_from_slice(&(w.len() as u64).to_le_bytes());
    out.extend_from_slice(&w);
    out.extend_from_slice(&mxq_byte_sum(&w).to_le_bytes());
    out.extend_from_slice(&MXQ_SENTINEL);
    out.extend_from_slice(&MXQ_SENTINEL);

    out.extend_from_slice(b"@RMI");
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&MXQ_SENTINEL);
    out.extend_from_slice(b"@CAD");
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&MXQ_SENTINEL);
    out.extend_from_slice(b"@INB");
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&MXQ_SENTINEL);
    out.extend_from_slice(b"@IVG");
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&MXQ_SENTINEL);
    out.extend_from_slice(&MXQ_SENTINEL);

    let whole_csum = mxq_byte_sum(&out[..0x14]).wrapping_add(mxq_byte_sum(&out[0x18..]));
    out[0x14..0x18].copy_from_slice(&whole_csum.to_le_bytes());
    out
}

fn pack_single_mxq_bundle(mxq_bytes: &[u8], ext: XyloExt) -> Vec<u8> {
    let align = |v: u64, a: u64| (v + (a - 1)) & !(a - 1);
    let comp = lz4_flex::block::compress(mxq_bytes);
    let raw_sha = sha256_bytes(mxq_bytes);
    let raw_crc = crc32fast::hash(mxq_bytes);
    let st_crc = crc32fast::hash(&comp);

    let mut manifest = MxqPackManifest {
        format_version: MXQP_VERSION,
        bundle_name: "e2e-mock-bundle".into(),
        default_chunk_bytes: 64 * 1024 * 1024,
        xylo_ext: ext,
        entries: vec![BundleEntryMeta {
            toc_index: 0,
            name: "decoder.mxq".into(),
            kind: EntryKind::MxqSubgraph,
            dtype: None,
            shape: Vec::new(),
            compression: CompressionKind::Lz4,
            raw_len: mxq_bytes.len() as u64,
            stored_len: comp.len() as u64,
            crc32: raw_crc,
            sha256: hex_encode(&raw_sha),
            chunk_range: Some([0, 1]),
            npu_ddr_addr: None,
        }],
        stream_chunks: StreamChunkTable {
            max_chunk_bytes: 64 * 1024 * 1024,
            chunks: vec![StreamChunkDesc {
                chunk_index: 0,
                toc_index: 0,
                entry_name: "decoder.mxq".into(),
                logical_offset: 0,
                file_offset: 0,
                comp_len: comp.len() as u64,
                raw_len: mxq_bytes.len() as u64,
                compression: CompressionKind::Lz4,
                crc32: raw_crc,
                sha256: hex_encode(&raw_sha),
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

    let total_size = payload_off + comp.len() as u64;
    let mut hdr = [0u8; MXQP_HEADER_SIZE];
    hdr[0..4].copy_from_slice(&MXQP_MAGIC);
    hdr[4..6].copy_from_slice(&MXQP_VERSION.to_le_bytes());
    let flags = FLAG_HAS_STREAM_CHUNKS | FLAG_HAS_XYLO_EXT | FLAG_COMPRESSED_CHUNKS;
    hdr[6..8].copy_from_slice(&flags.to_le_bytes());
    hdr[0x08..0x10].copy_from_slice(&64u64.to_le_bytes());
    hdr[0x10..0x18].copy_from_slice(&(mb.len() as u64).to_le_bytes());
    hdr[0x18..0x1C].copy_from_slice(&crc32fast::hash(&mb).to_le_bytes());
    hdr[0x1C..0x20].copy_from_slice(&1u32.to_le_bytes());
    hdr[0x20..0x28].copy_from_slice(&toc_off.to_le_bytes());
    hdr[0x28..0x30].copy_from_slice(&payload_off.to_le_bytes());
    hdr[0x30..0x38].copy_from_slice(&total_size.to_le_bytes());
    let hcrc = crc32fast::hash(&hdr[0..0x3C]);
    hdr[0x3C..0x40].copy_from_slice(&hcrc.to_le_bytes());

    let mut toc = [0u8; TOC_ENTRY_SIZE];
    toc[0x00..0x04].copy_from_slice(&0u32.to_le_bytes());
    toc[0x04..0x06].copy_from_slice(&0u16.to_le_bytes()); // MxqSubgraph
    toc[0x06..0x08].copy_from_slice(&1u16.to_le_bytes()); // Lz4
    toc[0x08..0x10].copy_from_slice(&payload_off.to_le_bytes());
    toc[0x10..0x18].copy_from_slice(&(comp.len() as u64).to_le_bytes());
    toc[0x18..0x20].copy_from_slice(&(mxq_bytes.len() as u64).to_le_bytes());
    toc[0x20..0x24].copy_from_slice(&st_crc.to_le_bytes());
    toc[0x24..0x28].copy_from_slice(&raw_crc.to_le_bytes());
    toc[0x28..0x48].copy_from_slice(&raw_sha);

    let mut out = Vec::with_capacity(total_size as usize);
    out.extend_from_slice(&hdr);
    out.extend_from_slice(&mb);
    out.resize(toc_off as usize, 0);
    out.extend_from_slice(&toc);
    out.resize(payload_off as usize, 0);
    out.extend_from_slice(&comp);
    out
}

#[test]
fn end_to_end_mma_xylo_ext_and_mxqpack_hybrid_execution_on_mock_device() {
    let base = std::env::temp_dir().join(format!("aries_ext_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).expect("mkdir");

    let mut arch = XyloArch::new(ArchFamily::Qwen3);
    arch.hidden_size = Some(8);
    arch.vocab_size = Some(8);

    let hybrid = XyloHybridGraph {
        inputs: vec!["x".into()],
        outputs: vec!["probs".into()],
        nodes: vec![
            HybridNode {
                id: "pre_norm".into(),
                node: HybridNodeKind::HostOp {
                    op: HostOpKind::RmsNorm,
                    attrs: BTreeMap::new(),
                },
                inputs: vec!["x".into()],
                outputs: vec!["x_norm".into()],
            },
            HybridNode {
                id: "npu_decoder".into(),
                node: HybridNodeKind::NpuSubgraph {
                    component: "decoder.mxq".into(),
                    entry_point: Some("decode".into()),
                    core_mode: Some("global8".into()),
                },
                inputs: vec!["x_norm".into()],
                outputs: vec!["logits".into()],
            },
            HybridNode {
                id: "post_softmax".into(),
                node: HybridNodeKind::HostOp {
                    op: HostOpKind::Softmax,
                    attrs: BTreeMap::new(),
                },
                inputs: vec!["logits".into()],
                outputs: vec!["probs".into()],
            },
        ],
    };

    let ext = XyloExt {
        xylo_dyn_params: Some(XyloDynParams::aries_mla100_default()),
        xylo_arch: Some(arch),
        xylo_hybrid: Some(hybrid.clone()),
        ..XyloExt::default()
    };

    // 1. Parse enriched MXQv8 with standard aries-mxq + extract xylo_ext
    let mxq_bytes = build_v8_mxq_with_xylo_ext(&ext);
    let archive = MxqArchive::parse(&mxq_bytes).expect("aries-mxq parse");
    archive.verify_checksums().expect("aries-mxq checksums");
    let extracted = extract_xylo_ext_from_archive(&archive)
        .expect("extract")
        .expect("xylo_ext present");
    assert_eq!(extracted, ext);

    // 2. Write .mxqpack to disk, open zero-copy via mmap, verify CRC-32 + SHA-256
    let pack_path = base.join("qwen3_e2e.mxqpack");
    std::fs::write(&pack_path, pack_single_mxq_bundle(&mxq_bytes, ext.clone())).expect("write");
    let pack = MxqPackArchive::open(&pack_path).expect("mmap open");
    let rep = pack.verify_all().expect("verify all");
    assert_eq!(rep.entries_verified, 1);

    // 3. Stream subgraph bytes into MockDevice DDR via StreamingChunkUploader
    let mock = Arc::new(MockDevice::new());
    mock.set_compute_hook(Arc::new(|_sel, _cq, mem| {
        let mut logits = [0i8; 8];
        logits[5] = 80;
        logits[2] = 20;
        let bytes: [u8; 8] = logits.map(|v| v as u8);
        mem.write(ARIES_DRAM_BASE_ADDR + 0x1000, &bytes);
    }));
    let uploader = StreamingChunkUploader::for_device(mock.as_ref()).expect("uploader");
    let staging = mock.alloc_ddr(mxq_bytes.len() as u64, 12, None).unwrap();
    let up_stats = uploader
        .upload_entry_pipelined(&pack, "decoder.mxq", mock.as_ref(), staging)
        .expect("pipelined upload");
    assert_eq!(up_stats.raw_bytes_uploaded, mxq_bytes.len() as u64);
    mock.free_ddr(staging).unwrap();

    // 4. Write declarative BAR4 dynamic slots via DynParamWriter
    let dp_writer = DynParamWriter::new(pack.xylo_ext().xylo_dyn_params.clone().unwrap());
    let writes = dp_writer
        .write_to_device(mock.as_ref(), &DynParamValues::new(0, 0, 1, 16))
        .expect("write bar4");
    assert_eq!(writes.len(), 8);
    assert_eq!(writes[0].0, ARIES_C0_DYN_PARAM_BASE);
    assert_eq!(writes[4].0, ARIES_C1_DYN_PARAM_BASE);

    // 5. Execute full CPU/NPU hybrid DAG on MockDevice via AriesSubgraphRunner!
    let extracted_mxq = pack.read_entry("decoder.mxq").expect("read decoder");
    let tmp_mxq = base.join("decoder.mxq");
    std::fs::write(&tmp_mxq, &extracted_mxq).expect("write decoder");
    let rt = AriesRuntime::from_device(mock.clone());
    let loaded = rt
        .load_mxq(&tmp_mxq, Some(CoreMode::Global8))
        .expect("load mxq");

    let mut runner = AriesSubgraphRunner::new();
    runner.register("decoder.mxq", loaded);
    let exec = HybridGraphExecutor::new(hybrid);
    let outs = exec
        .execute(
            &runner,
            BTreeMap::from([("x".into(), vec![0.5, -0.25, 1.0, 0.0, 0.2, 0.3, -0.1, 0.4])]),
        )
        .expect("hybrid execute");
    let probs = &outs["probs"];
    assert_eq!(probs.len(), 8);
    assert!((probs.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    assert!(probs[5] > probs[2] && probs[5] > 0.9);

    let _ = std::fs::remove_dir_all(&base);
}
