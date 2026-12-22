// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Synthetic golden-tensor & MockDevice end-to-end integration tests for generalized
//! `.mxqpack` multimodal sidecars (`--vision-pack` and `--audio-pack`) beyond Gemma 4:
//! - Qwen3-VL-2B-Instruct (3-input/4-output 2D-RoPE patch ViT + BF16 pos_embed + merger +
//!   3 DeepStack streams + interleaved 3D M-RoPE `[24, 20, 20]` token placement)
//! - Qwen2.5-VL (2-input window-partitioned 2D-RoPE ViT + reverse_index merger un-shuffling +
//!   contiguous 3D M-RoPE `[16, 24, 24]` token placement)
//! - Qwen3-ASR (128-bin Whisper log-mel + chunked audio encoder + tail-token trimming +
//!   `<|audio_pad|>` splicing)

use std::collections::BTreeMap;
use std::sync::Arc;

use aries_ext::{
    ArchFamily, AudioMelHint, AudioPackEncoder, BundleEntryMeta, CompressionKind, EntryKind,
    ExtRuntimeError, FLAG_HAS_XYLO_EXT, HostTensorDtype, MXQP_HEADER_SIZE, MXQP_MAGIC,
    MXQP_VERSION, MultimodalPackFamily, MultimodalSpecialTokens, MxqPackManifest, PAYLOAD_ALIGN,
    StreamChunkTable, TOC_ENTRY_SIZE, VisionPackEncoder, XyloArch, XyloExt, XyloIoHints,
    crc32_hash, detect_multimodal_pack_family, hex_encode, sha256_bytes, splice_multimodal_prompt,
};
use aries_ioctl::{ARIES_DRAM_BASE_ADDR, MockDevice};
use aries_mxq::{CoreMode, MXQ_MAGIC, MXQ_SENTINEL, mxq_byte_sum};
use aries_rt::AriesRuntime;
use aries_rt::asr::{AudioWaveform, qwen3_asr_tail_tokens};
use aries_rt::qwen25_vl::Qwen25VlWindowPlan;
use aries_rt::vlm::RgbImage;

struct TensorSpec<'a> {
    name: &'a str,
    addr: u64,
    shape: [u32; 3],
    dynamic: bool,
    scale: f32,
}

fn push_tensor_section(out: &mut Vec<u8>, tag: &[u8; 4], specs: &[TensorSpec<'_>], a16: bool) {
    out.extend_from_slice(tag);
    out.extend_from_slice(&(specs.len() as u32).to_le_bytes());
    for s in specs {
        out.extend_from_slice(&(s.name.len() as u32).to_le_bytes());
        out.extend_from_slice(s.name.as_bytes());
        out.extend_from_slice(&1u32.to_le_bytes()); // 1 mode entry: Global8
        out.extend_from_slice(&(-2i16).to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0x04u32.to_le_bytes());
        out.extend_from_slice(&0x3fu32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&s.addr.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        let flags: u32 = if s.dynamic { 0x80 } else { 0x00 };
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&7u16.to_le_bytes()); // INT8
        out.extend_from_slice(&1u16.to_le_bytes());
        let [h, w, c] = s.shape;
        let padded_c = if a16 { c.div_ceil(64) * 128 } else { c };
        for d in [h, w, c, h, w, c, h, w, padded_c] {
            out.extend_from_slice(&d.to_le_bytes());
        }
        let dyn_axes = if s.dynamic {
            [-1i32, 0, -1]
        } else {
            [-1, -1, -1]
        };
        for d in dyn_axes {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes());
        let sc_bytes = s.scale.to_le_bytes();
        out.extend_from_slice(&sc_bytes);
        out.extend_from_slice(&mxq_byte_sum(&sc_bytes).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
    }
    out.extend_from_slice(&MXQ_SENTINEL);
}

fn build_synthetic_mxq(inputs: &[TensorSpec<'_>], outputs: &[TensorSpec<'_>]) -> Vec<u8> {
    build_synthetic_mxq_with_a16(inputs, outputs, false)
}

fn build_synthetic_mxq_with_a16(
    inputs: &[TensorSpec<'_>],
    outputs: &[TensorSpec<'_>],
    a16: bool,
) -> Vec<u8> {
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

    let mp = if a16 {
        &b"\x81\xa8mxcc_sim\x82\xabin_act_bits\x10\xacout_act_bits\x10"[..]
    } else {
        &b"\x81\xa4info\x80"[..]
    };
    out.extend_from_slice(b"@MMA");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&0x1fe0u32.to_le_bytes());
    out.extend_from_slice(&(mp.len() as u32).to_le_bytes());
    out.extend_from_slice(mp);
    out.extend_from_slice(&mxq_byte_sum(mp).to_le_bytes());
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

    push_tensor_section(&mut out, b"@IPT", inputs, a16);
    push_tensor_section(&mut out, b"@OPT", outputs, a16);

    for tag in [b"@SQL", b"@BIN", b"@RMI", b"@CAD", b"@RLC"] {
        out.extend_from_slice(tag);
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
    }
    out.extend_from_slice(&MXQ_SENTINEL);

    let csum = mxq_byte_sum(&out[..0x14]).wrapping_add(mxq_byte_sum(&out[0x18..]));
    out[0x14..0x18].copy_from_slice(&csum.to_le_bytes());
    out
}

#[test]
fn vision_and_audio_sidecars_reject_a16_subgraphs_in_mxqp_v1() {
    let mxq = build_synthetic_mxq_with_a16(
        &[TensorSpec {
            name: "input",
            addr: ARIES_DRAM_BASE_ADDR,
            shape: [1, 1, 64],
            dynamic: false,
            scale: 1.0,
        }],
        &[TensorSpec {
            name: "output",
            addr: ARIES_DRAM_BASE_ADDR + 0x1000,
            shape: [1, 1, 64],
            dynamic: false,
            scale: 1.0,
        }],
        true,
    );
    let mock = Arc::new(MockDevice::new());
    let rt = AriesRuntime::from_device(mock.clone());
    let path =
        std::env::temp_dir().join(format!("aries_sidecar_a16_{}.mxqpack", std::process::id()));
    let archive = build_mxqpack(
        "Qwen3-VL-2B-Instruct-vision",
        XyloExt::default(),
        &[
            PackPayload {
                name: "vision_encoder.mxq",
                kind: EntryKind::MxqSubgraph,
                dtype: None,
                shape: Vec::new(),
                data: &mxq,
            },
            PackPayload {
                name: "audio_encoder.mxq",
                kind: EntryKind::MxqSubgraph,
                dtype: None,
                shape: Vec::new(),
                data: &mxq,
            },
        ],
    );
    std::fs::write(&path, archive).unwrap();
    let errors = [
        VisionPackEncoder::load(&rt, &path, Some(CoreMode::Global8)).err(),
        AudioPackEncoder::load(&rt, &path, Some(CoreMode::Global8)).err(),
    ];
    std::fs::remove_file(path).unwrap();
    for error in errors {
        assert!(matches!(
            error,
            Some(ExtRuntimeError::Validation(message)) if message.contains("MXQP v2 feature a16_s8s8_v1")
        ));
    }
    assert_eq!(mock.active_ddr_allocations(), 0);
}

struct PackPayload<'a> {
    name: &'a str,
    kind: EntryKind,
    dtype: Option<HostTensorDtype>,
    shape: Vec<u64>,
    data: &'a [u8],
}

fn build_mxqpack(bundle_name: &str, xylo_ext: XyloExt, payloads: &[PackPayload<'_>]) -> Vec<u8> {
    let align_up = |v: u64| v.div_ceil(PAYLOAD_ALIGN) * PAYLOAD_ALIGN;
    let mut entries = Vec::with_capacity(payloads.len());
    let mut raw_hashes = Vec::with_capacity(payloads.len());
    for (idx, p) in payloads.iter().enumerate() {
        let sha = sha256_bytes(p.data);
        raw_hashes.push(sha);
        entries.push(BundleEntryMeta {
            toc_index: idx as u32,
            name: p.name.into(),
            kind: p.kind,
            compression: CompressionKind::None,
            raw_len: p.data.len() as u64,
            stored_len: p.data.len() as u64,
            crc32: crc32_hash(p.data),
            sha256: hex_encode(&sha),
            dtype: p.dtype,
            shape: p.shape.clone(),
            chunk_range: None,
            npu_ddr_addr: None,
        });
    }

    let manifest = MxqPackManifest {
        format_version: MXQP_VERSION,
        bundle_name: bundle_name.into(),
        default_chunk_bytes: 64 * 1024 * 1024,
        xylo_ext,
        entries: entries.clone(),
        stream_chunks: StreamChunkTable {
            max_chunk_bytes: 64 * 1024 * 1024,
            chunks: Vec::new(),
        },
        expert_table: None,
        required_features: Vec::new(),
    };
    let manifest_bytes = serde_json::to_vec(&manifest).unwrap();

    let manifest_off = MXQP_HEADER_SIZE as u64;
    let manifest_size = manifest_bytes.len() as u64;
    let toc_off = align_up(manifest_off + manifest_size);
    let payload_off = align_up(toc_off + (entries.len() * TOC_ENTRY_SIZE) as u64);
    let mut offsets = Vec::with_capacity(entries.len());
    let mut cursor = payload_off;
    for ent in &entries {
        offsets.push(cursor);
        cursor = align_up(cursor + ent.stored_len);
    }
    let total_size = cursor;

    let mut out = vec![0u8; total_size as usize];
    out[manifest_off as usize..(manifest_off + manifest_size) as usize]
        .copy_from_slice(&manifest_bytes);

    for (idx, ent) in entries.iter().enumerate() {
        let t_off = toc_off as usize + idx * TOC_ENTRY_SIZE;
        let kind_code: u16 = match ent.kind {
            EntryKind::MxqSubgraph => 0,
            EntryKind::HostTensor => 1,
            EntryKind::Tokenizer => 2,
            EntryKind::ChatTemplate => 3,
            EntryKind::Config => 4,
            EntryKind::MoEExpert => 5,
            EntryKind::StreamChunk => 6,
            EntryKind::Custom => 7,
        };
        let mut t = Vec::with_capacity(TOC_ENTRY_SIZE);
        t.extend_from_slice(&ent.toc_index.to_le_bytes());
        t.extend_from_slice(&kind_code.to_le_bytes());
        t.extend_from_slice(&0u16.to_le_bytes()); // CompressionKind::None
        t.extend_from_slice(&offsets[idx].to_le_bytes());
        t.extend_from_slice(&ent.stored_len.to_le_bytes());
        t.extend_from_slice(&ent.raw_len.to_le_bytes());
        t.extend_from_slice(&ent.crc32.to_le_bytes());
        t.extend_from_slice(&ent.crc32.to_le_bytes());
        t.extend_from_slice(&raw_hashes[idx]);
        assert_eq!(t.len(), TOC_ENTRY_SIZE);
        out[t_off..t_off + TOC_ENTRY_SIZE].copy_from_slice(&t);

        let p_off = offsets[idx] as usize;
        out[p_off..p_off + payloads[idx].data.len()].copy_from_slice(payloads[idx].data);
    }

    let mut hdr = Vec::with_capacity(MXQP_HEADER_SIZE);
    hdr.extend_from_slice(&MXQP_MAGIC);
    hdr.extend_from_slice(&MXQP_VERSION.to_le_bytes());
    hdr.extend_from_slice(&FLAG_HAS_XYLO_EXT.to_le_bytes());
    hdr.extend_from_slice(&manifest_off.to_le_bytes());
    hdr.extend_from_slice(&manifest_size.to_le_bytes());
    hdr.extend_from_slice(&crc32_hash(&manifest_bytes).to_le_bytes());
    hdr.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    hdr.extend_from_slice(&toc_off.to_le_bytes());
    hdr.extend_from_slice(&payload_off.to_le_bytes());
    hdr.extend_from_slice(&total_size.to_le_bytes());
    hdr.extend_from_slice(&0u32.to_le_bytes()); // reserved
    assert_eq!(hdr.len(), MXQP_HEADER_SIZE - 4);
    let hcrc = crc32_hash(&hdr);
    hdr.extend_from_slice(&hcrc.to_le_bytes());
    out[..MXQP_HEADER_SIZE].copy_from_slice(&hdr);
    out
}

#[test]
fn qwen3_vl_2b_vision_pack_deepstack_and_mrope_mock_e2e() {
    // 64x64 image with patch=16, merge=2 -> grid (4, 4) -> 16 patches, 4 merged visual tokens!
    let hidden = 64usize;
    let vis_dim = 64usize;
    let pe_size = 128usize;
    let patch_dim = 3 * 2 * 16 * 16; // 1536

    let out_m_addr = ARIES_DRAM_BASE_ADDR + 0x40_000;
    let out_d0_addr = ARIES_DRAM_BASE_ADDR + 0x50_000;
    let out_d1_addr = ARIES_DRAM_BASE_ADDR + 0x60_000;
    let out_d2_addr = ARIES_DRAM_BASE_ADDR + 0x70_000;

    let mxq = build_synthetic_mxq(
        &[
            TensorSpec {
                name: "folded",
                addr: ARIES_DRAM_BASE_ADDR,
                shape: [1, 1, patch_dim as u32],
                dynamic: true,
                scale: 0.05,
            },
            TensorSpec {
                name: "pos_embed",
                addr: ARIES_DRAM_BASE_ADDR + 0x20_000,
                shape: [1, 1, vis_dim as u32],
                dynamic: true,
                scale: 0.05,
            },
            TensorSpec {
                name: "rope",
                addr: ARIES_DRAM_BASE_ADDR + 0x30_000,
                shape: [1, 1, pe_size as u32],
                dynamic: true,
                scale: 0.02,
            },
        ],
        &[
            TensorSpec {
                name: "merger",
                addr: out_m_addr,
                shape: [1, 1, hidden as u32],
                dynamic: true,
                scale: 0.25,
            },
            TensorSpec {
                name: "deepstack_0",
                addr: out_d0_addr,
                shape: [1, 1, hidden as u32],
                dynamic: true,
                scale: 0.25,
            },
            TensorSpec {
                name: "deepstack_1",
                addr: out_d1_addr,
                shape: [1, 1, hidden as u32],
                dynamic: true,
                scale: 0.25,
            },
            TensorSpec {
                name: "deepstack_2",
                addr: out_d2_addr,
                shape: [1, 1, hidden as u32],
                dynamic: true,
                scale: 0.25,
            },
        ],
    );

    // Pack 4x4 BF16 pos_embed table [16, 64]
    let mut pos_bf16 = Vec::with_capacity(16 * vis_dim * 2);
    for _ in 0..(16 * vis_dim) {
        let bf = (0.5f32.to_bits() >> 16) as u16;
        pos_bf16.extend_from_slice(&bf.to_le_bytes());
    }

    let mut extra = BTreeMap::new();
    extra.insert("patch_size".into(), serde_json::json!(16));
    extra.insert("spatial_merge_size".into(), serde_json::json!(2));
    extra.insert("max_pixels".into(), serde_json::json!(4096));

    let mut arch = XyloArch::new(ArchFamily::Vlm);
    arch.model_name = Some("Qwen3-VL-2B-Instruct".into());
    arch.num_hidden_layers = Some(24);
    arch.hidden_size = Some(vis_dim as u32);
    arch.num_attention_heads = Some(16);
    arch.num_key_value_heads = Some(16);
    arch.head_dim = Some(64);
    arch.rope_theta = Some(10_000.0);
    arch.extra = extra;
    let ext = XyloExt {
        schema_version: 1,
        xylo_arch: Some(arch),
        ..XyloExt::default()
    };

    let pack_bytes = build_mxqpack(
        "Qwen3-VL-2B-Instruct-vision",
        ext,
        &[
            PackPayload {
                name: "vision_encoder.mxq",
                kind: EntryKind::MxqSubgraph,
                dtype: None,
                shape: Vec::new(),
                data: &mxq,
            },
            PackPayload {
                name: "model.visual.pos_embed.weight",
                kind: EntryKind::HostTensor,
                dtype: Some(HostTensorDtype::Bf16),
                shape: vec![16, vis_dim as u64],
                data: &pos_bf16,
            },
        ],
    );

    let tmp_path = std::env::temp_dir().join(format!(
        "aries_qwen3_vl_2b_vision_{}.mxqpack",
        std::process::id()
    ));
    std::fs::write(&tmp_path, &pack_bytes).unwrap();

    let mock = Arc::new(MockDevice::new());
    let rt = AriesRuntime::from_device(mock.clone());
    let enc = VisionPackEncoder::load(&rt, &tmp_path, Some(CoreMode::Global8)).unwrap();
    assert_eq!(enc.family(), MultimodalPackFamily::Qwen3VlVision);

    let m_phy = enc.model().translate_addr(out_m_addr);
    let d0_phy = enc.model().translate_addr(out_d0_addr);
    let d1_phy = enc.model().translate_addr(out_d1_addr);
    let d2_phy = enc.model().translate_addr(out_d2_addr);

    // Golden output values (4 tokens * 64 dims): merger = 4*0.25 = 1.0, ds0 = 2.0, ds1 = 3.0, ds2 = 4.0
    mock.set_compute_hook(Arc::new(move |_, _, mem| {
        mem.write(m_phy, &vec![4u8; 4 * hidden]);
        mem.write(d0_phy, &vec![8u8; 4 * hidden]);
        mem.write(d1_phy, &vec![12u8; 4 * hidden]);
        mem.write(d2_phy, &vec![16u8; 4 * hidden]);
    }));

    let img = RgbImage::synthetic(64, 64);
    let vis = enc.encode_image(&img, Some(4096)).unwrap();
    assert_eq!((vis.grid_t, vis.grid_h, vis.grid_w), (1, 4, 4));
    assert_eq!(vis.num_tokens, 4);
    assert_eq!(vis.hidden_size, hidden);
    assert_eq!(vis.deepstack.len(), 3);
    assert!(vis.mrope_interleaved);
    assert_eq!(vis.mrope_section, vec![24, 20, 20]);
    assert!((vis.merged_embeddings[0] - 1.0).abs() < 1e-5);
    assert!((vis.deepstack[0][0] - 2.0).abs() < 1e-5);
    assert!((vis.deepstack[1][0] - 3.0).abs() < 1e-5);
    assert!((vis.deepstack[2][0] - 4.0).abs() < 1e-5);

    // Splice into prompt and verify 3D M-RoPE (t, h, w) token placement + DeepStack alignment!
    let splice = splice_multimodal_prompt(
        &[10, 11],
        &[20, 21],
        Some(&vis),
        None,
        hidden,
        MultimodalSpecialTokens::default(),
        |ids| Ok(vec![0.1f32; ids.len() * hidden]),
    )
    .unwrap();
    // Sequence: [10, 11, <vis_start>, 4x <img_pad>, <vis_end>, 20, 21] = 10 tokens
    assert_eq!(splice.prompt_tokens.len(), 10);
    assert_eq!(splice.vision_spans, vec![(3, 4)]);
    // 2x2 merged grid starts at base_p = 3:
    //   tok 3 -> (3, 3, 3), tok 4 -> (3, 3, 4), tok 5 -> (3, 4, 3), tok 6 -> (3, 4, 4)
    assert_eq!(&splice.pos_t[3..7], &[3, 3, 3, 3]);
    assert_eq!(&splice.pos_h[3..7], &[3, 3, 4, 4]);
    assert_eq!(&splice.pos_w[3..7], &[3, 4, 3, 4]);
    // <vis_end> advances to base_p + max(2, 2) = 5, followed by suffix tokens 6, 7
    assert_eq!(&splice.pos_t[7..10], &[5, 6, 7]);
    assert!((splice.embeddings[3 * hidden] - 1.0).abs() < 1e-5);
    assert!((splice.embeddings[0] - 0.1).abs() < 1e-5);
    assert_eq!(splice.deepstack.len(), 3);
    assert!((splice.deepstack[2][3 * hidden] - 4.0).abs() < 1e-5);
    assert_eq!(splice.deepstack[0][0], 0.0);

    let mrope_tensor = splice.build_mrope_tensor(
        128,
        256,
        5_000_000.0,
        &vis.mrope_section,
        vis.mrope_interleaved,
    );
    assert_eq!(mrope_tensor.len(), 10 * 256);

    drop(enc);
    assert_eq!(mock.active_ddr_allocations(), 0);
    let _ = std::fs::remove_file(&tmp_path);
}

#[test]
fn qwen25_vl_vision_pack_window_unshuffle_and_qwen3_asr_audio_pack_mock_e2e() {
    // 1. Qwen2.5-VL: 224x224 with patch=14, merge=2 -> grid (16, 16) -> 64 merged tokens across 4 windows!
    let hidden = 64usize;
    let vis_out_addr = ARIES_DRAM_BASE_ADDR + 0x80_000;
    let vis_mxq = build_synthetic_mxq(
        &[
            TensorSpec {
                name: "folded",
                addr: ARIES_DRAM_BASE_ADDR,
                shape: [1, 1, (3 * 2 * 14 * 14) as u32],
                dynamic: true,
                scale: 0.05,
            },
            TensorSpec {
                name: "rope",
                addr: ARIES_DRAM_BASE_ADDR + 0x50_000,
                shape: [1, 1, 160],
                dynamic: true,
                scale: 0.02,
            },
        ],
        &[TensorSpec {
            name: "merger",
            addr: vis_out_addr,
            shape: [1, 1, hidden as u32],
            dynamic: true,
            scale: 1.0,
        }],
    );

    let mut extra = BTreeMap::new();
    extra.insert("patch_size".into(), serde_json::json!(14));
    extra.insert("spatial_merge_size".into(), serde_json::json!(2));
    extra.insert("window_size".into(), serde_json::json!(112));
    extra.insert("max_pixels".into(), serde_json::json!(50_176)); // 224x224

    let mut vis_arch = XyloArch::new(ArchFamily::Vlm);
    vis_arch.model_name = Some("Qwen2.5-VL-3B-Instruct".into());
    vis_arch.num_hidden_layers = Some(32);
    vis_arch.hidden_size = Some(1280);
    vis_arch.num_attention_heads = Some(16);
    vis_arch.num_key_value_heads = Some(16);
    vis_arch.head_dim = Some(80);
    vis_arch.rope_theta = Some(1_000_000.0);
    vis_arch.extra = extra;
    let vis_ext = XyloExt {
        schema_version: 1,
        xylo_arch: Some(vis_arch),
        ..XyloExt::default()
    };

    let vis_pack = build_mxqpack(
        "Qwen2.5-VL-3B-vision",
        vis_ext,
        &[PackPayload {
            name: "vision_encoder.mxq",
            kind: EntryKind::MxqSubgraph,
            dtype: None,
            shape: Vec::new(),
            data: &vis_mxq,
        }],
    );
    let vis_path = std::env::temp_dir().join(format!(
        "aries_qwen25_vl_vision_{}.mxqpack",
        std::process::id()
    ));
    std::fs::write(&vis_path, &vis_pack).unwrap();

    // 2. Qwen3-ASR: [128, 100, 1] mel input -> [1, 13, 64] audio tokens
    let aud_out_addr = ARIES_DRAM_BASE_ADDR + 0x40_000;
    let aud_mxq = build_synthetic_mxq(
        &[TensorSpec {
            name: "mel",
            addr: ARIES_DRAM_BASE_ADDR,
            shape: [128, 100, 1],
            dynamic: false,
            scale: 0.05,
        }],
        &[TensorSpec {
            name: "audio_embeds",
            addr: aud_out_addr,
            shape: [1, 13, hidden as u32],
            dynamic: false,
            scale: 0.5,
        }],
    );
    let mut aud_arch = XyloArch::new(ArchFamily::Whisper);
    aud_arch.model_name = Some("Qwen3-ASR-1.7B".into());
    aud_arch.num_hidden_layers = Some(24);
    aud_arch.hidden_size = Some(hidden as u32);
    aud_arch.num_attention_heads = Some(16);
    aud_arch.num_key_value_heads = Some(16);
    aud_arch.head_dim = Some(64);
    let aud_ext = XyloExt {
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
    };
    let aud_pack = build_mxqpack(
        "Qwen3-ASR-1.7B-audio",
        aud_ext,
        &[PackPayload {
            name: "audio_encoder.mxq",
            kind: EntryKind::MxqSubgraph,
            dtype: None,
            shape: Vec::new(),
            data: &aud_mxq,
        }],
    );
    let aud_path = std::env::temp_dir().join(format!(
        "aries_qwen3_asr_audio_{}.mxqpack",
        std::process::id()
    ));
    std::fs::write(&aud_path, &aud_pack).unwrap();

    // Verify auto-detection of both packs
    assert_eq!(
        detect_multimodal_pack_family(&aries_ext::MxqPackArchive::open(&vis_path).unwrap()),
        Some(MultimodalPackFamily::Qwen25VlVision)
    );
    assert_eq!(
        detect_multimodal_pack_family(&aries_ext::MxqPackArchive::open(&aud_path).unwrap()),
        Some(MultimodalPackFamily::Qwen3AsrAudio)
    );

    // Run Qwen2.5-VL sidecar with golden window-ordered bytes proving exact un-shuffling!
    let mock = Arc::new(MockDevice::new());
    let rt = AriesRuntime::from_device(mock.clone());
    let vis_enc = VisionPackEncoder::load(&rt, &vis_path, Some(CoreMode::Global8)).unwrap();
    let v_phy = vis_enc.model().translate_addr(vis_out_addr);
    let plan = Qwen25VlWindowPlan::build(1, 16, 16, 14, 2, 112).unwrap();
    let mut golden_win = vec![0u8; 64 * hidden];
    for (win_slot, &raster_idx) in plan.window_index.iter().enumerate() {
        let val = (raster_idx as i8) + 1;
        golden_win[win_slot * hidden..(win_slot + 1) * hidden].fill(val as u8);
    }
    mock.set_compute_hook(Arc::new(move |_, _, mem| {
        mem.write(v_phy, &golden_win);
    }));
    let vis_out = vis_enc
        .encode_image(&RgbImage::synthetic(224, 224), Some(50_176))
        .unwrap();
    assert_eq!(vis_out.num_tokens, 64);
    assert!(!vis_out.mrope_interleaved);
    assert_eq!(vis_out.mrope_section, vec![16, 24, 24]);
    // Every raster token `r` must have recovered exact value `r + 1` after reverse_index un-shuffle!
    for r in 0..64 {
        assert!(
            (vis_out.merged_embeddings[r * hidden] - (r + 1) as f32).abs() < 1e-5,
            "raster token {r} un-shuffle mismatch: got {}",
            vis_out.merged_embeddings[r * hidden]
        );
    }
    drop(vis_enc);

    // Run Qwen3-ASR sidecar on 1.5s audio (150 frames -> 1 full chunk of 13 + tail chunk of 50 frames -> 7 tokens = 20 tokens!)
    let aud_enc = AudioPackEncoder::load(&rt, &aud_path, Some(CoreMode::Global8)).unwrap();
    let a_phy = aud_enc.model().translate_addr(aud_out_addr);
    mock.set_compute_hook(Arc::new(move |_, _, mem| {
        mem.write(a_phy, &vec![6u8; 13 * hidden]); // 6 * 0.5 = 3.0
    }));
    let wf = AudioWaveform::synthetic_sine(1.5, 440.0);
    let aud_out = aud_enc.encode_waveform(&wf).unwrap();
    assert_eq!(aud_out.num_chunks, 2);
    assert_eq!(aud_out.num_tokens, 13 + qwen3_asr_tail_tokens(50));
    assert_eq!(aud_out.hidden_size, hidden);
    assert!((aud_out.embeddings[0] - 3.0).abs() < 1e-5);
    drop(aud_enc);

    // Verify combined vision + audio splice in a single multimodal prompt!
    let combined = splice_multimodal_prompt(
        &[1],
        &[2],
        Some(&vis_out),
        Some(&aud_out),
        hidden,
        MultimodalSpecialTokens::default(),
        |ids| Ok(vec![0.0f32; ids.len() * hidden]),
    )
    .unwrap();
    assert_eq!(combined.vision_spans, vec![(2, 64)]);
    assert_eq!(combined.audio_spans, vec![(68, aud_out.num_tokens)]);
    assert!((combined.embeddings[2 * hidden] - 1.0).abs() < 1e-5);
    assert!((combined.embeddings[68 * hidden] - 3.0).abs() < 1e-5);

    assert_eq!(mock.active_ddr_allocations(), 0);
    let _ = std::fs::remove_file(&vis_path);
    let _ = std::fs::remove_file(&aud_path);
}

/// The vision and audio encoders of a sidecar pack refuse a program whose DMA has no bank patch,
/// before device memory is allocated.
#[test]
fn encoders_refuse_an_incomplete_patch_table() {
    let tensor = |name, addr| TensorSpec {
        name,
        addr,
        shape: [1, 1, 64],
        dynamic: false,
        scale: 1.0,
    };
    let empty = build_synthetic_mxq(
        &[tensor("input", ARIES_DRAM_BASE_ADDR)],
        &[tensor("output", ARIES_DRAM_BASE_ADDR + 0x1000)],
    );
    let code_at = ARIES_DRAM_BASE_ADDR + 0x2000;
    // MOVI r8, input; load from r8 with length r4; halt.
    let code: Vec<u8> = [
        0x2000_0008_0000_0000u64,
        0x0c04_0020_0000_0800,
        0x7c00_0000_0000_0000,
    ]
    .iter()
    .flat_map(|w| w.to_le_bytes())
    .collect();
    let mut blob = 0xFF40u32.to_le_bytes().to_vec();
    blob.extend_from_slice(&1u32.to_le_bytes());
    blob.extend_from_slice(&(-2i16).to_le_bytes());
    blob.extend_from_slice(&1u16.to_le_bytes());
    for v in [0x04u32, 0x3f, 0] {
        blob.extend_from_slice(&v.to_le_bytes());
    }
    blob.extend_from_slice(&code_at.to_le_bytes());
    blob.extend_from_slice(&(code.len() as u64).to_le_bytes());
    blob.extend_from_slice(&code);
    blob.extend_from_slice(&mxq_byte_sum(&code).to_le_bytes());
    blob.extend_from_slice(&MXQ_SENTINEL);
    for complete in [true, false] {
        // No region, one patch with its bank word or without, one target.
        let mut group = 0u32.to_le_bytes().to_vec();
        group.extend_from_slice(&1u32.to_le_bytes());
        group.extend_from_slice(&ARIES_DRAM_BASE_ADDR.to_le_bytes());
        let lists: &[u32] = if complete {
            &[1, 0, 1, 1, 0]
        } else {
            &[1, 0, 0, 0]
        };
        for v in lists {
            group.extend_from_slice(&v.to_le_bytes());
        }
        group.extend_from_slice(&MXQ_SENTINEL);
        group.extend_from_slice(&1u32.to_le_bytes());
        group.extend_from_slice(&code_at.to_le_bytes());
        group.extend_from_slice(&4u32.to_le_bytes());

        let mut mxq = Vec::new();
        let mut at = 0;
        for (tag, body) in [(b"@BIN", &blob), (b"@RLC", &group)] {
            let pos = empty.windows(4).position(|w| w == tag).unwrap() + 4;
            mxq.extend_from_slice(&empty[at..pos]);
            mxq.extend_from_slice(&1u32.to_le_bytes());
            mxq.extend_from_slice(body);
            at = pos + 4;
        }
        mxq.extend_from_slice(&empty[at..]);
        let payload = |name| PackPayload {
            name,
            kind: EntryKind::MxqSubgraph,
            dtype: None,
            shape: Vec::new(),
            data: &mxq,
        };
        let path = std::env::temp_dir().join(format!(
            "aries_enc_patch_{}_{complete}.mxqpack",
            std::process::id()
        ));
        let pack = build_mxqpack(
            "Qwen3-VL-2B-Instruct-vision",
            XyloExt::default(),
            &[payload("vision_encoder.mxq"), payload("audio_encoder.mxq")],
        );
        std::fs::write(&path, pack).unwrap();
        let mock = Arc::new(MockDevice::new());
        let rt = AriesRuntime::from_device(mock.clone());
        let mode = Some(CoreMode::Global8);
        let errors = [
            VisionPackEncoder::load(&rt, &path, mode).err(),
            AudioPackEncoder::load(&rt, &path, mode).err(),
        ];
        std::fs::remove_file(&path).unwrap();
        for e in errors {
            let why = e.map_or_else(String::new, |e| e.to_string());
            assert_eq!(
                why.contains("relocation table"),
                !complete,
                "{complete}: {why}"
            );
        }
        if !complete {
            assert_eq!(mock.stats().ddr_alloc_count, 0);
        }
    }
}
