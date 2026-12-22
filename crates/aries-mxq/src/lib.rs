// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Zero-copy `.mxq` (v7/v8) and Hugging Face `.mxqpkg` container parser for Mobilint ARIES.

pub mod error;
pub mod model;
pub mod msgpack;
pub mod package;
pub mod parser;
pub mod reloc;

pub use error::{MxqError, Result};
pub use model::*;
pub use package::{
    HfAriesConfig, HfAudioConfig, HfPreprocessorConfig, HfRopeScaling, HfRuntimeManifest,
    HfThinkerConfig, HfVisionConfig, MxqPackage,
};
pub use parser::{MxqArchive, MxqFile, mxq_byte_sum};

#[cfg(test)]
mod tests {
    use super::*;

    const OUTPUT_SHAPES: [[u32; 3]; 3] = [[1, 1, 1000], [1, 1, 1000], [1, 1, 1024]];

    /// Build a minimal valid synthetic MXQv7 container for deterministic unit testing.
    fn build_synthetic_mxq_v7(
        mxcc_sim: Option<&[u8]>,
        output_shapes: [[u32; 3]; 3],
        output_dtype: u16,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&MXQ_MAGIC);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&7u16.to_le_bytes()); // MXQv7
        out.extend_from_slice(&3u32.to_le_bytes()); // aries-rb
        out.extend_from_slice(&0u16.to_le_bytes()); // patch
        out.push(4); // minor
        out.push(1); // major
        out.extend_from_slice(&0u32.to_le_bytes()); // flags
        out.extend_from_slice(&0x11223344u32.to_le_bytes()); // model_tag_id
        out.extend_from_slice(&1u32.to_le_bytes()); // 1 component
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(b"mxcc");
        out.extend_from_slice(b"deadbeef");

        // @MMA MsgPack: {"info": {"source": "onnx", "layerOrder": ["sg1"], "modelInputList": ["in0"], "modelOutputList": ["out0"]}}
        let mut mp = Vec::new();
        mp.push(if mxcc_sim.is_some() { 0x82 } else { 0x81 });
        mp.push(0xa4);
        mp.extend_from_slice(b"info");
        mp.push(0x84); // fixmap(4)
        mp.push(0xa6);
        mp.extend_from_slice(b"source");
        mp.push(0xa4);
        mp.extend_from_slice(b"onnx");
        mp.push(0xaa);
        mp.extend_from_slice(b"layerOrder");
        mp.push(0x91);
        mp.push(0xa3);
        mp.extend_from_slice(b"sg1");
        mp.push(0xae);
        mp.extend_from_slice(b"modelInputList");
        mp.push(0x91);
        mp.push(0xa3);
        mp.extend_from_slice(b"in0");
        mp.push(0xaf);
        mp.extend_from_slice(b"modelOutputList");
        mp.push(0x91);
        mp.push(0xa4);
        mp.extend_from_slice(b"out0");
        if let Some(sim) = mxcc_sim {
            mp.extend_from_slice(b"\xa8mxcc_sim");
            mp.extend_from_slice(sim);
        }

        out.extend_from_slice(b"@MMA");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&0x1fe0u32.to_le_bytes());
        out.extend_from_slice(&(mp.len() as u32).to_le_bytes());
        out.extend_from_slice(&mp);
        out.extend_from_slice(&mxq_byte_sum(&mp).to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);

        // @BDY
        out.extend_from_slice(b"@BDY");
        out.extend_from_slice(&1u32.to_le_bytes());

        // @MTA
        out.extend_from_slice(b"@MTA");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);

        // @CRE (Single + Global4)
        out.extend_from_slice(b"@CRE");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&1i16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0x20u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&(-2i16).to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0x03u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);

        // @IPT (1 input: 224x224x3)
        out.extend_from_slice(b"@IPT");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(b"in0");
        out.extend_from_slice(&1u32.to_le_bytes()); // 1 loc
        out.extend_from_slice(&1i16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0x20u32.to_le_bytes());
        out.extend_from_slice(&0x3fu32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&ARIES_DRAM_BASE.to_le_bytes());
        // 68B header
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes()); // per-channel, no sg_map
        out.extend_from_slice(&7u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        for d in [224u32, 224, 3, 224, 224, 3, 224, 256, 3] {
            out.extend_from_slice(&d.to_le_bytes());
        }
        for d in [-1i32, -1, -1] {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes());
        let in_scale_start = out.len();
        for s in [0.017f32, 0.019f32, 0.021f32] {
            out.extend_from_slice(&s.to_le_bytes());
        }
        let in_scale_ck = mxq_byte_sum(&out[in_scale_start..]);
        out.extend_from_slice(&in_scale_ck.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // zp_ck (no zero_point)
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);

        // @OPT (1 output: 1x1x1000)
        out.extend_from_slice(b"@OPT");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(b"out0");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&1i16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0x20u32.to_le_bytes());
        out.extend_from_slice(&0x3fu32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(ARIES_DRAM_BASE + 0x2a000).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // per-tensor, no sg_map
        out.extend_from_slice(&output_dtype.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        for d in output_shapes.into_iter().flatten() {
            out.extend_from_slice(&d.to_le_bytes());
        }
        for d in [-1i32, -1, -1] {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes());
        let out_scale_bytes = 0.25f32.to_le_bytes();
        out.extend_from_slice(&out_scale_bytes);
        out.extend_from_slice(&mxq_byte_sum(&out_scale_bytes).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // zp_ck
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);

        // @SQL (0)
        out.extend_from_slice(b"@SQL");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);

        // @BIN (1 weight blob + 1 IMEM blob)
        out.extend_from_slice(b"@BIN");
        out.extend_from_slice(&2u32.to_le_bytes());
        let weights = vec![0x42u8; 1024];
        out.extend_from_slice(&0xFF4Cu32.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&1i16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0x20u32.to_le_bytes());
        out.extend_from_slice(&0x3fu32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(ARIES_DRAM_BASE + 0x40000).to_le_bytes());
        out.extend_from_slice(&(weights.len() as u64).to_le_bytes());
        out.extend_from_slice(&weights);
        out.extend_from_slice(&mxq_byte_sum(&weights).to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);

        let imem = vec![0x01u8; 128];
        out.extend_from_slice(&0xFF14u32.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&1i16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0x20u32.to_le_bytes());
        out.extend_from_slice(&0x3fu32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0x100800000u64.to_le_bytes());
        out.extend_from_slice(&(imem.len() as u64).to_le_bytes());
        out.extend_from_slice(&imem);
        out.extend_from_slice(&mxq_byte_sum(&imem).to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);

        // @RMI
        out.extend_from_slice(b"@RMI");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&0x10u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&1.0f32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);

        // @CAD
        out.extend_from_slice(b"@CAD");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);

        // @RLC
        out.extend_from_slice(b"@RLC");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes()); // 1 region
        out.extend_from_slice(&ARIES_DRAM_BASE.to_le_bytes());
        out.extend_from_slice(&0x41000u64.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&0u32.to_le_bytes()); // 0 patches
        out.extend_from_slice(&0u32.to_le_bytes()); // 0 target blobs
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);
        out
    }

    #[test]
    fn parse_and_verify_synthetic_mxq_v7() {
        let raw = build_synthetic_mxq_v7(None, OUTPUT_SHAPES, TensorDesc::DTYPE_INT8);
        let archive = MxqArchive::parse(&raw).expect("parse synthetic MXQv7");
        assert_eq!(archive.header.format_version, 7);
        assert_eq!(archive.header.compiler_version_string(), "1.4.0");
        assert_eq!(archive.graph.source_framework, "onnx");
        assert_eq!(
            archive.supported_modes(),
            vec![CoreMode::Single, CoreMode::Global4]
        );
        assert_eq!(archive.bundles.len(), 1);
        assert_eq!(archive.bundles[0].inputs[0].orig_shape, [224, 224, 3]);
        assert_eq!(archive.bundles[0].inputs[0].scales.len(), 3);
        assert_eq!(archive.bundles[0].outputs[0].orig_shape, [1, 1, 1000]);
        assert_eq!(archive.bundles[0].static_blobs.len(), 2);
        assert_eq!(archive.bundles[0].static_blobs[0].kind, BlobKind::Weights);
        assert_eq!(
            archive.bundles[0].static_blobs[1].kind,
            BlobKind::ImemBootstrap
        );
        let checked = archive.verify_checksums().expect("checksums valid");
        assert_eq!(checked, 3);
    }

    #[test]
    fn detect_corrupted_blob_checksum() {
        let mut raw = build_synthetic_mxq_v7(None, OUTPUT_SHAPES, TensorDesc::DTYPE_INT8);
        let archive = MxqArchive::parse(&raw).expect("parse");
        let flip_off = archive.bundles[0].static_blobs[0].data_offset + 10;
        raw[flip_off] ^= 0xFF;
        let corrupted = MxqArchive::parse(&raw).expect("structure parses");
        let err = corrupted.verify_checksums().unwrap_err();
        assert!(matches!(err, MxqError::ChecksumMismatch { .. }));
    }

    #[test]
    fn parse_rejects_overflowing_tensor_sizes() {
        for (index, label) in [
            (0, "original element count"),
            (1, "logical element count"),
            (2, "padded element count"),
        ] {
            let mut shapes = OUTPUT_SHAPES;
            shapes[index] = [u32::MAX; 3];
            let raw = build_synthetic_mxq_v7(None, shapes, TensorDesc::DTYPE_INT8);
            assert!(matches!(
                MxqArchive::parse(&raw),
                Err(MxqError::InvalidFormat(message)) if message.contains(label)
            ));
        }

        if usize::BITS == 64 {
            let mut shapes = OUTPUT_SHAPES;
            shapes[2] = [u32::MAX, 1 << 31, 2];
            let raw = build_synthetic_mxq_v7(None, shapes, TensorDesc::DTYPE_FP16);
            assert!(matches!(
                MxqArchive::parse(&raw),
                Err(MxqError::InvalidFormat(message)) if message.contains("padded byte size")
            ));
        }
    }

    #[test]
    fn parse_reads_and_defaults_activation_widths() {
        let cases = [
            (None, (8, 8)),
            (Some(b"\x80".as_slice()), (8, 8)),
            (
                Some(b"\x82\xabin_act_bits\x10\xacout_act_bits\x08"),
                (16, 8),
            ),
            (Some(b"\x81\xabin_act_bits\x10"), (16, 8)),
            (Some(b"\x81\xacout_act_bits\x10"), (8, 16)),
        ];
        for (metadata, expected) in cases {
            let raw = build_synthetic_mxq_v7(metadata, OUTPUT_SHAPES, TensorDesc::DTYPE_INT8);
            let archive = MxqArchive::parse(&raw).unwrap();
            assert_eq!(
                (archive.graph.in_act_bits, archive.graph.out_act_bits),
                expected
            );
        }
    }

    #[test]
    fn parse_reads_and_rejects_w6_planes_metadata() {
        let w6 = |inner: &[u8]| {
            let mut m = b"\x81\xacw6_planes_v1".to_vec();
            m.extend_from_slice(inner);
            m
        };
        let good = w6(b"\x83\xa1k\xcd\x08\x00\xa6factor\x04\xaca16_code_max\xcd\x1f\xdf");
        let raw = build_synthetic_mxq_v7(Some(&good), OUTPUT_SHAPES, TensorDesc::DTYPE_INT8);
        assert_eq!(
            MxqArchive::parse(&raw).unwrap().graph.w6_planes,
            Some(W6PlanesMeta {
                k: 2048,
                factor: 4,
                a16_code_max: 8159
            })
        );
        let raw = build_synthetic_mxq_v7(Some(b"\x80"), OUTPUT_SHAPES, TensorDesc::DTYPE_INT8);
        assert_eq!(MxqArchive::parse(&raw).unwrap().graph.w6_planes, None);
        for (inner, key) in [
            (&b"\x04"[..], "must be a map"),
            (
                &b"\x83\xa1k\xcd\x08\x00\xa6factor\x00\xaca16_code_max\xcd\x1f\xdf"[..],
                "factor",
            ),
            (
                &b"\x82\xa6factor\x04\xaca16_code_max\xcd\x1f\xdf"[..],
                ".k ",
            ),
            (
                &b"\x83\xa1k\xcd\x08\x00\xa6factor\x04\xaca16_code_max\xcd\x80\x00"[..],
                "a16_code_max",
            ),
        ] {
            let meta = w6(inner);
            let raw = build_synthetic_mxq_v7(Some(&meta), OUTPUT_SHAPES, TensorDesc::DTYPE_INT8);
            assert!(
                matches!(
                    MxqArchive::parse(&raw),
                    Err(MxqError::InvalidFormat(ref message)) if message.contains(key)
                ),
                "{key}"
            );
        }
    }

    #[test]
    fn parse_rejects_invalid_activation_widths() {
        for (metadata, key) in [
            (&b"\x81\xabin_act_bits\x0c"[..], "in_act_bits"),
            (&b"\x81\xacout_act_bits\xa2\x31\x36"[..], "out_act_bits"),
            (&b"\xc0"[..], "mxcc_sim"),
        ] {
            let raw = build_synthetic_mxq_v7(Some(metadata), OUTPUT_SHAPES, TensorDesc::DTYPE_INT8);
            assert!(matches!(
                MxqArchive::parse(&raw),
                Err(MxqError::InvalidFormat(message)) if message.contains(key)
            ));
        }
    }

    #[test]
    fn ivg_variant_selection_exact_seq_and_cache_bounds() {
        let tables = vec![ModeVariantTable {
            mode_id: 0x84,
            mode: Some(CoreMode::Global8),
            variants: vec![
                InstructionVariant {
                    name: "decode".into(),
                    variant_idx: 0,
                    conditions: vec![VariantCondition {
                        cond_type: 3,
                        axis: 8193,
                        op: 5,
                        value: 1,
                    }],
                },
                InstructionVariant {
                    name: "prefill_128_cache_le_4096".into(),
                    variant_idx: 1,
                    conditions: vec![
                        VariantCondition {
                            cond_type: 3,
                            axis: 8193,
                            op: 5,
                            value: 128,
                        },
                        VariantCondition {
                            cond_type: 8,
                            axis: 2,
                            op: 5,
                            value: 3968,
                        },
                    ],
                },
                InstructionVariant {
                    name: "prefill_cache_le_4096".into(),
                    variant_idx: 5,
                    conditions: vec![VariantCondition {
                        cond_type: 8,
                        axis: 2,
                        op: 5,
                        value: 3072,
                    }],
                },
            ],
        }];

        assert_eq!(
            select_variant_from_tables(&tables, CoreMode::Global8, 1, 5),
            Some((0, "decode".into()))
        );
        assert_eq!(
            select_variant_from_tables(&tables, CoreMode::Global8, 5, 0),
            Some((5, "prefill_cache_le_4096".into()))
        );
        assert_eq!(
            select_variant_from_tables(&tables, CoreMode::Global8, 128, 0),
            Some((1, "prefill_128_cache_le_4096".into()))
        );
        assert_eq!(
            select_variant_from_tables(&tables, CoreMode::Global8, 256, 0),
            Some((5, "prefill_cache_le_4096".into()))
        );
        assert_eq!(
            select_variant_from_tables(&tables, CoreMode::Global8, 5, 12000),
            None
        );
    }

    #[test]
    fn parse_gemm_variants_v1_valid_and_rejects_malformed() {
        // Minimal MsgPack encoder for gemm_variants_v1 test payloads inside mxcc_sim.
        fn mp_str(out: &mut Vec<u8>, s: &str) {
            assert!(s.len() < 32);
            out.push(0xa0 | (s.len() as u8));
            out.extend_from_slice(s.as_bytes());
        }
        let mut sim = Vec::new();
        sim.push(0x83); // map(3): in_act_bits, out_act_bits, gemm_variants_v1
        mp_str(&mut sim, "in_act_bits");
        sim.push(16);
        mp_str(&mut sim, "out_act_bits");
        sim.push(16);
        mp_str(&mut sim, "gemm_variants_v1");
        sim.push(0x83); // map(3): max_rows, k_super_lim, variants
        mp_str(&mut sim, "max_rows");
        sim.push(32);
        mp_str(&mut sim, "k_super_lim");
        sim.push(16);
        mp_str(&mut sim, "variants");
        sim.push(0x92); // array(2)
        // variant 0: decode_m1
        sim.push(0x85);
        mp_str(&mut sim, "id");
        sim.push(0);
        mp_str(&mut sim, "rows");
        sim.push(1);
        mp_str(&mut sim, "input_layout");
        mp_str(&mut sim, "row_major");
        mp_str(&mut sim, "output_layout");
        mp_str(&mut sim, "row_major");
        mp_str(&mut sim, "k_super_lim");
        sim.push(32);
        // variant 1: prefill_m32
        sim.push(0x85);
        mp_str(&mut sim, "id");
        sim.push(1);
        mp_str(&mut sim, "rows");
        sim.push(32);
        mp_str(&mut sim, "input_layout");
        mp_str(&mut sim, "planar_tile_major");
        mp_str(&mut sim, "output_layout");
        mp_str(&mut sim, "planar_per_oc_tile");
        mp_str(&mut sim, "k_super_lim");
        sim.push(16);

        let raw = build_synthetic_mxq_v7(Some(&sim), OUTPUT_SHAPES, TensorDesc::DTYPE_INT8);
        let parsed = MxqArchive::parse(&raw).expect("valid gemm_variants_v1 must parse");
        let gv = parsed
            .graph
            .gemm_variants
            .as_ref()
            .expect("gemm_variants populated");
        assert_eq!(gv.max_rows, 32);
        assert_eq!(gv.k_super_lim, 16);
        assert_eq!(gv.variants.len(), 2);
        assert_eq!(gv.variants[0].id, 0);
        assert_eq!(gv.variants[0].rows, 1);
        assert_eq!(gv.variants[0].input_layout, GemmInputLayout::RowMajor);
        assert_eq!(gv.variants[0].output_layout, GemmOutputLayout::RowMajor);
        assert_eq!(gv.variants[0].k_super_lim, Some(32));
        assert_eq!(gv.variants[1].id, 1);
        assert_eq!(gv.variants[1].rows, 32);
        assert_eq!(
            gv.variants[1].input_layout,
            GemmInputLayout::PlanarTileMajor
        );
        assert_eq!(
            gv.variants[1].output_layout,
            GemmOutputLayout::PlanarPerOcTile
        );
        assert_eq!(gv.variants[1].k_super_lim, Some(16));

        // Unknown output_layout must fail closed.
        let mut bad_out = Vec::new();
        bad_out.push(0x81);
        mp_str(&mut bad_out, "gemm_variants_v1");
        bad_out.push(0x82);
        mp_str(&mut bad_out, "max_rows");
        bad_out.push(32);
        mp_str(&mut bad_out, "variants");
        bad_out.push(0x91);
        bad_out.push(0x84);
        mp_str(&mut bad_out, "id");
        bad_out.push(0);
        mp_str(&mut bad_out, "rows");
        bad_out.push(32);
        mp_str(&mut bad_out, "input_layout");
        mp_str(&mut bad_out, "planar_tile_major");
        mp_str(&mut bad_out, "output_layout");
        mp_str(&mut bad_out, "unknown_out");
        let bad_out_raw =
            build_synthetic_mxq_v7(Some(&bad_out), OUTPUT_SHAPES, TensorDesc::DTYPE_INT8);
        assert!(matches!(
            MxqArchive::parse(&bad_out_raw),
            Err(MxqError::InvalidFormat(msg)) if msg.contains("unknown output_layout")
        ));

        // Out-of-range per-variant k_super_lim must fail closed.
        let mut bad_k = Vec::new();
        bad_k.push(0x81);
        mp_str(&mut bad_k, "gemm_variants_v1");
        bad_k.push(0x82);
        mp_str(&mut bad_k, "max_rows");
        bad_k.push(32);
        mp_str(&mut bad_k, "variants");
        bad_k.push(0x91);
        bad_k.push(0x84);
        mp_str(&mut bad_k, "id");
        bad_k.push(0);
        mp_str(&mut bad_k, "rows");
        bad_k.push(32);
        mp_str(&mut bad_k, "input_layout");
        mp_str(&mut bad_k, "planar_tile_major");
        mp_str(&mut bad_k, "k_super_lim");
        bad_k.push(1);
        let bad_k_raw = build_synthetic_mxq_v7(Some(&bad_k), OUTPUT_SHAPES, TensorDesc::DTYPE_INT8);
        assert!(matches!(
            MxqArchive::parse(&bad_k_raw),
            Err(MxqError::InvalidFormat(msg)) if msg.contains("variants[].k_super_lim")
        ));

        // Unknown input_layout must fail closed.
        let mut bad_sim = Vec::new();
        bad_sim.push(0x81);
        mp_str(&mut bad_sim, "gemm_variants_v1");
        bad_sim.push(0x82);
        mp_str(&mut bad_sim, "max_rows");
        bad_sim.push(32);
        mp_str(&mut bad_sim, "variants");
        bad_sim.push(0x91);
        bad_sim.push(0x83);
        mp_str(&mut bad_sim, "id");
        bad_sim.push(0);
        mp_str(&mut bad_sim, "rows");
        bad_sim.push(1);
        mp_str(&mut bad_sim, "input_layout");
        mp_str(&mut bad_sim, "unknown_layout");
        let bad_raw = build_synthetic_mxq_v7(Some(&bad_sim), OUTPUT_SHAPES, TensorDesc::DTYPE_INT8);
        assert!(matches!(
            MxqArchive::parse(&bad_raw),
            Err(MxqError::InvalidFormat(msg)) if msg.contains("unknown input_layout")
        ));

        // Duplicate variant rows must fail closed.
        let mut dup_sim = Vec::new();
        dup_sim.push(0x81);
        mp_str(&mut dup_sim, "gemm_variants_v1");
        dup_sim.push(0x82);
        mp_str(&mut dup_sim, "max_rows");
        dup_sim.push(32);
        mp_str(&mut dup_sim, "variants");
        dup_sim.push(0x92);
        for id in [0u8, 1u8] {
            dup_sim.push(0x83);
            mp_str(&mut dup_sim, "id");
            dup_sim.push(id);
            mp_str(&mut dup_sim, "rows");
            dup_sim.push(32);
            mp_str(&mut dup_sim, "input_layout");
            mp_str(&mut dup_sim, "row_major");
        }
        let dup_raw = build_synthetic_mxq_v7(Some(&dup_sim), OUTPUT_SHAPES, TensorDesc::DTYPE_INT8);
        assert!(matches!(
            MxqArchive::parse(&dup_raw),
            Err(MxqError::InvalidFormat(msg)) if msg.contains("duplicate variant rows")
        ));
    }
}
