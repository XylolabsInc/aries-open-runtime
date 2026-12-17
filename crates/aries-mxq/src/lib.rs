// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Clean-room `.mxq` (v7/v8) and Hugging Face `.mxqpkg` container parser for Mobilint ARIES.

pub mod error;
pub mod model;
pub mod msgpack;
pub mod package;
pub mod parser;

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
}
