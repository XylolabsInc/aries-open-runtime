// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust inference runtime for Mobilint ARIES / MLA100 accelerators.

#![deny(unsafe_code)]

pub mod asr;
pub mod engine;
pub mod error;
pub mod fast_pipe;
pub mod llm;
pub mod memory;
pub mod quant;
pub mod qwen25_vl;
pub mod qwen3_vl;
pub mod safetensors;
pub mod scheduler;
pub mod simd_ops;
pub mod tokenizer;
pub mod vision;
pub mod vlm;

pub use aries_prof::{
    BottleneckKind, ChromeTrace, DmaTransferKind, HostOpBreakdown, LatencyPercentiles, PhaseKind,
    ProfileSummary, Profiler, ProfilerConfig, RooflineSpec, SubgraphSummary, SubgraphWorkload,
    TelemetryPoller, TelemetrySample, TelemetrySummary, TraceEvent, TraceGuard,
};
pub use asr::{AsrRunner, AsrTranscriptionResult, AudioWaveform, extract_whisper_log_mel_chunks};
pub use engine::{
    AriesRuntime, AsyncInferencePool, DeviceTelemetry, GreedyStepOutput, InferenceFuture,
    InferenceResult, LoadedModel, PendingInfer, dequantize_i8_to_f32, quantize_f32_to_i8,
};
pub use error::{Result, RuntimeError};
pub use fast_pipe::{DoubleBufferedPipeline, PipelineTicket, SharedIoArena};
pub use llm::{
    GenerationParams, KvCacheState, KvRegion, LlmGenerationResult, LlmRunner, LlmStepTrace,
};
pub use memory::{
    AddressMap, ChunkRunner, DdrAllocation, DdrKeepSwitch, DmaBufferPool, LoadedMemoryStats,
    MxqMemoryPlan, PingPongArena, PingPongLease, PingPongPool, PinnedBufferGuard, PinnedBufferPool,
    PinnedHostBuffer, PinnedImemBlob, ReplicaArena, ScheduleTopology, StageProfile,
    StageProfileSnapshot, UnitTicket, core_seq_to_imem_addr, core_seq_to_rmi_base,
    imem_addr_to_core_seq, stage_profiling_enabled,
};
pub use qwen3_vl::{
    MRoPECache, Qwen3VlImageFeatures, Qwen3VlMropePlan, Qwen3VlRunner,
    build_text_mrope_rotate_tensor, build_vision_rotate_tensor, fold_qwen3_vl_patches,
    interpolate_vision_pos_embed, smart_resize,
};
pub use qwen25_vl::{
    Qwen25VlImageFeatures, Qwen25VlRunner, Qwen25VlWindowPlan, build_qwen25_vl_mrope_rotate_tensor,
    build_qwen25_vl_vision_rope, fold_qwen25_vl_patches,
};
pub use safetensors::{SafeDtype, SafeTensorsReader, unpack_bf16_to_f32_into};
pub use scheduler::{CoreLease, CoreScheduler, LOCAL_CORE_INDICES};
pub use simd_ops::{
    RopeCosSinTable, axpy_f32, dot_f32, fwht_blocks_inplace, gdn_recurrent_step_into, geglu_into,
    gqa_attention_decode_into, layer_norm_into, mrope_inplace, rms_norm_add_into, rms_norm_into,
    rope_2d_inplace, rope_inplace, softmax_inplace, swiglu_into,
};
pub use tokenizer::SimpleTokenizer;
pub use vision::{TopKPrediction, VisionResult, VisionRunner, softmax_top_k};
pub use vlm::{
    Qwen2VlPreprocessConfig, RgbImage, VlaAction, VlaActionDecoder, VlmGenerationResult, VlmRunner,
};

#[cfg(test)]
mod tests {
    use super::*;
    use aries_ioctl::{ARIES_DRAM_BASE_ADDR, AriesDevice, MockDevice};
    use aries_mxq::{CoreMode, MXQ_MAGIC, MXQ_SENTINEL, mxq_byte_sum};
    use std::sync::Arc;

    pub(crate) fn write_test_mxq(path: &std::path::Path, weight_len: usize) {
        let mut out = Vec::new();
        out.extend_from_slice(&MXQ_MAGIC);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&7u16.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.push(4);
        out.push(1);
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0xCAFEBABEu32.to_le_bytes());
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
        out.extend_from_slice(&3u32.to_le_bytes());
        for (core, cl, mask) in [(1i16, 1u16, 0x20u32), (1, 1, 0x21), (-2, 1, 0x03)] {
            out.extend_from_slice(&core.to_le_bytes());
            out.extend_from_slice(&cl.to_le_bytes());
            out.extend_from_slice(&mask.to_le_bytes());
            out.extend_from_slice(&MXQ_SENTINEL);
        }
        out.extend_from_slice(&MXQ_SENTINEL);

        // @IPT: 8x8x3 RGB
        out.extend_from_slice(b"@IPT");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(b"img");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&1i16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0x20u32.to_le_bytes());
        out.extend_from_slice(&0x3fu32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&ARIES_DRAM_BASE_ADDR.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes()); // per-channel, no sg_map
        out.extend_from_slice(&7u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        for d in [8u32, 8, 3, 8, 8, 3, 8, 8, 3] {
            out.extend_from_slice(&d.to_le_bytes());
        }
        for d in [-1i32, -1, -1] {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes());
        let in_scale_start = out.len();
        for s in [0.02f32, 0.02f32, 0.02f32] {
            out.extend_from_slice(&s.to_le_bytes());
        }
        let in_scale_ck = aries_mxq::mxq_byte_sum(&out[in_scale_start..]);
        out.extend_from_slice(&in_scale_ck.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);

        // @OPT: 1x1x10 classes
        out.extend_from_slice(b"@OPT");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&6u32.to_le_bytes());
        out.extend_from_slice(b"logits");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&1i16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0x20u32.to_le_bytes());
        out.extend_from_slice(&0x3fu32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(ARIES_DRAM_BASE_ADDR + 0x1000).to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // per-tensor, no sg_map
        out.extend_from_slice(&7u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        for d in [1u32, 1, 10, 1, 1, 10, 1, 1, 16] {
            out.extend_from_slice(&d.to_le_bytes());
        }
        for d in [-1i32, -1, -1] {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes());
        let out_scale_bytes = 0.1f32.to_le_bytes();
        out.extend_from_slice(&out_scale_bytes);
        out.extend_from_slice(&aries_mxq::mxq_byte_sum(&out_scale_bytes).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);

        out.extend_from_slice(b"@SQL");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);

        out.extend_from_slice(b"@BIN");
        out.extend_from_slice(&1u32.to_le_bytes());
        let w = vec![7u8; weight_len];
        out.extend_from_slice(&0xFF4Cu32.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&1i16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0x20u32.to_le_bytes());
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
        out.extend_from_slice(b"@RLC");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);

        std::fs::write(path, out).expect("write test mxq");
    }

    #[test]
    fn vision_runner_and_async_pool_on_mock_device() {
        let tmp =
            std::env::temp_dir().join(format!("aries_rt_test_vision_{}.mxq", std::process::id()));
        write_test_mxq(&tmp, 512);

        let mock = Arc::new(MockDevice::new());
        // Simulate class 3 having highest score in output buffer at DDR + 0x1000
        mock.set_compute_hook(Arc::new(|_sel, _cq, mem| {
            let mut out = [0i8; 10];
            out[3] = 100;
            out[7] = 50;
            let bytes: [u8; 10] = out.map(|v| v as u8);
            mem.write(ARIES_DRAM_BASE_ADDR + 0x1000, &bytes);
        }));

        let rt = AriesRuntime::from_device(mock.clone());
        let model = rt.load_mxq(&tmp, Some(CoreMode::Multi)).expect("load mxq");

        let vision = VisionRunner::new(model.clone());
        let rgb = vec![128u8; 16 * 16 * 3];
        let res = vision.classify_rgb_u8(&rgb, 16, 16, 3).expect("classify");
        assert_eq!(res.top_k.len(), 3);
        assert_eq!(res.top_k[0].class_id, 3);
        assert!(res.top_k[0].probability > res.top_k[1].probability);

        // Test async worker pool across MultiCore
        let pool = AsyncInferencePool::new(4);
        let input = vec![0.1f32; 8 * 8 * 3];
        let mut futs = Vec::new();
        for _ in 0..8 {
            futs.push(
                pool.submit(model.clone(), input.clone(), None)
                    .expect("submit"),
            );
        }
        for f in futs {
            let r = f.wait().expect("async wait");
            assert_eq!(r.outputs[0].len(), 10);
        }

        drop(pool);
        drop(vision);
        drop(model);
        assert_eq!(mock.active_ddr_allocations(), 0);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn plan_and_relocate_four_and_eight_ddr_banks() {
        use aries_mxq::{ARIES_DRAM_BANK_BYTES, MxqArchive};
        let path = std::env::temp_dir().join(format!("aries-banks-{}.mxq", std::process::id()));
        write_test_mxq(&path, 512);
        let raw = std::fs::read(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        for banks in [4, 8] {
            let mut archive = MxqArchive::parse(&raw).unwrap();
            let mode = CoreMode::Single;
            let blob = archive.bundles[0].static_blobs[0].clone();
            let ddr_start = |b: usize| ARIES_DRAM_BASE_ADDR + b as u64 * ARIES_DRAM_BANK_BYTES;
            for b in 1..banks {
                let mut copy = blob.clone();
                copy.locations[0].npu_addr = ddr_start(b) + 0x2000;
                archive.bundles[0].static_blobs.push(copy);
            }
            let spans = archive.ddr_bank_spans(mode);
            let windows = archive.resident_bank_windows(mode, &[]);
            assert_eq!(spans.len(), 8);
            for b in 0..8 {
                assert_eq!(spans[b], if b < banks { 0x2200 } else { 0 });
                assert_eq!(windows[b], (b < banks).then_some((0, 0x2200)));
            }
            let mock = Arc::new(MockDevice::with_ddr_banks(banks as u32));
            // Occupy the first slot in the last bank to force a nonzero relocation.
            let busy = mock
                .alloc_ddr(65536, 16, Some(ddr_start(banks - 1)))
                .unwrap();
            let plan = MxqMemoryPlan::load(
                mock.clone(),
                &archive,
                mode,
                1,
                &memory::ImemTracker::new(),
                Arc::new(StageProfile::default()),
            )
            .unwrap();
            for b in 0..banks {
                let addr = plan.translate_addr(ddr_start(b) + 0x2000);
                assert_eq!(
                    addr,
                    ddr_start(b) + 0x2000 + if b + 1 == banks { 65536 } else { 0 }
                );
                let mut data = [0; 512];
                mock.dma_read(addr, &mut data).unwrap();
                assert_eq!(data, [7; 512]);
            }
            drop(plan);
            mock.free_ddr(busy).unwrap();
            assert_eq!(mock.active_ddr_allocations(), 0);
        }
    }

    #[test]
    fn model_loader_uploads_weight_blob_in_chunks() {
        let tmp = std::env::temp_dir().join(format!("aries_rt_chunked_{}.mxq", std::process::id()));
        let weight_len = 150_001;
        write_test_mxq(&tmp, weight_len);
        let mock = Arc::new(MockDevice::new());
        mock.set_dma_limits(65_536, 131_072, Some(131_072), 0)
            .unwrap();
        let rt = AriesRuntime::from_device(mock.clone());
        let model = rt.load_mxq(&tmp, Some(CoreMode::Single)).unwrap();
        let stats = mock.stats();
        assert_eq!(stats.dma_writes, 3);
        assert_eq!(stats.dma_pin_count, 2);
        assert_eq!(stats.dma_bytes_written, weight_len as u64);
        let mut card = vec![0; weight_len];
        mock.dma_read(ARIES_DRAM_BASE_ADDR + 0x2000, &mut card)
            .unwrap();
        assert_eq!(card, vec![7; weight_len]);
        drop(model);
        assert_eq!(mock.active_ddr_allocations(), 0);
        std::fs::remove_file(tmp).unwrap();
    }

    #[test]
    fn safetensors_f16_and_bf16_roundtrip() {
        let tmp = std::env::temp_dir().join(format!(
            "aries_rt_test_emb_{}.safetensors",
            std::process::id()
        ));
        // Write a 2x4 BF16 safetensors file
        let header = serde_json::json!({
            "model.embed_tokens.weight": {
                "dtype": "BF16",
                "shape": [2, 4],
                "data_offsets": [0, 16]
            }
        });
        let hbytes = serde_json::to_vec(&header).unwrap();
        let mut raw = Vec::new();
        raw.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
        raw.extend_from_slice(&hbytes);
        for v in [1.0f32, -2.0, 0.5, 4.0, -0.25, 3.0, 0.0, 1.5] {
            let bf = (v.to_bits() >> 16) as u16;
            raw.extend_from_slice(&bf.to_le_bytes());
        }
        std::fs::write(&tmp, &raw).unwrap();

        let reader = SafeTensorsReader::open(&tmp).unwrap();
        assert_eq!(
            reader.find_embedding_tensor(),
            Some("model.embed_tokens.weight")
        );
        let rows = reader
            .read_embedding_rows("model.embed_tokens.weight", &[1, 0])
            .unwrap();
        assert_eq!(rows, vec![-0.25, 3.0, 0.0, 1.5, 1.0, -2.0, 0.5, 4.0]);
        let _ = std::fs::remove_file(&tmp);
    }

    fn write_relocatable_test_mxq(path: &std::path::Path) {
        write_relocatable_test_mxq_with_a16(path, false);
    }

    fn write_relocatable_test_mxq_with_a16(path: &std::path::Path, a16: bool) {
        let mut out = Vec::new();
        out.extend_from_slice(&MXQ_MAGIC);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&7u16.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.push(4);
        out.push(1);
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0x12345678u32.to_le_bytes());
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

        // @CRE: Single (0x20), Multi (0x01), Global4 (0x03), Global8 (0x04)
        out.extend_from_slice(b"@CRE");
        out.extend_from_slice(&4u32.to_le_bytes());
        for (core, cl, mask) in [
            (1i16, 1u16, 0x20u32),
            (-2, 1, 0x01),
            (-2, 1, 0x03),
            (-2, 1, 0x04),
        ] {
            out.extend_from_slice(&core.to_le_bytes());
            out.extend_from_slice(&cl.to_le_bytes());
            out.extend_from_slice(&mask.to_le_bytes());
            out.extend_from_slice(&MXQ_SENTINEL);
        }
        out.extend_from_slice(&MXQ_SENTINEL);

        // @IPT (all 4 modes at 0x8_0000_0000)
        out.extend_from_slice(b"@IPT");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(b"in");
        out.extend_from_slice(&4u32.to_le_bytes());
        for (core, mask) in [(1i16, 0x20u32), (-2, 0x01), (-2, 0x03), (-2, 0x04)] {
            out.extend_from_slice(&core.to_le_bytes());
            out.extend_from_slice(&1u16.to_le_bytes());
            out.extend_from_slice(&mask.to_le_bytes());
            out.extend_from_slice(&0x3fu32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&ARIES_DRAM_BASE_ADDR.to_le_bytes());
        }
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&7u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        let in_shapes = if a16 {
            [1u32, 1, 64, 1, 1, 64, 1, 1, 128]
        } else {
            [4u32, 4, 3, 4, 4, 3, 4, 4, 3]
        };
        for d in in_shapes {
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

        // @OPT at 0x8_0000_1000
        out.extend_from_slice(b"@OPT");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(b"out");
        out.extend_from_slice(&4u32.to_le_bytes());
        for (core, mask) in [(1i16, 0x20u32), (-2, 0x01), (-2, 0x03), (-2, 0x04)] {
            out.extend_from_slice(&core.to_le_bytes());
            out.extend_from_slice(&1u16.to_le_bytes());
            out.extend_from_slice(&mask.to_le_bytes());
            out.extend_from_slice(&0x3fu32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&(ARIES_DRAM_BASE_ADDR + 0x1000).to_le_bytes());
        }
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&7u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        let channels = if a16 { 64 } else { 8 };
        let padded = if a16 { 128 } else { 8 };
        for d in [1u32, 1, channels, 1, 1, channels, 1, 1, padded] {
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

        // @BIN: 9 blobs (Single, Multi, Global4, Global8)
        let make_instr = |addr_lo: u32| -> Vec<u8> {
            let mut b = vec![0u8; 64];
            // w[1].lo = addr_lo (L0 relocation word)
            b[8..12].copy_from_slice(&addr_lo.to_le_bytes());
            b[12..16].copy_from_slice(&0x2000_0008u32.to_le_bytes());
            // w[2] loads from DDR at r8 (L1 DDR read bank nibble 0x8 in lo[11:8])
            b[16..20].copy_from_slice(&0xa188_0801u32.to_le_bytes());
            b[20..24].copy_from_slice(&0x0c04_0820u32.to_le_bytes());
            // w[3] stores to DDR at r8 (L2 DDR write bank nibble 0x8 in lo[3:0])
            b[24..28].copy_from_slice(&0xa408_0008u32.to_le_bytes());
            b[28..32].copy_from_slice(&0x0ca1_8820u32.to_le_bytes());
            b
        };
        let push_bin =
            |out: &mut Vec<u8>, bid: u32, core: i16, mask: u32, addr: u64, data: &[u8]| {
                out.extend_from_slice(&bid.to_le_bytes());
                out.extend_from_slice(&1u32.to_le_bytes());
                out.extend_from_slice(&core.to_le_bytes());
                out.extend_from_slice(&1u16.to_le_bytes());
                out.extend_from_slice(&mask.to_le_bytes());
                out.extend_from_slice(&0x3fu32.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&addr.to_le_bytes());
                out.extend_from_slice(&(data.len() as u64).to_le_bytes());
                out.extend_from_slice(data);
                out.extend_from_slice(&mxq_byte_sum(data).to_le_bytes());
                out.extend_from_slice(&MXQ_SENTINEL);
            };

        out.extend_from_slice(b"@BIN");
        out.extend_from_slice(&9u32.to_le_bytes());
        push_bin(
            &mut out,
            0xFF40,
            1,
            0x20,
            ARIES_DRAM_BASE_ADDR + 0x2000,
            &make_instr(0x0000),
        );
        push_bin(
            &mut out,
            0xFF14,
            1,
            0x20,
            0x1_0080_0000,
            &make_instr(0x2000),
        );
        push_bin(
            &mut out,
            0xFF40,
            -2,
            0x01,
            ARIES_DRAM_BASE_ADDR + 0x3000,
            &make_instr(0x0000),
        );
        push_bin(
            &mut out,
            0xFF14,
            -2,
            0x01,
            0x1_0880_0000,
            &make_instr(0x3000),
        );
        push_bin(
            &mut out,
            0xFF40,
            -2,
            0x03,
            ARIES_DRAM_BASE_ADDR + 0x4000,
            &make_instr(0x0000),
        );
        push_bin(
            &mut out,
            0xFF14,
            -2,
            0x03,
            0x1_0880_0000,
            &make_instr(0x4000),
        );
        push_bin(
            &mut out,
            0xFF40,
            -2,
            0x04,
            ARIES_DRAM_BASE_ADDR + 0x5000,
            &make_instr(0x0000),
        );
        push_bin(
            &mut out,
            0xFF14,
            -2,
            0x04,
            0x1_0880_0000,
            &make_instr(0x5000),
        );
        push_bin(
            &mut out,
            0xFF14,
            -2,
            0x04,
            0x1_1880_0000,
            &make_instr(0x5000),
        );
        out.extend_from_slice(&MXQ_SENTINEL);

        out.extend_from_slice(b"@RMI");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(b"@CAD");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);

        // @RLC: 9 groups with L0=[1], L1=[2], L2=[3] (Multi slot 17 & Global4 slot 19 share 0x1_0880_0000!)
        let push_rlc = |out: &mut Vec<u8>, targ_addr: u64, slot: u32| {
            out.extend_from_slice(&1u32.to_le_bytes()); // 1 region
            out.extend_from_slice(&ARIES_DRAM_BASE_ADDR.to_le_bytes());
            out.extend_from_slice(&0x10000u64.to_le_bytes());
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&MXQ_SENTINEL);
            out.extend_from_slice(&1u32.to_le_bytes()); // 1 patch: L0=[1], L1=[2], L2=[3]
            out.extend_from_slice(&ARIES_DRAM_BASE_ADDR.to_le_bytes());
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&2u32.to_le_bytes());
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&3u32.to_le_bytes());
            out.extend_from_slice(&MXQ_SENTINEL);
            out.extend_from_slice(&1u32.to_le_bytes()); // 1 target blob
            out.extend_from_slice(&targ_addr.to_le_bytes());
            out.extend_from_slice(&slot.to_le_bytes());
        };
        out.extend_from_slice(b"@RLC");
        out.extend_from_slice(&9u32.to_le_bytes());
        push_rlc(&mut out, ARIES_DRAM_BASE_ADDR + 0x2000, 0);
        push_rlc(&mut out, 0x1_0080_0000, 16);
        push_rlc(&mut out, ARIES_DRAM_BASE_ADDR + 0x3000, 1);
        push_rlc(&mut out, 0x1_0880_0000, 17);
        push_rlc(&mut out, ARIES_DRAM_BASE_ADDR + 0x4000, 3);
        push_rlc(&mut out, 0x1_0880_0000, 19);
        push_rlc(&mut out, ARIES_DRAM_BASE_ADDR + 0x5000, 4);
        push_rlc(&mut out, 0x1_0880_0000, 20);
        push_rlc(&mut out, 0x1_1880_0000, 20);

        std::fs::write(path, out).expect("write relocatable mxq");
    }

    #[derive(Clone, Copy)]
    pub(crate) enum DmaFault {
        Timeout,
        FailedStop,
        Panic,
    }

    impl DmaFault {
        pub(crate) const CASES: [Self; 3] = [Self::Timeout, Self::FailedStop, Self::Panic];

        pub(crate) fn arm(self, mock: &MockDevice, completed: usize) {
            match self {
                Self::Timeout => mock.timeout_dma_after(completed),
                Self::FailedStop => mock.fail_dma_stop_after(completed),
                Self::Panic => mock.panic_dma_after(completed),
            }
        }

        pub(crate) fn uncertain(self) -> bool {
            !matches!(self, Self::Timeout)
        }

        pub(crate) fn expect_failure<T>(self, f: impl FnOnce() -> Result<T>) {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
            if matches!(self, Self::Panic) {
                let payload = result.err().expect("DMA panic should propagate");
                assert_eq!(
                    payload.downcast_ref::<&str>().copied(),
                    Some("mock panic with DMA in flight")
                );
            } else {
                let error = result.unwrap().err().expect("DMA should fail");
                assert!(
                    matches!(&error, RuntimeError::Ioctl(e) if e.dma_uncertain() == self.uncertain()),
                    "{error}"
                );
            }
        }
    }

    pub(crate) fn assert_kv_reset_dma_fault(
        mock: &MockDevice,
        fault: DmaFault,
        mut reset: impl FnMut() -> Result<()>,
    ) {
        let before = mock.stats();
        fault.arm(mock, 1);
        fault.expect_failure(&mut reset);
        let after = mock.stats();
        assert_eq!(after.dma_writes, before.dma_writes + 1);
        assert_eq!(after.dma_inflight, usize::from(fault.uncertain()));
        if fault.uncertain() {
            let retry = reset().unwrap_err();
            assert!(retry.to_string().contains("poisoned"), "{retry}");
            let retry_stats = mock.stats();
            assert_eq!(retry_stats.dma_pin_attempts, after.dma_pin_attempts);
            assert_eq!(retry_stats.dma_writes, after.dma_writes);
            assert_eq!(retry_stats.dma_host_releases, before.dma_host_releases);
        } else {
            reset().unwrap();
        }
    }

    pub(crate) fn assert_kv_reset_teardown(mock: &MockDevice, fault: DmaFault) {
        let stats = mock.stats();
        if fault.uncertain() {
            assert_eq!(mock.ddr_free_attempts(), 0);
            assert_eq!(mock.active_ddr_allocations() as u64, stats.ddr_alloc_count);
        } else {
            assert_eq!(mock.active_ddr_allocations(), 0);
            assert_eq!(stats.dma_pin_count, stats.dma_unpin_count);
        }
    }

    fn assert_mxq_load_dma_fault(
        archive: &aries_mxq::MxqArchive<'_>,
        mode: CoreMode,
        blocker: bool,
        completed: usize,
    ) {
        use crate::memory::{DeviceFaultGuard, ImemTracker};
        for fault in DmaFault::CASES {
            let mock = Arc::new(MockDevice::with_strict_dma());
            if blocker {
                mock.alloc_ddr(65_536, 16, Some(ARIES_DRAM_BASE_ADDR))
                    .unwrap();
            }
            let guard = Arc::new(DeviceFaultGuard::new());
            fault.arm(&mock, completed);
            fault.expect_failure(|| {
                MxqMemoryPlan::load_with_profiler_and_fault_guard(
                    mock.clone(),
                    archive,
                    mode,
                    Arc::new(StageProfile::default()),
                    None,
                    "dma-test".into(),
                    guard.clone(),
                )
                // The first use uploads the IMEM bootstraps.
                .and_then(|plan| {
                    plan.ensure_imem_active(mock.as_ref(), None, 0, 1, &ImemTracker::new())?;
                    Ok(plan)
                })
            });
            let stats = mock.stats();
            assert_eq!(stats.dma_writes, completed as u64);
            assert_eq!(stats.dma_inflight, usize::from(fault.uncertain()));
            assert_eq!(guard.check("loading again").is_err(), fault.uncertain());
            assert_eq!(guard.try_quiesce(1).is_err(), fault.uncertain());
            let released = if fault.uncertain() {
                0
            } else {
                stats.ddr_alloc_count - u64::from(blocker)
            };
            assert_eq!(mock.ddr_free_attempts(), released);
            assert_eq!(stats.ddr_free_count, released);
            if !fault.uncertain() {
                assert_eq!(stats.dma_pin_count, stats.dma_unpin_count);
            }
        }
    }

    /// One frame in flight per unit runs the first slot of each and uploads its IMEM.
    fn run_each_unit_once(model: &Arc<LoadedModel>, units: usize) {
        let pending: Vec<_> = (0..units)
            .map(|_| model.submit_f32_pipelined(&[0.0; 48]).unwrap())
            .collect();
        for frame in pending {
            frame.wait_into(&mut [0.0; 8]).unwrap();
        }
    }

    fn mxq_load_fault_fixture(write: impl FnOnce(&std::path::Path)) -> Vec<u8> {
        let dir = std::env::temp_dir().join(format!(
            "aries-load-dma-{}-{}",
            std::process::id(),
            std::thread::current().name().unwrap()
        ));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("decoder.mxq");
        write(&path);
        let bytes = std::fs::read(path).unwrap();
        std::fs::remove_dir_all(dir).unwrap();
        bytes
    }

    #[test]
    fn dma_load_serial_raw_blob() {
        let bytes = mxq_load_fault_fixture(|path| write_test_mxq(path, 65_537));
        assert_mxq_load_dma_fault(
            &aries_mxq::MxqArchive::parse(&bytes).unwrap(),
            CoreMode::Single,
            false,
            0,
        );
    }

    #[test]
    fn dma_load_serial_relocated_blob() {
        let bytes = mxq_load_fault_fixture(write_relocatable_test_mxq);
        let mut archive = aries_mxq::MxqArchive::parse(&bytes).unwrap();
        archive.bundles[0].has_dynamic_seq = true; // Disable ping-pong.
        assert_mxq_load_dma_fault(&archive, CoreMode::Global8, true, 0);
    }

    #[test]
    fn dma_load_ping_pong_raw_blob() {
        let bytes = mxq_load_fault_fixture(write_relocatable_test_mxq);
        assert_mxq_load_dma_fault(
            &aries_mxq::MxqArchive::parse(&bytes).unwrap(),
            CoreMode::Global8,
            false,
            0,
        );
    }

    #[test]
    fn dma_load_ping_pong_relocated_blob() {
        let bytes = mxq_load_fault_fixture(write_relocatable_test_mxq);
        assert_mxq_load_dma_fault(
            &aries_mxq::MxqArchive::parse(&bytes).unwrap(),
            CoreMode::Global8,
            true,
            0,
        );
    }

    #[test]
    fn dma_load_mxqv8_instruction_blob() {
        let bytes = mxq_load_fault_fixture(|path| write_ax31_light_bundle(path.parent().unwrap()));
        assert_mxq_load_dma_fault(
            &aries_mxq::MxqArchive::parse(&bytes).unwrap(),
            CoreMode::Global8,
            false,
            1,
        );
    }

    #[test]
    fn dma_load_static_imem_bootstrap() {
        let bytes = mxq_load_fault_fixture(write_relocatable_test_mxq);
        let mut archive = aries_mxq::MxqArchive::parse(&bytes).unwrap();
        assert_mxq_load_dma_fault(&archive, CoreMode::Global8, false, 1);
        archive.bundles[0].has_dynamic_seq = true;
        assert_mxq_load_dma_fault(&archive, CoreMode::Global8, false, 1);
    }

    #[test]
    fn dma_load_mxqv8_variant_imem_bootstrap() {
        let bytes = mxq_load_fault_fixture(|path| write_ax31_light_bundle(path.parent().unwrap()));
        let mut archive = aries_mxq::MxqArchive::parse(&bytes).unwrap();
        assert_mxq_load_dma_fault(&archive, CoreMode::Global8, false, 3);
        for blob in &mut archive.bundles[0].instruction_blobs {
            blob.variant_id = None;
        }
        assert_mxq_load_dma_fault(&archive, CoreMode::Global8, false, 2);
    }

    mod edit_patches {
        include!("../../aries-mxq/testdata/edit_patches.rs");
    }

    /// Every mode of a plain `.mxq` with one broken patch, or with a damaged block, is refused
    /// before device memory is allocated.
    #[test]
    fn broken_patch_tables_and_blocks_are_refused_before_device_memory() {
        use edit_patches::{Fault, broken};
        let path = std::env::temp_dir().join(format!("aries_patch_rt_{}.mxq", std::process::id()));
        write_relocatable_test_mxq(&path);
        let good = std::fs::read(&path).unwrap();
        let archive = aries_mxq::MxqArchive::parse(&good).unwrap();
        let mut damaged = good.clone();
        damaged[archive.bundles[0].static_blobs[0].data_offset] ^= 1;
        let mut cases: Vec<(String, Vec<u8>, &str)> = [
            Fault::MissingAddress,
            Fault::MissingBank,
            Fault::Duplicate,
            Fault::PastEnd,
        ]
        .map(|f| (format!("{f:?}"), broken(&good, f), "relocation table"))
        .into();
        cases.push(("damaged".into(), damaged, "checksum mismatch"));
        for (what, bytes, want) in cases {
            std::fs::write(&path, bytes).unwrap();
            for mode in archive.supported_modes() {
                let mock = Arc::new(MockDevice::new());
                let rt = AriesRuntime::from_device(mock.clone());
                let err = rt.load_mxq(&path, Some(mode)).err().expect(&what);
                assert!(err.to_string().contains(want), "{what} {mode}: {err}");
                assert_eq!(mock.stats().ddr_alloc_count, 0, "{what} {mode}");
            }
        }
        std::fs::remove_file(path).unwrap();
    }

    /// Code under another block kind would be loaded without patches, so it is refused.
    #[test]
    fn code_under_another_block_kind_is_refused() {
        let path = std::env::temp_dir().join(format!("aries_label_{}.mxq", std::process::id()));
        write_relocatable_test_mxq(&path);
        let good = std::fs::read(&path).unwrap();
        for (from, to) in [
            (0xFF40u32, 0xFF44u32),
            (0xFF40, 0xFF99),
            (0xFF14, 0xFF40),
            (0xFF14, 0xFF99),
        ] {
            let mut bytes = good.clone();
            // A block starts with its kind and a location count of one.
            let head = [from.to_le_bytes(), 1u32.to_le_bytes()].concat();
            let blocks: Vec<usize> = (0..bytes.len() - 8)
                .filter(|&i| bytes[i..i + 8] == head)
                .collect();
            assert!(!blocks.is_empty());
            for i in blocks {
                bytes[i..i + 4].copy_from_slice(&to.to_le_bytes());
            }
            std::fs::write(&path, bytes).unwrap();
            let mock = Arc::new(MockDevice::new());
            let rt = AriesRuntime::from_device(mock.clone());
            let err = rt.load_mxq(&path, Some(CoreMode::Single)).err();
            let why = err.expect("must be refused").to_string();
            assert!(why.contains("UnmarkedCode"), "{from:x} as {to:x}: {why}");
            assert_eq!(mock.stats().ddr_alloc_count, 0);
        }
        std::fs::remove_file(path).unwrap();
    }

    /// A data block may have the address of a program of another core mode.
    #[test]
    fn data_at_the_address_of_another_modes_program_loads() {
        let path = std::env::temp_dir().join(format!("aries_shared_{}.mxq", std::process::id()));
        write_relocatable_test_mxq(&path);
        let mut bytes = std::fs::read(&path).unwrap();
        let archive = aries_mxq::MxqArchive::parse(&bytes).unwrap();
        let program = |mode| {
            let blobs = &archive.bundles[0].static_blobs;
            blobs
                .iter()
                .filter(|b| b.kind == aries_mxq::BlobKind::Instruction)
                .find(|b| b.addr_for_mode(mode).is_some())
                .unwrap()
        };
        // Turn the Multi program into weights of Single at the address of the Global4 program.
        let addr = program(CoreMode::Global4).locations[0].npu_addr;
        // Kind, location count, one 24-byte location with its address last, block length, data.
        let data = program(CoreMode::Multi).data_offset;
        bytes[data - 40..data - 36].copy_from_slice(&0xFF4Cu32.to_le_bytes());
        bytes[data - 28..data - 24].copy_from_slice(&0x20u32.to_le_bytes());
        bytes[data - 16..data - 8].copy_from_slice(&addr.to_le_bytes());
        std::fs::write(&path, bytes).unwrap();
        let rt = AriesRuntime::from_device(Arc::new(MockDevice::new()));
        rt.load_mxq(&path, Some(CoreMode::Single))
            .expect("must load");
        std::fs::remove_file(path).unwrap();
    }

    /// A file without a relocation table runs as the first model on the card and is refused as
    /// the second, where its programs would run on the first model's memory.
    #[test]
    fn a_model_without_a_table_loads_only_at_its_own_address() {
        use edit_patches::{Fault, broken};
        let dir = std::env::temp_dir();
        let movable = dir.join(format!("aries_movable_{}.mxq", std::process::id()));
        let fixed = dir.join(format!("aries_fixed_{}.mxq", std::process::id()));
        write_relocatable_test_mxq(&movable);
        let good = std::fs::read(&movable).unwrap();
        std::fs::write(&fixed, broken(&good, Fault::NoTable)).unwrap();
        for mode in aries_mxq::MxqArchive::parse(&good)
            .unwrap()
            .supported_modes()
        {
            let mock = Arc::new(MockDevice::new());
            let rt = AriesRuntime::from_device(mock.clone());
            let first = rt.load_mxq(&fixed, Some(mode)).expect("first model");
            assert_eq!(
                first.translate_addr(ARIES_DRAM_BASE_ADDR),
                ARIES_DRAM_BASE_ADDR
            );
            let held = mock.active_ddr_allocations();
            // A second model that can move loads beside it, one that cannot is refused.
            let second = rt.load_mxq(&movable, Some(mode)).expect("movable model");
            drop(second);
            let err = rt.load_mxq(&fixed, Some(mode)).err().expect("second model");
            assert!(
                err.to_string()
                    .contains("must be the first model on the card"),
                "{mode}: {err}"
            );
            assert_eq!(mock.active_ddr_allocations(), held, "{mode}");
            drop(first);
            rt.load_mxq(&fixed, Some(mode)).expect("first model again");
        }
        std::fs::remove_file(movable).unwrap();
        std::fs::remove_file(fixed).unwrap();
    }

    #[test]
    fn a16_o16_mxq_rejects_float_inference_and_preserves_raw_tiles() {
        let path = std::env::temp_dir().join(format!("aries_rt_a16_{}.mxq", std::process::id()));
        write_relocatable_test_mxq_with_a16(&path, true);
        let mock = Arc::new(MockDevice::new());
        let rt = AriesRuntime::from_device(mock.clone());
        let model = rt.load_mxq(&path, Some(CoreMode::Global8));
        std::fs::remove_file(path).unwrap();
        let model = model.expect("load A16/O16 MXQ");

        let require_a16_error = |error: Option<RuntimeError>| {
            assert!(matches!(
                error,
                Some(RuntimeError::InvalidConfig(message)) if message.contains("infer_raw")
                    && message.contains("pack-llm")
            ));
        };
        let input = [0.25; 64];
        let mut output = [0.0; 64];
        require_a16_error(model.infer_f32(&input, None, None).err());
        require_a16_error(model.infer_f32_into(&input, &mut output).err());
        require_a16_error(
            model
                .infer_f32_with_regs_into(&input, None, &[], &mut output)
                .err(),
        );
        require_a16_error(
            model
                .infer_multi_f32_with_regs(&[&input], None, None, &[], None)
                .err(),
        );
        require_a16_error(model.submit_f32_pipelined(&input).err());
        assert!(!model.supports_pipelined());
        assert!(!model.supports_greedy_i8_output());
        {
            let lease = model.acquire_session_lease().unwrap();
            require_a16_error(
                model
                    .infer_f32_with_regs_leased_into(&lease, &input, None, &[], &mut output)
                    .err(),
            );
            require_a16_error(
                model
                    .infer_multi_f32_with_regs_leased_into(
                        &lease,
                        &[&input],
                        None,
                        &[],
                        &mut output,
                    )
                    .err(),
            );
            require_a16_error(
                model
                    .infer_greedy_i8_with_regs_leased(&lease, &input, None, &[])
                    .err(),
            );
            require_a16_error(
                model
                    .infer_multi_greedy_i8_with_regs_leased(&lease, &[&input], None, &[])
                    .err(),
            );
        }

        let in_addr = model.translate_addr(ARIES_DRAM_BASE_ADDR);
        let out_addr = model.translate_addr(ARIES_DRAM_BASE_ADDR + 0x1000);
        mock.set_compute_hook(Arc::new(move |_, _, mem| {
            let mut tile = [0; 128];
            mem.read(in_addr, &mut tile);
            mem.write(out_addr, &tile);
        }));
        let raw = std::array::from_fn::<u8, 128, _>(|i| i as u8);
        assert!(matches!(
            model.infer_raw(&raw[..127]),
            Err(RuntimeError::InvalidConfig(message)) if message.contains("requires 128 bytes")
        ));
        assert_eq!(model.infer_raw(&raw).unwrap(), raw);
    }

    #[test]
    fn multi_replica_single_and_global4_with_mode_filtered_relocs() {
        let tmp =
            std::env::temp_dir().join(format!("aries_rt_test_replicas_{}.mxq", std::process::id()));
        write_relocatable_test_mxq(&tmp);

        let mock = Arc::new(MockDevice::new());
        let rt = AriesRuntime::from_device(mock.clone());

        // 1. Single mode allocates 16 bank-striped ping-pong arenas (8 local cores x 2 arenas)
        let single = rt
            .load_mxq(&tmp, Some(CoreMode::Single))
            .expect("load single");
        assert_eq!(single.memory_stats().replica_count, 8);
        assert_eq!(single.memory_stats().ping_pong_arenas, 16);
        assert_eq!(single.memory_stats().imem_blobs_loaded, 8);
        assert_eq!(mock.active_ddr_allocations(), 16);
        assert!(single.supports_pipelined());
        // Check Core 2 (seq 2, bank 1 -> 0x9) IMEM got L1=0x9 and L2=0x9 (relocated exactly once!)
        run_each_unit_once(&single, 8);
        let mut imem_s2 = [0u8; 64];
        mock.dma_read(0x1_0180_0000, &mut imem_s2).unwrap();
        let w2_lo = u32::from_le_bytes(imem_s2[16..20].try_into().unwrap());
        let w3_lo = u32::from_le_bytes(imem_s2[24..28].try_into().unwrap());
        assert_eq!(
            (w2_lo >> 8) & 0xF,
            0x9,
            "Single core 2 L1 bank nibble must be 0x9"
        );
        assert_eq!(w3_lo & 0xF, 0x9, "Single core 2 L2 bank nibble must be 0x9");

        // Verify zero-copy infer_f32_into AND depth-2 pipelined submit across 8 workers
        let input = vec![0.5f32; 4 * 4 * 3];
        let mut out_buf = vec![0.0f32; 8];
        let n = single
            .infer_f32_into(&input, &mut out_buf)
            .expect("infer_into");
        assert_eq!(n, 8);

        let shared_in: Arc<[f32]> = Arc::from(input.clone());
        let mut handles = Vec::new();
        for _ in 0..8 {
            let m = single.clone();
            let inp = shared_in.clone();
            handles.push(std::thread::spawn(move || {
                let mut ob = vec![0.0f32; 8];
                let mut prev: Option<PendingInfer> = None;
                for _ in 0..12 {
                    let cur = m.submit_f32_pipelined(&inp).expect("submit pipelined");
                    if let Some(p) = prev.replace(cur) {
                        assert_eq!(p.wait_into(&mut ob).expect("wait_into"), 8);
                    }
                }
                if let Some(p) = prev {
                    assert_eq!(p.wait_into(&mut ob).expect("wait_into tail"), 8);
                }
            }));
        }
        for h in handles {
            h.join().expect("single pipelined worker joined");
        }

        drop(single);
        assert_eq!(mock.active_ddr_allocations(), 0);

        // 2. Global4 mode allocates 4 bank-striped ping-pong arenas (2 clusters x 2 arenas on banks 0,2,1,3)
        let g4 = rt
            .load_mxq(&tmp, Some(CoreMode::Global4))
            .expect("load global4");
        assert_eq!(g4.memory_stats().replica_count, 2);
        assert_eq!(g4.memory_stats().ping_pong_arenas, 4);
        assert_eq!(g4.memory_stats().imem_blobs_loaded, 2);
        assert_eq!(mock.active_ddr_allocations(), 4);

        // Verify C1 IMEM (0x1_1880_0000, bank 2 -> 0xA) was patched ONCE by slot 19 (not slot 17!)
        run_each_unit_once(&g4, 2);
        let mut imem_c1 = [0u8; 64];
        mock.dma_read(0x1_1880_0000, &mut imem_c1).unwrap();
        let patched_lo = u32::from_le_bytes(imem_c1[8..12].try_into().unwrap());
        let patched_l1 = (u32::from_le_bytes(imem_c1[16..20].try_into().unwrap()) >> 8) & 0xF;
        let patched_l2 = u32::from_le_bytes(imem_c1[24..28].try_into().unwrap()) & 0xF;
        assert_eq!(
            patched_lo, 0x4000u32,
            "Bank 2 base offset lo must remain 0x4000"
        );
        assert_eq!(
            patched_l1, 0xA,
            "C1 L1 bank nibble must be 0xA (patched once, not doubled)"
        );
        assert_eq!(
            patched_l2, 0xA,
            "C1 L2 bank nibble must be 0xA (patched once, not doubled)"
        );
        assert_eq!(g4.infer_f32_into(&input, &mut out_buf).unwrap(), 8);
        let mut g4_handles = Vec::new();
        for _ in 0..8 {
            let m = g4.clone();
            let inp = shared_in.clone();
            g4_handles.push(std::thread::spawn(move || {
                let mut ob = vec![0.0f32; 8];
                for _ in 0..12 {
                    assert_eq!(m.infer_f32_into(&inp, &mut ob).unwrap(), 8);
                }
            }));
        }
        for h in g4_handles {
            h.join().expect("global4 worker joined");
        }

        drop(g4);
        assert_eq!(mock.active_ddr_allocations(), 0);

        // 3. Global8 mode allocates 2 bank-striped ping-pong arenas (banks 0 & 2) with mode-filtered slot-20 relocs
        let g8 = rt
            .load_mxq(&tmp, Some(CoreMode::Global8))
            .expect("load global8");
        assert_eq!(g8.memory_stats().replica_count, 1);
        assert_eq!(g8.memory_stats().ping_pong_arenas, 2);
        assert_eq!(mock.active_ddr_allocations(), 2);
        // Arena 1 (bank 2 -> delta_lo=0, bank_delta=2) patches L1 + L2 across 3 blobs = 6
        assert_eq!(g8.memory_stats().reloc_patches_applied, 6);
        let n = g8
            .infer_f32_into(&input, &mut out_buf)
            .expect("g8 infer_into");
        assert_eq!(n, 8);
        let r = g8.infer_f32(&input, None, None).expect("g8 infer_f32");
        assert_eq!(r.outputs[0].len(), 8);
        let mut g8_handles = Vec::new();
        for _ in 0..8 {
            let m = g8.clone();
            let inp = shared_in.clone();
            g8_handles.push(std::thread::spawn(move || {
                let mut ob = vec![0.0f32; 8];
                for _ in 0..12 {
                    assert_eq!(m.infer_f32_into(&inp, &mut ob).unwrap(), 8);
                }
            }));
        }
        for h in g8_handles {
            h.join().expect("global8 worker joined");
        }

        drop(g8);
        assert_eq!(mock.active_ddr_allocations(), 0);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn chunked_polled_pinned_buffer_roundtrip() {
        let mock = Arc::new(MockDevice::new());
        let ddr = mock.alloc_ddr(256 * 1024, 16, None).expect("alloc ddr");

        // 172,032 bytes = standard 224x256x3 ImageNet input (> 64 KiB poll threshold, <= 256 KiB)
        let len = 172_032usize;
        let mut wbuf =
            PinnedHostBuffer::new(mock.clone(), len, aries_ioctl::DmaDirection::ToDevice)
                .expect("pinned write buf");
        assert!(wbuf.is_pinned());
        assert_eq!(wbuf.pinned_chunk_count(), 3);
        assert_eq!(wbuf.as_slice().as_ptr() as usize % 4096, 0);

        for (i, b) in wbuf.as_mut_slice().iter_mut().enumerate() {
            *b = ((i.wrapping_mul(37) ^ (i >> 8)) & 0xFF) as u8;
        }
        wbuf.write_to_npu(ddr, len).expect("chunked write");
        let st_after_write = mock.stats();
        assert_eq!(st_after_write.dma_polled_ops, 3);
        assert_eq!(st_after_write.dma_irq_ops, 0);

        let mut rbuf =
            PinnedHostBuffer::new(mock.clone(), len, aries_ioctl::DmaDirection::FromDevice)
                .expect("pinned read buf");
        assert_eq!(rbuf.pinned_chunk_count(), 3);
        rbuf.read_from_npu(ddr, len).expect("chunked read");
        assert_eq!(rbuf.as_slice(), wbuf.as_slice());

        let st_after_read = mock.stats();
        assert_eq!(st_after_read.dma_polled_ops, 6);
        assert_eq!(st_after_read.dma_irq_ops, 0);

        drop(wbuf);
        drop(rbuf);
        mock.free_ddr(ddr).expect("free ddr");
    }

    #[test]
    fn chunked_polled_pinned_buffer_handles_lm_head_sized_transfers() {
        let mock = Arc::new(MockDevice::new());
        let len = 524_288usize; // 512 KiB (e.g. 262,144 vocab x 2 B O16 lm_head)
        let ddr = mock.alloc_ddr(len as u64, 16, None).expect("alloc ddr");

        let mut wbuf =
            PinnedHostBuffer::new(mock.clone(), len, aries_ioctl::DmaDirection::ToDevice)
                .expect("pinned write buf");
        assert!(wbuf.is_pinned());
        assert_eq!(wbuf.pinned_chunk_count(), 8);
        for (i, b) in wbuf.as_mut_slice().iter_mut().enumerate() {
            *b = ((i.wrapping_mul(131) ^ (i >> 9)) & 0xFF) as u8;
        }
        wbuf.write_to_npu(ddr, len).expect("chunked write");
        let st_after_write = mock.stats();
        assert_eq!(st_after_write.dma_polled_ops, 8);
        assert_eq!(st_after_write.dma_irq_ops, 0);

        let mut rbuf =
            PinnedHostBuffer::new(mock.clone(), len, aries_ioctl::DmaDirection::FromDevice)
                .expect("pinned read buf");
        assert_eq!(rbuf.pinned_chunk_count(), 8);
        rbuf.read_from_npu(ddr, len).expect("chunked read");
        assert_eq!(rbuf.as_slice(), wbuf.as_slice());

        let st_after_read = mock.stats();
        assert_eq!(st_after_read.dma_polled_ops, 16);
        assert_eq!(st_after_read.dma_irq_ops, 0);

        drop(wbuf);
        drop(rbuf);
        let st_final = mock.stats();
        assert_eq!(st_final.dma_pin_count, st_final.dma_unpin_count);
        mock.free_ddr(ddr).expect("free ddr");
    }

    #[test]
    fn chunked_polled_pinned_buffer_caps_registrations_at_16_for_unaligned_thresholds() {
        struct CustomThresholdDevice {
            inner: Arc<MockDevice>,
            threshold: u32,
        }
        impl AriesDevice for CustomThresholdDevice {
            fn backend_name(&self) -> &'static str {
                "custom-threshold-mock"
            }
            fn driver_info(&self) -> aries_ioctl::Result<aries_ioctl::DriverInfo> {
                self.inner.driver_info()
            }
            fn fast_info(&self) -> aries_ioctl::Result<Option<aries_ioctl::FastInfo>> {
                Ok(self.inner.fast_info()?.map(|mut fi| {
                    fi.poll_dma_threshold = self.threshold;
                    fi
                }))
            }
            fn telemetry(&self) -> aries_ioctl::Result<aries_ioctl::HardwareTelemetry> {
                self.inner.telemetry()
            }
            fn alloc_ddr(&self, s: u64, a: u8, f: Option<u64>) -> aries_ioctl::Result<u64> {
                self.inner.alloc_ddr(s, a, f)
            }
            fn free_ddr(&self, p: u64) -> aries_ioctl::Result<()> {
                self.inner.free_ddr(p)
            }
            fn dma_write(&self, a: u64, d: &[u8]) -> aries_ioctl::Result<()> {
                self.inner.dma_write(a, d)
            }
            fn dma_read(&self, a: u64, d: &mut [u8]) -> aries_ioctl::Result<()> {
                self.inner.dma_read(a, d)
            }
            fn dma_pin(
                &self,
                p: u64,
                s: u64,
                dir: aries_ioctl::DmaDirection,
            ) -> aries_ioctl::Result<()> {
                self.inner.dma_pin(p, s, dir)
            }
            fn dma_unpin(
                &self,
                p: u64,
                s: u64,
                dir: aries_ioctl::DmaDirection,
            ) -> aries_ioctl::Result<()> {
                self.inner.dma_unpin(p, s, dir)
            }
            fn lock_cores(
                &self,
                r: aries_ioctl::CoreSelection,
                m: aries_ioctl::LockCoreMode,
            ) -> aries_ioctl::Result<aries_ioctl::CoreLockGrant> {
                self.inner.lock_cores(r, m)
            }
            fn unlock_cores(&self, s: aries_ioctl::CoreSelection) -> aries_ioctl::Result<()> {
                self.inner.unlock_cores(s)
            }
            fn post_infer(&self, s: aries_ioctl::CoreSelection) -> aries_ioctl::Result<()> {
                self.inner.post_infer(s)
            }
            fn post_infer_cq(
                &self,
                s: aries_ioctl::CoreSelection,
                c: u32,
            ) -> aries_ioctl::Result<()> {
                self.inner.post_infer_cq(s, c)
            }
            fn wait_done(&self, s: aries_ioctl::CoreSelection, t: u64) -> aries_ioctl::Result<()> {
                self.inner.wait_done(s, t)
            }
            fn process_snapshots(&self) -> aries_ioctl::Result<Vec<aries_ioctl::ProcessInfo>> {
                self.inner.process_snapshots()
            }
        }

        // Unaligned thresholds (65,535 -> 61,440 B page chunk; 8,191 -> 4,096 B page chunk)
        // previously produced 18 and 32 registrations at 16 * threshold; hard 16-chunk cap must
        // keep registration counts <= 16 (falling back to 1 contiguous pin above 16 * chunk_cap).
        for &(threshold, len, expected_chunks) in &[
            (65_535u32, 65_535usize * 16, 1usize),
            (65_535u32, 61_440usize * 16, 16usize),
            (8_191u32, 8_191usize * 16, 1usize),
            (8_191u32, 4_096usize * 16, 16usize),
        ] {
            let mock = Arc::new(MockDevice::new());
            let dev: Arc<dyn AriesDevice> = Arc::new(CustomThresholdDevice {
                inner: mock.clone(),
                threshold,
            });
            let buf = PinnedHostBuffer::new(dev, len, aries_ioctl::DmaDirection::ToDevice).unwrap();
            assert_eq!(
                buf.pinned_chunk_count(),
                expected_chunks,
                "threshold={threshold} len={len}"
            );
            drop(buf);
            assert_eq!(mock.stats().dma_pin_count, mock.stats().dma_unpin_count);
        }
    }

    #[test]
    fn raw_inference_dma_panic_keeps_its_core_lease() {
        let path =
            std::env::temp_dir().join(format!("aries-raw-dma-panic-{}.mxq", std::process::id()));
        write_test_mxq(&path, 256);
        for completed in [0, 1] {
            let mock = Arc::new(MockDevice::with_strict_dma());
            let runtime = AriesRuntime::from_device(mock.clone());
            let model = runtime.load_mxq(&path, Some(CoreMode::Single)).unwrap();
            let fault = DmaFault::Panic;
            fault.arm(&mock, completed);
            fault.expect_failure(|| model.infer_raw(&[0; 192]));
            assert_eq!(mock.stats().infer_count, completed as u64);
            assert_eq!(mock.stats().dma_inflight, 1);
            let scheduler = CoreScheduler::new(mock.clone());
            assert!(matches!(
                scheduler.acquire(CoreMode::Single),
                Err(RuntimeError::Ioctl(aries_ioctl::IoctlError::CoreBusy))
            ));
            drop(model);
            drop(runtime);
            assert!(matches!(
                scheduler.acquire(CoreMode::Single),
                Err(RuntimeError::Ioctl(aries_ioctl::IoctlError::CoreBusy))
            ));
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn infer_raw_with_timeout_poisons_model_and_retains_core_lease_on_wait_timeout() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct WaitTimeoutDevice {
            inner: Arc<MockDevice>,
            post_calls: AtomicUsize,
            unlock_calls: AtomicUsize,
        }
        impl AriesDevice for WaitTimeoutDevice {
            fn backend_name(&self) -> &'static str {
                "wait-timeout-mock"
            }
            fn driver_info(&self) -> aries_ioctl::Result<aries_ioctl::DriverInfo> {
                self.inner.driver_info()
            }
            fn fast_info(&self) -> aries_ioctl::Result<Option<aries_ioctl::FastInfo>> {
                self.inner.fast_info()
            }
            fn telemetry(&self) -> aries_ioctl::Result<aries_ioctl::HardwareTelemetry> {
                self.inner.telemetry()
            }
            fn alloc_ddr(&self, s: u64, a: u8, f: Option<u64>) -> aries_ioctl::Result<u64> {
                self.inner.alloc_ddr(s, a, f)
            }
            fn free_ddr(&self, p: u64) -> aries_ioctl::Result<()> {
                self.inner.free_ddr(p)
            }
            fn dma_write(&self, a: u64, d: &[u8]) -> aries_ioctl::Result<()> {
                self.inner.dma_write(a, d)
            }
            fn dma_read(&self, a: u64, d: &mut [u8]) -> aries_ioctl::Result<()> {
                self.inner.dma_read(a, d)
            }
            fn lock_cores(
                &self,
                r: aries_ioctl::CoreSelection,
                m: aries_ioctl::LockCoreMode,
            ) -> aries_ioctl::Result<aries_ioctl::CoreLockGrant> {
                self.inner.lock_cores(r, m)
            }
            fn unlock_cores(&self, s: aries_ioctl::CoreSelection) -> aries_ioctl::Result<()> {
                self.unlock_calls.fetch_add(1, Ordering::SeqCst);
                self.inner.unlock_cores(s)
            }
            fn post_infer(&self, s: aries_ioctl::CoreSelection) -> aries_ioctl::Result<()> {
                self.post_calls.fetch_add(1, Ordering::SeqCst);
                self.inner.post_infer(s)
            }
            fn post_infer_cq(
                &self,
                s: aries_ioctl::CoreSelection,
                c: u32,
            ) -> aries_ioctl::Result<()> {
                self.inner.post_infer_cq(s, c)
            }
            fn wait_done(&self, _s: aries_ioctl::CoreSelection, t: u64) -> aries_ioctl::Result<()> {
                Err(aries_ioctl::IoctlError::Timeout { timeout_ms: t })
            }
            fn process_snapshots(&self) -> aries_ioctl::Result<Vec<aries_ioctl::ProcessInfo>> {
                self.inner.process_snapshots()
            }
        }

        let tmp = std::env::temp_dir().join(format!(
            "aries_rt_test_raw_timeout_{}.mxq",
            std::process::id()
        ));
        write_test_mxq(&tmp, 256);
        let mock = Arc::new(MockDevice::new());
        let dev = Arc::new(WaitTimeoutDevice {
            inner: mock.clone(),
            post_calls: AtomicUsize::new(0),
            unlock_calls: AtomicUsize::new(0),
        });
        let rt = AriesRuntime::from_device(dev.clone());
        let model = rt.load_mxq(&tmp, Some(CoreMode::Single)).unwrap();
        let allocs_loaded = mock.active_ddr_allocations();
        assert!(allocs_loaded > 0);

        let input = vec![1u8; 8 * 8 * 3];
        let err1 = model.infer_raw_with_timeout(&input, 50).unwrap_err();
        assert!(err1.to_string().contains("timed out") || err1.to_string().contains("Timeout"));
        assert_eq!(dev.post_calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            dev.unlock_calls.load(Ordering::SeqCst),
            0,
            "core lease must stay locked after post_infer + wait_done timeout"
        );

        let err2 = model.infer_raw_with_timeout(&input, 50).unwrap_err();
        assert!(
            err2.to_string().contains("poisoned"),
            "second call after timeout must fail closed as poisoned, got: {err2}"
        );
        assert_eq!(
            dev.post_calls.load(Ordering::SeqCst),
            1,
            "poisoned model must not issue a second post_infer"
        );
        // Dropping the model MUST NOT release the quarantined CoreLease OR free its DDR while the
        // runtime is still unquiesced, and reloading on the same runtime MUST remain blocked.
        drop(model);
        assert_eq!(
            dev.unlock_calls.load(Ordering::SeqCst),
            0,
            "dropping model after uncertain fault must not unlock quarantined core lease"
        );
        assert_eq!(
            mock.active_ddr_allocations(),
            allocs_loaded,
            "dropping model after uncertain fault must keep model DDR allocated while lease is held"
        );
        let reload_err = rt.load_mxq(&tmp, Some(CoreMode::Single)).err().unwrap();
        assert!(
            reload_err.to_string().contains("poisoned"),
            "reload on poisoned runtime must fail closed, got: {reload_err}"
        );
        assert_eq!(dev.post_calls.load(Ordering::SeqCst), 1);
        assert_eq!(mock.active_ddr_allocations(), allocs_loaded);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn pinned_buffer_rejects_dma_after_partial_unpin_until_full_cleanup() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        struct PartialUnpinDevice {
            inner: Arc<MockDevice>,
            fail_first_unpin: AtomicBool,
            unpin_attempts: AtomicUsize,
            dma_write_calls: AtomicUsize,
            dma_read_calls: AtomicUsize,
        }

        impl AriesDevice for PartialUnpinDevice {
            fn backend_name(&self) -> &'static str {
                "partial-unpin-mock"
            }
            fn driver_info(&self) -> aries_ioctl::Result<aries_ioctl::DriverInfo> {
                self.inner.driver_info()
            }
            fn fast_info(&self) -> aries_ioctl::Result<Option<aries_ioctl::FastInfo>> {
                let mut fi = self.inner.fast_info()?.unwrap();
                fi.poll_dma_threshold = 65_536;
                Ok(Some(fi))
            }
            fn telemetry(&self) -> aries_ioctl::Result<aries_ioctl::HardwareTelemetry> {
                self.inner.telemetry()
            }
            fn alloc_ddr(
                &self,
                size: u64,
                align_log2: u8,
                fixed_addr: Option<u64>,
            ) -> aries_ioctl::Result<u64> {
                self.inner.alloc_ddr(size, align_log2, fixed_addr)
            }
            fn free_ddr(&self, addr: u64) -> aries_ioctl::Result<()> {
                self.inner.free_ddr(addr)
            }
            fn lock_cores(
                &self,
                sel: aries_ioctl::CoreSelection,
                mode: aries_ioctl::LockCoreMode,
            ) -> aries_ioctl::Result<aries_ioctl::CoreLockGrant> {
                self.inner.lock_cores(sel, mode)
            }
            fn unlock_cores(&self, sel: aries_ioctl::CoreSelection) -> aries_ioctl::Result<()> {
                self.inner.unlock_cores(sel)
            }
            fn post_infer(&self, sel: aries_ioctl::CoreSelection) -> aries_ioctl::Result<()> {
                self.inner.post_infer(sel)
            }
            fn post_infer_cq(
                &self,
                sel: aries_ioctl::CoreSelection,
                cq: u32,
            ) -> aries_ioctl::Result<()> {
                self.inner.post_infer_cq(sel, cq)
            }
            fn wait_done(
                &self,
                sel: aries_ioctl::CoreSelection,
                timeout_ms: u64,
            ) -> aries_ioctl::Result<()> {
                self.inner.wait_done(sel, timeout_ms)
            }
            fn process_snapshots(&self) -> aries_ioctl::Result<Vec<aries_ioctl::ProcessInfo>> {
                self.inner.process_snapshots()
            }
            fn dma_write(&self, addr: u64, data: &[u8]) -> aries_ioctl::Result<()> {
                self.dma_write_calls.fetch_add(1, Ordering::SeqCst);
                self.inner.dma_write(addr, data)
            }
            fn dma_read(&self, addr: u64, data: &mut [u8]) -> aries_ioctl::Result<()> {
                self.dma_read_calls.fetch_add(1, Ordering::SeqCst);
                self.inner.dma_read(addr, data)
            }
            fn dma_pin(
                &self,
                vaddr: u64,
                len: u64,
                dir: aries_ioctl::DmaDirection,
            ) -> aries_ioctl::Result<()> {
                self.inner.dma_pin(vaddr, len, dir)
            }
            fn dma_unpin(
                &self,
                vaddr: u64,
                len: u64,
                dir: aries_ioctl::DmaDirection,
            ) -> aries_ioctl::Result<()> {
                let n = self.unpin_attempts.fetch_add(1, Ordering::SeqCst);
                if n == 0 && self.fail_first_unpin.load(Ordering::SeqCst) {
                    return Err(aries_ioctl::IoctlError::Timeout { timeout_ms: 1 });
                }
                self.inner.dma_unpin(vaddr, len, dir)
            }
            fn dma_write_pinned(
                &self,
                npu_addr: u64,
                host_vaddr: u64,
                off: u32,
                data: &[u8],
            ) -> aries_ioctl::Result<()> {
                self.dma_write_calls.fetch_add(1, Ordering::SeqCst);
                self.inner.dma_write_pinned(npu_addr, host_vaddr, off, data)
            }
            fn dma_read_pinned(
                &self,
                npu_addr: u64,
                host_vaddr: u64,
                off: u32,
                data: &mut [u8],
            ) -> aries_ioctl::Result<()> {
                self.dma_read_calls.fetch_add(1, Ordering::SeqCst);
                self.inner.dma_read_pinned(npu_addr, host_vaddr, off, data)
            }
        }

        // Exact G2-R2 reproducer: 3x 65,536 B chunks (196,608 B), fail first unpin while 2nd & 3rd
        // succeed -> BOTH write_to_npu and read_from_npu MUST fail with 0 DMA calls until cleanup.
        for dir in [
            aries_ioctl::DmaDirection::ToDevice,
            aries_ioctl::DmaDirection::FromDevice,
        ] {
            let mock = Arc::new(MockDevice::new());
            let dev = Arc::new(PartialUnpinDevice {
                inner: mock.clone(),
                fail_first_unpin: AtomicBool::new(true),
                unpin_attempts: AtomicUsize::new(0),
                dma_write_calls: AtomicUsize::new(0),
                dma_read_calls: AtomicUsize::new(0),
            });
            let ddr = mock.alloc_ddr(256 * 1024, 12, None).unwrap();
            let mut buf = PinnedHostBuffer::new(dev.clone(), 196_608, dir).unwrap();
            assert_eq!(buf.pinned_chunk_count(), 3);
            assert!(buf.is_pinned());

            assert!(buf.try_unpin().is_err());
            assert_eq!(buf.pinned_chunk_count(), 1);
            assert!(!buf.is_pinned());

            let w_err = buf.write_to_npu(ddr, 196_608).unwrap_err();
            assert!(w_err.to_string().contains("cleanup-only"), "{w_err}");
            let r_err = buf.read_from_npu(ddr, 196_608).unwrap_err();
            assert!(r_err.to_string().contains("cleanup-only"), "{r_err}");
            assert_eq!(dev.dma_write_calls.load(Ordering::SeqCst), 0);
            assert_eq!(dev.dma_read_calls.load(Ordering::SeqCst), 0);

            // Retry cleanup -> releases final chunk cleanly.
            dev.fail_first_unpin.store(false, Ordering::SeqCst);
            buf.try_unpin().unwrap();
            assert_eq!(buf.pinned_chunk_count(), 0);
            assert_eq!(mock.stats().dma_pin_count, mock.stats().dma_unpin_count);
        }
    }

    #[test]
    fn raw_infer_quarantines_ambiguous_post_or_device_loss_but_releases_stopped_dma() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Clone, Copy)]
        enum FaultMode {
            PostErrorAfterAccept,
            InputDmaTimeout,
            OutputDmaTimeout,
            InputDeviceRemoved,
            OutputDeviceRemoved,
        }

        struct RawFaultDevice {
            inner: Arc<MockDevice>,
            mode: FaultMode,
            posts: AtomicUsize,
            unlocks: AtomicUsize,
        }

        impl AriesDevice for RawFaultDevice {
            fn backend_name(&self) -> &'static str {
                "raw-fault-mock"
            }
            fn driver_info(&self) -> aries_ioctl::Result<aries_ioctl::DriverInfo> {
                self.inner.driver_info()
            }
            fn fast_info(&self) -> aries_ioctl::Result<Option<aries_ioctl::FastInfo>> {
                self.inner.fast_info()
            }
            fn telemetry(&self) -> aries_ioctl::Result<aries_ioctl::HardwareTelemetry> {
                self.inner.telemetry()
            }
            fn alloc_ddr(
                &self,
                size: u64,
                align_log2: u8,
                fixed_addr: Option<u64>,
            ) -> aries_ioctl::Result<u64> {
                self.inner.alloc_ddr(size, align_log2, fixed_addr)
            }
            fn free_ddr(&self, addr: u64) -> aries_ioctl::Result<()> {
                self.inner.free_ddr(addr)
            }
            fn lock_cores(
                &self,
                sel: aries_ioctl::CoreSelection,
                mode: aries_ioctl::LockCoreMode,
            ) -> aries_ioctl::Result<aries_ioctl::CoreLockGrant> {
                self.inner.lock_cores(sel, mode)
            }
            fn unlock_cores(&self, sel: aries_ioctl::CoreSelection) -> aries_ioctl::Result<()> {
                self.unlocks.fetch_add(1, Ordering::SeqCst);
                self.inner.unlock_cores(sel)
            }
            fn post_infer(&self, sel: aries_ioctl::CoreSelection) -> aries_ioctl::Result<()> {
                self.posts.fetch_add(1, Ordering::SeqCst);
                self.inner.post_infer(sel)?;
                if matches!(self.mode, FaultMode::PostErrorAfterAccept) {
                    return Err(aries_ioctl::IoctlError::Timeout { timeout_ms: 50 });
                }
                Ok(())
            }
            fn post_infer_cq(
                &self,
                sel: aries_ioctl::CoreSelection,
                cq: u32,
            ) -> aries_ioctl::Result<()> {
                self.inner.post_infer_cq(sel, cq)
            }
            fn wait_done(
                &self,
                sel: aries_ioctl::CoreSelection,
                timeout_ms: u64,
            ) -> aries_ioctl::Result<()> {
                self.inner.wait_done(sel, timeout_ms)
            }
            fn process_snapshots(&self) -> aries_ioctl::Result<Vec<aries_ioctl::ProcessInfo>> {
                self.inner.process_snapshots()
            }
            fn dma_write(&self, addr: u64, data: &[u8]) -> aries_ioctl::Result<()> {
                if data.len() == 8 * 8 * 3 {
                    match self.mode {
                        FaultMode::InputDmaTimeout => {
                            return Err(aries_ioctl::IoctlError::Timeout { timeout_ms: 50 });
                        }
                        FaultMode::InputDeviceRemoved => {
                            return Err(aries_ioctl::IoctlError::DeviceRemoved);
                        }
                        _ => {}
                    }
                }
                self.inner.dma_write(addr, data)
            }
            fn dma_read(&self, addr: u64, data: &mut [u8]) -> aries_ioctl::Result<()> {
                match self.mode {
                    FaultMode::OutputDmaTimeout => {
                        Err(aries_ioctl::IoctlError::Timeout { timeout_ms: 50 })
                    }
                    FaultMode::OutputDeviceRemoved => Err(aries_ioctl::IoctlError::DeviceRemoved),
                    _ => self.inner.dma_read(addr, data),
                }
            }
        }

        let tmp = std::env::temp_dir().join(format!(
            "aries_rt_test_raw_faults_{}.mxq",
            std::process::id()
        ));
        write_test_mxq(&tmp, 256);
        let input = vec![1u8; 8 * 8 * 3];

        for mode in [
            FaultMode::PostErrorAfterAccept,
            FaultMode::InputDmaTimeout,
            FaultMode::OutputDmaTimeout,
            FaultMode::InputDeviceRemoved,
            FaultMode::OutputDeviceRemoved,
        ] {
            let mock = Arc::new(MockDevice::new());
            let dev = Arc::new(RawFaultDevice {
                inner: mock.clone(),
                mode,
                posts: AtomicUsize::new(0),
                unlocks: AtomicUsize::new(0),
            });
            let rt = AriesRuntime::from_device(dev.clone());
            let model = rt.load_mxq(&tmp, Some(CoreMode::Single)).unwrap();
            let active_ddr = mock.active_ddr_allocations();
            assert_eq!(active_ddr, 1);
            if matches!(
                mode,
                FaultMode::InputDmaTimeout | FaultMode::OutputDmaTimeout
            ) {
                for attempt in 1..=2 {
                    assert!(matches!(
                        model.infer_raw_with_timeout(&input, 50),
                        Err(RuntimeError::Ioctl(aries_ioctl::IoctlError::Timeout { .. }))
                    ));
                    assert_eq!(dev.unlocks.load(Ordering::SeqCst), attempt);
                }
                drop(model);
                assert_eq!(mock.active_ddr_allocations(), 0);
                continue;
            }
            assert!(model.infer_raw_with_timeout(&input, 50).is_err());
            assert_eq!(dev.unlocks.load(Ordering::SeqCst), 0);
            assert_eq!(mock.active_ddr_allocations(), active_ddr);
            let posts_after_first = dev.posts.load(Ordering::SeqCst);
            assert!(model.infer_raw_with_timeout(&input, 50).is_err());
            assert_eq!(dev.posts.load(Ordering::SeqCst), posts_after_first);
            drop(model);
            assert_eq!(dev.unlocks.load(Ordering::SeqCst), 0);
            assert_eq!(
                mock.active_ddr_allocations(),
                active_ddr,
                "dropping model after uncertain fault must retain DDR alongside core lease"
            );
            assert!(rt.load_mxq(&tmp, Some(CoreMode::Single)).is_err());
            assert_eq!(mock.active_ddr_allocations(), active_ddr);
            // Dropping the poisoned runtime without confirmed completion + unlock MUST ALSO keep
            // both the locked core lease and the quarantined DDR allocated.
            drop(rt);
            assert_eq!(dev.unlocks.load(Ordering::SeqCst), 0);
            assert_eq!(
                mock.active_ddr_allocations(),
                active_ddr,
                "unquiesced runtime teardown must never free quarantined DDR"
            );
            assert!(
                mock.lock_cores(
                    aries_ioctl::CoreSelection::all(),
                    aries_ioctl::LockCoreMode::All
                )
                .is_err(),
                "unquiesced runtime teardown must keep faulted cores locked"
            );
        }
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn runtime_teardown_and_quiesce_never_free_ddr_when_wait_or_unlock_fails() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        struct TeardownFaultDevice {
            inner: Arc<MockDevice>,
            fail_post: AtomicBool,
            fail_wait: AtomicBool,
            fail_unlock: AtomicBool,
            fail_input_dma: AtomicBool,
            wait_calls: AtomicUsize,
            unlock_calls: AtomicUsize,
            free_calls: AtomicUsize,
        }

        impl AriesDevice for TeardownFaultDevice {
            fn backend_name(&self) -> &'static str {
                "teardown-fault-mock"
            }
            fn driver_info(&self) -> aries_ioctl::Result<aries_ioctl::DriverInfo> {
                self.inner.driver_info()
            }
            fn fast_info(&self) -> aries_ioctl::Result<Option<aries_ioctl::FastInfo>> {
                self.inner.fast_info()
            }
            fn telemetry(&self) -> aries_ioctl::Result<aries_ioctl::HardwareTelemetry> {
                self.inner.telemetry()
            }
            fn alloc_ddr(
                &self,
                size: u64,
                align_log2: u8,
                fixed_addr: Option<u64>,
            ) -> aries_ioctl::Result<u64> {
                self.inner.alloc_ddr(size, align_log2, fixed_addr)
            }
            fn free_ddr(&self, addr: u64) -> aries_ioctl::Result<()> {
                self.free_calls.fetch_add(1, Ordering::SeqCst);
                self.inner.free_ddr(addr)
            }
            fn lock_cores(
                &self,
                sel: aries_ioctl::CoreSelection,
                mode: aries_ioctl::LockCoreMode,
            ) -> aries_ioctl::Result<aries_ioctl::CoreLockGrant> {
                self.inner.lock_cores(sel, mode)
            }
            fn unlock_cores(&self, sel: aries_ioctl::CoreSelection) -> aries_ioctl::Result<()> {
                self.unlock_calls.fetch_add(1, Ordering::SeqCst);
                if self.fail_unlock.load(Ordering::SeqCst) {
                    return Err(aries_ioctl::IoctlError::Timeout { timeout_ms: 50 });
                }
                self.inner.unlock_cores(sel)
            }
            fn post_infer(&self, sel: aries_ioctl::CoreSelection) -> aries_ioctl::Result<()> {
                self.inner.post_infer(sel)?;
                if self.fail_post.load(Ordering::SeqCst) {
                    return Err(aries_ioctl::IoctlError::Timeout { timeout_ms: 50 });
                }
                Ok(())
            }
            fn post_infer_cq(
                &self,
                sel: aries_ioctl::CoreSelection,
                cq: u32,
            ) -> aries_ioctl::Result<()> {
                self.inner.post_infer_cq(sel, cq)
            }
            fn wait_done(
                &self,
                sel: aries_ioctl::CoreSelection,
                timeout_ms: u64,
            ) -> aries_ioctl::Result<()> {
                self.wait_calls.fetch_add(1, Ordering::SeqCst);
                if self.fail_wait.load(Ordering::SeqCst) {
                    return Err(aries_ioctl::IoctlError::Timeout { timeout_ms });
                }
                self.inner.wait_done(sel, timeout_ms)
            }
            fn process_snapshots(&self) -> aries_ioctl::Result<Vec<aries_ioctl::ProcessInfo>> {
                self.inner.process_snapshots()
            }
            fn dma_write(&self, addr: u64, data: &[u8]) -> aries_ioctl::Result<()> {
                if self.fail_input_dma.load(Ordering::SeqCst) && data.len() == 8 * 8 * 3 {
                    return Err(aries_ioctl::IoctlError::DeviceRemoved);
                }
                self.inner.dma_write(addr, data)
            }
            fn dma_write_fast(
                &self,
                addr: u64,
                data: &[u8],
                timeout_us: u32,
            ) -> aries_ioctl::Result<()> {
                if self.fail_input_dma.load(Ordering::SeqCst) && data.len() == 8 * 8 * 3 {
                    return Err(aries_ioctl::IoctlError::DeviceRemoved);
                }
                self.inner.dma_write_fast(addr, data, timeout_us)
            }
            fn dma_read(&self, addr: u64, data: &mut [u8]) -> aries_ioctl::Result<()> {
                self.inner.dma_read(addr, data)
            }
        }

        let tmp = std::env::temp_dir().join(format!(
            "aries_rt_test_teardown_quarantine_{}.mxq",
            std::process::id()
        ));
        write_test_mxq(&tmp, 256);
        let input = vec![1u8; 8 * 8 * 3];

        // 1. Failed unlock during explicit quiescence + subsequent runtime teardown:
        // DDR MUST remain allocated and cores MUST remain busy.
        {
            let mock = Arc::new(MockDevice::new());
            let dev = Arc::new(TeardownFaultDevice {
                inner: mock.clone(),
                fail_post: AtomicBool::new(true),
                fail_wait: AtomicBool::new(false),
                fail_unlock: AtomicBool::new(true),
                fail_input_dma: AtomicBool::new(false),
                wait_calls: AtomicUsize::new(0),
                unlock_calls: AtomicUsize::new(0),
                free_calls: AtomicUsize::new(0),
            });
            let rt = AriesRuntime::from_device(dev.clone());
            let model = rt.load_mxq(&tmp, Some(CoreMode::Single)).unwrap();
            assert_eq!(mock.active_ddr_allocations(), 1);
            assert!(model.infer_raw_with_timeout(&input, 50).is_err());
            drop(model);
            assert_eq!(mock.active_ddr_allocations(), 1);
            assert_eq!(dev.free_calls.load(Ordering::SeqCst), 0);

            assert!(
                rt.try_quiesce_quarantine(50).is_err(),
                "failed unlock_cores must fail quiescence and keep DDR quarantined"
            );
            assert_eq!(dev.wait_calls.load(Ordering::SeqCst), 1);
            assert_eq!(dev.unlock_calls.load(Ordering::SeqCst), 1);
            assert_eq!(dev.free_calls.load(Ordering::SeqCst), 0);
            assert_eq!(mock.active_ddr_allocations(), 1);
            assert!(
                mock.lock_cores(
                    aries_ioctl::CoreSelection::all(),
                    aries_ioctl::LockCoreMode::All
                )
                .is_err()
            );

            // Dropping the runtime after failed unlock must STILL not free quarantined DDR!
            drop(rt);
            assert_eq!(dev.free_calls.load(Ordering::SeqCst), 0);
            assert_eq!(mock.active_ddr_allocations(), 1);
            assert!(
                mock.lock_cores(
                    aries_ioctl::CoreSelection::all(),
                    aries_ioctl::LockCoreMode::All
                )
                .is_err()
            );
        }

        // 2. Failed wait_done during explicit quiescence: never calls unlock_cores or free_ddr.
        {
            let mock = Arc::new(MockDevice::new());
            let dev = Arc::new(TeardownFaultDevice {
                inner: mock.clone(),
                fail_post: AtomicBool::new(true),
                fail_wait: AtomicBool::new(true),
                fail_unlock: AtomicBool::new(false),
                fail_input_dma: AtomicBool::new(false),
                wait_calls: AtomicUsize::new(0),
                unlock_calls: AtomicUsize::new(0),
                free_calls: AtomicUsize::new(0),
            });
            let rt = AriesRuntime::from_device(dev.clone());
            let model = rt.load_mxq(&tmp, Some(CoreMode::Single)).unwrap();
            assert!(model.infer_raw_with_timeout(&input, 50).is_err());
            drop(model);
            assert!(rt.try_quiesce_quarantine(50).is_err());
            assert_eq!(dev.wait_calls.load(Ordering::SeqCst), 1);
            assert_eq!(dev.unlock_calls.load(Ordering::SeqCst), 0);
            assert_eq!(dev.free_calls.load(Ordering::SeqCst), 0);
            assert_eq!(mock.active_ddr_allocations(), 1);
            drop(rt);
            assert_eq!(dev.free_calls.load(Ordering::SeqCst), 0);
            assert_eq!(mock.active_ddr_allocations(), 1);
        }

        // 3. Confirmed wait_done + clean unlock_cores releases quarantined DDR cleanly,
        // and clean (unpoisoned) model + runtime teardown frees DDR normally.
        {
            let mock = Arc::new(MockDevice::new());
            let dev = Arc::new(TeardownFaultDevice {
                inner: mock.clone(),
                fail_post: AtomicBool::new(true),
                fail_wait: AtomicBool::new(false),
                fail_unlock: AtomicBool::new(false),
                fail_input_dma: AtomicBool::new(false),
                wait_calls: AtomicUsize::new(0),
                unlock_calls: AtomicUsize::new(0),
                free_calls: AtomicUsize::new(0),
            });
            let rt = AriesRuntime::from_device(dev.clone());
            let model = rt.load_mxq(&tmp, Some(CoreMode::Single)).unwrap();
            assert!(model.infer_raw_with_timeout(&input, 50).is_err());
            drop(model);
            assert_eq!(mock.active_ddr_allocations(), 1);
            rt.try_quiesce_quarantine(50)
                .expect("confirmed wait_done + clean unlock must release quarantine");
            assert_eq!(dev.wait_calls.load(Ordering::SeqCst), 1);
            assert_eq!(dev.unlock_calls.load(Ordering::SeqCst), 1);
            assert_eq!(dev.free_calls.load(Ordering::SeqCst), 1);
            assert_eq!(mock.active_ddr_allocations(), 0);

            // Clean reload + clean drop releases DDR normally.
            dev.fail_post.store(false, Ordering::SeqCst);
            let model2 = rt.load_mxq(&tmp, Some(CoreMode::Single)).unwrap();
            assert_eq!(mock.active_ddr_allocations(), 1);
            assert!(model2.infer_raw_with_timeout(&input, 50).is_ok());
            drop(model2);
            assert_eq!(mock.active_ddr_allocations(), 0);
            drop(rt);
            assert_eq!(mock.active_ddr_allocations(), 0);
        }

        // 4. Device loss during DMA cannot be quiesced in userspace. Keep DDR
        // allocated across both try_quiesce_quarantine and runtime drop.
        {
            let mock = Arc::new(MockDevice::new());
            let dev = Arc::new(TeardownFaultDevice {
                inner: mock.clone(),
                fail_post: AtomicBool::new(false),
                fail_wait: AtomicBool::new(false),
                fail_unlock: AtomicBool::new(false),
                fail_input_dma: AtomicBool::new(true),
                wait_calls: AtomicUsize::new(0),
                unlock_calls: AtomicUsize::new(0),
                free_calls: AtomicUsize::new(0),
            });
            let rt = AriesRuntime::from_device(dev.clone());
            let model = rt.load_mxq(&tmp, Some(CoreMode::Single)).unwrap();
            assert!(model.infer_raw_with_timeout(&input, 50).is_err());
            drop(model);
            assert!(rt.try_quiesce_quarantine(50).is_err());
            assert_eq!(dev.free_calls.load(Ordering::SeqCst), 0);
            assert_eq!(mock.active_ddr_allocations(), 1);
            drop(rt);
            assert_eq!(dev.free_calls.load(Ordering::SeqCst), 0);
            assert_eq!(mock.active_ddr_allocations(), 1);
        }

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn standalone_batched_o8_partial_tile_raw_infer_reads_full_padded_planar_bytes() {
        // Reproduces G2-R2 & G2-R3 standalone O8 partial-tile raw readback across BOTH
        // PlanarTileMajor and RowMajor input layouts (with and without explicit out_layout):
        // Single W8, M=4, K=64, N=65, O8 -> DDR has 512 B with [1,2,3,4] at offsets 256,320,384,448.
        let tmp = std::env::temp_dir().join(format!(
            "aries_rt_test_o8_partial_{}.mxq",
            std::process::id()
        ));
        let mp_str = |b: &mut Vec<u8>, s: &str| {
            b.push(0xa0 | (s.len() as u8));
            b.extend_from_slice(s.as_bytes());
        };

        for &(act_layout, out_layout) in &[
            ("PlanarTileMajor", None),
            ("RowMajor", None),
            ("RowMajor", Some("PlanarPerOcTile")),
        ] {
            let mut out = Vec::new();
            out.extend_from_slice(&MXQ_MAGIC);
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&7u16.to_le_bytes());
            out.extend_from_slice(&3u32.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.push(4);
            out.push(1);
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&0x0808_0065u32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());

            let mut mp = Vec::new();
            mp.push(0x82); // map(2): info, provenance
            mp_str(&mut mp, "info");
            mp.push(0x80);
            mp_str(&mut mp, "provenance");
            mp.push(if out_layout.is_some() { 0x83 } else { 0x82 });
            mp_str(&mut mp, "batched_m");
            mp.push(4);
            mp_str(&mut mp, "act_layout");
            mp_str(&mut mp, act_layout);
            if let Some(ol) = out_layout {
                mp_str(&mut mp, "out_layout");
                mp_str(&mut mp, ol);
            }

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
            out.extend_from_slice(&1i16.to_le_bytes());
            out.extend_from_slice(&1u16.to_le_bytes());
            out.extend_from_slice(&0x20u32.to_le_bytes());
            out.extend_from_slice(&MXQ_SENTINEL);
            out.extend_from_slice(&MXQ_SENTINEL);

            let in_orig = ARIES_DRAM_BASE_ADDR;
            let out_orig = ARIES_DRAM_BASE_ADDR + 0x1000;
            let write_tensor =
                |buf: &mut Vec<u8>, tag: &[u8; 4], name: &[u8], addr: u64, lch: u32, pch: u32| {
                    buf.extend_from_slice(tag);
                    buf.extend_from_slice(&1u32.to_le_bytes());
                    buf.extend_from_slice(&(name.len() as u32).to_le_bytes());
                    buf.extend_from_slice(name);
                    buf.extend_from_slice(&1u32.to_le_bytes());
                    buf.extend_from_slice(&1i16.to_le_bytes());
                    buf.extend_from_slice(&1u16.to_le_bytes());
                    buf.extend_from_slice(&0x20u32.to_le_bytes());
                    buf.extend_from_slice(&0x3fu32.to_le_bytes());
                    buf.extend_from_slice(&0u32.to_le_bytes());
                    buf.extend_from_slice(&addr.to_le_bytes());
                    buf.extend_from_slice(&0u64.to_le_bytes());
                    buf.extend_from_slice(&0u32.to_le_bytes());
                    buf.extend_from_slice(&7u16.to_le_bytes());
                    buf.extend_from_slice(&1u16.to_le_bytes());
                    for d in [4u32, 1, lch, 4, 1, lch, 4, 1, pch] {
                        buf.extend_from_slice(&d.to_le_bytes());
                    }
                    for d in [-1i32, -1, -1] {
                        buf.extend_from_slice(&d.to_le_bytes());
                    }
                    buf.extend_from_slice(&0u32.to_le_bytes());
                    let sc = 1.0f32.to_le_bytes();
                    buf.extend_from_slice(&sc);
                    buf.extend_from_slice(&mxq_byte_sum(&sc).to_le_bytes());
                    buf.extend_from_slice(&0u32.to_le_bytes());
                    buf.extend_from_slice(&MXQ_SENTINEL);
                    buf.extend_from_slice(&MXQ_SENTINEL);
                };
            write_tensor(&mut out, b"@IPT", b"in", in_orig, 64, 64);
            write_tensor(&mut out, b"@OPT", b"out", out_orig, 65, 128);

            for tag in [b"@SQL", b"@BIN", b"@RMI", b"@CAD", b"@RLC"] {
                out.extend_from_slice(tag);
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&MXQ_SENTINEL);
            }
            out.extend_from_slice(&MXQ_SENTINEL);
            let csum = mxq_byte_sum(&out);
            out.extend_from_slice(&csum.to_le_bytes());
            std::fs::write(&tmp, &out).unwrap();

            let mock = Arc::new(MockDevice::new());
            let rt = AriesRuntime::from_device(mock.clone());
            let model = rt.load_mxq(&tmp, Some(CoreMode::Single)).unwrap();
            let out_phy = model.translate_addr(out_orig);
            mock.set_compute_hook(Arc::new(move |_sel, _req, mem| {
                let mut tile_out = vec![0u8; 512];
                tile_out[256] = 1;
                tile_out[320] = 2;
                tile_out[384] = 3;
                tile_out[448] = 4;
                mem.write(out_phy, &tile_out);
            }));

            let got = model.infer_raw_with_timeout(&vec![0u8; 256], 1000).unwrap();
            assert_eq!(
                got.len(),
                512,
                "act_layout={act_layout} out_layout={out_layout:?} must return full padded 512 B planar output"
            );
            assert_eq!([got[256], got[320], got[384], got[448]], [1, 2, 3, 4]);
        }
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn ping_pong_rejects_incomplete_submit_counts_and_blocks_reuse() {
        use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

        struct BadSubmitCountDevice {
            inner: Arc<MockDevice>,
            ret_count: AtomicU32,
            submits: AtomicUsize,
        }

        impl AriesDevice for BadSubmitCountDevice {
            fn backend_name(&self) -> &'static str {
                "bad-submit-count-mock"
            }
            fn driver_info(&self) -> aries_ioctl::Result<aries_ioctl::DriverInfo> {
                self.inner.driver_info()
            }
            fn fast_info(&self) -> aries_ioctl::Result<Option<aries_ioctl::FastInfo>> {
                self.inner.fast_info()
            }
            fn telemetry(&self) -> aries_ioctl::Result<aries_ioctl::HardwareTelemetry> {
                self.inner.telemetry()
            }
            fn alloc_ddr(
                &self,
                size: u64,
                align_log2: u8,
                fixed_addr: Option<u64>,
            ) -> aries_ioctl::Result<u64> {
                self.inner.alloc_ddr(size, align_log2, fixed_addr)
            }
            fn free_ddr(&self, addr: u64) -> aries_ioctl::Result<()> {
                self.inner.free_ddr(addr)
            }
            fn lock_cores(
                &self,
                sel: aries_ioctl::CoreSelection,
                mode: aries_ioctl::LockCoreMode,
            ) -> aries_ioctl::Result<aries_ioctl::CoreLockGrant> {
                self.inner.lock_cores(sel, mode)
            }
            fn unlock_cores(&self, sel: aries_ioctl::CoreSelection) -> aries_ioctl::Result<()> {
                self.inner.unlock_cores(sel)
            }
            fn post_infer(&self, sel: aries_ioctl::CoreSelection) -> aries_ioctl::Result<()> {
                self.inner.post_infer(sel)
            }
            fn post_infer_cq(
                &self,
                sel: aries_ioctl::CoreSelection,
                cq: u32,
            ) -> aries_ioctl::Result<()> {
                self.inner.post_infer_cq(sel, cq)
            }
            fn wait_done(
                &self,
                sel: aries_ioctl::CoreSelection,
                timeout_ms: u64,
            ) -> aries_ioctl::Result<()> {
                self.inner.wait_done(sel, timeout_ms)
            }
            fn process_snapshots(&self) -> aries_ioctl::Result<Vec<aries_ioctl::ProcessInfo>> {
                self.inner.process_snapshots()
            }
            fn submit_batch(&self, _ops: &[aries_ioctl::CqBatchOp]) -> aries_ioctl::Result<u32> {
                self.submits.fetch_add(1, Ordering::SeqCst);
                Ok(self.ret_count.load(Ordering::SeqCst))
            }
            fn dma_write(&self, addr: u64, data: &[u8]) -> aries_ioctl::Result<()> {
                self.inner.dma_write(addr, data)
            }
            fn dma_read(&self, addr: u64, data: &mut [u8]) -> aries_ioctl::Result<()> {
                self.inner.dma_read(addr, data)
            }
        }

        let tmp = std::env::temp_dir().join(format!(
            "aries_rt_test_pp_bad_submit_{}.mxq",
            std::process::id()
        ));
        write_relocatable_test_mxq(&tmp);

        for bad_count in [0u32, 2u32] {
            // 1. Synchronous ping-pong `infer_f32_into`
            let mock_sync = Arc::new(MockDevice::new());
            let dev_sync = Arc::new(BadSubmitCountDevice {
                inner: mock_sync.clone(),
                ret_count: AtomicU32::new(bad_count),
                submits: AtomicUsize::new(0),
            });
            let rt_sync = AriesRuntime::from_device(dev_sync.clone());
            let model_sync = rt_sync.load_mxq(&tmp, Some(CoreMode::Single)).unwrap();
            assert!(model_sync.supports_pipelined());
            let pp_ddr_sync = mock_sync.active_ddr_allocations();
            assert!(pp_ddr_sync > 0);
            let input = vec![0.1f32; model_sync.input_descs()[0].logical_elements()];
            let mut out = vec![0.0f32; model_sync.output_descs()[0].logical_elements()];
            assert!(
                model_sync.infer_f32_into(&input, &mut out).is_err(),
                "infer_f32_into must fail closed on submit_batch Ok({bad_count})"
            );
            assert_eq!(dev_sync.submits.load(Ordering::SeqCst), 1);
            assert!(
                model_sync.infer_f32_into(&input, &mut out).is_err(),
                "poisoned runtime must block reuse after Ok({bad_count})"
            );
            assert_eq!(dev_sync.submits.load(Ordering::SeqCst), 1);
            drop(model_sync);
            assert_eq!(
                mock_sync.active_ddr_allocations(),
                pp_ddr_sync,
                "dropping ping-pong model after uncertain submit_batch must retain DDR"
            );

            // 2. Async pipelined `submit_f32_pipelined(...).wait_into(...)`
            let mock_async = Arc::new(MockDevice::new());
            let dev_async = Arc::new(BadSubmitCountDevice {
                inner: mock_async.clone(),
                ret_count: AtomicU32::new(bad_count),
                submits: AtomicUsize::new(0),
            });
            let rt_async = AriesRuntime::from_device(dev_async.clone());
            let model_async = rt_async.load_mxq(&tmp, Some(CoreMode::Single)).unwrap();
            let pp_ddr_async = mock_async.active_ddr_allocations();
            let pending = model_async.submit_f32_pipelined(&input).unwrap();
            assert!(
                pending.wait_into(&mut out).is_err(),
                "submit_f32_pipelined.wait_into must fail closed on submit_batch Ok({bad_count})"
            );
            assert_eq!(dev_async.submits.load(Ordering::SeqCst), 1);
            assert!(
                model_async.submit_f32_pipelined(&input).is_err(),
                "poisoned runtime must block subsequent submit_f32_pipelined"
            );
            assert_eq!(dev_async.submits.load(Ordering::SeqCst), 1);
            drop(model_async);
            assert_eq!(
                mock_async.active_ddr_allocations(),
                pp_ddr_async,
                "dropping async ping-pong model after uncertain submit_batch must retain DDR"
            );
        }
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn per_region_axi4_alignment_relocation() {
        let tmp = std::env::temp_dir().join(format!(
            "aries_rt_test_region_align_{}.mxq",
            std::process::id()
        ));
        let mut out = Vec::new();
        out.extend_from_slice(&MXQ_MAGIC);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&7u16.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.push(4);
        out.push(1);
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0xA116_0001u32.to_le_bytes());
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
        out.extend_from_slice(&1i16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0x20u32.to_le_bytes()); // Single
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);

        let in_orig = ARIES_DRAM_BASE_ADDR;
        let out_orig = ARIES_DRAM_BASE_ADDR + 0x1000;
        let wt_orig = ARIES_DRAM_BASE_ADDR + 0x2340; // Misaligned 0x340 weight region (64 KiB)
        let instr_orig = ARIES_DRAM_BASE_ADDR + 0x12340; // Instruction blob

        // @IPT: 4x4x3
        out.extend_from_slice(b"@IPT");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(b"img");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&1i16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0x20u32.to_le_bytes());
        out.extend_from_slice(&0x3fu32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&in_orig.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&7u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        for d in [4u32, 4, 3, 4, 4, 3, 4, 4, 3] {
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

        // @OPT: 1x1x8
        out.extend_from_slice(b"@OPT");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(b"out");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&1i16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0x20u32.to_le_bytes());
        out.extend_from_slice(&0x3fu32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&out_orig.to_le_bytes());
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
        out.extend_from_slice(&sc);
        out.extend_from_slice(&mxq_byte_sum(&sc).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);

        out.extend_from_slice(b"@SQL");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);

        // @BIN: three test blobs (weights, instructions, IMEM bootstrap)
        out.extend_from_slice(b"@BIN");
        out.extend_from_slice(&3u32.to_le_bytes());

        let wt_data = vec![0x5Au8; 65_536];
        let mut instr_data = vec![0u8; 64];
        // Word 1 holds wt_orig lo + 0x100 inner offset; Word 2 holds L1 bank=0x8
        instr_data[8..12].copy_from_slice(&((wt_orig as u32) + 0x100).to_le_bytes());
        instr_data[16..20].copy_from_slice(&0x0000_0800u32.to_le_bytes());
        // MOVI r8, then a DMA from r8 with length r4.
        let (movi, dma) = (0x2000_0008u32, 0x0c04_0020u32);
        instr_data[12..16].copy_from_slice(&movi.to_le_bytes());
        instr_data[20..24].copy_from_slice(&dma.to_le_bytes());
        let mut imem_data = vec![0u8; 64];
        imem_data[8..12].copy_from_slice(&(instr_orig as u32).to_le_bytes());
        imem_data[16..20].copy_from_slice(&0x0000_0800u32.to_le_bytes());
        imem_data[12..16].copy_from_slice(&movi.to_le_bytes());
        imem_data[20..24].copy_from_slice(&dma.to_le_bytes());

        for (bid, addr, payload) in [
            (0xFF4Cu32, wt_orig, wt_data.as_slice()),
            (0xFF40u32, instr_orig, instr_data.as_slice()),
            (0xFF14u32, 0x1_0080_0000u64, imem_data.as_slice()),
        ] {
            out.extend_from_slice(&bid.to_le_bytes());
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&1i16.to_le_bytes());
            out.extend_from_slice(&1u16.to_le_bytes());
            out.extend_from_slice(&0x20u32.to_le_bytes());
            out.extend_from_slice(&0x3fu32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&addr.to_le_bytes());
            out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
            out.extend_from_slice(payload);
            out.extend_from_slice(&mxq_byte_sum(payload).to_le_bytes());
            out.extend_from_slice(&MXQ_SENTINEL);
        }
        out.extend_from_slice(&MXQ_SENTINEL);

        out.extend_from_slice(b"@RMI");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(b"@CAD");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);

        // @RLC: 2 groups (instr + IMEM), sharing the 4 non-overlapping regions
        let push_regs = |out: &mut Vec<u8>| {
            out.extend_from_slice(&4u32.to_le_bytes());
            for (a, sz, k) in [
                (in_orig, 4096u64, 1u32),
                (out_orig, 4096u64, 2u32),
                (wt_orig, 65_536u64, 5u32),
                (instr_orig, 64u64, 6u32),
            ] {
                out.extend_from_slice(&a.to_le_bytes());
                out.extend_from_slice(&sz.to_le_bytes());
                out.extend_from_slice(&k.to_le_bytes());
                out.extend_from_slice(&MXQ_SENTINEL);
            }
        };
        out.extend_from_slice(b"@RLC");
        out.extend_from_slice(&2u32.to_le_bytes());
        // Group 0: patches wt_orig in instr_orig
        push_regs(&mut out);
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&wt_orig.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&instr_orig.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        // Group 1: patches instr_orig in IMEM
        push_regs(&mut out);
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&instr_orig.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&0x1_0080_0000u64.to_le_bytes());
        out.extend_from_slice(&0x10u32.to_le_bytes());

        std::fs::write(&tmp, out).expect("write region align mxq");

        let mock = Arc::new(MockDevice::new());
        let rt = AriesRuntime::from_device(mock.clone());
        let model = rt
            .load_mxq(&tmp, Some(CoreMode::Single))
            .expect("load aligned");

        // Replica 0 (Bank 0) should relocate wt_orig (0x2340) to 64 KiB boundary (0x8_0001_0000)!
        let wt_new = model.translate_addr(wt_orig);
        assert_eq!(
            wt_new & 0xFFFF,
            0,
            "64 KiB weight region must be 64 KiB aligned"
        );
        assert_eq!(wt_new, ARIES_DRAM_BASE_ADDR + 0x10000);

        let instr_new = model.translate_addr(instr_orig);
        assert_eq!(
            instr_new & 0xFFF,
            0,
            "instruction region must be 4 KiB aligned"
        );
        assert_eq!(instr_new, ARIES_DRAM_BASE_ADDR + 0x20000);

        // Verify Bank 0 instruction word 1 was patched to wt_new_lo + 0x100 = 0x10100!
        let mut read_instr = [0u8; 64];
        mock.dma_read(instr_new, &mut read_instr).unwrap();
        let w1_lo = u32::from_le_bytes(read_instr[8..12].try_into().unwrap());
        assert_eq!(w1_lo, 0x10100u32);

        // Verify weights actually landed at aligned wt_new (0x5A fill)
        let mut wt_head = [0u8; 16];
        mock.dma_read(wt_new, &mut wt_head).unwrap();
        assert_eq!(wt_head, [0x5Au8; 16]);

        // Verify Core 2 (Bank 1 -> 0x9) IMEM got relocated instr_new_lo + L1 bank 0x9!
        run_each_unit_once(&model, 8);
        let mut imem_c2 = [0u8; 64];
        mock.dma_read(0x1_0180_0000, &mut imem_c2).unwrap();
        let imem_w1 = u32::from_le_bytes(imem_c2[8..12].try_into().unwrap());
        let imem_l1 = (u32::from_le_bytes(imem_c2[16..20].try_into().unwrap()) >> 8) & 0xF;
        assert_eq!(imem_w1, 0x20000u32);
        assert_eq!(imem_l1, 0x9);

        drop(model);
        assert_eq!(mock.active_ddr_allocations(), 0);
        let _ = std::fs::remove_file(&tmp);
    }

    pub(crate) struct Ax31Fixture(pub(crate) std::path::PathBuf);

    impl Ax31Fixture {
        pub(crate) fn new() -> Self {
            let dir = Self(std::env::temp_dir().join(format!(
                "aries-ax31-dma-{}-{}",
                std::process::id(),
                std::thread::current().name().unwrap()
            )));
            std::fs::create_dir(&dir.0).unwrap();
            write_ax31_light_bundle(&dir.0);
            dir
        }
    }

    impl Drop for Ax31Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn write_ax31_light_bundle(dir: &std::path::Path) {
        // Synthetic multi-bank (Bank 0 + Bank 1 > 4 GiB address span) A.X-3.1-Light-profile
        // MXQv8 decoder verifying MHA (kv_heads == attn_heads), bos=0, dual EOS (27 + 0),
        // ByteLevel use_regex=true array merges with Korean + chat tokens, and multi-bank DDR.
        let bank0 = ARIES_DRAM_BASE_ADDR;
        let bank1 = ARIES_DRAM_BASE_ADDR + aries_mxq::ARIES_DRAM_BANK_BYTES;
        let hidden = 64usize;
        let vocab = 128usize;

        // 1. config.json + generation_config.json mirroring skt/A.X-3.1-Light structure
        std::fs::write(
            dir.join("config.json"),
            serde_json::json!({
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "hidden_size": hidden,
                "vocab_size": vocab,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "max_position_embeddings": 1024,
                "bos_token_id": 0,
                "eos_token_id": 0,
                "core_mode": "global8",
                "max_batch_size": 1,
                "target_device": "aries-rb",
                "npu_prefill_chunk_size": { "global8": 128 }
            })
            .to_string(),
        )
        .unwrap();
        std::fs::write(
            dir.join("generation_config.json"),
            serde_json::json!({ "bos_token_id": 0, "eos_token_id": 27, "pad_token_id": 1 })
                .to_string(),
        )
        .unwrap();

        // 2. ByteLevel use_regex=true tokenizer.json with array merges + A.X-3.1 special tokens
        let mut vocab_map = serde_json::Map::new();
        vocab_map.insert("<|endoftext|>".into(), serde_json::json!(0));
        vocab_map.insert("<|pad|>".into(), serde_json::json!(1));
        vocab_map.insert("<|user|>".into(), serde_json::json!(8));
        vocab_map.insert("<|assistant|>".into(), serde_json::json!(10));
        vocab_map.insert("<|im_start|>".into(), serde_json::json!(25));
        vocab_map.insert("<|im_end|>".into(), serde_json::json!(27));
        let mut alphabet = [char::default(); 256];
        let mut extra = 256u32;
        for (b, slot) in alphabet.iter_mut().enumerate() {
            let cp = match b {
                33..=126 | 161..=172 | 174..=255 => b as u32,
                _ => {
                    let c = extra;
                    extra += 1;
                    c
                }
            };
            *slot = char::from_u32(cp).unwrap();
        }
        // Map ASCII printable 'A'..'Z', 'a'..'z', space, and UTF-8 bytes for "한" (0xED,0x95,0x9C)
        let mut next_id = 32u32;
        for byte in [
            b' ', b'H', b'i', b'a', b'b', b'c', 0xED, 0x95, 0x9C, 0xEA, 0xB5, 0xAD,
        ] {
            vocab_map.insert(
                alphabet[byte as usize].to_string(),
                serde_json::json!(next_id),
            );
            next_id += 1;
        }
        let han_tok = format!("{}{}", alphabet[0xED], alphabet[0x95]);
        vocab_map.insert(han_tok.clone(), serde_json::json!(next_id));
        next_id += 1;
        let hi_tok = "Hi".to_owned();
        vocab_map.insert(hi_tok, serde_json::json!(next_id));

        std::fs::write(
            dir.join("tokenizer.json"),
            serde_json::json!({
                "version": "1.0",
                "normalizer": null,
                "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
                "post_processor": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": false, "use_regex": true},
                "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
                "added_tokens": [
                    {"id": 0, "content": "<|endoftext|>", "special": true},
                    {"id": 8, "content": "<|user|>", "special": true},
                    {"id": 10, "content": "<|assistant|>", "special": true},
                    {"id": 25, "content": "<|im_start|>", "special": true},
                    {"id": 27, "content": "<|im_end|>", "special": true}
                ],
                "model": {
                    "type": "BPE",
                    "vocab": vocab_map,
                    "merges": [[alphabet[0xED].to_string(), alphabet[0x95].to_string()], ["H", "i"]],
                    "ignore_merges": false,
                    "byte_fallback": false
                }
            })
            .to_string(),
        )
        .unwrap();

        // 3. BF16 model.safetensors [128, 64]
        let payload = vec![0u8; vocab * hidden * 2];
        let st_hdr = serde_json::json!({
            "model.embed_tokens.weight": {
                "dtype": "BF16",
                "shape": [vocab, hidden],
                "data_offsets": [0, payload.len()]
            }
        })
        .to_string();
        let mut st = (st_hdr.len() as u64).to_le_bytes().to_vec();
        st.extend_from_slice(st_hdr.as_bytes());
        st.extend_from_slice(&payload);
        std::fs::write(dir.join("model.safetensors"), st).unwrap();

        // 4. Multi-bank MXQv8 decoder.mxq: @IPT/@OPT in Bank 0, weights & @CAD KV in Bank 1!
        let mut out = Vec::new();
        out.extend_from_slice(&MXQ_MAGIC);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&8u16.to_le_bytes()); // MXQv8
        out.extend_from_slice(&3u32.to_le_bytes()); // aries-rb
        out.extend_from_slice(&0u16.to_le_bytes());
        out.push(5);
        out.push(1);
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0xA310_0001u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        let mp = vec![0x81, 0xa4, b'i', b'n', b'f', b'o', 0x80];
        out.extend_from_slice(b"@MMA");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&0x1FE0u32.to_le_bytes());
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

        let write_loc = |buf: &mut Vec<u8>, addr: u64| {
            buf.extend_from_slice(&1u32.to_le_bytes());
            buf.extend_from_slice(&(-2i16).to_le_bytes());
            buf.extend_from_slice(&1u16.to_le_bytes());
            buf.extend_from_slice(&0x04u32.to_le_bytes());
            buf.extend_from_slice(&0x3fu32.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&addr.to_le_bytes());
        };

        // @IPT in Bank 0 (0x8_0000_0000)
        out.extend_from_slice(b"@IPT");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&6u32.to_le_bytes());
        out.extend_from_slice(b"embeds");
        write_loc(&mut out, bank0);
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&0x89u32.to_le_bytes());
        out.extend_from_slice(&7u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        for d in [
            1u32,
            1,
            hidden as u32,
            1,
            1,
            hidden as u32,
            1,
            1,
            hidden as u32,
        ] {
            out.extend_from_slice(&d.to_le_bytes());
        }
        for d in [-1i32, 0, -1] {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes());
        let s0 = out.len();
        for _ in 0..hidden {
            out.extend_from_slice(&0.01f32.to_le_bytes());
        }
        let sck = mxq_byte_sum(&out[s0..]);
        out.extend_from_slice(&sck.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);

        // @OPT in Bank 0 (0x8_0001_0000)
        out.extend_from_slice(b"@OPT");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&6u32.to_le_bytes());
        out.extend_from_slice(b"logits");
        write_loc(&mut out, bank0 + 0x10000);
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&7u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        for d in [
            1u32,
            1,
            vocab as u32,
            1,
            1,
            vocab as u32,
            1,
            1,
            vocab as u32,
        ] {
            out.extend_from_slice(&d.to_le_bytes());
        }
        for d in [-1i32, -1, -1] {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes());
        let os = 0.25f32.to_le_bytes();
        out.extend_from_slice(&os);
        out.extend_from_slice(&mxq_byte_sum(&os).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);

        out.extend_from_slice(b"@SQL");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);

        // @BIN: weight blob placed in BANK 1 (0x9_0000_0000) -> proves > 4 GiB multi-bank!
        let wt = vec![0x33u8; 4096];
        out.extend_from_slice(b"@BIN");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&0xFF4Cu32.to_le_bytes());
        write_loc(&mut out, bank1);
        out.extend_from_slice(&(wt.len() as u64).to_le_bytes());
        out.extend_from_slice(&wt);
        out.extend_from_slice(&mxq_byte_sum(&wt).to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);

        // @RMI: standard LLM slots (id=1->2, id=2->3, id=16->0, id=17->1)
        out.extend_from_slice(b"@RMI");
        out.extend_from_slice(&4u32.to_le_bytes());
        for (id, idx) in [(1u32, 2u32), (2, 3), (16, 0), (17, 1)] {
            out.extend_from_slice(&id.to_le_bytes());
            out.extend_from_slice(&idx.to_le_bytes());
            out.extend_from_slice(&1.0f32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&MXQ_SENTINEL);
        }
        out.extend_from_slice(&MXQ_SENTINEL);

        // @CAD: 2 MHA KV buffers placed in BANK 1 (64 KiB each = 1024 ctx * 64 width)
        out.extend_from_slice(b"@CAD");
        out.extend_from_slice(&2u32.to_le_bytes());
        for (idx, name) in [(0u64, "mha_l0_k"), (1u64, "mha_l0_v")] {
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&(name.len() as u32).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&65536u64.to_le_bytes());
            out.extend_from_slice(&1u32.to_le_bytes());
            write_loc(&mut out, bank1 + 0x10000 + idx * 0x10000);
            out.extend_from_slice(&0u64.to_le_bytes());
            out.extend_from_slice(&MXQ_SENTINEL);
        }
        out.extend_from_slice(&MXQ_SENTINEL);

        // @INB: decode (variant 0) + prefill (variant 1) across Bank 1 instructions + Global8 IMEM
        out.extend_from_slice(b"@INB");
        out.extend_from_slice(&6u32.to_le_bytes());
        for vid in 0u32..2 {
            for (kind, cluster, addr) in [
                (0xFF40u32, 1u16, bank1 + 0x40000 + u64::from(vid) * 0x1000),
                (0xFF14, 1, 0x1_0880_0000),
                (0xFF14, 2, 0x1_1880_0000),
            ] {
                let payload_b = [0x11u8 + vid as u8; 64];
                out.extend_from_slice(&kind.to_le_bytes());
                out.extend_from_slice(&1u32.to_le_bytes());
                out.extend_from_slice(&(-2i16).to_le_bytes());
                out.extend_from_slice(&cluster.to_le_bytes());
                out.extend_from_slice(&0x04u32.to_le_bytes());
                out.extend_from_slice(&0x3fu32.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&addr.to_le_bytes());
                out.extend_from_slice(&(payload_b.len() as u64).to_le_bytes());
                out.extend_from_slice(&payload_b);
                out.extend_from_slice(&mxq_byte_sum(&payload_b).to_le_bytes());
                out.extend_from_slice(&MXQ_SENTINEL);
                out.extend_from_slice(&0u64.to_le_bytes()); // 0 regions + 0 patches
                out.extend_from_slice(&vid.to_le_bytes());
            }
        }
        out.extend_from_slice(&MXQ_SENTINEL);

        // @IVG: Global8 decode (seq==1) + dynamic prefill_cache_le_4096 (cache<=3072)
        out.extend_from_slice(b"@IVG");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&0x84u32.to_le_bytes());
        out.extend_from_slice(&2u32.to_le_bytes());
        for (vname, vidx, cond_type, axis, bound) in [
            ("decode", 0u32, 3u32, 0x2001u32, 1u64),
            ("prefill_cache_le_4096", 1u32, 8u32, 2u32, 3072u64),
        ] {
            out.extend_from_slice(&(vname.len() as u32).to_le_bytes());
            out.extend_from_slice(vname.as_bytes());
            out.extend_from_slice(&vidx.to_le_bytes());
            for _ in 0..4 {
                out.extend_from_slice(&0u32.to_le_bytes());
            }
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&cond_type.to_le_bytes());
            out.extend_from_slice(&axis.to_le_bytes());
            out.extend_from_slice(&5u32.to_le_bytes());
            out.extend_from_slice(&bound.to_le_bytes());
            out.extend_from_slice(&MXQ_SENTINEL);
            out.extend_from_slice(&MXQ_SENTINEL);
            out.extend_from_slice(&MXQ_SENTINEL);
        }
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);
        let checksum = mxq_byte_sum(&out[..20]).wrapping_add(mxq_byte_sum(&out[24..]));
        out[20..24].copy_from_slice(&checksum.to_le_bytes());
        std::fs::write(dir.join("decoder.mxq"), out).unwrap();
    }

    #[test]
    fn ax31_light_multibank_mha_and_tokenizer_readiness() {
        let dir = std::env::temp_dir().join(format!("aries_ax31_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_ax31_light_bundle(&dir);

        let bank0 = ARIES_DRAM_BASE_ADDR;
        let bank1 = bank0 + aries_mxq::ARIES_DRAM_BANK_BYTES;
        let mock = Arc::new(MockDevice::new());
        let rt = AriesRuntime::from_device(mock.clone());
        let mut runner = LlmRunner::load(&rt, &dir, Some(CoreMode::Global8))
            .expect("load multi-bank A.X-3.1-Light profile");

        // Verify BOTH Bank 0 and Bank 1 DDR regions were allocated!
        assert_eq!(mock.active_ddr_allocations(), 2);
        assert_eq!(runner.kv_cache().regions[0].addr, bank1 + 0x10000);

        // Verify Korean + A.X-3.1 chat special token encoding
        let enc = runner
            .encode_prompt("<|im_start|><|user|>한국 Hi<|im_end|><|im_start|><|assistant|>")
            .expect("encode Korean chat prompt");
        assert_eq!(enc[0], 25); // <|im_start|>
        assert_eq!(enc[1], 8); // <|user|>
        assert_eq!(enc[enc.len() - 3], 27); // <|im_end|>
        assert_eq!(enc[enc.len() - 2], 25); // <|im_start|>
        assert_eq!(enc[enc.len() - 1], 10); // <|assistant|>

        // Verify generation emits one token then stops cleanly on generation_config EOS 27 (<|im_end|>)
        let step = std::sync::atomic::AtomicUsize::new(0);
        let out_addr = runner.model().translate_addr(bank0 + 0x10000);
        mock.set_compute_hook(Arc::new(move |_sel, _cq, mem| {
            let n = step.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let mut logits = [0u8; 128];
            logits[if n == 0 { 45 } else { 27 }] = 100;
            mem.write(out_addr, &logits);
        }));
        let res = runner
            .generate(
                "<|im_start|><|user|>Hi<|im_end|><|im_start|><|assistant|>",
                &GenerationParams {
                    max_new_tokens: 8,
                    temperature: 0.0,
                    ..GenerationParams::default()
                },
            )
            .expect("generate multi-bank A.X-3.1-Light");
        assert_eq!(res.generated_tokens, vec![45, 27]);

        drop(runner);
        assert_eq!(mock.active_ddr_allocations(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn tag_imem(base: &[u8], marker: u8) -> Vec<u8> {
        let mut raw = base.to_vec();
        let archive = aries_mxq::MxqArchive::parse(base).unwrap();
        for b in archive.bundles[0]
            .static_blobs
            .iter()
            .filter(|b| b.kind == aries_mxq::BlobKind::ImemBootstrap)
        {
            // Leave the relocation words at bytes 8..32 intact.
            let off = b.data_offset;
            let len = b.data_len;
            raw[off] = marker;
            let ck = mxq_byte_sum(&raw[off..off + len]);
            raw[off + len..off + len + 4].copy_from_slice(&ck.to_le_bytes());
        }
        let file_ck = mxq_byte_sum(&raw[..20]).wrapping_add(mxq_byte_sum(&raw[24..]));
        raw[20..24].copy_from_slice(&file_ck.to_le_bytes());
        raw
    }

    fn assert_imem_recovers_after_confirmed_timeout(ping_pong: bool, completed: usize) {
        let raw = mxq_load_fault_fixture(write_relocatable_test_mxq);
        let mock = Arc::new(MockDevice::with_strict_dma());
        let executed = Arc::new(std::sync::Mutex::new(Vec::new()));
        let observed = executed.clone();
        mock.set_compute_hook(Arc::new(move |_, _, mem| {
            let mut markers = [0; 2];
            for (marker, core) in markers.iter_mut().zip([0, 5]) {
                mem.read(
                    core_seq_to_imem_addr(core).unwrap(),
                    std::slice::from_mut(marker),
                );
            }
            observed.lock().unwrap().push(markers);
        }));

        let mode = CoreMode::Global8;
        let tracker = memory::ImemTracker::new();
        let load = |uid, marker| {
            let tagged = tag_imem(&raw, marker);
            let mut archive = aries_mxq::MxqArchive::parse(&tagged).unwrap();
            archive.bundles[0].has_dynamic_seq = !ping_pong;
            let plan = MxqMemoryPlan::load(
                mock.clone(),
                &archive,
                mode,
                uid,
                &tracker,
                Arc::new(StageProfile::default()),
            )
            .unwrap();
            assert_eq!(plan.ping_pong_pool().is_some(), ping_pong);
            plan
        };
        let model_a = load(1, 0xA5);
        let model_b = load(2, 0x5A);
        let scheduler = CoreScheduler::new(mock.clone());
        let lease = scheduler.acquire_topology(mode, &model_a.topology).unwrap();
        let activate = |plan: &MxqMemoryPlan, uid| {
            plan.ensure_imem_active(mock.as_ref(), None, lease.primary_core(), uid, &tracker)
        };
        let run_a = || {
            activate(&model_a, 1).unwrap();
            mock.post_infer(lease.dispatch_selection()).unwrap();
            mock.wait_done(lease.dispatch_selection(), 100).unwrap();
        };

        run_a();
        mock.timeout_partial_dma_write_after(completed);
        let error = activate(&model_b, 2).unwrap_err();
        assert!(matches!(
            error,
            RuntimeError::Ioctl(aries_ioctl::IoctlError::Sys { errno, .. })
                if std::io::Error::from_raw_os_error(errno).kind() == std::io::ErrorKind::TimedOut
        ));
        assert_eq!(mock.stats().dma_inflight, 0);
        let writes_before_a = mock.stats().dma_writes;
        run_a();
        run_a();
        assert_eq!(*executed.lock().unwrap(), vec![[0xA5, 0xA5]; 3]);
        assert_eq!(
            mock.stats().dma_writes - writes_before_a,
            (completed + 1) as u64
        );
    }

    #[test]
    fn static_imem_recovers_after_first_blob_times_out() {
        assert_imem_recovers_after_confirmed_timeout(false, 0);
    }

    #[test]
    fn static_imem_recovers_after_second_blob_times_out() {
        assert_imem_recovers_after_confirmed_timeout(false, 1);
    }

    #[test]
    fn ping_pong_imem_recovers_after_first_blob_times_out() {
        assert_imem_recovers_after_confirmed_timeout(true, 0);
    }

    #[test]
    fn ping_pong_imem_recovers_after_second_blob_times_out() {
        assert_imem_recovers_after_confirmed_timeout(true, 1);
    }

    /// One mock card, the files of models A and B, and the first program byte of every core that
    /// a run dispatched.
    struct SharedCard {
        mock: Arc<MockDevice>,
        dir: std::path::PathBuf,
        ran: Arc<std::sync::Mutex<Vec<Vec<u8>>>>,
    }

    const MODEL_A: u8 = 0xA5;
    const MODEL_B: u8 = 0x5A;

    impl SharedCard {
        fn new(name: &str) -> Self {
            let raw = mxq_load_fault_fixture(write_relocatable_test_mxq);
            let dir =
                std::env::temp_dir().join(format!("aries-card-{name}-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            for marker in [MODEL_A, MODEL_B] {
                std::fs::write(dir.join(format!("{marker}.mxq")), tag_imem(&raw, marker)).unwrap();
            }
            let mock = Arc::new(MockDevice::new());
            let ran = Arc::new(std::sync::Mutex::new(Vec::new()));
            let log = ran.clone();
            mock.set_compute_hook(Arc::new(move |sel, _, mem| {
                let programs = (0..10).filter(|&core| sel.cores[core]).map(|core| {
                    let mut marker = [0];
                    mem.read(memory::core_seq_to_imem_addr(core).unwrap(), &mut marker);
                    marker[0]
                });
                log.lock().unwrap().push(programs.collect());
            }));
            Self { mock, dir, ran }
        }

        fn load(&self, rt: &AriesRuntime, marker: u8, mode: CoreMode) -> Arc<LoadedModel> {
            rt.load_mxq(self.dir.join(format!("{marker}.mxq")), Some(mode))
                .unwrap()
        }

        /// Run `model` once and return the number of program uploads.
        fn run(&self, model: &LoadedModel, marker: u8) -> u64 {
            let before = self.mock.stats().dma_writes;
            model.infer_f32_into(&[0.25; 48], &mut [0.0; 8]).unwrap();
            let programs = self.ran.lock().unwrap().pop().unwrap();
            assert!(
                programs.iter().all(|&p| p == marker),
                "model {marker:#x} ran {programs:x?}"
            );
            self.mock.stats().dma_writes - before - 1
        }
    }

    impl Drop for SharedCard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    fn assert_two_runtimes_run_their_own_programs(name: &str, mode: CoreMode) {
        for run_before_second_load in [false, true] {
            let card = SharedCard::new(name);
            let [rt_a, rt_b] = [(); 2].map(|()| AriesRuntime::from_device(card.mock.clone()));
            let a = card.load(&rt_a, MODEL_A, mode);
            if run_before_second_load {
                card.run(&a, MODEL_A);
            }
            let b = card.load(&rt_b, MODEL_B, mode);
            for _ in 0..2 {
                card.run(&a, MODEL_A);
                card.run(&b, MODEL_B);
            }
        }
    }

    #[test]
    fn two_runtimes_run_their_own_single_programs() {
        assert_two_runtimes_run_their_own_programs("two-single", CoreMode::Single);
    }

    #[test]
    fn two_runtimes_run_their_own_global4_programs() {
        assert_two_runtimes_run_their_own_programs("two-global4", CoreMode::Global4);
    }

    #[test]
    fn two_runtimes_run_their_own_global8_programs() {
        assert_two_runtimes_run_their_own_programs("two-global8", CoreMode::Global8);
    }

    /// The pack runners lock all cores themselves and never tell the runtime what they uploaded.
    #[test]
    fn a_plain_model_runs_its_own_program_after_a_pack_process() {
        for mode in [CoreMode::Single, CoreMode::Global4, CoreMode::Global8] {
            let card = SharedCard::new("pack");
            let rt = AriesRuntime::from_device(card.mock.clone());
            let model = card.load(&rt, MODEL_A, mode);
            card.run(&model, MODEL_A);
            let all = aries_ioctl::CoreSelection::all();
            card.mock
                .lock_cores(all, aries_ioctl::LockCoreMode::All)
                .unwrap();
            for core in 0..10 {
                let addr = memory::core_seq_to_imem_addr(core).unwrap();
                card.mock.dma_write(addr, &[MODEL_B; 64]).unwrap();
            }
            card.mock.unlock_cores(all).unwrap();
            card.run(&model, MODEL_A);
        }
    }

    /// The highest previous count of the last grant is runtime A's own, although runtime B used
    /// cluster 0 since A did.
    #[test]
    fn a_grant_with_one_foreign_cluster_uploads_only_there() {
        let card = SharedCard::new("one-cluster");
        let [rt_a, rt_b] = [(); 2].map(|()| AriesRuntime::from_device(card.mock.clone()));
        let a = card.load(&rt_a, MODEL_A, CoreMode::Global8);
        let b = card.load(&rt_b, MODEL_B, CoreMode::Global4);
        card.run(&a, MODEL_A);
        card.run(&b, MODEL_B);
        let cluster_1 = ScheduleTopology::ClusterPool(vec![5]);
        drop(
            rt_a.scheduler()
                .acquire_topology(CoreMode::Global4, &cluster_1)
                .unwrap(),
        );
        assert_eq!(card.run(&a, MODEL_A), 1);
        assert_eq!(card.run(&a, MODEL_A), 0);
    }

    /// Neither another runtime nor the same one may touch program memory of leased cores, and a
    /// load must not wait for them.
    #[test]
    fn a_load_leaves_the_programs_of_leased_cores_alone() {
        for same_runtime in [false, true] {
            let card = SharedCard::new("leased");
            let [rt_a, rt_b] = [(); 2].map(|()| AriesRuntime::from_device(card.mock.clone()));
            let a = card.load(&rt_a, MODEL_A, CoreMode::Global8);
            card.run(&a, MODEL_A);
            let programs = || {
                [0, 5].map(|core| {
                    let mut marker = [0];
                    let addr = memory::core_seq_to_imem_addr(core).unwrap();
                    card.mock.dma_read(addr, &mut marker).unwrap();
                    marker[0]
                })
            };
            let lease = a.acquire_session_lease().unwrap();
            let b = card.load(
                if same_runtime { &rt_a } else { &rt_b },
                MODEL_B,
                CoreMode::Global8,
            );
            assert_eq!(programs(), [MODEL_A; 2]);
            a.infer_f32_with_regs_leased_into(&lease, &[0.25; 48], None, &[], &mut [0.0; 8])
                .unwrap();
            assert_eq!(card.ran.lock().unwrap().pop().unwrap(), [MODEL_A; 2]);
            drop(lease);
            card.run(&b, MODEL_B);
        }
    }

    /// The totals of v0.3.0, which uploaded each program once while loading, are upper bounds.
    #[test]
    fn a_single_runtime_uploads_programs_no_more_often_than_v0_3_0() {
        let total = |steps: &[(u8, CoreMode)], repeat: usize| {
            let card = SharedCard::new("uploads");
            let rt = AriesRuntime::from_device(card.mock.clone());
            let mut models: Vec<((u8, CoreMode), Arc<LoadedModel>)> = Vec::new();
            for &(marker, mode) in steps {
                if models.iter().all(|m| m.0 != (marker, mode)) {
                    models.push(((marker, mode), card.load(&rt, marker, mode)));
                }
            }
            let mut runs = Vec::new();
            for step in steps.iter().cycle().take(steps.len() * repeat) {
                let model = &models.iter().find(|m| m.0 == *step).unwrap().1;
                runs.push(card.run(model, step.0));
            }
            (card.mock.stats().dma_writes, runs)
        };
        use CoreMode::{Global4, Global8, Single};
        // Per mode: DMA writes of v0.3.0 and of this version for one model, then for two.
        for (mode, uploads, one, two) in [
            (Single, 1, (27, 20), (59, 43)),
            (Global4, 1, (9, 8), (23, 19)),
            (Global8, 2, (7, 7), (24, 20)),
        ] {
            // v0.3.0: no upload in the first run, but one per program while loading.
            let (writes, runs) = total(&[(MODEL_A, mode)], 3);
            assert_eq!((writes, runs), (one.1, vec![uploads, 0, 0]), "{mode:?}");
            let (writes, runs) = total(&[(MODEL_A, mode), (MODEL_B, mode), (MODEL_A, mode)], 2);
            let switches = [1, 1, 1, 0, 1, 1].map(|n| n * uploads);
            assert_eq!((writes, runs), (two.1, switches.to_vec()), "{mode:?}");
            assert!(one.1 <= one.0 && two.1 <= two.0);
        }
        // Grants of different sizes leave the cores with different counts. v0.3.0: 61 writes and
        // the same uploads per run.
        let mixed = [Global8, Single, Global4, Single, Single, Global8, Global4];
        let (writes, runs) = total(&mixed.map(|mode| (MODEL_A, mode)), 2);
        assert_eq!(writes, 49);
        assert_eq!(runs, [2, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1]);
    }

    fn read_imem(mock: &MockDevice, core: usize) -> [u8; 64] {
        let mut program = [0; 64];
        mock.dma_read(memory::core_seq_to_imem_addr(core).unwrap(), &mut program)
            .unwrap();
        program
    }

    #[test]
    fn two_runtimes_keep_static_and_ping_pong_slot_programs_apart() {
        let raw = mxq_load_fault_fixture(write_relocatable_test_mxq);
        let mode = CoreMode::Global8;
        for ping_pong in [false, true] {
            let mock = Arc::new(MockDevice::new());
            let sides = [MODEL_A, MODEL_B].map(|marker| {
                let tagged = tag_imem(&raw, marker);
                let mut archive = aries_mxq::MxqArchive::parse(&tagged).unwrap();
                archive.bundles[0].has_dynamic_seq = !ping_pong;
                let tracker = Arc::new(memory::ImemTracker::new());
                let profile = Arc::new(StageProfile::default());
                let plan = MxqMemoryPlan::load(mock.clone(), &archive, mode, 1, &tracker, profile)
                    .unwrap();
                assert_eq!(plan.ping_pong_pool().is_some(), ping_pong);
                let scheduler =
                    CoreScheduler::new(mock.clone()).with_imem_tracker(Arc::clone(&tracker));
                (plan, scheduler, tracker)
            });
            for core in [0, 5] {
                assert_eq!(read_imem(&mock, core), [0; 64], "a load wrote IMEM");
            }
            let mut programs = std::collections::BTreeMap::new();
            let steps = [
                (0, 0),
                (1, 0),
                (0, 0),
                (0, 1),
                (1, 1),
                (0, 1),
                (0, 1),
                (1, 0),
                (0, 0),
            ];
            for (side, slot) in steps {
                let (plan, scheduler, tracker) = &sides[side];
                let lease = scheduler.acquire_topology(mode, &plan.topology).unwrap();
                let slot = if let Some(pool) = plan.ping_pong_pool() {
                    pool.activate(mock.as_ref(), slot, 1, tracker).unwrap();
                    slot
                } else {
                    plan.ensure_imem_active(mock.as_ref(), None, 0, 1, tracker)
                        .unwrap();
                    0
                };
                drop(lease);
                let loaded = [0, 5].map(|core| read_imem(&mock, core));
                assert_eq!(loaded[0][0], [MODEL_A, MODEL_B][side]);
                assert_eq!(*programs.entry((side, slot)).or_insert(loaded), loaded);
            }
            let distinct: std::collections::BTreeSet<_> = programs.values().collect();
            assert_eq!(distinct.len(), if ping_pong { 4 } else { 2 });
        }
    }

    /// A load leaves IMEM alone, so the first run also uploads the programs that no named variant
    /// covers.
    #[test]
    fn variant_programs_upload_on_first_use_and_after_another_runtime() {
        let bytes = mxq_load_fault_fixture(|path| write_ax31_light_bundle(path.parent().unwrap()));
        let mode = CoreMode::Global8;
        for core_5_is_static in [false, true] {
            let mut archive = aries_mxq::MxqArchive::parse(&bytes).unwrap();
            if core_5_is_static {
                for blob in &mut archive.bundles[0].instruction_blobs {
                    let addrs = blob.addrs_for_mode(mode);
                    if addrs.contains(&memory::core_seq_to_imem_addr(5).unwrap()) {
                        blob.variant_id = None;
                    }
                }
            }
            let mock = Arc::new(MockDevice::new());
            let tracker = Arc::new(memory::ImemTracker::new());
            let profile = Arc::new(StageProfile::default());
            let plan =
                MxqMemoryPlan::load(mock.clone(), &archive, mode, 1, &tracker, profile).unwrap();
            let scheduler =
                CoreScheduler::new(mock.clone()).with_imem_tracker(Arc::clone(&tracker));
            for core in [0, 5] {
                assert_eq!(read_imem(&mock, core), [0; 64], "a load wrote IMEM");
            }
            let use_variant = |variant| {
                let _lease = scheduler.acquire_topology(mode, &plan.topology).unwrap();
                let before = mock.stats().dma_writes;
                plan.ensure_imem_active(mock.as_ref(), variant, 0, 1, &tracker)
                    .unwrap();
                mock.stats().dma_writes - before
            };
            let other_runtime = || {
                let _lease = CoreScheduler::new(mock.clone()).acquire(mode).unwrap();
            };
            let switch = if core_5_is_static { 1 } else { 2 };
            assert_eq!(use_variant(None), 2);
            assert_eq!(use_variant(Some(0)), 0);
            assert_eq!(use_variant(Some(1)), switch);
            assert_eq!(use_variant(None), 0);
            for variant in [None, Some(1)] {
                other_runtime();
                assert_eq!(use_variant(variant), 2);
                assert_eq!(use_variant(variant), 0);
            }
        }
    }

    /// `archive` has programs for `cores` in `mode`, but a run leases only one of them. The run must
    /// upload its own program and leave the core that another runtime holds alone.
    fn assert_a_run_uploads_only_to_its_leased_cores(
        archive: &aries_mxq::MxqArchive,
        mode: CoreMode,
        cores: [usize; 2],
        variants: &[Option<u32>],
    ) {
        const FOREIGN: [u8; 64] = [0xEE; 64];
        let pool = |cores: &[usize]| match mode {
            CoreMode::Global4 => ScheduleTopology::ClusterPool(cores.to_vec()),
            _ => ScheduleTopology::SingleCorePool(cores.to_vec()),
        };
        for &variant in variants {
            for [mine, other] in [cores, [cores[1], cores[0]]] {
                let mock = Arc::new(MockDevice::new());
                let tracker = Arc::new(memory::ImemTracker::new());
                let profile = Arc::new(StageProfile::default());
                let plan =
                    MxqMemoryPlan::load(mock.clone(), archive, mode, 1, &tracker, profile).unwrap();
                assert!(plan.ping_pong_pool().is_none());
                assert_eq!(plan.replica_count(), 1);
                assert_eq!(plan.topology, pool(&cores));
                let scheduler =
                    CoreScheduler::new(mock.clone()).with_imem_tracker(Arc::clone(&tracker));

                let other_runtime = CoreScheduler::new(mock.clone());
                let theirs = other_runtime
                    .acquire_topology(mode, &pool(&[other]))
                    .unwrap();
                let addr = memory::core_seq_to_imem_addr(other).unwrap();
                mock.dma_write(addr, &FOREIGN).unwrap();
                let run = |core: usize| {
                    let lease = scheduler.acquire_topology(mode, &pool(&[core])).unwrap();
                    assert_eq!(lease.primary_core(), core);
                    plan.ensure_imem_active(mock.as_ref(), variant, core, 1, &tracker)
                        .unwrap();
                };
                for _ in 0..2 {
                    run(mine);
                    assert_ne!(read_imem(&mock, mine), [0; 64]);
                    assert_eq!(read_imem(&mock, other), FOREIGN, "{mode} {variant:?}");
                }
                drop(theirs);
                run(other);
                assert_ne!(read_imem(&mock, other), FOREIGN, "{mode} {variant:?}");
            }
        }
    }

    #[test]
    fn a_run_uploads_static_programs_only_to_its_leased_cores() {
        let raw = mxq_load_fault_fixture(write_relocatable_test_mxq);
        for (mode, cores) in [(CoreMode::Global4, [0, 5]), (CoreMode::Single, [1, 8])] {
            let mut archive = aries_mxq::MxqArchive::parse(&raw).unwrap();
            let bundle = &mut archive.bundles[0];
            bundle.has_dynamic_seq = true; // Disable ping-pong.
            // Give the program of the first core and its patches a second location.
            let [first, second] = cores.map(|core| memory::core_seq_to_imem_addr(core).unwrap());
            for blob in &mut bundle.static_blobs {
                let own = |l: &&aries_mxq::TargetLocation| {
                    l.core_mode() == Some(mode) && l.npu_addr == first
                };
                if let Some(&location) = blob.locations.iter().find(own) {
                    blob.locations.push(aries_mxq::TargetLocation {
                        cluster_id: 2,
                        npu_addr: second,
                        ..location
                    });
                }
            }
            for group in &mut bundle.reloc_groups {
                let own = group.target_blobs.iter().find(|t| t.blob_addr == first);
                if let Some(mut target) = own.cloned() {
                    target.blob_addr = second;
                    group.target_blobs.push(target);
                }
            }
            assert_a_run_uploads_only_to_its_leased_cores(&archive, mode, cores, &[None]);
        }
    }

    #[test]
    fn a_run_uploads_variant_programs_only_to_its_leased_cores() {
        let raw = mxq_load_fault_fixture(|path| write_ax31_light_bundle(path.parent().unwrap()));
        let mut archive = aries_mxq::MxqArchive::parse(&raw).unwrap();
        // Turn the programs of both clusters into Global4 programs.
        for blob in &mut archive.bundles[0].instruction_blobs {
            for location in blob.locations.iter_mut().filter(|l| l.is_internal_imem()) {
                location.mode_mask = 0x03;
            }
        }
        let variants = [None, Some(0), Some(1)];
        assert_a_run_uploads_only_to_its_leased_cores(
            &archive,
            CoreMode::Global4,
            [0, 5],
            &variants,
        );
    }

    #[test]
    fn a_run_uploads_global_and_local_programs_of_its_cluster() {
        let raw = mxq_load_fault_fixture(write_relocatable_test_mxq);
        let mode = CoreMode::Global4;
        let mut archive = aries_mxq::MxqArchive::parse(&raw).unwrap();
        let bundle = &mut archive.bundles[0];
        bundle.has_dynamic_seq = true; // Disable ping-pong.
        // Each cluster gets a program for its global core and for one local core.
        let [global, others @ ..] = [0, 2, 5, 7].map(|c| memory::core_seq_to_imem_addr(c).unwrap());
        for blob in &mut bundle.static_blobs {
            let own = |l: &&aries_mxq::TargetLocation| {
                l.core_mode() == Some(mode) && l.npu_addr == global
            };
            if let Some(&location) = blob.locations.iter().find(own) {
                blob.locations
                    .extend(others.map(|npu_addr| aries_mxq::TargetLocation {
                        npu_addr,
                        ..location
                    }));
            }
        }
        for group in &mut bundle.reloc_groups {
            let own = group.target_blobs.iter().find(|t| t.blob_addr == global);
            if let Some(target) = own.cloned() {
                for blob_addr in others {
                    let mut target = target.clone();
                    target.blob_addr = blob_addr;
                    group.target_blobs.push(target);
                }
            }
        }
        for (cluster, own, foreign) in [(0, [0, 2], [5, 7]), (5, [5, 7], [0, 2])] {
            let mock = Arc::new(MockDevice::new());
            let tracker = Arc::new(memory::ImemTracker::new());
            let profile = Arc::new(StageProfile::default());
            let plan =
                MxqMemoryPlan::load(mock.clone(), &archive, mode, 1, &tracker, profile).unwrap();
            assert_eq!(plan.topology, ScheduleTopology::ClusterPool(vec![0, 5]));
            let scheduler = CoreScheduler::new(mock.clone());
            let _lease = scheduler
                .acquire_topology(mode, &ScheduleTopology::ClusterPool(vec![cluster]))
                .unwrap();
            plan.ensure_imem_active(mock.as_ref(), None, cluster, 1, &tracker)
                .unwrap();
            for core in own {
                assert_ne!(
                    read_imem(&mock, core),
                    [0; 64],
                    "core {core} has no program"
                );
            }
            for core in foreign {
                assert_eq!(read_imem(&mock, core), [0; 64], "core {core} is not leased");
            }
        }
    }

    #[test]
    fn registers_select_the_core_or_cluster_they_belong_to() {
        use ScheduleTopology::{ClusterPool, GlobalAll, SingleCorePool};
        let reg = |core| (memory::core_seq_to_rmi_base(core).unwrap() + 8, 7u32);
        let cluster_0: Vec<_> = (0..5).map(reg).collect();
        for (topology, regs, want) in [
            (GlobalAll, vec![reg(0), reg(5)], Some(GlobalAll)),
            (
                ClusterPool(vec![0, 5]),
                vec![],
                Some(ClusterPool(vec![0, 5])),
            ),
            (
                ClusterPool(vec![0, 5]),
                vec![reg(0)],
                Some(ClusterPool(vec![0])),
            ),
            (
                ClusterPool(vec![0, 5]),
                vec![reg(5)],
                Some(ClusterPool(vec![5])),
            ),
            (
                ClusterPool(vec![0, 5]),
                cluster_0,
                Some(ClusterPool(vec![0])),
            ),
            (ClusterPool(vec![0, 5]), vec![reg(0), reg(5)], None),
            (ClusterPool(vec![5]), vec![reg(0)], None),
            (
                SingleCorePool(vec![1, 8]),
                vec![reg(1)],
                Some(SingleCorePool(vec![1])),
            ),
            (SingleCorePool(vec![1, 8]), vec![reg(2)], None),
            (SingleCorePool(vec![8]), vec![reg(1)], None),
            // An address outside the cores is accepted only if there is no choice of core.
            (
                SingleCorePool(vec![1]),
                vec![(0x10, 7)],
                Some(SingleCorePool(vec![1])),
            ),
            (SingleCorePool(vec![1, 8]), vec![(0x10, 7)], None),
        ] {
            let got = topology.for_registers(&regs).ok().map(|t| t.into_owned());
            assert_eq!(got, want, "{topology:?} {regs:x?}");
        }
    }

    /// The register addresses are those of core 1 and of cluster 0. A run with registers must not
    /// go to another replica while these are taken.
    #[test]
    fn a_run_with_registers_goes_only_to_the_cores_of_the_registers() {
        for (mode, target, other) in [(CoreMode::Global4, 0, 5), (CoreMode::Single, 1, 8)] {
            let card = SharedCard::new("registers");
            let rt = AriesRuntime::from_device(card.mock.clone());
            let model = card.load(&rt, MODEL_A, mode);
            let regs = llm::parse_dyn_reg_writes(mode, &[], 7, 0);
            let seq_len = |core| {
                let base = memory::core_seq_to_rmi_base(core).unwrap();
                card.mock.reg_read32(base + 8).unwrap()
            };
            let dispatched = Arc::new(std::sync::Mutex::new(Vec::new()));
            let log = dispatched.clone();
            card.mock.set_compute_hook(Arc::new(move |sel, _, _| {
                log.lock().unwrap().push(sel.cores.iter().position(|&c| c));
            }));
            let pool = |core| match mode {
                CoreMode::Global4 => ScheduleTopology::ClusterPool(vec![core]),
                _ => ScheduleTopology::SingleCorePool(vec![core]),
            };
            let input = [0.25; 48];
            let mut out = [0.0; 8];
            let another = CoreScheduler::new(card.mock.clone());

            // Taken cores: the card's driver would wait, the mock says busy. Nothing is written.
            let theirs = another.acquire_topology(mode, &pool(target)).unwrap();
            let writes = card.mock.stats().dma_writes;
            let busy = |r: Result<()>| {
                assert!(matches!(
                    r,
                    Err(RuntimeError::Ioctl(aries_ioctl::IoctlError::CoreBusy))
                ));
            };
            busy(
                model
                    .infer_f32_with_regs(&input, None, None, &regs)
                    .map(drop),
            );
            busy(
                model
                    .infer_multi_f32_with_regs(&[&input], None, None, &regs, None)
                    .map(drop),
            );
            busy(
                model
                    .infer_f32_with_regs_into(&input, None, &regs, &mut out)
                    .map(drop),
            );
            busy(model.acquire_lease_for_registers(&regs).map(drop));

            // A lease on another core is refused before anything is written.
            let wrong = rt.scheduler().acquire_topology(mode, &pool(other)).unwrap();
            for result in [
                model
                    .infer_f32_with_regs_leased_into(&wrong, &input, None, &regs, &mut out)
                    .map(drop),
                model
                    .infer_greedy_i8_with_regs_leased(&wrong, &input, None, &regs)
                    .map(drop),
                model
                    .infer_multi_greedy_i8_with_regs_leased(&wrong, &[&input], None, &regs)
                    .map(drop),
                model
                    .infer_multi_f32_with_regs_leased_into(&wrong, &[&input], None, &regs, &mut out)
                    .map(drop),
            ] {
                let error = result.unwrap_err().to_string();
                assert!(error.contains("nothing was written"), "{error}");
            }
            assert_eq!(card.mock.stats().dma_writes, writes);
            assert_eq!([seq_len(target), seq_len(other)], [0, 0]);
            assert_eq!(read_imem(&card.mock, other), [0; 64]);
            assert!(dispatched.lock().unwrap().is_empty());
            drop(wrong);
            drop(theirs);

            model
                .infer_f32_with_regs(&input, None, None, &regs)
                .unwrap();
            assert_eq!([seq_len(target), seq_len(other)], [7, 0]);
            assert_eq!(*dispatched.lock().unwrap(), [Some(target)]);
        }
    }

    #[test]
    fn ping_pong_imem_recovers_after_a_batched_bar4_upload_fails() {
        let raw = mxq_load_fault_fixture(write_relocatable_test_mxq);
        let mock = Arc::new(MockDevice::new());
        let tracker = memory::ImemTracker::new();
        let [a, b] = [MODEL_A, MODEL_B].map(|marker| {
            let tagged = tag_imem(&raw, marker);
            let archive = aries_mxq::MxqArchive::parse(&tagged).unwrap();
            let profile = Arc::new(StageProfile::default());
            MxqMemoryPlan::load(
                mock.clone(),
                &archive,
                CoreMode::Global8,
                1,
                &tracker,
                profile,
            )
            .unwrap()
        });
        let activate = |plan: &MxqMemoryPlan, uid| {
            let pool = plan.ping_pong_pool().unwrap();
            pool.activate(mock.as_ref(), 0, uid, &tracker)
        };
        activate(&a, 1).unwrap();
        mock.fail_next_bar4_batch();
        activate(&b, 2).unwrap_err();
        assert_eq!(
            read_imem(&mock, 0)[0],
            MODEL_B,
            "the batch stopped half way"
        );
        activate(&a, 1).unwrap();
        assert_eq!([0, 5].map(|core| read_imem(&mock, core)[0]), [MODEL_A; 2]);
    }

    #[test]
    fn multi_model_imem_switching_prevents_clobber() {
        let dir = std::env::temp_dir().join(format!("aries_multi_imem_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let base_path = dir.join("base.mxq");
        write_relocatable_test_mxq(&base_path);
        let base_raw = std::fs::read(&base_path).unwrap();

        let path_a = dir.join("model_a.mxq");
        let path_b = dir.join("model_b.mxq");
        std::fs::write(&path_a, tag_imem(&base_raw, 0xA5)).unwrap();
        std::fs::write(&path_b, tag_imem(&base_raw, 0x5A)).unwrap();

        let mock = Arc::new(MockDevice::new());
        let seen_imem = Arc::new(std::sync::Mutex::new(Vec::<u8>::new()));
        let seen_hook = seen_imem.clone();
        mock.set_compute_hook(Arc::new(move |_sel, _cq, mem| {
            let mut b = [0u8; 1];
            mem.read(0x1_0880_0000, &mut b);
            seen_hook.lock().unwrap().push(b[0]);
        }));

        let rt = AriesRuntime::from_device(mock.clone());
        let model_a = rt.load_mxq(&path_a, Some(CoreMode::Global8)).unwrap();
        let model_b = rt.load_mxq(&path_b, Some(CoreMode::Global8)).unwrap();

        let input = vec![0.25f32; 4 * 4 * 3];
        // Alternate A -> B -> A -> A and verify on-chip IMEM matches the executing model every time!
        let _ = model_a.infer_f32(&input, None, None).unwrap();
        let _ = model_b.infer_f32(&input, None, None).unwrap();
        let _ = model_a.infer_f32(&input, None, None).unwrap();
        let _ = model_a.infer_f32(&input, None, None).unwrap();

        assert_eq!(*seen_imem.lock().unwrap(), vec![0xA5, 0x5A, 0xA5, 0xA5]);

        drop(model_a);
        drop(model_b);
        assert_eq!(mock.active_ddr_allocations(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn inject_static_rmi_16_17(raw: &[u8]) -> Vec<u8> {
        let needle = b"@RMI\x00\x00\x00\x00";
        let pos = raw
            .windows(needle.len())
            .position(|w| w == needle)
            .expect("find empty @RMI");
        let mut out = Vec::with_capacity(raw.len() + 40);
        out.extend_from_slice(&raw[..pos]);
        out.extend_from_slice(b"@RMI");
        out.extend_from_slice(&2u32.to_le_bytes());
        for (id, idx) in [(16u32, 0u32), (17u32, 1u32)] {
            out.extend_from_slice(&id.to_le_bytes());
            out.extend_from_slice(&idx.to_le_bytes());
            out.extend_from_slice(&1.0f32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&MXQ_SENTINEL);
        }
        out.extend_from_slice(&raw[pos + needle.len()..]);
        let file_ck = mxq_byte_sum(&out[..20]).wrapping_add(mxq_byte_sum(&out[24..]));
        out[20..24].copy_from_slice(&file_ck.to_le_bytes());
        out
    }

    #[test]
    fn ping_pong_active_with_static_rmi_and_imem_switch() {
        let dir = std::env::temp_dir().join(format!("aries_pp_rmi_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let base_path = dir.join("base.mxq");
        write_relocatable_test_mxq(&base_path);
        let base_raw = inject_static_rmi_16_17(&std::fs::read(&base_path).unwrap());

        let path_a = dir.join("rmi_a.mxq");
        let path_b = dir.join("rmi_b.mxq");
        std::fs::write(&path_a, tag_imem(&base_raw, 0xA5)).unwrap();
        std::fs::write(&path_b, tag_imem(&base_raw, 0x5A)).unwrap();

        let mock = Arc::new(MockDevice::new());
        let seen_imem = Arc::new(std::sync::Mutex::new(Vec::<u8>::new()));
        let seen_hook = seen_imem.clone();
        mock.set_compute_hook(Arc::new(move |_sel, _cq, mem| {
            let mut b = [0u8; 1];
            mem.read(0x1_0880_0000, &mut b);
            seen_hook.lock().unwrap().push(b[0]);
        }));

        let rt = AriesRuntime::from_device(mock.clone());
        let model_a = rt.load_mxq(&path_a, Some(CoreMode::Global8)).unwrap();
        assert_eq!(model_a.memory_stats().ping_pong_arenas, 2);
        assert!(
            model_a.supports_pipelined(),
            "static @RMI id=16,17 model must keep PingPongPool & pipelining active"
        );
        let model_b = rt.load_mxq(&path_b, Some(CoreMode::Global8)).unwrap();

        let input = vec![0.25f32; 4 * 4 * 3];
        let mut out_buf = vec![0.0f32; 8];
        // Both ping-pong infer_f32, infer_f32_into, and explicit reg_writes fallback must reload Model A IMEM!
        let _ = model_a.infer_f32(&input, None, None).unwrap();
        let _ = model_b.infer_f32(&input, None, None).unwrap();
        let _ = model_a.infer_f32_into(&input, &mut out_buf).unwrap();
        let _ = model_b.infer_f32(&input, None, None).unwrap();
        let _ = model_a
            .infer_f32_with_regs(&input, None, None, &[(0x1_08c0_0000, 0)])
            .unwrap();
        assert_eq!(
            *seen_imem.lock().unwrap(),
            vec![0xA5, 0x5A, 0xA5, 0x5A, 0xA5]
        );

        // Also stress 8 concurrent workers across Global8, Global4, and Single with @RMI id=16,17
        drop(model_a);
        drop(model_b);
        for mode in [CoreMode::Global8, CoreMode::Global4, CoreMode::Single] {
            let m = rt.load_mxq(&path_a, Some(mode)).unwrap();
            assert!(m.supports_pipelined());
            let mut handles = Vec::new();
            for _ in 0..8 {
                let mc = m.clone();
                let inp = input.clone();
                handles.push(std::thread::spawn(move || {
                    let mut ob = vec![0.0f32; 8];
                    if mode == CoreMode::Single {
                        let mut prev: Option<PendingInfer> = None;
                        for _ in 0..16 {
                            let cur = mc.submit_f32_pipelined(&inp).unwrap();
                            if let Some(p) = prev.take() {
                                assert_eq!(p.wait_into(&mut ob).unwrap(), 8);
                            }
                            prev = Some(cur);
                        }
                        if let Some(p) = prev {
                            assert_eq!(p.wait_into(&mut ob).unwrap(), 8);
                        }
                    } else {
                        for _ in 0..16 {
                            assert_eq!(mc.infer_f32_into(&inp, &mut ob).unwrap(), 8);
                        }
                    }
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
        }
        assert_eq!(mock.active_ddr_allocations(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn post_global4_first_use_single_and_multi_bit_exact() {
        let dir = std::env::temp_dir().join(format!("aries_post_g4_reg_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let base_path = dir.join("base.mxq");
        write_relocatable_test_mxq(&base_path);
        let mut raw = inject_static_rmi_16_17(&std::fs::read(&base_path).unwrap());

        // Tag each mode's 0xFF14 IMEM bootstrap byte 0 with a unique marker so the mock silicon
        // hook verifies that Global4's local-core IMEM clobbering always triggers a Single reload.
        const SINGLE_IMEM_TAG: u8 = 0x51;
        const MULTI_IMEM_TAG: u8 = 0x52;
        const GLOBAL4_IMEM_TAG: u8 = 0x54;
        const GLOBAL8_IMEM_TAG: u8 = 0x58;
        const GLOBAL4_LOCAL_CLOBBER: u8 = 0xE4;

        {
            let archive = aries_mxq::MxqArchive::parse(&raw).unwrap();
            for b in archive.bundles[0]
                .static_blobs
                .iter()
                .filter(|b| b.kind == aries_mxq::BlobKind::ImemBootstrap)
            {
                let marker = if !b.addrs_for_mode(CoreMode::Single).is_empty() {
                    SINGLE_IMEM_TAG
                } else if !b.addrs_for_mode(CoreMode::Multi).is_empty() {
                    MULTI_IMEM_TAG
                } else if !b.addrs_for_mode(CoreMode::Global4).is_empty() {
                    GLOBAL4_IMEM_TAG
                } else {
                    GLOBAL8_IMEM_TAG
                };
                let off = b.data_offset;
                let len = b.data_len;
                raw[off] = marker;
                let ck = mxq_byte_sum(&raw[off..off + len]);
                raw[off + len..off + len + 4].copy_from_slice(&ck.to_le_bytes());
            }
            let file_ck = mxq_byte_sum(&raw[..20]).wrapping_add(mxq_byte_sum(&raw[24..]));
            raw[20..24].copy_from_slice(&file_ck.to_le_bytes());
        }
        let model_path = dir.join("resnet_like_1_4.mxq");
        std::fs::write(&model_path, &raw).unwrap();

        let mock = Arc::new(MockDevice::new());
        let single_imem_tags = Arc::new(std::sync::Mutex::new(Vec::<u8>::new()));
        let tags_hook = single_imem_tags.clone();

        // Simulate MLA100 BAR4 RMI + Global4 local-IMEM clobbering behavior:
        // - Global cores (seq 0 / seq 5) DMA-broadcast their 16-byte RMI table to all 4 local
        //   cores and overwrite all 4 local cores' IMEMs with `GLOBAL4_LOCAL_CLOBBER`.
        // - Every core reads `RMI[0]` (in_delta) and `RMI[1]` (out_delta) from its BAR4 RMI SRAM
        //   and shifts its input/output DDR accesses accordingly; non-zero stale RMI causes the
        //   real output slot to stay untouched (`rc=0`, deterministic wrong output).
        mock.set_compute_hook(Arc::new(move |sel, _cq, mem| {
            for (seq, &active) in sel.cores.iter().enumerate() {
                if !active {
                    continue;
                }
                let imem_addr = memory::core_seq_to_imem_addr(seq).unwrap();
                let rmi_base = memory::core_seq_to_rmi_base(seq).unwrap();

                let mut imem = [0u8; 64];
                mem.read(imem_addr, &mut imem);

                // Extract exact relocated DDR arena base (bank nibble + 64 KiB-aligned low offset)
                // from the core's uploaded 0xFF14 IMEM relocation words.
                let w1_lo = u32::from_le_bytes(imem[8..12].try_into().unwrap());
                let w2_lo = u32::from_le_bytes(imem[16..20].try_into().unwrap());
                let bank = u64::from(((w2_lo >> 8) & 0xF).saturating_sub(8));
                let arena_off = u64::from(w1_lo & !0xFFFF);
                let arena_base =
                    ARIES_DRAM_BASE_ADDR + bank * aries_mxq::ARIES_DRAM_BANK_BYTES + arena_off;

                if seq == 0 || seq == 5 {
                    let mut rmi_page = [0u8; 16];
                    mem.read(rmi_base, &mut rmi_page);
                    let loc_range = if seq == 0 { 1..5 } else { 6..10 };
                    for loc in loc_range {
                        let loc_rmi = memory::core_seq_to_rmi_base(loc).unwrap();
                        let loc_imem = memory::core_seq_to_imem_addr(loc).unwrap();
                        mem.write(loc_rmi, &rmi_page);
                        mem.write(loc_imem, &[GLOBAL4_LOCAL_CLOBBER]);
                    }
                } else {
                    tags_hook.lock().unwrap().push(imem[0]);
                }

                let mut rmi_words = [0u8; 16];
                mem.read(rmi_base, &mut rmi_words);
                let in_delta = u64::from(u32::from_le_bytes(rmi_words[0..4].try_into().unwrap()));
                let out_delta = u64::from(u32::from_le_bytes(rmi_words[4..8].try_into().unwrap()));

                let mut inp = [0u8; 8];
                mem.read(arena_base + in_delta, &mut inp);
                let mut out = [0u8; 8];
                for i in 0..8 {
                    out[i] = inp[i].wrapping_add((i as u8 + 1) * 3);
                }
                mem.write(arena_base + 0x1000 + out_delta, &out);
            }
        }));

        let poison_bar4_after_vendor_global4 = |dev: &MockDevice| {
            // Simulate a vendor Global4 job followed by a PCIe bus reset (BAR4 SRAM + IMEM persist)
            for seq in 0..10 {
                let rmi = memory::core_seq_to_rmi_base(seq).unwrap();
                dev.reg_write32(rmi, 0x4000).unwrap();
                dev.reg_write32(rmi + 4, 0x8000).unwrap();
                for word in 2u64..16 {
                    dev.reg_write32(rmi + word * 4, (0x100 + word) as u32)
                        .unwrap();
                }
                if seq != 0 && seq != 5 {
                    let imem = memory::core_seq_to_imem_addr(seq).unwrap();
                    dev.dma_write(imem, &[GLOBAL4_LOCAL_CLOBBER; 4]).unwrap();
                }
            }
        };

        let input: Vec<f32> = (0..(4 * 4 * 3))
            .map(|i| ((i % 9) as f32 - 4.0) * 0.1)
            .collect();
        // Compute exact expected FP32 output matching input scale=0.05 and output scale=0.25
        let mut expected_in_q = vec![0u8; input.len()];
        quant::quantize_f32_to_i8(&input, &[0.05], 0, &mut expected_in_q);
        let expected_out_f32: Vec<f32> = (0..8)
            .map(|i| {
                let q = expected_in_q[i].wrapping_add((i as u8 + 1) * 3) as i8;
                f32::from(q) * 0.25
            })
            .collect();

        // Scenario 1: Vendor Global4 -> bus reset (poisoned BAR4 SRAM) -> fresh AriesRuntime
        // runs Single FIRST (1-in-flight Slot-0 PingPongPool::execute_sync) and Multi SECOND!
        poison_bar4_after_vendor_global4(mock.as_ref());
        {
            let rt = AriesRuntime::from_device(mock.clone());
            let single = rt.load_mxq(&model_path, Some(CoreMode::Single)).unwrap();
            assert_eq!(single.memory_stats().ping_pong_arenas, 16);
            let mut out0 = vec![0.0f32; 8];
            let mut out1 = vec![0.0f32; 8];
            assert_eq!(single.infer_f32_into(&input, &mut out0).unwrap(), 8);
            assert_eq!(single.infer_f32_into(&input, &mut out1).unwrap(), 8);
            assert_eq!(
                out0, expected_out_f32,
                "first Single run after poisoned BAR4 RMI must be bit-exact"
            );
            assert_eq!(out1, expected_out_f32);
            for word in 0u64..16 {
                assert_eq!(mock.reg_read32(0x1_00c0_0000 + word * 4).unwrap(), 0);
            }
        }

        poison_bar4_after_vendor_global4(mock.as_ref());
        {
            let rt = AriesRuntime::from_device(mock.clone());
            let multi = rt.load_mxq(&model_path, Some(CoreMode::Multi)).unwrap();
            assert_eq!(multi.memory_stats().ping_pong_arenas, 4);
            let mut out0 = vec![0.0f32; 8];
            let mut out1 = vec![0.0f32; 8];
            assert_eq!(multi.infer_f32_into(&input, &mut out0).unwrap(), 8);
            assert_eq!(multi.infer_f32_into(&input, &mut out1).unwrap(), 8);
            assert_eq!(
                out0, expected_out_f32,
                "first Multi run after poisoned BAR4 RMI must be bit-exact"
            );
            assert_eq!(out1, expected_out_f32);
            for seq in 0..5 {
                let rmi = memory::core_seq_to_rmi_base(seq).unwrap();
                for word in 0u64..16 {
                    assert_eq!(mock.reg_read32(rmi + word * 4).unwrap(), 0);
                }
            }
        }

        // Scenario 2: Same-process Global4 FIRST -> Single & Multi bit-exact (including dynamic
        // non-zero Global4 RMI and Global4 overwriting local-core IMEM with GLOBAL4_LOCAL_CLOBBER).
        single_imem_tags.lock().unwrap().clear();
        {
            let rt = AriesRuntime::from_device(mock.clone());
            let g4 = rt.load_mxq(&model_path, Some(CoreMode::Global4)).unwrap();
            let single = rt.load_mxq(&model_path, Some(CoreMode::Single)).unwrap();
            let multi = rt.load_mxq(&model_path, Some(CoreMode::Multi)).unwrap();

            // 1) Run Global4 with non-zero dynamic RMI, clobbering Cluster 0 local IMEMs + RMIs.
            let _ = g4
                .infer_f32_with_regs(
                    &input,
                    None,
                    None,
                    &[(0x1_08c0_0000, 0x2000), (0x1_08c0_0004, 0x6000)],
                )
                .unwrap();

            // 2) Single must immediately reload its 0x51 IMEM, zero its local RMI, and match bit-exact.
            let mut out_s1 = vec![0.0f32; 8];
            assert_eq!(single.infer_f32_into(&input, &mut out_s1).unwrap(), 8);
            assert_eq!(
                out_s1, expected_out_f32,
                "Single after Global4 must be bit-exact"
            );

            // 3) Multi must zero Cluster 0 RMI and match bit-exact.
            let mut out_m1 = vec![0.0f32; 8];
            assert_eq!(multi.infer_f32_into(&input, &mut out_m1).unwrap(), 8);
            assert_eq!(
                out_m1, expected_out_f32,
                "Multi after Global4 -> Single must be bit-exact"
            );

            // 4) Run static Global4 again (clobbers local IMEMs with 0xE4), then Single again!
            let mut out_g4 = vec![0.0f32; 8];
            assert_eq!(g4.infer_f32_into(&input, &mut out_g4).unwrap(), 8);
            assert_eq!(out_g4, expected_out_f32);

            let mut out_s2 = vec![0.0f32; 8];
            assert_eq!(single.infer_f32_into(&input, &mut out_s2).unwrap(), 8);
            assert_eq!(
                out_s2, expected_out_f32,
                "repeated Global4 -> Single transition must reload Single IMEM and match bit-exact"
            );
        }

        let observed_tags = single_imem_tags.lock().unwrap();
        assert_eq!(
            observed_tags.as_slice(),
            &[SINGLE_IMEM_TAG, SINGLE_IMEM_TAG],
            "Single must never execute stale Global4 local IMEM (0xE4)"
        );

        assert_eq!(mock.active_ddr_allocations(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ping_pong_inline_to_worker_handoff_is_race_free() {
        use aries_ioctl::{
            AriesDevice, CoreLockGrant, CoreSelection, CqBatchOp, DmaDirection, DriverInfo,
            FastInfo, HardwareTelemetry, LockCoreMode, ProcessInfo,
        };
        use std::sync::atomic::{AtomicBool, Ordering};

        /// Thin `MockDevice` wrapper that simulates a ~3 ms on-chip compute window inside
        /// `submit_batch` (without holding `MockDevice`'s internal state lock) so a second thread
        /// deterministically arrives mid-inline-execution and triggers `unit_worker_loop` spawn.
        struct SlowSubmitDevice {
            inner: Arc<MockDevice>,
            in_submit: Arc<AtomicBool>,
            arm_delay: Arc<AtomicBool>,
        }

        impl AriesDevice for SlowSubmitDevice {
            fn backend_name(&self) -> &'static str {
                self.inner.backend_name()
            }
            fn driver_info(&self) -> aries_ioctl::Result<DriverInfo> {
                self.inner.driver_info()
            }
            fn fast_info(&self) -> aries_ioctl::Result<Option<FastInfo>> {
                self.inner.fast_info()
            }
            fn telemetry(&self) -> aries_ioctl::Result<HardwareTelemetry> {
                self.inner.telemetry()
            }
            fn alloc_ddr(
                &self,
                size: u64,
                align_log2: u8,
                fixed_addr: Option<u64>,
            ) -> aries_ioctl::Result<u64> {
                self.inner.alloc_ddr(size, align_log2, fixed_addr)
            }
            fn free_ddr(&self, phy_addr: u64) -> aries_ioctl::Result<()> {
                self.inner.free_ddr(phy_addr)
            }
            fn dma_write(&self, npu_phy_addr: u64, src: &[u8]) -> aries_ioctl::Result<()> {
                self.inner.dma_write(npu_phy_addr, src)
            }
            fn dma_read(&self, npu_phy_addr: u64, dst: &mut [u8]) -> aries_ioctl::Result<()> {
                self.inner.dma_read(npu_phy_addr, dst)
            }
            fn dma_write_fast(
                &self,
                npu_phy_addr: u64,
                src: &[u8],
                poll_timeout_us: u32,
            ) -> aries_ioctl::Result<()> {
                self.inner
                    .dma_write_fast(npu_phy_addr, src, poll_timeout_us)
            }
            fn dma_read_fast(
                &self,
                npu_phy_addr: u64,
                dst: &mut [u8],
                poll_timeout_us: u32,
            ) -> aries_ioctl::Result<()> {
                self.inner.dma_read_fast(npu_phy_addr, dst, poll_timeout_us)
            }
            fn dma_pin(
                &self,
                user_ptr: u64,
                byte_len: u64,
                dir: DmaDirection,
            ) -> aries_ioctl::Result<()> {
                self.inner.dma_pin(user_ptr, byte_len, dir)
            }
            fn dma_unpin(
                &self,
                user_ptr: u64,
                byte_len: u64,
                dir: DmaDirection,
            ) -> aries_ioctl::Result<()> {
                self.inner.dma_unpin(user_ptr, byte_len, dir)
            }
            fn dma_write_pinned(
                &self,
                npu_phy_addr: u64,
                user_ptr: u64,
                offset: u32,
                src: &[u8],
            ) -> aries_ioctl::Result<()> {
                self.inner
                    .dma_write_pinned(npu_phy_addr, user_ptr, offset, src)
            }
            fn dma_read_pinned(
                &self,
                npu_phy_addr: u64,
                user_ptr: u64,
                offset: u32,
                dst: &mut [u8],
            ) -> aries_ioctl::Result<()> {
                self.inner
                    .dma_read_pinned(npu_phy_addr, user_ptr, offset, dst)
            }
            fn lock_cores(
                &self,
                requested: CoreSelection,
                mode: LockCoreMode,
            ) -> aries_ioctl::Result<CoreLockGrant> {
                self.inner.lock_cores(requested, mode)
            }
            fn unlock_cores(&self, selection: CoreSelection) -> aries_ioctl::Result<()> {
                self.inner.unlock_cores(selection)
            }
            fn post_infer(&self, selection: CoreSelection) -> aries_ioctl::Result<()> {
                self.inner.post_infer(selection)
            }
            fn post_infer_cq(
                &self,
                selection: CoreSelection,
                cq_value: u32,
            ) -> aries_ioctl::Result<()> {
                self.inner.post_infer_cq(selection, cq_value)
            }
            fn wait_done(
                &self,
                selection: CoreSelection,
                timeout_ms: u64,
            ) -> aries_ioctl::Result<()> {
                self.inner.wait_done(selection, timeout_ms)
            }
            fn submit_batch(&self, ops: &[CqBatchOp]) -> aries_ioctl::Result<u32> {
                if self.arm_delay.swap(false, Ordering::AcqRel) {
                    self.in_submit.store(true, Ordering::Release);
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                self.inner.submit_batch(ops)
            }
            fn process_snapshots(&self) -> aries_ioctl::Result<Vec<ProcessInfo>> {
                self.inner.process_snapshots()
            }
            fn reg_read32(&self, phys_off: u64) -> aries_ioctl::Result<u32> {
                self.inner.reg_read32(phys_off)
            }
            fn reg_write32(&self, phys_off: u64, val: u32) -> aries_ioctl::Result<()> {
                self.inner.reg_write32(phys_off, val)
            }
        }

        let dir = std::env::temp_dir().join(format!("aries_pp_handoff_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("handoff.mxq");
        write_relocatable_test_mxq(&path);
        let raw = inject_static_rmi_16_17(&std::fs::read(&path).unwrap());
        std::fs::write(&path, raw).unwrap();

        let mock = Arc::new(MockDevice::new());
        let in_submit = Arc::new(AtomicBool::new(false));
        let arm_delay = Arc::new(AtomicBool::new(false));
        let dev: Arc<dyn AriesDevice> = Arc::new(SlowSubmitDevice {
            inner: mock.clone(),
            in_submit: in_submit.clone(),
            arm_delay: arm_delay.clone(),
        });
        let rt = AriesRuntime::from_device(dev);
        let input: Arc<[f32]> = Arc::from(vec![0.25f32; 4 * 4 * 3]);

        // Deterministically force Thread 1 into inline `execute_sync` (`CoreLease` held) while
        // Thread 2 arrives on the same unit (`pending_npu == 2`) and triggers `unit_worker_loop`.
        for mode in [CoreMode::Global8, CoreMode::Global4, CoreMode::Single] {
            let model = rt.load_mxq(&path, Some(mode)).unwrap();
            in_submit.store(false, Ordering::Release);
            arm_delay.store(true, Ordering::Release);

            let m1 = model.clone();
            let inp1 = input.clone();
            let t1 = std::thread::spawn(move || {
                let mut ob = vec![0.0f32; 8];
                assert_eq!(m1.infer_f32_into(&inp1, &mut ob).unwrap(), 8);
            });

            while !in_submit.load(Ordering::Acquire) {
                std::hint::spin_loop();
            }

            // Spawn enough concurrent callers to guarantee at least 2 arenas hit unit 0.
            let extra_threads = match mode {
                CoreMode::Global8 => 2,
                CoreMode::Global4 => 4,
                CoreMode::Single => 10,
                CoreMode::Multi => 4,
            };
            let mut others = Vec::with_capacity(extra_threads);
            for _ in 0..extra_threads {
                let m = model.clone();
                let inp = input.clone();
                others.push(std::thread::spawn(move || {
                    let mut ob = vec![0.0f32; 8];
                    for _ in 0..4 {
                        assert_eq!(m.infer_f32_into(&inp, &mut ob).unwrap(), 8);
                    }
                }));
            }
            t1.join().unwrap();
            for h in others {
                h.join().unwrap();
            }
        }
        assert_eq!(mock.active_ddr_allocations(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
