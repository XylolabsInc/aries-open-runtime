// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure-Rust inference runtime for Mobilint ARIES / MLA100 accelerators.

#![forbid(unsafe_code)]

pub mod engine;
pub mod error;
pub mod llm;
pub mod memory;
pub mod safetensors;
pub mod scheduler;
pub mod tokenizer;
pub mod vision;

pub use engine::{
    AriesRuntime, AsyncInferencePool, DeviceTelemetry, InferenceFuture, InferenceResult,
    LoadedModel, dequantize_i8_to_f32, quantize_f32_to_i8,
};
pub use error::{Result, RuntimeError};
pub use llm::{GenerationParams, KvCacheState, LlmGenerationResult, LlmRunner, LlmStepTrace};
pub use memory::{DdrAllocation, DmaBufferPool, LoadedMemoryStats, MxqMemoryPlan};
pub use safetensors::{SafeDtype, SafeTensorsReader};
pub use scheduler::{CoreLease, CoreScheduler, LOCAL_CORE_INDICES};
pub use tokenizer::SimpleTokenizer;
pub use vision::{TopKPrediction, VisionResult, VisionRunner, softmax_top_k};

#[cfg(test)]
mod tests {
    use super::*;
    use aries_ioctl::{ARIES_DRAM_BASE_ADDR, MockDevice};
    use aries_mxq::{CoreMode, MXQ_MAGIC, MXQ_SENTINEL, mxq_byte_sum};
    use std::sync::Arc;

    fn write_test_mxq(path: &std::path::Path) {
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
        let w = vec![7u8; 512];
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
        let tmp = std::env::temp_dir().join("aries_rt_test_vision.mxq");
        write_test_mxq(&tmp);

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
        let model = rt
            .load_mxq(&tmp, Some(CoreMode::Multi))
            .expect("load mxq");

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
            futs.push(pool.submit(model.clone(), input.clone(), None).expect("submit"));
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
    fn safetensors_f16_and_bf16_roundtrip() {
        let tmp = std::env::temp_dir().join("aries_rt_test_emb.safetensors");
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
}
