// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure-Rust inference runtime for Mobilint ARIES / MLA100 accelerators.

#![deny(unsafe_code)]

pub mod engine;
pub mod error;
pub mod llm;
pub mod memory;
pub mod quant;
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
pub use memory::{
    AddressMap, DdrAllocation, DmaBufferPool, LoadedMemoryStats, MxqMemoryPlan, PingPongArena,
    PingPongLease, PingPongPool, PinnedBufferGuard, PinnedBufferPool, PinnedHostBuffer,
    PinnedImemBlob, ReplicaArena, ScheduleTopology, core_seq_to_imem_addr, imem_addr_to_core_seq,
};
pub use safetensors::{SafeDtype, SafeTensorsReader};
pub use scheduler::{CoreLease, CoreScheduler, LOCAL_CORE_INDICES};
pub use tokenizer::SimpleTokenizer;
pub use vision::{TopKPrediction, VisionResult, VisionRunner, softmax_top_k};

#[cfg(test)]
mod tests {
    use super::*;
    use aries_ioctl::{ARIES_DRAM_BASE_ADDR, AriesDevice, MockDevice};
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

    fn write_relocatable_test_mxq(path: &std::path::Path) {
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

        // @IPT: 4x4x3 (all 4 modes at 0x8_0000_0000)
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

        // @OPT: 1x1x8 at 0x8_0000_1000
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
        let push_bin = |out: &mut Vec<u8>, bid: u32, core: i16, mask: u32, addr: u64, data: &[u8]| {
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
        push_bin(&mut out, 0xFF40, 1, 0x20, ARIES_DRAM_BASE_ADDR + 0x2000, &make_instr(0x0000));
        push_bin(&mut out, 0xFF14, 1, 0x20, 0x1_0080_0000, &make_instr(0x2000));
        push_bin(&mut out, 0xFF40, -2, 0x01, ARIES_DRAM_BASE_ADDR + 0x3000, &make_instr(0x0000));
        push_bin(&mut out, 0xFF14, -2, 0x01, 0x1_0880_0000, &make_instr(0x3000));
        push_bin(&mut out, 0xFF40, -2, 0x03, ARIES_DRAM_BASE_ADDR + 0x4000, &make_instr(0x0000));
        push_bin(&mut out, 0xFF14, -2, 0x03, 0x1_0880_0000, &make_instr(0x4000));
        push_bin(&mut out, 0xFF40, -2, 0x04, ARIES_DRAM_BASE_ADDR + 0x5000, &make_instr(0x0000));
        push_bin(&mut out, 0xFF14, -2, 0x04, 0x1_0880_0000, &make_instr(0x5000));
        push_bin(&mut out, 0xFF14, -2, 0x04, 0x1_1880_0000, &make_instr(0x5000));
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

    #[test]
    fn multi_replica_single_and_global4_with_mode_filtered_relocs() {
        let tmp = std::env::temp_dir().join("aries_rt_test_replicas.mxq");
        write_relocatable_test_mxq(&tmp);

        let mock = Arc::new(MockDevice::new());
        let rt = AriesRuntime::from_device(mock.clone());

        // 1. Single mode replicates across all 8 local cores striped across all 4 DDR banks
        let single = rt.load_mxq(&tmp, Some(CoreMode::Single)).expect("load single");
        assert_eq!(single.memory_stats().replica_count, 8);
        assert_eq!(single.memory_stats().imem_blobs_loaded, 8);
        assert_eq!(mock.active_ddr_allocations(), 8);
        // Check Core 2 (seq 2, bank 1 -> 0x9) IMEM got L1=0x9 and L2=0x9 (relocated exactly once!)
        let mut imem_s2 = [0u8; 64];
        mock.dma_read(0x1_0180_0000, &mut imem_s2).unwrap();
        let w2_lo = u32::from_le_bytes(imem_s2[16..20].try_into().unwrap());
        let w3_lo = u32::from_le_bytes(imem_s2[24..28].try_into().unwrap());
        assert_eq!((w2_lo >> 8) & 0xF, 0x9, "Single core 2 L1 bank nibble must be 0x9");
        assert_eq!(w3_lo & 0xF, 0x9, "Single core 2 L2 bank nibble must be 0x9");

        // Verify zero-copy infer_f32_into works cleanly
        let input = vec![0.5f32; 4 * 4 * 3];
        let mut out_buf = vec![0.0f32; 8];
        let n = single.infer_f32_into(&input, &mut out_buf).expect("infer_into");
        assert_eq!(n, 8);

        drop(single);
        assert_eq!(mock.active_ddr_allocations(), 0);

        // 2. Global4 mode allocates 4 bank-striped ping-pong arenas (2 clusters x 2 arenas on banks 0,2,1,3)
        let g4 = rt.load_mxq(&tmp, Some(CoreMode::Global4)).expect("load global4");
        assert_eq!(g4.memory_stats().replica_count, 2);
        assert_eq!(g4.memory_stats().ping_pong_arenas, 4);
        assert_eq!(g4.memory_stats().imem_blobs_loaded, 2);
        assert_eq!(mock.active_ddr_allocations(), 4);

        // Verify C1 IMEM (0x1_1880_0000, bank 2 -> 0xA) was patched ONCE by slot 19 (not slot 17!)
        let mut imem_c1 = [0u8; 64];
        mock.dma_read(0x1_1880_0000, &mut imem_c1).unwrap();
        let patched_lo = u32::from_le_bytes(imem_c1[8..12].try_into().unwrap());
        let patched_l1 = (u32::from_le_bytes(imem_c1[16..20].try_into().unwrap()) >> 8) & 0xF;
        let patched_l2 = u32::from_le_bytes(imem_c1[24..28].try_into().unwrap()) & 0xF;
        assert_eq!(patched_lo, 0x4000u32, "Bank 2 base offset lo must remain 0x4000");
        assert_eq!(patched_l1, 0xA, "C1 L1 bank nibble must be 0xA (patched once, not doubled)");
        assert_eq!(patched_l2, 0xA, "C1 L2 bank nibble must be 0xA (patched once, not doubled)");
        assert_eq!(g4.infer_f32_into(&input, &mut out_buf).unwrap(), 8);

        drop(g4);
        assert_eq!(mock.active_ddr_allocations(), 0);

        // 3. Global8 mode allocates 2 bank-striped ping-pong arenas (banks 0 & 2) with mode-filtered slot-20 relocs
        let g8 = rt.load_mxq(&tmp, Some(CoreMode::Global8)).expect("load global8");
        assert_eq!(g8.memory_stats().replica_count, 1);
        assert_eq!(g8.memory_stats().ping_pong_arenas, 2);
        assert_eq!(mock.active_ddr_allocations(), 2);
        // Arena 1 (bank 2 -> delta_lo=0, bank_delta=2) patches L1 + L2 across 3 blobs = 6
        assert_eq!(g8.memory_stats().reloc_patches_applied, 6);
        let n = g8.infer_f32_into(&input, &mut out_buf).expect("g8 infer_into");
        assert_eq!(n, 8);
        let r = g8.infer_f32(&input, None, None).expect("g8 infer_f32");
        assert_eq!(r.outputs[0].len(), 8);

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
    fn per_region_axi4_alignment_relocation() {
        let tmp = std::env::temp_dir().join("aries_rt_test_region_align.mxq");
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
        let mut imem_data = vec![0u8; 64];
        imem_data[8..12].copy_from_slice(&(instr_orig as u32).to_le_bytes());
        imem_data[16..20].copy_from_slice(&0x0000_0800u32.to_le_bytes());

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
        let model = rt.load_mxq(&tmp, Some(CoreMode::Single)).expect("load aligned");

        // Replica 0 (Bank 0) should relocate wt_orig (0x2340) to 64 KiB boundary (0x8_0001_0000)!
        let wt_new = model.translate_addr(wt_orig);
        assert_eq!(wt_new & 0xFFFF, 0, "64 KiB weight region must be 64 KiB aligned");
        assert_eq!(wt_new, ARIES_DRAM_BASE_ADDR + 0x10000);

        let instr_new = model.translate_addr(instr_orig);
        assert_eq!(instr_new & 0xFFF, 0, "instruction region must be 4 KiB aligned");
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
}
