// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Runtime extensions for Mobilint ARIES / MLA100:
//! - Backward-compatible `@MMA` `"xylo_ext"` extractor
//! - Zero-copy `mmap` `.mxqpack` (`MXQP` v1) archive reader and validator
//! - Sequential & pipelined `<= 64 MiB` `StreamingChunkUploader`
//! - LRU hot-expert DDR cache & prefetcher (`ExpertCacheManager`)
//! - Declarative BAR4 dynamic register writer (`DynParamWriter`)
//! - Built-in pre/post-processing operators (`PrePostProcessor`) and `HybridGraphExecutor`
//! - Multi-card Tensor-Parallel / Pipeline-Parallel `MeshCoordinator`

#![deny(unsafe_code)]

pub mod archive;
pub mod dyn_params;
pub mod error;
pub mod expert_cache;
pub mod file_sums;
pub(crate) mod host_simd;
pub(crate) mod kv_touch;
pub mod mesh;
pub mod mma;
pub(crate) mod moe_dispatch;
pub mod multimodal_pack;
pub mod onnx_kernels;
mod onnx_unary;
pub mod ops;
mod pack_chat;
pub mod pack_linears;
pub mod pack_llm;
pub mod pack_minicpm5;
pub mod pack_mm;
pub mod pack_nemotron_h;
pub mod pack_onnx;
pub mod pack_probe;
pub mod pack_qwen;
pub mod pack_raon;
pub mod portable_math;
pub mod schema;
pub mod smolvla;
pub mod streaming;

pub use archive::{
    BundleEntryMeta, BundleVerifyReport, CompressionKind, EntryKind, ExpertEntry, ExpertTable,
    FEATURE_A16_S8S8_V1, FEATURE_BATCHED_GEMM_V1, FEATURE_HADAMARD_BLOCK_V1, FEATURE_W6_PLANES_V1,
    FLAG_COMPRESSED_CHUNKS, FLAG_HAS_A16_ACTIVATIONS, FLAG_HAS_BATCHED_PREFILL,
    FLAG_HAS_EXPERT_TABLE, FLAG_HAS_HADAMARD_ROTATION, FLAG_HAS_STREAM_CHUNKS, FLAG_HAS_XYLO_EXT,
    HostTensorDtype, MAX_STREAM_CHUNK_BYTES, MXQP_HEADER_SIZE, MXQP_MAGIC, MXQP_VERSION,
    MXQP_VERSION_EXTENDED, MxqPackArchive, MxqPackHeader, MxqPackManifest, PAYLOAD_ALIGN,
    StreamChunkDesc, StreamChunkTable, TOC_ENTRY_SIZE, TocEntry, crc32_hash, decompress_bytes,
    hex_encode, sha256_bytes,
};
pub use dyn_params::{DynParamValues, DynParamWriter};
pub use error::{ExtRuntimeError, Result};
pub use expert_cache::{ExpertCacheManager, ExpertCacheStats, ExpertResidency};
pub use file_sums::{FILE_SUMS, FileSums};
pub use mesh::{CardPartition, MAX_MESH_CARDS, MeshCollectiveInput, MeshCoordinator, MeshPlan};
pub use mma::{
    extract_xylo_ext_from_archive, extract_xylo_ext_from_bytes, extract_xylo_ext_from_file,
};
pub use multimodal_pack::{
    AudioPackEncoder, EncodedAudioOutput, EncodedVisionOutput, MultimodalPackFamily,
    MultimodalPromptSplice, MultimodalSpecialTokens, VisionPackEncoder,
    detect_multimodal_pack_family, splice_multimodal_prompt,
};
pub use onnx_unary::Unary;
pub use ops::{
    AriesSubgraphRunner, HybridGraphExecutor, PrePostProcessor, RoutedExpert, SubgraphRunner,
    YoloDetection,
};
pub use pack_linears::{LINEARS_MANIFEST, LinearInfo, LinearsPack};
pub use pack_llm::core_steps::{CoreStep, CoreStepRecord, run_core_steps};
pub use pack_llm::{
    ArenaArgs, DispatchPhase, Gemma4PackRunner, LoadPoint, PackBackend, PackGenReport,
    PackLlmOptions, PackLlmRunner, PlacementTrace, TokenSink, VERSION_WITH_COMMIT,
    format_gemma4_chat_prompt, runtime_build_info, trace_pack_placement, with_cpu_sim_device_order,
};
pub use pack_minicpm5::{MiniCpm5MoEPackConfig, MiniCpm5MoEPackRunner};
pub use pack_mm::Gemma4MmEncoder;
pub use pack_nemotron_h::{NemotronHBlockKind, NemotronHPackConfig, NemotronHPackRunner};
pub use pack_onnx::{
    ONNX_PACK_PLAN_ENTRY, ONNX_PACK_PLAN_VERSION, OnnxPackInferResult, OnnxPackOp, OnnxPackOpKind,
    OnnxPackOutput, OnnxPackPlan, OnnxPackRunner, OnnxPackTensorInfo, PackFusedAct, PackPadMode,
};
pub use pack_probe::{
    ProbeDdrRegion, ProbeDispatch, ProbeImem, ProbeOptions, ProbeRecord, ProbeReport,
    ProbeShardPlacement, probe_pack_projections,
};
pub use pack_qwen::{
    QwenLlamaPackRunner, current_llama3_chat_date, format_llama3_chat_prompt,
    format_llama3_chat_prompt_with_date, format_qwen_chat_prompt, format_qwen25_chat_prompt,
};
pub use pack_raon::RaonPackRunner;
pub use schema::{
    ARIES_C0_DYN_PARAM_BASE, ARIES_C1_DYN_PARAM_BASE, ARIES_DEFAULT_CARD_DDR_BYTES,
    ArchComponentRef, ArchFamily, AudioMelHint, CardMemoryBudget, ClassificationHint, CollectiveOp,
    DynParamBinding, DynParamCluster, DynParamSlot, HostOpKind, HybridNode, HybridNodeKind,
    LayerQuantMeta, MeshCollectiveSpec, QuantMethodTag, QuantScheme, RgbNormalizeHint,
    TensorLayout, XYLO_EXT_MMA_KEY, XYLO_EXT_SCHEMA_VERSION, XyloArch, XyloDynParams, XyloExt,
    XyloHybridGraph, XyloIoHints, XyloMesh, XyloQuant, YoloDecodeHint,
};
pub use streaming::{StreamingChunkUploader, UploadStats};

#[cfg(test)]
mod tests {
    use super::*;
    use aries_ioctl::{
        AriesDevice, CoreLockGrant, CoreSelection, DriverInfo, FastInfo, HardwareTelemetry,
        LockCoreMode, MockDevice, ProcessInfo,
    };
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex};

    /// Thin recording wrapper around `MockDevice` capturing BAR4 `reg_write32` calls and
    /// enforcing a configurable `max_dma_bytes` ceiling for unit tests.
    struct RecordingDevice {
        inner: MockDevice,
        reg_writes: Mutex<Vec<(u64, u32)>>,
        max_dma_override: Option<u32>,
        observed_dma_sizes: Mutex<Vec<usize>>,
    }

    impl RecordingDevice {
        fn new(max_dma_override: Option<u32>) -> Self {
            Self {
                inner: MockDevice::new(),
                reg_writes: Mutex::new(Vec::new()),
                max_dma_override,
                observed_dma_sizes: Mutex::new(Vec::new()),
            }
        }

        fn reg_writes(&self) -> Vec<(u64, u32)> {
            self.reg_writes.lock().expect("lock").clone()
        }

        fn observed_dma_sizes(&self) -> Vec<usize> {
            self.observed_dma_sizes.lock().expect("lock").clone()
        }
    }

    impl AriesDevice for RecordingDevice {
        fn backend_name(&self) -> &'static str {
            "recording-mock"
        }
        fn driver_info(&self) -> aries_ioctl::Result<DriverInfo> {
            self.inner.driver_info()
        }
        fn fast_info(&self) -> aries_ioctl::Result<Option<FastInfo>> {
            let mut fi = self.inner.fast_info()?;
            if let (Some(f), Some(cap)) = (&mut fi, self.max_dma_override) {
                f.max_dma_bytes = cap;
            }
            Ok(fi)
        }
        fn telemetry(&self) -> aries_ioctl::Result<HardwareTelemetry> {
            self.inner.telemetry()
        }
        fn alloc_ddr(
            &self,
            byte_size: u64,
            align_log2: u8,
            fixed_addr: Option<u64>,
        ) -> aries_ioctl::Result<u64> {
            self.inner.alloc_ddr(byte_size, align_log2, fixed_addr)
        }
        fn free_ddr(&self, phy_addr: u64) -> aries_ioctl::Result<()> {
            self.inner.free_ddr(phy_addr)
        }
        fn dma_write(&self, npu_phy_addr: u64, src: &[u8]) -> aries_ioctl::Result<()> {
            self.observed_dma_sizes
                .lock()
                .expect("lock")
                .push(src.len());
            self.inner.dma_write(npu_phy_addr, src)
        }
        fn dma_read(&self, npu_phy_addr: u64, dst: &mut [u8]) -> aries_ioctl::Result<()> {
            self.inner.dma_read(npu_phy_addr, dst)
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
        fn wait_done(&self, selection: CoreSelection, timeout_ms: u64) -> aries_ioctl::Result<()> {
            self.inner.wait_done(selection, timeout_ms)
        }
        fn process_snapshots(&self) -> aries_ioctl::Result<Vec<ProcessInfo>> {
            self.inner.process_snapshots()
        }
        fn reg_write32(&self, phys_off: u64, val: u32) -> aries_ioctl::Result<()> {
            self.reg_writes.lock().expect("lock").push((phys_off, val));
            Ok(())
        }
    }

    /// Minimal self-contained `.mxqpack` writer for unit tests inside `aries-ext`.
    fn build_test_mxqpack(
        entry_name: &str,
        entry_raw: &[u8],
        chunk_size: usize,
        compression: CompressionKind,
        experts: &[(u32, u32, Vec<u8>)],
    ) -> Vec<u8> {
        let align = |v: u64, a: u64| (v + (a - 1)) & !(a - 1);
        let compress = |raw: &[u8]| -> Vec<u8> {
            match compression {
                CompressionKind::None => raw.to_vec(),
                CompressionKind::Lz4 => lz4_flex::block::compress(raw),
                CompressionKind::Zstd => zstd::bulk::compress(raw, 3).unwrap(),
            }
        };

        let mut spans: Vec<(TocEntry, u64, Vec<u8>)> = Vec::new();
        let mut chunks_meta = Vec::new();
        let mut rel = 0u64;
        let mut stored_total = 0u64;

        let mut off = 0usize;
        let multi = entry_raw.len() > chunk_size;
        while off < entry_raw.len() {
            let end = (off + chunk_size).min(entry_raw.len());
            let sl = &entry_raw[off..end];
            let st = compress(sl);
            let rel_off = align(rel, PAYLOAD_ALIGN);
            let toc_idx = spans.len() as u32;
            let raw_sha = sha256_bytes(sl);
            let raw_crc = crc32fast::hash(sl);
            let st_crc = crc32fast::hash(&st);
            stored_total += st.len() as u64;
            spans.push((
                TocEntry {
                    entry_id: toc_idx,
                    kind: if multi {
                        EntryKind::StreamChunk
                    } else {
                        EntryKind::HostTensor
                    },
                    compression,
                    file_offset: 0,
                    stored_len: st.len() as u64,
                    raw_len: sl.len() as u64,
                    stored_crc32: st_crc,
                    raw_crc32: raw_crc,
                    raw_sha256: raw_sha,
                },
                rel_off,
                st.clone(),
            ));
            chunks_meta.push(StreamChunkDesc {
                chunk_index: chunks_meta.len() as u32,
                toc_index: toc_idx,
                entry_name: entry_name.to_owned(),
                logical_offset: off as u64,
                file_offset: 0,
                comp_len: st.len() as u64,
                raw_len: sl.len() as u64,
                compression,
                crc32: raw_crc,
                sha256: hex_encode(&raw_sha),
            });
            rel = rel_off + st.len() as u64;
            off = end;
        }

        let mut expert_entries = Vec::new();
        let mut max_stride = PAYLOAD_ALIGN;
        for (l, e, raw) in experts {
            let st = compress(raw);
            let rel_off = align(rel, PAYLOAD_ALIGN);
            let toc_idx = spans.len() as u32;
            let raw_sha = sha256_bytes(raw);
            let raw_crc = crc32fast::hash(raw);
            let st_crc = crc32fast::hash(&st);
            max_stride = max_stride.max(align(raw.len() as u64, PAYLOAD_ALIGN));
            spans.push((
                TocEntry {
                    entry_id: toc_idx,
                    kind: EntryKind::MoEExpert,
                    compression,
                    file_offset: 0,
                    stored_len: st.len() as u64,
                    raw_len: raw.len() as u64,
                    stored_crc32: st_crc,
                    raw_crc32: raw_crc,
                    raw_sha256: raw_sha,
                },
                rel_off,
                st.clone(),
            ));
            expert_entries.push(ExpertEntry {
                layer_idx: *l,
                expert_idx: *e,
                toc_index: toc_idx,
                file_offset: 0,
                comp_len: st.len() as u64,
                raw_len: raw.len() as u64,
                npu_ddr_size: raw.len() as u64,
                compression,
                crc32: raw_crc,
                sha256: hex_encode(&raw_sha),
            });
            rel = rel_off + st.len() as u64;
        }

        let expert_table = if expert_entries.is_empty() {
            None
        } else {
            Some(ExpertTable {
                num_layers: 2,
                num_experts_per_layer: 4,
                hot_ddr_budget_bytes: max_stride * 2,
                slot_stride_bytes: max_stride,
                experts: expert_entries,
            })
        };

        let mut manifest = MxqPackManifest {
            format_version: MXQP_VERSION,
            bundle_name: "unit-test".into(),
            default_chunk_bytes: chunk_size as u64,
            xylo_ext: XyloExt {
                xylo_dyn_params: Some(XyloDynParams::aries_mla100_default()),
                xylo_arch: Some(XyloArch::new(ArchFamily::Qwen4MoE)),
                ..XyloExt::default()
            },
            entries: vec![BundleEntryMeta {
                toc_index: 0,
                name: entry_name.to_owned(),
                kind: EntryKind::HostTensor,
                dtype: Some(HostTensorDtype::RawBytes),
                shape: vec![entry_raw.len() as u64],
                compression,
                raw_len: entry_raw.len() as u64,
                stored_len: stored_total,
                crc32: crc32fast::hash(entry_raw),
                sha256: hex_encode(&sha256_bytes(entry_raw)),
                chunk_range: Some([0, chunks_meta.len() as u32]),
                npu_ddr_addr: None,
            }],
            stream_chunks: StreamChunkTable {
                max_chunk_bytes: chunk_size as u64,
                chunks: chunks_meta,
            },
            expert_table,
            required_features: Vec::new(),
        };

        let toc_bytes = (spans.len() * TOC_ENTRY_SIZE) as u64;
        let mut payload_off = align(64 + 512 + toc_bytes, PAYLOAD_ALIGN);
        let (mb, toc_off) = loop {
            for ch in &mut manifest.stream_chunks.chunks {
                ch.file_offset = payload_off + spans[ch.toc_index as usize].1;
            }
            if let Some(et) = &mut manifest.expert_table {
                for ex in &mut et.experts {
                    ex.file_offset = payload_off + spans[ex.toc_index as usize].1;
                }
            }
            let mb = serde_json::to_vec(&manifest).unwrap();
            let to = align(64 + mb.len() as u64, 8);
            let po = align(to + toc_bytes, PAYLOAD_ALIGN);
            if po == payload_off {
                break (mb, to);
            }
            payload_off = po;
        };

        for (t, rel_o, _) in &mut spans {
            t.file_offset = payload_off + *rel_o;
        }
        let total_size = spans
            .last()
            .map(|(t, _, _)| t.file_offset + t.stored_len)
            .unwrap_or(payload_off);

        let mut hdr = [0u8; MXQP_HEADER_SIZE];
        hdr[0..4].copy_from_slice(&MXQP_MAGIC);
        hdr[4..6].copy_from_slice(&MXQP_VERSION.to_le_bytes());
        let flags = FLAG_HAS_STREAM_CHUNKS
            | FLAG_HAS_XYLO_EXT
            | if manifest.expert_table.is_some() {
                FLAG_HAS_EXPERT_TABLE
            } else {
                0
            }
            | if compression != CompressionKind::None {
                FLAG_COMPRESSED_CHUNKS
            } else {
                0
            };
        hdr[6..8].copy_from_slice(&flags.to_le_bytes());
        hdr[0x08..0x10].copy_from_slice(&64u64.to_le_bytes());
        hdr[0x10..0x18].copy_from_slice(&(mb.len() as u64).to_le_bytes());
        hdr[0x18..0x1C].copy_from_slice(&crc32fast::hash(&mb).to_le_bytes());
        hdr[0x1C..0x20].copy_from_slice(&(spans.len() as u32).to_le_bytes());
        hdr[0x20..0x28].copy_from_slice(&toc_off.to_le_bytes());
        hdr[0x28..0x30].copy_from_slice(&payload_off.to_le_bytes());
        hdr[0x30..0x38].copy_from_slice(&total_size.to_le_bytes());
        let hcrc = crc32fast::hash(&hdr[0..0x3C]);
        hdr[0x3C..0x40].copy_from_slice(&hcrc.to_le_bytes());

        let mut out = Vec::with_capacity(total_size as usize);
        out.extend_from_slice(&hdr);
        out.extend_from_slice(&mb);
        out.resize(toc_off as usize, 0);
        for (t, _, _) in &spans {
            let mut b = [0u8; TOC_ENTRY_SIZE];
            b[0x00..0x04].copy_from_slice(&t.entry_id.to_le_bytes());
            let kc: u16 = match t.kind {
                EntryKind::MxqSubgraph => 0,
                EntryKind::HostTensor => 1,
                EntryKind::Tokenizer => 2,
                EntryKind::ChatTemplate => 3,
                EntryKind::Config => 4,
                EntryKind::MoEExpert => 5,
                EntryKind::StreamChunk => 6,
                EntryKind::Custom => 7,
            };
            let cc: u16 = match t.compression {
                CompressionKind::None => 0,
                CompressionKind::Lz4 => 1,
                CompressionKind::Zstd => 2,
            };
            b[0x04..0x06].copy_from_slice(&kc.to_le_bytes());
            b[0x06..0x08].copy_from_slice(&cc.to_le_bytes());
            b[0x08..0x10].copy_from_slice(&t.file_offset.to_le_bytes());
            b[0x10..0x18].copy_from_slice(&t.stored_len.to_le_bytes());
            b[0x18..0x20].copy_from_slice(&t.raw_len.to_le_bytes());
            b[0x20..0x24].copy_from_slice(&t.stored_crc32.to_le_bytes());
            b[0x24..0x28].copy_from_slice(&t.raw_crc32.to_le_bytes());
            b[0x28..0x48].copy_from_slice(&t.raw_sha256);
            out.extend_from_slice(&b);
        }
        out.resize(payload_off as usize, 0);
        for (t, _, data) in &spans {
            out.resize(t.file_offset as usize, 0);
            out.extend_from_slice(data);
        }
        out
    }

    #[test]
    fn dyn_param_writer_writes_exact_bar4_slots() {
        let dev = RecordingDevice::new(None);
        let spec =
            XyloDynParams::aries_mla100_default().with_named_slot("active_expert_id", 0x10, 0x1); // cluster 0 only
        let writer = DynParamWriter::new(spec);
        let vals = DynParamValues::new(0x1000, 0x2000, 128, 512).with_named("active_expert_id", 7);

        let writes = writer.write_to_device(&dev, &vals).expect("write bar4");
        assert_eq!(writes, dev.reg_writes());
        assert_eq!(
            writes,
            vec![
                (ARIES_C0_DYN_PARAM_BASE, 0x1000),
                (ARIES_C0_DYN_PARAM_BASE + 0x04, 0x2000),
                (ARIES_C0_DYN_PARAM_BASE + 0x08, 128),
                (ARIES_C0_DYN_PARAM_BASE + 0x0c, 640),
                (ARIES_C0_DYN_PARAM_BASE + 0x10, 7),
                (ARIES_C1_DYN_PARAM_BASE, 0x1000),
                (ARIES_C1_DYN_PARAM_BASE + 0x04, 0x2000),
                (ARIES_C1_DYN_PARAM_BASE + 0x08, 128),
                (ARIES_C1_DYN_PARAM_BASE + 0x0c, 640),
            ]
        );
    }

    #[test]
    fn streaming_chunk_uploader_sequential_and_pipelined_honor_max_dma_bytes() {
        let payload: Vec<u8> = (0..(96 * 1024))
            .map(|i| ((i * 13 + 7) & 0xFF) as u8)
            .collect();
        let pack = build_test_mxqpack(
            "weights.bin",
            &payload,
            32 * 1024,
            CompressionKind::Lz4,
            &[],
        );
        let archive = MxqPackArchive::from_bytes(pack).expect("parse archive");
        archive.verify_all().expect("verify archive");

        // Configure device with a tight 16 KiB max_dma_bytes ceiling -> each 32 KiB chunk must split into 2 DMA ops!
        let dev = RecordingDevice::new(Some(16 * 1024));
        let uploader = StreamingChunkUploader::for_device(&dev).expect("uploader");
        assert_eq!(uploader.max_dma_bytes(), 16 * 1024);

        let ddr_seq = dev.alloc_ddr(payload.len() as u64, 12, None).unwrap();
        let st_seq = uploader
            .upload_entry_sequential(&archive, "weights.bin", &dev, ddr_seq)
            .expect("seq upload");
        assert_eq!(st_seq.chunks_uploaded, 3);
        assert_eq!(st_seq.dma_transfers, 6);
        assert_eq!(st_seq.raw_bytes_uploaded, payload.len() as u64);
        let mut back = vec![0u8; payload.len()];
        uploader
            .dma_read_bounded(&dev, ddr_seq, &mut back)
            .expect("bounded read");
        assert_eq!(back, payload);

        let ddr_pipe = dev.alloc_ddr(payload.len() as u64, 12, None).unwrap();
        let st_pipe = uploader
            .upload_entry_pipelined(&archive, "weights.bin", &dev, ddr_pipe)
            .expect("pipelined upload");
        assert!(st_pipe.pipelined);
        assert_eq!(st_pipe.chunks_uploaded, 3);
        assert_eq!(st_pipe.dma_transfers, 6);
        let mut back_pipe = vec![0u8; payload.len()];
        uploader
            .dma_read_bounded(&dev, ddr_pipe, &mut back_pipe)
            .expect("bounded read pipe");
        assert_eq!(back_pipe, payload);

        // Every single DMA transfer observed on device must be <= 16 KiB.
        assert!(dev.observed_dma_sizes().iter().all(|&n| n <= 16 * 1024));
        dev.free_ddr(ddr_seq).unwrap();
        dev.free_ddr(ddr_pipe).unwrap();
    }

    #[test]
    fn expert_cache_manager_lru_eviction_and_prefetch() {
        let experts = vec![
            (0, 0, vec![0x11u8; 4096]),
            (0, 1, vec![0x22u8; 4096]),
            (0, 2, vec![0x33u8; 4096]),
            (1, 0, vec![0x44u8; 4096]),
        ];
        let pack = build_test_mxqpack(
            "meta.bin",
            &[1, 2, 3, 4],
            4096,
            CompressionKind::Zstd,
            &experts,
        );
        let archive = MxqPackArchive::from_bytes(pack).expect("parse");
        let table = archive
            .manifest()
            .expert_table
            .as_ref()
            .expect("expert table");

        let mock = Arc::new(MockDevice::new());
        {
            let mut cache =
                ExpertCacheManager::from_expert_table(mock.clone(), table, Some(2)).expect("cache");
            // Miss (0,0) and (0,1) -> fills 2 slots
            let r0 = cache.ensure_resident(0, 0, &archive).expect("load e0");
            assert!(!r0.cache_hit);
            let r1 = cache.ensure_resident(0, 1, &archive).expect("load e1");
            assert!(!r1.cache_hit);

            // Hit (0,0) -> promotes (0,0) to MRU, making (0,1) the LRU victim
            let r0_hit = cache.ensure_resident(0, 0, &archive).expect("hit e0");
            assert!(r0_hit.cache_hit);
            assert_eq!(r0_hit.npu_ddr_addr, r0.npu_ddr_addr);

            // Miss (0,2) -> must evict (0,1), keeping (0,0) resident!
            let r2 = cache.ensure_resident(0, 2, &archive).expect("load e2");
            assert!(!r2.cache_hit);
            assert_eq!(r2.slot_index, r1.slot_index);
            assert!(cache.is_resident(0, 0));
            assert!(!cache.is_resident(0, 1));
            assert!(cache.is_resident(0, 2));

            // Verify DDR contents of (0,2) match 0x33!
            let mut buf = [0u8; 4096];
            mock.dma_read(r2.npu_ddr_addr, &mut buf).unwrap();
            assert!(buf.iter().all(|&b| b == 0x33));

            // Prefetch (1,0) into queue and drain it
            cache.enqueue_prefetch(1, 0);
            let drained = cache.drain_prefetch(&archive, 1).expect("prefetch");
            assert_eq!(drained, 1);
            assert!(cache.is_resident(1, 0));

            let st = cache.stats();
            assert_eq!(st.hits, 1);
            assert_eq!(st.misses, 3);
            assert_eq!(st.evictions, 2);
            assert_eq!(st.prefetches_completed, 1);
            assert!((st.hit_rate() - 0.25).abs() < 1e-6);
        }
        // Drop must free the DDR pool cleanly.
        assert_eq!(mock.active_ddr_allocations(), 0);
    }

    fn assert_expert_cache_dma_fault(prefetch: bool) {
        let archive = MxqPackArchive::from_bytes(build_test_mxqpack(
            "meta.bin",
            &[1],
            4096,
            CompressionKind::Zstd,
            &[(0, 0, vec![1; 4096]), (0, 1, vec![2; 4096])],
        ))
        .unwrap();
        for uncertain in [false, true] {
            let mock = Arc::new(MockDevice::with_strict_dma());
            let mut cache = ExpertCacheManager::new(mock.clone(), 1, 4096).unwrap();
            if prefetch {
                cache.ensure_resident(0, 0, &archive).unwrap();
                cache.enqueue_prefetch(0, 1);
            }
            let before = mock.stats();
            if uncertain {
                mock.fail_next_dma_stop();
            } else {
                mock.timeout_next_dma();
            }
            let err = if prefetch {
                cache.drain_prefetch(&archive, 1).unwrap_err()
            } else {
                cache.ensure_resident(0, 1, &archive).unwrap_err()
            };
            assert!(matches!(&err, ExtRuntimeError::Ioctl(e) if e.dma_uncertain() == uncertain));
            assert!(!cache.is_resident(0, 1));
            let failed = mock.stats();
            assert_eq!(failed.dma_writes, before.dma_writes);
            if uncertain {
                let retry = cache.ensure_resident(0, 1, &archive);
                let drain = cache.drain_prefetch(&archive, 1);
                drop(cache);
                for err in [retry.unwrap_err(), drain.unwrap_err()] {
                    assert!(err.to_string().contains("unconfirmed DMA"), "{err}");
                }
                assert_eq!(mock.stats().dma_pin_attempts, failed.dma_pin_attempts);
            } else {
                assert_eq!(cache.ensure_resident(0, 1, &archive).unwrap().slot_index, 0);
                drop(cache);
            }
            let stats = mock.stats();
            assert_eq!(stats.dma_inflight, usize::from(uncertain));
            assert_eq!(mock.ddr_free_attempts(), u64::from(!uncertain));
            assert_eq!(stats.ddr_free_count, u64::from(!uncertain));
            if uncertain {
                assert_eq!(stats.dma_host_releases, before.dma_host_releases);
            } else {
                assert_eq!(stats.dma_pin_count, stats.dma_unpin_count);
            }
        }
    }

    #[test]
    fn dma_fault_expert_cache_miss() {
        assert_expert_cache_dma_fault(false);
    }

    #[test]
    fn dma_fault_expert_cache_prefetch_eviction() {
        assert_expert_cache_dma_fault(true);
    }

    #[test]
    fn prepost_processor_and_hybrid_graph_executor() {
        // 1. RGB normalize
        let rgb = vec![255u8; 4 * 4 * 3];
        let norm = PrePostProcessor::rgb_normalize(
            &rgb,
            4,
            4,
            &RgbNormalizeHint {
                mean: [0.5, 0.5, 0.5],
                std: [0.5, 0.5, 0.5],
                scale: 1.0 / 255.0,
                bgr_order: false,
                letterbox: false,
                target_hw: [2, 2],
            },
        )
        .expect("rgb_normalize");
        assert_eq!(norm.len(), 12);
        assert!(norm.iter().all(|&v| (v - 1.0).abs() < 1e-5));

        // 2. YOLO decode + NMS (2 overlapping boxes of class 0 + 1 distinct box of class 1)
        let preds = vec![
            // cx, cy, w, h, cls0, cls1
            50.0, 50.0, 20.0, 20.0, 0.90, 0.05, // box 0 (keep)
            51.0, 51.0, 20.0, 20.0, 0.80, 0.05, // box 1 (high IoU with box 0, suppress!)
            150.0, 150.0, 20.0, 20.0, 0.10, 0.75, // box 2 (class 1, keep)
        ];
        let dets = PrePostProcessor::yolo_decode_and_nms(
            &preds,
            3,
            &YoloDecodeHint {
                num_classes: 2,
                conf_threshold: 0.5,
                iou_threshold: 0.45,
                max_detections: 10,
                strides: vec![8],
                reg_max: 0,
                anchor_free: true,
            },
        )
        .expect("yolo");
        assert_eq!(dets.len(), 2);
        assert_eq!(dets[0].class_id, 0);
        assert_eq!(dets[1].class_id, 1);

        // 3. RmsNorm, LayerNorm, RoPE, SwiGLU, GeGLU, MelSpectrogram, RouterTopK
        let rms = PrePostProcessor::rms_norm(&[3.0, 4.0], &[1.0, 1.0], 0.0).unwrap();
        let expected_rms = (25.0f32 / 2.0).sqrt();
        assert!((rms[0] - 3.0 / expected_rms).abs() < 1e-5);

        let ln = PrePostProcessor::layer_norm(&[1.0, 3.0], &[1.0, 1.0], Some(&[0.0, 0.0]), 1e-5)
            .unwrap();
        assert!((ln[0] + 1.0).abs() < 1e-4 && (ln[1] - 1.0).abs() < 1e-4);

        let mut q = vec![1.0f32, 0.0, 0.0, 1.0];
        PrePostProcessor::rope(&mut q, 4, 1, 10_000.0).unwrap();
        assert!((q[0] - 1.0f32.cos()).abs() < 1e-5);

        let sw = PrePostProcessor::swiglu(&[0.0, 1.0], &[2.0, 3.0]).unwrap();
        assert!((sw[0] - 0.0).abs() < 1e-6);
        assert!(sw[1] > 2.0);

        let ge = PrePostProcessor::geglu(&[1.0], &[2.0]).unwrap();
        assert!((ge[0] - 1.682).abs() < 0.02);

        let pcm: Vec<f32> = (0..128).map(|i| (i as f32 * 0.1).sin()).collect();
        let mel = PrePostProcessor::mel_spectrogram(
            &pcm,
            &AudioMelHint {
                sample_rate: 16000,
                n_fft: 64,
                hop_length: 32,
                n_mels: 8,
                f_min: 0.0,
                f_max: 8000.0,
                log_mel: true,
            },
        )
        .unwrap();
        assert_eq!(mel.len(), 3 * 8);

        let routed = PrePostProcessor::router_top_k(&[0.1, 3.0, 2.0, -1.0], 2, true);
        assert_eq!(routed.len(), 2);
        assert_eq!(routed[0].expert_idx, 1);
        assert_eq!(routed[1].expert_idx, 2);
        assert!(((routed[0].weight + routed[1].weight) - 1.0).abs() < 1e-6);

        // 4. HybridGraphExecutor DAG: RmsNorm -> Mock NPU Subgraph -> Softmax
        struct DummyNpu;
        impl SubgraphRunner for DummyNpu {
            fn run_subgraph(
                &self,
                component: &str,
                _entry_point: Option<&str>,
                _core_mode: Option<&str>,
                inputs: &[&[f32]],
            ) -> Result<Vec<Vec<f32>>> {
                assert_eq!(component, "block0.mxq");
                Ok(vec![inputs[0].iter().map(|&x| x * 2.0).collect()])
            }
        }

        let graph = XyloHybridGraph {
            inputs: vec!["x".into()],
            outputs: vec!["probs".into()],
            nodes: vec![
                HybridNode {
                    id: "norm".into(),
                    node: HybridNodeKind::HostOp {
                        op: HostOpKind::RmsNorm,
                        attrs: BTreeMap::new(),
                    },
                    inputs: vec!["x".into(), "norm_w".into()],
                    outputs: vec!["x_norm".into()],
                },
                HybridNode {
                    id: "npu".into(),
                    node: HybridNodeKind::NpuSubgraph {
                        component: "block0.mxq".into(),
                        entry_point: None,
                        core_mode: Some("global8".into()),
                    },
                    inputs: vec!["x_norm".into()],
                    outputs: vec!["logits".into()],
                },
                HybridNode {
                    id: "softmax".into(),
                    node: HybridNodeKind::HostOp {
                        op: HostOpKind::Softmax,
                        attrs: BTreeMap::new(),
                    },
                    inputs: vec!["logits".into()],
                    outputs: vec!["probs".into()],
                },
            ],
        };

        let exec = HybridGraphExecutor::new(graph).with_weight("norm_w", vec![1.0, 1.0, 1.0, 1.0]);
        let outs = exec
            .execute(
                &DummyNpu,
                BTreeMap::from([("x".into(), vec![0.0, 1.0, 2.0, 3.0])]),
            )
            .expect("execute hybrid dag");
        let probs = &outs["probs"];
        assert_eq!(probs.len(), 4);
        assert!((probs.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!(probs[3] > probs[2] && probs[2] > probs[1] && probs[1] > probs[0]);
    }

    #[test]
    fn mesh_coordinator_multi_card_tp_pp_and_collectives() {
        let spec = XyloMesh {
            cards: 4,
            tp: 2,
            pp: 2,
            device_paths: vec![
                "/dev/aries0".into(),
                "/dev/aries1".into(),
                "/dev/aries2".into(),
                "/dev/aries3".into(),
            ],
            collectives: vec![
                MeshCollectiveSpec {
                    stage_name: "stage0_tp_sum".into(),
                    op: CollectiveOp::AllReduceSum,
                    participating_cards: vec![0, 1],
                    tensor_elements: 4,
                    dtype_bytes: 4,
                },
                MeshCollectiveSpec {
                    stage_name: "stage0_to_stage1".into(),
                    op: CollectiveOp::SendRecv,
                    participating_cards: vec![0, 2],
                    tensor_elements: 4,
                    dtype_bytes: 4,
                },
            ],
            per_card_budgets: (0..4)
                .map(|c| CardMemoryBudget {
                    card_index: c,
                    ddr_total_bytes: ARIES_DEFAULT_CARD_DDR_BYTES,
                    weights_bytes: 4 * 1024 * 1024 * 1024,
                    kv_cache_bytes: 2 * 1024 * 1024 * 1024,
                    scratch_bytes: 512 * 1024 * 1024,
                    assigned_layers: if c < 2 { [0, 20] } else { [20, 40] },
                })
                .collect(),
        };

        let coord = MeshCoordinator::from_mock_mesh(&spec).expect("mesh");
        assert_eq!(coord.plan().tp_group(0), vec![0, 1]);
        assert_eq!(coord.plan().tp_group(1), vec![2, 3]);
        assert_eq!(coord.plan().pp_chain(0), vec![0, 2]);
        assert_eq!(coord.plan().pp_chain(1), vec![1, 3]);

        let ddr = coord.card_ddr_summary().expect("ddr summary");
        assert_eq!(ddr.len(), 4);
        assert!(
            ddr.iter()
                .all(|&(_, tot, _)| tot == ARIES_DEFAULT_CARD_DDR_BYTES)
        );

        let sum = coord
            .execute_collective(
                &spec.collectives[0],
                MeshCollectiveInput::HostShards(&[
                    vec![1.0, 2.0, 3.0, 4.0],
                    vec![10.0, 20.0, 30.0, 40.0],
                ]),
            )
            .expect("all_reduce_sum");
        assert_eq!(sum, Some(vec![11.0, 22.0, 33.0, 44.0]));

        let avg = coord
            .all_reduce_avg(&[vec![2.0, 4.0], vec![6.0, 8.0]])
            .expect("all_reduce_avg");
        assert_eq!(avg, vec![4.0, 6.0]);

        let gathered = coord
            .all_gather(&[vec![1.0, 2.0], vec![3.0, 4.0]])
            .expect("all_gather");
        assert_eq!(gathered, vec![1.0, 2.0, 3.0, 4.0]);

        let src = &coord.devices()[0];
        let dst = &coord.devices()[2];
        let src_ddr = aries_rt::DdrAllocation::alloc(src.clone(), 16, 12, None).unwrap();
        let dst_ddr = aries_rt::DdrAllocation::alloc(dst.clone(), 16, 12, None).unwrap();
        let (src_addr, dst_addr) = (src_ddr.phy_addr(), dst_ddr.phy_addr());
        let expected = [1.5f32, -2.5, 3.25, 0.0].map(f32::to_le_bytes).concat();
        src.dma_write(src_addr, &expected).unwrap();
        dst.dma_write(dst_addr, &[0xa5; 16]).unwrap();
        assert_eq!(
            coord
                .execute_collective(
                    &spec.collectives[1],
                    MeshCollectiveInput::Ddr { src_addr, dst_addr },
                )
                .expect("send_recv"),
            None
        );
        let mut arrived = [0; 16];
        dst.dma_read(dst_addr, &mut arrived).unwrap();
        assert_eq!(arrived.as_slice(), expected);

        let tp_out = coord
            .execute_tp_step(
                &[vec![1.0, 2.0], vec![3.0, 4.0]],
                CollectiveOp::AllReduceSum,
            )
            .expect("tp step");
        assert_eq!(tp_out, vec![vec![4.0, 6.0], vec![4.0, 6.0]]);
    }
}
