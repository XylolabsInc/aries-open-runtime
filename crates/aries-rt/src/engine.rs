// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
// SPDX-License-Identifier: Apache-2.0

//! Core ARIES inference runtime engine (sync + async multi-cluster execution).

use crate::error::{Result, RuntimeError};
use crate::memory::{
    DmaBufferPool, ImemTracker, LoadedMemoryStats, MxqMemoryPlan, PinnedBufferGuard,
    PinnedBufferPool,
};
use crate::quant::{
    dequantize_i8_to_f32_into, dequantize_i8_to_f32_last_token_into, dequantize_i8_to_f32_sg_into,
    dequantize_i8_to_f32_tiled64_all_into, pack_f32_to_f16, pack_f32_to_f16_tiled64,
    quantize_f32_to_i8_sg, quantize_f32_to_i8_tiled64, unpack_f16_to_f32_into,
    unpack_f16_to_f32_tiled64_into,
};
use crate::scheduler::CoreScheduler;
use aries_ioctl::{
    ARIES_OPEN_OP_WAIT_DONE, AriesDevice, CqBatchOp, DmaDirection, DriverInfo, FastInfo,
    HardwareTelemetry, LinuxDevice, MockDevice,
};
use aries_mxq::{
    CoreMode, ModeVariantTable, MxqArchive, MxqFile, MxqSummary, RmiEntry, TensorDesc,
    select_variant_from_tables,
};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::Instant;

static NEXT_MODEL_UID: AtomicU64 = AtomicU64::new(1);

pub use crate::quant::{dequantize_i8_to_f32, quantize_f32_to_i8};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviceTelemetry {
    pub backend: String,
    pub driver: DriverInfo,
    pub fast_abi: Option<FastInfo>,
    pub temp_c: i32,
    pub temp_misc_c: i32,
    pub power_w: f32,
    pub voltage_v: f32,
    pub current_a: f32,
    pub extra_power_w: f32,
    pub npu_clock_mhz: i32,
    pub noc_clock_mhz: i32,
    pub fan_duty_percent: i32,
    pub chip_id: i32,
    pub active_fds: i32,
}

impl DeviceTelemetry {
    pub fn from_raw(
        backend: &str,
        driver: DriverInfo,
        fast_abi: Option<FastInfo>,
        hw: HardwareTelemetry,
    ) -> Self {
        Self {
            backend: backend.to_owned(),
            driver,
            fast_abi,
            temp_c: hw.temperature_c,
            temp_misc_c: hw.temperature_misc_c,
            power_w: hw.total_power_mw as f32 / 1000.0,
            voltage_v: hw.total_voltage_mv as f32 / 1000.0,
            current_a: hw.total_current_ma as f32 / 1000.0,
            extra_power_w: hw.extra_power_mw as f32 / 1000.0,
            npu_clock_mhz: hw.npu_clock_mhz,
            noc_clock_mhz: hw.noc_clock_mhz,
            fan_duty_percent: hw.fan_duty_percent,
            chip_id: hw.chip_id,
            active_fds: hw.active_fds,
        }
    }
}

/// Top-level ARIES runtime holding device handle, DMA buffer pool, and cluster scheduler.
pub struct AriesRuntime {
    device: Arc<dyn AriesDevice>,
    scheduler: Arc<CoreScheduler>,
    dma_pool: Arc<DmaBufferPool>,
    imem_tracker: Arc<ImemTracker>,
}

impl AriesRuntime {
    pub fn open_device<P: AsRef<Path>>(path: P) -> Result<Self> {
        let dev = LinuxDevice::open(path, false)?;
        Ok(Self::from_device(Arc::new(dev)))
    }

    pub fn open_monitor<P: AsRef<Path>>(path: P) -> Result<Self> {
        let dev = LinuxDevice::open(path, true)?;
        Ok(Self::from_device(Arc::new(dev)))
    }

    pub fn open_mock() -> Self {
        Self::from_device(Arc::new(MockDevice::new()))
    }

    pub fn from_device(device: Arc<dyn AriesDevice>) -> Self {
        let scheduler = Arc::new(CoreScheduler::new(device.clone()));
        let dma_pool = Arc::new(DmaBufferPool::new(32));
        let imem_tracker = Arc::new(ImemTracker::new());
        Self {
            device,
            scheduler,
            dma_pool,
            imem_tracker,
        }
    }

    pub fn device(&self) -> &Arc<dyn AriesDevice> {
        &self.device
    }

    pub fn scheduler(&self) -> &Arc<CoreScheduler> {
        &self.scheduler
    }

    pub fn dma_pool(&self) -> &Arc<DmaBufferPool> {
        &self.dma_pool
    }

    pub fn telemetry(&self) -> Result<DeviceTelemetry> {
        let driver = self.device.driver_info()?;
        let fast = self.device.fast_info()?;
        let hw = self.device.telemetry()?;
        Ok(DeviceTelemetry::from_raw(
            self.device.backend_name(),
            driver,
            fast,
            hw,
        ))
    }

    pub fn load_mxq<P: AsRef<Path>>(
        &self,
        path: P,
        requested_mode: Option<CoreMode>,
    ) -> Result<Arc<LoadedModel>> {
        self.load_checked(path.as_ref(), requested_mode, |_, _| Ok(()))
            .map(|(model, ())| model)
    }

    /// Validate model-specific metadata while the archive is borrowed, before any device writes.
    pub(crate) fn load_checked<T>(
        &self,
        path: &Path,
        requested_mode: Option<CoreMode>,
        validate: impl FnOnce(&MxqArchive<'_>, CoreMode) -> Result<T>,
    ) -> Result<(Arc<LoadedModel>, T)> {
        let file = MxqFile::open(path)?;
        let archive = file.parse()?;
        let supported = archive.supported_modes();
        let mode = match requested_mode {
            Some(m) => {
                if !supported.is_empty() && !supported.contains(&m) {
                    return Err(RuntimeError::UnsupportedMode(m));
                }
                m
            }
            None => supported.last().copied().unwrap_or(CoreMode::Single),
        };

        let bundle = archive.bundles.first().ok_or(RuntimeError::EmptyModel)?;
        let plan = validate(&archive, mode)?;
        let inputs = bundle.inputs.clone();
        let outputs = bundle.outputs.clone();
        let rmi_entries = bundle.rmi_entries.clone();
        let legacy_local_rmi =
            archive.header.compiler_major == 1 && archive.header.compiler_minor < 4;
        let variant_tables = bundle.variant_tables.clone();
        let summary = archive.summary();
        let model_uid = NEXT_MODEL_UID.fetch_add(1, Ordering::Relaxed);
        let memory_plan = MxqMemoryPlan::load(
            self.device.clone(),
            &archive,
            mode,
            model_uid,
            &self.imem_tracker,
        )?;
        let initial_slots = memory_plan
            .replica_count()
            .max(memory_plan.stats.ping_pong_arenas)
            .max(16);

        let in_pool = inputs.first().and_then(|d| {
            let len = if d.has_dynamic_axis() {
                d.logical_elements().saturating_mul(d.elem_bytes())
            } else {
                input_dma_len(d)
            };
            PinnedBufferPool::new(
                self.device.clone(),
                len,
                DmaDirection::ToDevice,
                initial_slots,
            )
        });
        let out_pools: Vec<Option<Arc<PinnedBufferPool>>> = outputs
            .iter()
            .map(|d| {
                let len = if d.has_dynamic_axis() {
                    d.logical_elements().saturating_mul(d.elem_bytes())
                } else {
                    output_dma_len(d)
                };
                PinnedBufferPool::new(
                    self.device.clone(),
                    len,
                    DmaDirection::FromDevice,
                    initial_slots,
                )
            })
            .collect();

        Ok((
            Arc::new(LoadedModel {
                model_uid,
                file,
                mode,
                summary,
                inputs,
                outputs,
                rmi_entries,
                legacy_local_rmi,
                variant_tables,
                memory_plan,
                in_pool,
                out_pools,
                device: self.device.clone(),
                scheduler: self.scheduler.clone(),
                dma_pool: self.dma_pool.clone(),
                imem_tracker: self.imem_tracker.clone(),
            }),
            plan,
        ))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferenceResult {
    pub outputs: Vec<Vec<f32>>,
    pub elapsed_us: u64,
    pub mode: CoreMode,
    pub variant: Option<String>,
}

enum IoBuffer {
    Pinned(PinnedBufferGuard),
    Pooled(Vec<u8>),
}

impl IoBuffer {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Pinned(g) => g.as_slice(),
            Self::Pooled(v) => v.as_slice(),
        }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        match self {
            Self::Pinned(g) => g.as_mut_slice(),
            Self::Pooled(v) => v.as_mut_slice(),
        }
    }

    fn write_to_npu(&self, device: &dyn AriesDevice, npu_phy_addr: u64, len: usize) -> Result<()> {
        match self {
            Self::Pinned(g) => g.write_to_npu(npu_phy_addr, len),
            Self::Pooled(v) => {
                let slice = &v[..len.min(v.len())];
                if slice.len() <= 65_536 {
                    device.dma_write_fast(npu_phy_addr, slice, 20_000)?;
                } else {
                    device.dma_write(npu_phy_addr, slice)?;
                }
                Ok(())
            }
        }
    }

    fn read_from_npu(
        &mut self,
        device: &dyn AriesDevice,
        npu_phy_addr: u64,
        len: usize,
    ) -> Result<()> {
        match self {
            Self::Pinned(g) => g.read_from_npu(npu_phy_addr, len),
            Self::Pooled(v) => {
                let n = len.min(v.len());
                let slice = &mut v[..n];
                if slice.len() <= 65_536 {
                    device.dma_read_fast(npu_phy_addr, slice, 20_000)?;
                } else {
                    device.dma_read(npu_phy_addr, slice)?;
                }
                Ok(())
            }
        }
    }

    fn release(self, pool: &DmaBufferPool) {
        if let Self::Pooled(v) = self {
            pool.release(v);
        }
    }
}

/// Loaded `.mxq` model resident in on-card NPU DDR, ready for sync or async inference.
pub struct LoadedModel {
    model_uid: u64,
    file: MxqFile,
    mode: CoreMode,
    summary: MxqSummary,
    inputs: Vec<TensorDesc>,
    outputs: Vec<TensorDesc>,
    rmi_entries: Vec<RmiEntry>,
    legacy_local_rmi: bool,
    variant_tables: Vec<ModeVariantTable>,
    memory_plan: MxqMemoryPlan,
    in_pool: Option<Arc<PinnedBufferPool>>,
    out_pools: Vec<Option<Arc<PinnedBufferPool>>>,
    device: Arc<dyn AriesDevice>,
    scheduler: Arc<CoreScheduler>,
    dma_pool: Arc<DmaBufferPool>,
    imem_tracker: Arc<ImemTracker>,
}

impl LoadedModel {
    pub fn mode(&self) -> CoreMode {
        self.mode
    }

    pub fn summary(&self) -> &MxqSummary {
        &self.summary
    }

    pub fn memory_stats(&self) -> &LoadedMemoryStats {
        &self.memory_plan.stats
    }

    pub fn input_descs(&self) -> &[TensorDesc] {
        &self.inputs
    }

    pub fn output_descs(&self) -> &[TensorDesc] {
        &self.outputs
    }

    pub fn rmi_entries(&self) -> &[RmiEntry] {
        &self.rmi_entries
    }

    pub fn mxq_file(&self) -> &MxqFile {
        &self.file
    }

    pub fn translate_addr(&self, compiled_addr: u64) -> u64 {
        self.memory_plan.translate_addr(compiled_addr)
    }

    pub fn select_variant(&self, seq_len: u64, cache_len: u64) -> Option<(u32, String)> {
        select_variant_from_tables(&self.variant_tables, self.mode, seq_len, cache_len)
    }

    fn resolve_tensor_addr(&self, desc: &TensorDesc, core_seq: usize) -> u64 {
        let compiled = if self.memory_plan.replica_count() > 1 {
            desc.addr_for_mode(self.mode)
        } else {
            desc.addr_for_mode_and_core(self.mode, core_seq)
        }
        .unwrap_or(aries_mxq::ARIES_DRAM_BASE);
        self.memory_plan.translate_addr_for_core(compiled, core_seq)
    }

    fn prepare_input_buf(&self, in_desc: &TensorDesc, input: &[f32]) -> (IoBuffer, usize) {
        let use_sg = !in_desc.has_dynamic_axis() && in_desc.sg_map.is_some();
        let dma_len = if use_sg {
            input_dma_len(in_desc)
        } else {
            input.len().saturating_mul(in_desc.elem_bytes())
        };

        let mut in_buf = if let Some(ref pool) = self.in_pool
            && pool.byte_len() == dma_len
            && let Some(guard) = pool.acquire()
        {
            IoBuffer::Pinned(guard)
        } else {
            let mut v = self.dma_pool.acquire(dma_len);
            if use_sg {
                v.fill(0);
            }
            IoBuffer::Pooled(v)
        };

        if in_desc.is_fp16() {
            let channels = in_desc.logical_shape[2] as usize;
            if in_desc.has_dynamic_axis()
                && channels >= 64
                && channels.is_multiple_of(64)
                && input.len() > channels
                && input.len().is_multiple_of(channels)
            {
                let seq_len = input.len() / channels;
                pack_f32_to_f16_tiled64(
                    input,
                    seq_len,
                    channels,
                    &mut in_buf.as_mut_slice()[..dma_len],
                );
            } else {
                pack_f32_to_f16(input, &mut in_buf.as_mut_slice()[..dma_len]);
            }
        } else if let (true, Some(sg)) = (use_sg, &in_desc.sg_map) {
            quantize_f32_to_i8_sg(
                input,
                &in_desc.scales,
                in_desc.zero_point,
                sg,
                &mut in_buf.as_mut_slice()[..dma_len],
            );
        } else if in_desc.has_dynamic_axis() {
            let channels = in_desc.logical_shape[2] as usize;
            if channels >= 64
                && channels.is_multiple_of(64)
                && input.len() > channels
                && input.len().is_multiple_of(channels)
            {
                let seq_len = input.len() / channels;
                quantize_f32_to_i8_tiled64(
                    input,
                    &in_desc.scales,
                    in_desc.zero_point,
                    seq_len,
                    channels,
                    &mut in_buf.as_mut_slice()[..dma_len],
                );
            } else {
                quantize_f32_to_i8(
                    input,
                    &in_desc.scales,
                    in_desc.zero_point,
                    &mut in_buf.as_mut_slice()[..dma_len],
                );
            }
        } else {
            quantize_f32_to_i8(
                input,
                &in_desc.scales,
                in_desc.zero_point,
                &mut in_buf.as_mut_slice()[..dma_len],
            );
        }

        (in_buf, dma_len)
    }

    fn acquire_output_buf(
        &self,
        out_idx: usize,
        out_desc: &TensorDesc,
        seq_len: usize,
    ) -> (IoBuffer, usize) {
        let dma_len = if out_desc.has_dynamic_axis() {
            out_desc
                .logical_elements()
                .saturating_mul(seq_len.max(1))
                .saturating_mul(out_desc.elem_bytes())
        } else {
            output_dma_len(out_desc)
        };

        let buf = if let Some(Some(pool)) = self.out_pools.get(out_idx)
            && pool.byte_len() >= dma_len
            && let Some(guard) = pool.acquire()
        {
            IoBuffer::Pinned(guard)
        } else {
            IoBuffer::Pooled(self.dma_pool.acquire(dma_len))
        };
        (buf, dma_len)
    }

    fn default_static_rmi_writes(&self) -> Vec<(u64, u32)> {
        if self.rmi_entries.is_empty() {
            return Vec::new();
        }
        // Compiler < 1.4 graphs do not DMA-broadcast the Global Core BAR4 RMI table to the
        // cluster's local cores, so populate local + global RMI SRAMs directly.
        let bases: &[u64] = if self.legacy_local_rmi {
            match self.mode {
                CoreMode::Single => &[0x1_00c0_0000],
                CoreMode::Global4 | CoreMode::Multi => &[
                    0x1_00c0_0000,
                    0x1_01c0_0000,
                    0x1_02c0_0000,
                    0x1_03c0_0000,
                    0x1_08c0_0000,
                ],
                CoreMode::Global8 => &[
                    0x1_00c0_0000,
                    0x1_01c0_0000,
                    0x1_02c0_0000,
                    0x1_03c0_0000,
                    0x1_08c0_0000,
                    0x1_10c0_0000,
                    0x1_11c0_0000,
                    0x1_12c0_0000,
                    0x1_13c0_0000,
                    0x1_18c0_0000,
                ],
            }
        } else {
            match self.mode {
                CoreMode::Single => &[0x1_00c0_0000],
                CoreMode::Global4 | CoreMode::Multi => &[0x1_08c0_0000],
                CoreMode::Global8 => &[0x1_08c0_0000, 0x1_18c0_0000],
            }
        };
        let mut writes = Vec::new();
        for &base in bases {
            for e in &self.rmi_entries {
                if matches!(e.id, 16 | 17) {
                    writes.push((base + u64::from(e.index) * 4, 0));
                }
            }
        }
        writes
    }

    fn write_bar4_regs(&self, reg_writes: &[(u64, u32)]) -> Result<()> {
        for &(reg_addr, reg_val) in reg_writes {
            let bytes = reg_val.to_le_bytes();
            if !self.device.bar4_write_cached(reg_addr, &bytes)? {
                self.device.reg_write32(reg_addr, reg_val)?;
            }
        }
        Ok(())
    }

    /// Execute one synchronous inference pass with FP32 input tensor(s), handling quantization & DMA.
    pub fn infer_f32(
        &self,
        input: &[f32],
        variant_id: Option<u32>,
        variant_name: Option<String>,
    ) -> Result<InferenceResult> {
        self.infer_f32_with_regs(input, variant_id, variant_name, &[])
    }

    /// Execute one synchronous inference pass writing output tensor 0 directly into `out_first`
    /// with zero intermediate `Vec<f32>` allocation (ideal for low-latency C FFI callers).
    pub fn infer_f32_into(&self, input: &[f32], out_first: &mut [f32]) -> Result<usize> {
        let in_desc = self
            .inputs
            .first()
            .ok_or_else(|| RuntimeError::InvalidConfig("model declares no inputs".into()))?;
        let expected_in = in_desc.logical_elements();
        if !in_desc.has_dynamic_axis() && input.len() != expected_in {
            return Err(RuntimeError::InputSizeMismatch {
                expected: expected_in,
                actual: input.len(),
            });
        }
        let Some(out_desc) = self.outputs.first() else {
            return Ok(0);
        };
        let logical_out = out_desc.logical_elements();
        if out_first.len() < logical_out {
            return Err(RuntimeError::InvalidConfig(format!(
                "output buffer too small: need {logical_out}, cap {}",
                out_first.len()
            )));
        }

        // 1. CPU SIMD quantize BEFORE locking any NPU core/cluster
        let seq_len = infer_seq_len(in_desc, input.len());
        let (in_buf, in_dma_len) = self.prepare_input_buf(in_desc, input);
        let static_regs = self.default_static_rmi_writes();

        // 2. Minimal NPU critical section
        let mut out_buf;
        let out_dma_len;
        if static_regs.is_empty()
            && let Some(pp) = self.memory_plan.ping_pong_pool()
        {
            let arena = pp.acquire();
            let in_addr = arena.translate_addr(
                in_desc
                    .addr_for_mode(self.mode)
                    .unwrap_or(aries_mxq::ARIES_DRAM_BASE),
            );
            let out_addr = arena.translate_addr(
                out_desc
                    .addr_for_mode(self.mode)
                    .unwrap_or(aries_mxq::ARIES_DRAM_BASE),
            );

            // Upload input to this exclusive arena BEFORE acquiring CoreLease
            let write_res = in_buf.write_to_npu(self.device.as_ref(), in_addr, in_dma_len);
            in_buf.release(&self.dma_pool);
            write_res?;

            let lease = self
                .scheduler
                .acquire_topology(self.mode, arena.topology())?;
            pp.activate(
                self.device.as_ref(),
                arena.index(),
                self.model_uid,
                &self.imem_tracker,
            )?;
            let dispatch = lease.dispatch_selection();
            let op = CqBatchOp {
                core_mask: dispatch.to_bitmask(),
                cq_value: 0,
                flags: ARIES_OPEN_OP_WAIT_DONE,
                timeout_ms: 10_000,
            };
            self.device.submit_batch(&[op])?;
            // Release NPU cores BEFORE acquiring output buffer and reading from this arena
            drop(lease);

            (out_buf, out_dma_len) = self.acquire_output_buf(0, out_desc, seq_len);
            out_buf.read_from_npu(self.device.as_ref(), out_addr, out_dma_len)?;
            drop(arena);
        } else {
            (out_buf, out_dma_len) = self.acquire_output_buf(0, out_desc, seq_len);
            let lease = self
                .scheduler
                .acquire_topology(self.mode, &self.memory_plan.topology)?;
            let core_seq = lease.primary_core();
            let in_addr = self.resolve_tensor_addr(in_desc, core_seq);
            let out_addr = self.resolve_tensor_addr(out_desc, core_seq);

            self.memory_plan.ensure_imem_active(
                self.device.as_ref(),
                None,
                core_seq,
                self.model_uid,
                &self.imem_tracker,
            )?;

            let write_res = in_buf.write_to_npu(self.device.as_ref(), in_addr, in_dma_len);
            in_buf.release(&self.dma_pool);
            write_res?;

            self.write_bar4_regs(&static_regs)?;

            let dispatch = lease.dispatch_selection();
            let op = CqBatchOp {
                core_mask: dispatch.to_bitmask(),
                cq_value: 0,
                flags: ARIES_OPEN_OP_WAIT_DONE,
                timeout_ms: 10_000,
            };
            self.device.submit_batch(&[op])?;
            out_buf.read_from_npu(self.device.as_ref(), out_addr, out_dma_len)?;
            drop(lease);
        }

        // 3. CPU SIMD dequantize directly into caller slice AFTER releasing the NPU
        dequantize_output_into(
            out_desc,
            &out_buf.as_slice()[..out_dma_len],
            seq_len,
            &mut out_first[..logical_out],
        );
        out_buf.release(&self.dma_pool);
        Ok(logical_out)
    }

    /// Execute one synchronous inference pass with dynamic register writes, writing output tensor 0
    /// directly into `out_first` with zero per-step output heap allocation (hot path for LLM decode).
    pub fn infer_f32_with_regs_into(
        &self,
        input: &[f32],
        variant_id: Option<u32>,
        reg_writes: &[(u64, u32)],
        out_first: &mut [f32],
    ) -> Result<u64> {
        let start = Instant::now();
        let in_desc = self
            .inputs
            .first()
            .ok_or_else(|| RuntimeError::InvalidConfig("model declares no inputs".into()))?;
        let expected_in = in_desc.logical_elements();
        if !in_desc.has_dynamic_axis() && input.len() != expected_in {
            return Err(RuntimeError::InputSizeMismatch {
                expected: expected_in,
                actual: input.len(),
            });
        }
        let out_desc = self
            .outputs
            .first()
            .ok_or_else(|| RuntimeError::InvalidConfig("model declares no outputs".into()))?;
        let logical_out = out_desc.logical_elements();
        if out_first.len() < logical_out {
            return Err(RuntimeError::InvalidConfig(format!(
                "output buffer too small: need {logical_out}, cap {}",
                out_first.len()
            )));
        }

        let seq_len = infer_seq_len(in_desc, input.len());
        let (in_buf, in_dma_len) = self.prepare_input_buf(in_desc, input);
        let (mut out_buf, out_dma_len) = self.acquire_output_buf(0, out_desc, seq_len);

        let lease = self
            .scheduler
            .acquire_topology(self.mode, &self.memory_plan.topology)?;
        let core_seq = lease.primary_core();
        let in_addr = self.resolve_tensor_addr(in_desc, core_seq);
        let out_addr = self.resolve_tensor_addr(out_desc, core_seq);

        self.memory_plan.ensure_imem_active(
            self.device.as_ref(),
            variant_id,
            core_seq,
            self.model_uid,
            &self.imem_tracker,
        )?;

        let write_res = in_buf.write_to_npu(self.device.as_ref(), in_addr, in_dma_len);
        in_buf.release(&self.dma_pool);
        write_res?;

        self.write_bar4_regs(reg_writes)?;

        let dispatch = lease.dispatch_selection();
        let op = CqBatchOp {
            core_mask: dispatch.to_bitmask(),
            cq_value: 0,
            flags: ARIES_OPEN_OP_WAIT_DONE,
            timeout_ms: 10_000,
        };
        if self.device.submit_batch(&[op])? != 1 {
            return Err(RuntimeError::InvalidConfig(
                "device did not submit the requested operation".into(),
            ));
        }

        out_buf.read_from_npu(self.device.as_ref(), out_addr, out_dma_len)?;
        drop(lease);

        dequantize_output_into(
            out_desc,
            &out_buf.as_slice()[..out_dma_len],
            seq_len,
            &mut out_first[..logical_out],
        );
        out_buf.release(&self.dma_pool);
        Ok(start.elapsed().as_micros() as u64)
    }

    /// Execute one synchronous inference pass with optional dynamic register writes prior to launch.
    pub fn infer_f32_with_regs(
        &self,
        input: &[f32],
        variant_id: Option<u32>,
        variant_name: Option<String>,
        reg_writes: &[(u64, u32)],
    ) -> Result<InferenceResult> {
        let start = Instant::now();
        let in_desc = self
            .inputs
            .first()
            .ok_or_else(|| RuntimeError::InvalidConfig("model declares no inputs".into()))?;
        let expected_in = in_desc.logical_elements();
        if !in_desc.has_dynamic_axis() && input.len() != expected_in {
            return Err(RuntimeError::InputSizeMismatch {
                expected: expected_in,
                actual: input.len(),
            });
        }

        // 1. Quantize input and check out output DMA buffers BEFORE locking the NPU
        let seq_len = infer_seq_len(in_desc, input.len());
        let (in_buf, in_dma_len) = self.prepare_input_buf(in_desc, input);
        let mut out_bufs = Vec::with_capacity(self.outputs.len());
        for (out_idx, out_desc) in self.outputs.iter().enumerate() {
            out_bufs.push(self.acquire_output_buf(out_idx, out_desc, seq_len));
        }
        let default_regs = if reg_writes.is_empty() {
            self.default_static_rmi_writes()
        } else {
            Vec::new()
        };
        let effective_regs: &[(u64, u32)] = if reg_writes.is_empty() {
            &default_regs
        } else {
            reg_writes
        };

        // 2. Minimal NPU critical section
        if variant_id.is_none()
            && effective_regs.is_empty()
            && let Some(pp) = self.memory_plan.ping_pong_pool()
        {
            let arena = pp.acquire();
            let in_addr = arena.translate_addr(
                in_desc
                    .addr_for_mode(self.mode)
                    .unwrap_or(aries_mxq::ARIES_DRAM_BASE),
            );

            // Overlapped DMA-write into this exclusive arena BEFORE acquiring CoreLease
            let write_res = in_buf.write_to_npu(self.device.as_ref(), in_addr, in_dma_len);
            in_buf.release(&self.dma_pool);
            write_res?;

            let lease = self
                .scheduler
                .acquire_topology(self.mode, arena.topology())?;
            pp.activate(
                self.device.as_ref(),
                arena.index(),
                self.model_uid,
                &self.imem_tracker,
            )?;

            let dispatch = lease.dispatch_selection();
            let op = CqBatchOp {
                core_mask: dispatch.to_bitmask(),
                cq_value: 0,
                flags: ARIES_OPEN_OP_WAIT_DONE,
                timeout_ms: 10_000,
            };
            self.device.submit_batch(&[op])?;

            // Release NPU cores BEFORE reading outputs from this exclusive arena
            drop(lease);

            for (out_idx, out_desc) in self.outputs.iter().enumerate() {
                let out_addr = arena.translate_addr(
                    out_desc
                        .addr_for_mode(self.mode)
                        .unwrap_or(aries_mxq::ARIES_DRAM_BASE),
                );
                let (ref mut buf, dma_len) = out_bufs[out_idx];
                buf.read_from_npu(self.device.as_ref(), out_addr, dma_len)?;
            }
            drop(arena);
        } else {
            let lease = self
                .scheduler
                .acquire_topology(self.mode, &self.memory_plan.topology)?;
            let core_seq = lease.primary_core();
            let in_addr = self.resolve_tensor_addr(in_desc, core_seq);

            self.memory_plan.ensure_imem_active(
                self.device.as_ref(),
                variant_id,
                core_seq,
                self.model_uid,
                &self.imem_tracker,
            )?;

            let write_res = in_buf.write_to_npu(self.device.as_ref(), in_addr, in_dma_len);
            in_buf.release(&self.dma_pool);
            write_res?;

            self.write_bar4_regs(effective_regs)?;

            let dispatch = lease.dispatch_selection();
            let op = CqBatchOp {
                core_mask: dispatch.to_bitmask(),
                cq_value: 0,
                flags: ARIES_OPEN_OP_WAIT_DONE,
                timeout_ms: 10_000,
            };
            if self.device.submit_batch(&[op])? != 1 {
                return Err(RuntimeError::InvalidConfig(
                    "device did not submit the requested operation".into(),
                ));
            }

            for (out_idx, out_desc) in self.outputs.iter().enumerate() {
                let out_addr = self.resolve_tensor_addr(out_desc, core_seq);
                let (ref mut buf, dma_len) = out_bufs[out_idx];
                buf.read_from_npu(self.device.as_ref(), out_addr, dma_len)?;
            }

            // Release core/cluster lease BEFORE CPU dequantization
            drop(lease);
        }

        // 3. Dequantize outputs on CPU while the next queued job already owns the NPU
        let mut decoded_outputs = Vec::with_capacity(self.outputs.len());
        for (out_desc, (buf, dma_len)) in self.outputs.iter().zip(out_bufs) {
            let logical_len = out_desc.logical_elements();
            let mut f32_out = vec![0.0f32; logical_len];
            dequantize_output_into(out_desc, &buf.as_slice()[..dma_len], seq_len, &mut f32_out);
            buf.release(&self.dma_pool);
            decoded_outputs.push(f32_out);
        }

        Ok(InferenceResult {
            outputs: decoded_outputs,
            elapsed_us: start.elapsed().as_micros() as u64,
            mode: self.mode,
            variant: variant_name,
        })
    }

    /// Execute one synchronous multi-input inference pass (for dynamic vision encoders like
    /// Qwen3-VL `[folded, pos, rope]` and DeepStack + M-RoPE text decoders `[embeds, ds0..2, rope]`).
    ///
    /// When `all_output_seq_len` is `Some(n)` and an output tensor has a dynamic sequence axis,
    /// all `n` rows (`n * logical_elements()`) are unpacked into row-major FP32 (e.g. Qwen3-VL
    /// vision outputs `[T/4, hidden]`). When `None`, dynamic outputs unpack the last token only.
    pub fn infer_multi_f32_with_regs(
        &self,
        inputs: &[&[f32]],
        variant_id: Option<u32>,
        variant_name: Option<String>,
        reg_writes: &[(u64, u32)],
        all_output_seq_len: Option<usize>,
    ) -> Result<InferenceResult> {
        let start = Instant::now();
        if inputs.len() != self.inputs.len() {
            return Err(RuntimeError::InvalidConfig(format!(
                "model expects {} inputs, got {}",
                self.inputs.len(),
                inputs.len()
            )));
        }
        let mut prepared = Vec::with_capacity(inputs.len());
        let mut in_seq_len = 1usize;
        for (idx, (in_desc, &data)) in self.inputs.iter().zip(inputs.iter()).enumerate() {
            let expected = in_desc.logical_elements();
            if !in_desc.has_dynamic_axis() && data.len() != expected {
                return Err(RuntimeError::InputSizeMismatch {
                    expected,
                    actual: data.len(),
                });
            }
            if idx == 0 {
                in_seq_len = infer_seq_len(in_desc, data.len());
            }
            prepared.push(self.prepare_input_buf(in_desc, data));
        }

        let out_seq = all_output_seq_len.unwrap_or(in_seq_len).max(1);
        let mut out_bufs = Vec::with_capacity(self.outputs.len());
        for (out_idx, out_desc) in self.outputs.iter().enumerate() {
            out_bufs.push(self.acquire_output_buf(out_idx, out_desc, out_seq));
        }

        let default_regs = if reg_writes.is_empty() {
            self.default_static_rmi_writes()
        } else {
            Vec::new()
        };
        let effective_regs: &[(u64, u32)] = if reg_writes.is_empty() {
            &default_regs
        } else {
            reg_writes
        };

        let lease = self
            .scheduler
            .acquire_topology(self.mode, &self.memory_plan.topology)?;
        let core_seq = lease.primary_core();

        self.memory_plan.ensure_imem_active(
            self.device.as_ref(),
            variant_id,
            core_seq,
            self.model_uid,
            &self.imem_tracker,
        )?;

        for (in_desc, (in_buf, in_dma_len)) in self.inputs.iter().zip(prepared) {
            let in_addr = self.resolve_tensor_addr(in_desc, core_seq);
            let write_res = in_buf.write_to_npu(self.device.as_ref(), in_addr, in_dma_len);
            in_buf.release(&self.dma_pool);
            write_res?;
        }

        self.write_bar4_regs(effective_regs)?;

        let dispatch = lease.dispatch_selection();
        let op = CqBatchOp {
            core_mask: dispatch.to_bitmask(),
            cq_value: 0,
            flags: ARIES_OPEN_OP_WAIT_DONE,
            timeout_ms: 10_000,
        };
        if self.device.submit_batch(&[op])? != 1 {
            return Err(RuntimeError::InvalidConfig(
                "device did not submit the requested operation".into(),
            ));
        }

        for (out_idx, out_desc) in self.outputs.iter().enumerate() {
            let out_addr = self.resolve_tensor_addr(out_desc, core_seq);
            let (ref mut buf, dma_len) = out_bufs[out_idx];
            buf.read_from_npu(self.device.as_ref(), out_addr, dma_len)?;
        }
        drop(lease);

        let tiled64 = std::env::var("ARIES_OUT_LINEAR").is_err();
        let mut decoded_outputs = Vec::with_capacity(self.outputs.len());
        for (out_desc, (buf, dma_len)) in self.outputs.iter().zip(out_bufs) {
            let step_elems = out_desc.logical_elements();
            let mut f32_out = if out_desc.has_dynamic_axis()
                && let Some(seq_n) = all_output_seq_len
            {
                let mut v = vec![0.0f32; step_elems.saturating_mul(seq_n)];
                if out_desc.is_fp16() {
                    unpack_f16_to_f32_tiled64_into(
                        &buf.as_slice()[..dma_len],
                        seq_n,
                        step_elems,
                        &mut v,
                    );
                } else {
                    dequantize_i8_to_f32_tiled64_all_into(
                        &buf.as_slice()[..dma_len],
                        &out_desc.scales,
                        out_desc.zero_point,
                        seq_n,
                        step_elems,
                        tiled64,
                        &mut v,
                    );
                }
                v
            } else {
                let mut v = vec![0.0f32; step_elems];
                dequantize_output_into(out_desc, &buf.as_slice()[..dma_len], out_seq, &mut v);
                v
            };
            buf.release(&self.dma_pool);
            let _ = &mut f32_out;
            decoded_outputs.push(f32_out);
        }

        Ok(InferenceResult {
            outputs: decoded_outputs,
            elapsed_us: start.elapsed().as_micros() as u64,
            mode: self.mode,
            variant: variant_name,
        })
    }

    /// Execute a raw byte buffer directly against the primary input/output DDR slots.
    pub fn infer_raw(&self, input_bytes: &[u8]) -> Result<Vec<u8>> {
        let in_desc = self
            .inputs
            .first()
            .ok_or_else(|| RuntimeError::InvalidConfig("model declares no inputs".into()))?;
        let out_desc = self
            .outputs
            .first()
            .ok_or_else(|| RuntimeError::InvalidConfig("model declares no outputs".into()))?;

        let lease = self
            .scheduler
            .acquire_topology(self.mode, &self.memory_plan.topology)?;
        let core_seq = lease.primary_core();
        let in_addr = self.resolve_tensor_addr(in_desc, core_seq);
        let out_addr = self.resolve_tensor_addr(out_desc, core_seq);
        if input_bytes.len() <= 65_536 {
            self.device.dma_write_fast(in_addr, input_bytes, 20_000)?;
        } else {
            self.device.dma_write(in_addr, input_bytes)?;
        }
        let dispatch = lease.dispatch_selection();
        self.device.post_infer(dispatch)?;
        self.device.wait_done(dispatch, 10_000)?;

        let mut out = vec![
            0u8;
            out_desc
                .logical_elements()
                .saturating_mul(out_desc.elem_bytes())
        ];
        if out.len() <= 65_536 {
            self.device.dma_read_fast(out_addr, &mut out, 20_000)?;
        } else {
            self.device.dma_read(out_addr, &mut out)?;
        }
        Ok(out)
    }
}

fn infer_seq_len(in_desc: &TensorDesc, input_elems: usize) -> usize {
    if in_desc.has_dynamic_axis() {
        let step = in_desc.logical_elements().max(1);
        (input_elems / step).max(1)
    } else {
        1
    }
}

fn dequantize_output_into(out_desc: &TensorDesc, raw: &[u8], seq_len: usize, out_f32: &mut [f32]) {
    let logical_len = out_desc.logical_elements().min(out_f32.len());
    if out_desc.is_fp16() {
        let channels = out_desc.logical_shape[2] as usize;
        let tokens = if channels > 0 && logical_len.is_multiple_of(channels) {
            logical_len / channels
        } else {
            1
        };
        // Static 0x8003 FP16 outputs (e.g. Qwen3-ASR encoder `model_proj2` and Qwen2-VL vision
        // `model_merger_fc2`, flags=0x0a) run an on-NPU un-tile pass before final DDR store,
        // producing flat row-major `[tokens, channels]` IEEE-754 binary16. Dynamic 0x8003 outputs
        // remain 64-channel tiled `[channels / 64, tokens, 64]`.
        if out_desc.has_dynamic_axis()
            && tokens > 1
            && channels >= 64
            && channels.is_multiple_of(64)
        {
            unpack_f16_to_f32_tiled64_into(raw, tokens, channels, &mut out_f32[..logical_len]);
        } else {
            unpack_f16_to_f32_into(raw, &mut out_f32[..logical_len]);
        }
    } else if out_desc.has_dynamic_axis() && seq_len > 1 {
        let tiled64 = std::env::var("ARIES_OUT_LINEAR").is_err();
        dequantize_i8_to_f32_last_token_into(
            raw,
            &out_desc.scales,
            out_desc.zero_point,
            seq_len,
            logical_len,
            tiled64,
            &mut out_f32[..logical_len],
        );
    } else if !out_desc.has_dynamic_axis()
        && let Some(sg) = &out_desc.sg_map
    {
        dequantize_i8_to_f32_sg_into(
            raw,
            sg,
            &out_desc.scales,
            out_desc.zero_point,
            &mut out_f32[..logical_len],
        );
    } else {
        dequantize_i8_to_f32_into(
            &raw[..logical_len.min(raw.len())],
            &out_desc.scales,
            out_desc.zero_point,
            &mut out_f32[..logical_len],
        );
    }
}

/// Lightweight multi-worker asynchronous inference executor (no async runtime bloat).
pub struct AsyncInferencePool {
    tx: Option<mpsc::Sender<AsyncJob>>,
    workers: Vec<thread::JoinHandle<()>>,
}

struct AsyncJob {
    model: Arc<LoadedModel>,
    input: Arc<[f32]>,
    cq_value: Option<u32>,
    reply: mpsc::Sender<Result<InferenceResult>>,
}

pub struct InferenceFuture {
    rx: mpsc::Receiver<Result<InferenceResult>>,
}

impl InferenceFuture {
    pub fn wait(self) -> Result<InferenceResult> {
        self.rx
            .recv()
            .map_err(|_| RuntimeError::WorkerDisconnected)?
    }
}

impl AsyncInferencePool {
    pub fn new(num_workers: usize) -> Self {
        let count = num_workers.clamp(1, 16);
        let (tx, rx) = mpsc::channel::<AsyncJob>();
        let shared_rx = Arc::new(std::sync::Mutex::new(rx));
        let mut workers = Vec::with_capacity(count);

        for i in 0..count {
            let rx_clone = shared_rx.clone();
            let handle = thread::Builder::new()
                .name(format!("aries-worker-{i}"))
                .spawn(move || {
                    loop {
                        let job = {
                            let guard = rx_clone.lock().expect("worker rx lock");
                            guard.recv()
                        };
                        match job {
                            Ok(job) => {
                                let res = job.model.infer_f32(&job.input, job.cq_value, None);
                                let _ = job.reply.send(res);
                            }
                            Err(_) => break,
                        }
                    }
                })
                .expect("spawn aries worker");
            workers.push(handle);
        }

        Self {
            tx: Some(tx),
            workers,
        }
    }

    pub fn submit(
        &self,
        model: Arc<LoadedModel>,
        input: Vec<f32>,
        cq_value: Option<u32>,
    ) -> Result<InferenceFuture> {
        self.submit_shared(model, Arc::from(input), cq_value)
    }

    /// Submit an inference job referencing a shared immutable FP32 input buffer without cloning.
    pub fn submit_shared(
        &self,
        model: Arc<LoadedModel>,
        input: Arc<[f32]>,
        cq_value: Option<u32>,
    ) -> Result<InferenceFuture> {
        let tx = self.tx.as_ref().ok_or(RuntimeError::WorkerDisconnected)?;
        let (reply_tx, reply_rx) = mpsc::channel();
        tx.send(AsyncJob {
            model,
            input,
            cq_value,
            reply: reply_tx,
        })
        .map_err(|_| RuntimeError::WorkerDisconnected)?;
        Ok(InferenceFuture { rx: reply_rx })
    }
}

impl Drop for AsyncInferencePool {
    fn drop(&mut self) {
        drop(self.tx.take());
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

fn input_dma_len(d: &TensorDesc) -> usize {
    if !d.has_dynamic_axis()
        && let Some(sg) = &d.sg_map
    {
        d.padded_elements()
            .saturating_mul(d.elem_bytes())
            .max(sg.max_dst_end())
    } else {
        d.logical_elements().saturating_mul(d.elem_bytes())
    }
}

fn output_dma_len(d: &TensorDesc) -> usize {
    if !d.has_dynamic_axis()
        && let Some(sg) = &d.sg_map
    {
        d.padded_elements()
            .saturating_mul(d.elem_bytes())
            .max(sg.max_src_end())
    } else {
        d.logical_elements().saturating_mul(d.elem_bytes())
    }
}
