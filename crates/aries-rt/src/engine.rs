// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Core ARIES inference runtime engine (sync + async multi-cluster execution).

use crate::error::{Result, RuntimeError};
use crate::llm::parse_dyn_reg_writes;
use crate::memory::{
    DeviceFaultGuard, DmaBufferPool, ImemTracker, LoadedMemoryStats, MxqMemoryPlan, PingPongLease,
    PinnedBufferGuard, PinnedBufferPool, StageProfile, StageProfileSnapshot, UnitTicket,
    collect_static_rmi_indices, internal_addr_to_core_seq, stage_profiling_enabled,
    static_rmi_writes_for_selection,
};
use crate::quant::{
    argmax_i8_min_max, dequantize_i8_to_f32_into, dequantize_i8_to_f32_last_token_into,
    dequantize_i8_to_f32_sg_into, dequantize_i8_to_f32_tiled64_all_into, pack_f32_to_f16,
    pack_f32_to_f16_tiled64, quantize_f32_to_i8_sg, quantize_f32_to_i8_tiled64,
    unpack_f16_to_f32_into, unpack_f16_to_f32_tiled64_into,
};
use crate::scheduler::{CoreLease, CoreScheduler};
use aries_ioctl::{
    ARIES_OPEN_OP_WAIT_DONE, AriesDevice, CqBatchOp, DmaDirection, DriverInfo, FastInfo,
    HardwareTelemetry, LinuxDevice, MockDevice,
};
use aries_mxq::{
    CoreMode, ModeVariantTable, MxqArchive, MxqFile, MxqSummary, RmiEntry, TensorDesc,
    select_variant_from_tables,
};
use aries_prof::{DmaTransferKind, Profiler, TraceGuard};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, mpsc};
use std::thread;
use std::time::Instant;

static NEXT_MODEL_UID: AtomicU64 = AtomicU64::new(1);
static OUT_TILED64_CACHE: OnceLock<bool> = OnceLock::new();

#[inline(always)]
fn use_tiled64_output() -> bool {
    *OUT_TILED64_CACHE.get_or_init(|| std::env::var_os("ARIES_OUT_LINEAR").is_none())
}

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
    profiler: Option<Arc<Profiler>>,
    fault_guard: Arc<DeviceFaultGuard>,
}

impl Drop for AriesRuntime {
    fn drop(&mut self) {
        if let Some(prof) = self.profiler.take() {
            prof.stop_telemetry();
        }
    }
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
        let imem_tracker = Arc::new(ImemTracker::new());
        let scheduler = Arc::new(
            CoreScheduler::new(device.clone()).with_imem_tracker(Arc::clone(&imem_tracker)),
        );
        let dma_pool = Arc::new(DmaBufferPool::new(32));
        Self {
            device,
            scheduler,
            dma_pool,
            imem_tracker,
            profiler: None,
            fault_guard: Arc::new(DeviceFaultGuard::new()),
        }
    }

    /// Attach or detach an `aries_prof::Profiler` for subsequent model loads and inference calls.
    /// Stops any previously attached profiler's background telemetry poller before replacing it.
    pub fn set_profiler(&mut self, profiler: Option<Arc<Profiler>>) {
        if let Some(prev) = self.profiler.take() {
            prev.stop_telemetry();
        }
        if let Some(ref p) = profiler {
            p.set_backend(self.device.backend_name());
        }
        self.profiler = profiler;
    }

    /// Builder-style helper attaching an `aries_prof::Profiler`.
    pub fn with_profiler(mut self, profiler: Arc<Profiler>) -> Self {
        self.set_profiler(Some(profiler));
        self
    }

    pub fn profiler(&self) -> Option<&Arc<Profiler>> {
        self.profiler.as_ref()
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

    /// Attempt to confirm hardware quiescence (`wait_done` + `unlock_cores`) for every quarantined
    /// compute lease before releasing quarantined DDR allocations.
    ///
    /// Fails closed (leaving all leases locked and all DDR allocations retained) if a DMA fault
    /// occurred, if an unowned lease faulted, if `wait_done` fails, or if `unlock_cores` fails.
    pub fn try_quiesce_quarantine(&self, timeout_ms: u64) -> Result<()> {
        self.fault_guard.try_quiesce(timeout_ms)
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
        self.fault_guard.check("loading a model")?;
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
        let in_act_bits = archive.graph.in_act_bits;
        let out_act_bits = archive.graph.out_act_bits;
        let (standalone_batched_planar_in, standalone_batched_planar_out) = {
            let m_rows = archive
                .graph
                .raw_provenance
                .get("batched_m")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let in_layout = archive
                .graph
                .raw_provenance
                .get("act_layout")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let out_layout = archive
                .graph
                .raw_provenance
                .get("out_layout")
                .and_then(|v| v.as_str());
            let planar_in = m_rows > 1 && !in_layout.is_empty() && in_layout != "RowMajor";
            // Standalone batched GEMM stores outputs per OC tile whenever M > 1, regardless of
            // input layout (`RowMajor` or `PlanarTileMajor`).
            let planar_out = m_rows > 1 && out_layout != Some("RowMajor");
            (planar_in, planar_out)
        };
        let rmi_entries = bundle.rmi_entries.clone();
        let legacy_local_rmi =
            archive.header.compiler_major == 1 && archive.header.compiler_minor < 4;
        let variant_tables = bundle.variant_tables.clone();
        let summary = archive.summary();
        let model_name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("model")
            .to_owned();
        if let Some(ref prof) = self.profiler {
            prof.set_backend(self.device.backend_name());
            prof.register_mxq_workload(&model_name, &summary);
        }
        let model_uid = NEXT_MODEL_UID.fetch_add(1, Ordering::Relaxed);
        let stage_profile = Arc::new(StageProfile::default());
        let memory_plan = MxqMemoryPlan::load_with_profiler_and_fault_guard(
            self.device.clone(),
            &archive,
            mode,
            Arc::clone(&stage_profile),
            self.profiler.clone(),
            model_name.clone(),
            Arc::clone(&self.fault_guard),
        )?;
        let initial_slots = memory_plan
            .replica_count()
            .max(memory_plan.stats.ping_pong_arenas)
            .max(16);

        let in_pools: Vec<Option<Arc<PinnedBufferPool>>> = inputs
            .iter()
            .map(|d| {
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
            })
            .collect();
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
        let static_rmi_indices = collect_static_rmi_indices(&rmi_entries, bundle.has_dynamic_seq);

        Ok((
            Arc::new(LoadedModel {
                model_uid,
                model_name,
                file,
                mode,
                summary,
                inputs,
                outputs,
                in_act_bits,
                out_act_bits,
                standalone_batched_planar_in,
                standalone_batched_planar_out,
                rmi_entries,
                static_rmi_indices,
                always_write_rmi: legacy_local_rmi,
                variant_tables,
                memory_plan,
                in_pools,
                out_pools,
                device: self.device.clone(),
                scheduler: self.scheduler.clone(),
                dma_pool: self.dma_pool.clone(),
                imem_tracker: self.imem_tracker.clone(),
                stage_profile,
                profiler: self.profiler.clone(),
                fault_guard: Arc::clone(&self.fault_guard),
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

    fn write_to_npu(&self, model: &LoadedModel, npu_phy_addr: u64, len: usize) -> Result<()> {
        model.guard_dma("inference input DMA", || match self {
            Self::Pinned(g) => g.write_to_npu(npu_phy_addr, len),
            Self::Pooled(v) => {
                let slice = &v[..len.min(v.len())];
                if slice.len() <= 65_536 {
                    model.device.dma_write_fast(npu_phy_addr, slice, 20_000)
                } else {
                    model.device.dma_write(npu_phy_addr, slice)
                }
                .map_err(RuntimeError::Ioctl)
            }
        })
    }

    fn read_from_npu(&mut self, model: &LoadedModel, npu_phy_addr: u64, len: usize) -> Result<()> {
        model.guard_dma("inference output DMA", || match self {
            Self::Pinned(g) => g.read_from_npu(npu_phy_addr, len),
            Self::Pooled(v) => {
                let n = len.min(v.len());
                let slice = &mut v[..n];
                if slice.len() <= 65_536 {
                    model.device.dma_read_fast(npu_phy_addr, slice, 20_000)
                } else {
                    model.device.dma_read(npu_phy_addr, slice)
                }
                .map_err(RuntimeError::Ioctl)
            }
        })
    }

    fn release(self, pool: &DmaBufferPool) {
        if let Self::Pooled(v) = self {
            pool.release(v);
        }
    }

    #[inline(always)]
    fn dma_kind(&self, len: usize) -> DmaTransferKind {
        match self {
            Self::Pinned(_) => DmaTransferKind::Pinned,
            Self::Pooled(_) if len <= 65_536 => DmaTransferKind::Polled,
            Self::Pooled(_) => DmaTransferKind::PldaSg,
        }
    }
}

/// Result of a fused greedy INT8 inference step (avoids full FP32 vocab dequantization).
#[derive(Debug, Clone, Copy)]
pub struct GreedyStepOutput {
    pub token_id: u32,
    pub logits_min: f32,
    pub logits_max: f32,
    pub elapsed_us: u64,
}

/// Handle to an in-flight pipelined inference on a ping-pong DDR arena.
/// Call `wait_into` to complete NPU execution, read outputs via DMA, release the arena, and
/// dequantize directly into a caller-owned FP32 slice.
pub struct PendingInfer {
    model: Arc<LoadedModel>,
    arena: PingPongLease,
    ticket: Arc<UnitTicket>,
    out_addr: u64,
    seq_len: usize,
    logical_out: usize,
}

impl PendingInfer {
    pub fn wait_into(self, out_first: &mut [f32]) -> Result<usize> {
        if out_first.len() < self.logical_out {
            return Err(RuntimeError::InvalidConfig(format!(
                "output buffer too small: need {}, cap {}",
                self.logical_out,
                out_first.len()
            )));
        }
        self.ticket.wait()?;
        let out_desc = self
            .model
            .outputs
            .first()
            .ok_or_else(|| RuntimeError::InvalidConfig("model declares no outputs".into()))?;
        let (mut out_buf, out_dma_len) = self.model.acquire_output_buf(0, out_desc, self.seq_len);
        let prof = stage_profiling_enabled();
        let tr = if prof { Some(Instant::now()) } else { None };
        let read_res = {
            let _pg = TraceGuard::dma_d2h(
                self.model.prof(),
                &self.model.model_name,
                out_dma_len,
                out_buf.dma_kind(out_dma_len),
            );
            out_buf.read_from_npu(&self.model, self.out_addr, out_dma_len)
        };
        if let Some(ts) = tr {
            self.model
                .stage_profile
                .dma_r_ns
                .fetch_add(ts.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        // Release ping-pong arena BEFORE CPU dequantization so the next frame can upload immediately.
        drop(self.arena);
        read_res?;
        let td = if prof { Some(Instant::now()) } else { None };
        {
            let _pg = TraceGuard::host_op(
                self.model.prof(),
                &self.model.model_name,
                "dequantize_unpack",
                self.logical_out,
            );
            dequantize_output_into(
                out_desc,
                &out_buf.as_slice()[..out_dma_len],
                self.seq_len,
                &mut out_first[..self.logical_out],
            );
        }
        if let Some(ts) = td {
            self.model
                .stage_profile
                .dequant_ns
                .fetch_add(ts.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        out_buf.release(&self.model.dma_pool);
        Ok(self.logical_out)
    }
}

/// Loaded `.mxq` model resident in on-card NPU DDR, ready for sync or async inference.
pub struct LoadedModel {
    model_uid: u64,
    model_name: String,
    file: MxqFile,
    mode: CoreMode,
    summary: MxqSummary,
    inputs: Vec<TensorDesc>,
    outputs: Vec<TensorDesc>,
    in_act_bits: u8,
    out_act_bits: u8,
    standalone_batched_planar_in: bool,
    standalone_batched_planar_out: bool,
    rmi_entries: Vec<RmiEntry>,
    static_rmi_indices: Vec<u32>,
    always_write_rmi: bool,
    variant_tables: Vec<ModeVariantTable>,
    memory_plan: MxqMemoryPlan,
    in_pools: Vec<Option<Arc<PinnedBufferPool>>>,
    out_pools: Vec<Option<Arc<PinnedBufferPool>>>,
    device: Arc<dyn AriesDevice>,
    scheduler: Arc<CoreScheduler>,
    dma_pool: Arc<DmaBufferPool>,
    imem_tracker: Arc<ImemTracker>,
    stage_profile: Arc<StageProfile>,
    profiler: Option<Arc<Profiler>>,
    /// Runtime-scoped fault guard retaining quarantined `CoreLease` handles across model drop and
    /// reload whenever hardware or DMA completion becomes uncertain.
    fault_guard: Arc<DeviceFaultGuard>,
}

impl LoadedModel {
    pub(crate) fn check_device_fault(&self, operation: &str) -> Result<()> {
        self.fault_guard.check(operation)
    }

    pub(crate) fn guard_dma<T>(&self, operation: &str, f: impl FnOnce() -> Result<T>) -> Result<T> {
        self.fault_guard.guard_dma(operation, f)
    }

    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    pub fn profiler(&self) -> Option<&Arc<Profiler>> {
        self.profiler.as_ref()
    }

    #[inline(always)]
    fn prof(&self) -> Option<&Profiler> {
        self.profiler.as_deref()
    }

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

    pub fn supports_pipelined(&self) -> bool {
        !self.uses_s8s8_activations()
            && self.outputs.len() == 1
            && self
                .memory_plan
                .ping_pong_pool()
                .is_some_and(|pp| pp.len() > pp.num_units())
    }

    pub fn reset_stage_profile(&self) {
        self.stage_profile.reset();
    }

    pub fn stage_profile_snapshot(&self) -> StageProfileSnapshot {
        self.stage_profile.snapshot()
    }

    /// Acquire a session-scoped `CoreLease` to amortize `LOCK_CORES` / `UNLOCK_CORES` across an
    /// autoregressive LLM/VLM decode loop. Automatically unlocks on drop.
    ///
    /// A model with a dynamic input gets the core or cluster that its sequence registers belong
    /// to, if it has a program there.
    pub fn acquire_session_lease(&self) -> Result<CoreLease> {
        self.fault_guard.check("acquire_session_lease")?;
        let topology = &self.memory_plan.topology;
        if self.inputs.iter().any(TensorDesc::has_dynamic_axis) {
            let regs = parse_dyn_reg_writes(self.mode, &self.rmi_entries, 1, 0);
            if let Ok(standard) = topology.for_registers(&regs) {
                return self.scheduler.acquire_topology(self.mode, &standard);
            }
        }
        self.scheduler.acquire_topology(self.mode, topology)
    }

    /// Lease the core or cluster that `reg_writes` belong to, or refuse before anything is written.
    pub(crate) fn acquire_lease_for_registers(
        &self,
        reg_writes: &[(u64, u32)],
    ) -> Result<CoreLease> {
        self.fault_guard.check("acquire_lease_for_registers")?;
        let topology = self.memory_plan.topology.for_registers(reg_writes)?;
        self.scheduler.acquire_topology(self.mode, &topology)
    }

    /// Refuse a run whose registers belong to cores that `lease` does not hold.
    fn check_registers_are_leased(
        &self,
        lease: &CoreLease,
        reg_writes: &[(u64, u32)],
    ) -> Result<()> {
        self.memory_plan.topology.for_registers(reg_writes)?;
        let held = lease.selection();
        for &(addr, _) in reg_writes {
            if internal_addr_to_core_seq(addr).is_some_and(|seq| !held.cores[seq]) {
                return Err(RuntimeError::InvalidConfig(format!(
                    "register {addr:#x} belongs to a core that this lease does not hold; nothing \
                     was written"
                )));
            }
        }
        Ok(())
    }

    /// True if output tensor 0 is contiguous per-tensor INT8 with a single positive scale,
    /// enabling exact zero-dequant greedy argmax directly on the pinned DMA byte buffer.
    pub fn supports_greedy_i8_output(&self) -> bool {
        if self.uses_s8s8_activations() {
            return false;
        }
        let Some(out_desc) = self.outputs.first() else {
            return false;
        };
        if out_desc.is_fp16() || (!out_desc.has_dynamic_axis() && out_desc.sg_map.is_some()) {
            return false;
        }
        match out_desc.scales.as_slice() {
            [] => true,
            [s] => s.is_finite() && *s > 0.0,
            _ => false,
        }
    }

    fn uses_s8s8_activations(&self) -> bool {
        self.in_act_bits == 16 || self.out_act_bits == 16
    }

    fn validate_float_io(&self) -> Result<()> {
        if self.uses_s8s8_activations() {
            return Err(RuntimeError::InvalidConfig(
                "float inference does not support A16/O16 activations. Use infer_raw with packed bytes or run the model's pack with `aries-rt pack-llm`.".into(),
            ));
        }
        Ok(())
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

    fn prepare_input_buf(
        &self,
        in_idx: usize,
        in_desc: &TensorDesc,
        input: &[f32],
    ) -> (IoBuffer, usize) {
        let use_sg = !in_desc.has_dynamic_axis() && in_desc.sg_map.is_some();
        let dma_len = if use_sg {
            input_dma_len(in_desc)
        } else {
            input.len().saturating_mul(in_desc.elem_bytes())
        };

        let mut in_buf = if let Some(Some(pool)) = self.in_pools.get(in_idx)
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

    fn write_bar4_regs(&self, reg_writes: &[(u64, u32)]) -> Result<()> {
        if reg_writes.is_empty() {
            return Ok(());
        }
        if self.device.bar4_write_regs_batch(reg_writes)? {
            return Ok(());
        }
        for &(reg_addr, reg_val) in reg_writes {
            let bytes = reg_val.to_le_bytes();
            if !self.device.bar4_write_cached(reg_addr, &bytes)? {
                self.device.reg_write32(reg_addr, reg_val)?;
            }
        }
        Ok(())
    }

    /// Write either explicit dynamic `reg_writes` or first-use static RMI zeros for all cores
    /// owned by `lease`, keeping `ImemTracker` synchronized across modes and models.
    fn prepare_bar4_regs_for_lease(
        &self,
        lease: &CoreLease,
        reg_writes: &[(u64, u32)],
    ) -> Result<()> {
        let leased_cores = lease.selection();
        if !reg_writes.is_empty() {
            let _pg = TraceGuard::scheduler(self.prof(), &self.model_name, "bar4_regs");
            self.write_bar4_regs(reg_writes)?;
            self.imem_tracker.invalidate_rmi_for_selection(leased_cores);
            return Ok(());
        }
        if !self.static_rmi_indices.is_empty()
            && (self.always_write_rmi
                || !self
                    .imem_tracker
                    .is_rmi_clean_for_selection(leased_cores, self.model_uid))
        {
            let _pg = TraceGuard::scheduler(self.prof(), &self.model_name, "bar4_rmi");
            let writes = static_rmi_writes_for_selection(leased_cores, &self.static_rmi_indices);
            self.write_bar4_regs(&writes)?;
            self.imem_tracker
                .record_rmi_clean_for_selection(leased_cores, self.model_uid);
        }
        Ok(())
    }

    /// Dispatch `lease`, wait for completion, invalidate cluster local-core IMEM tags whenever a
    /// Global Core runs (`Global4`/`Global8`/`Multi`), and clear RMI cleanliness on failure.
    fn submit_lease_and_wait(&self, lease: &CoreLease, variant_name: Option<&str>) -> Result<()> {
        self.fault_guard.check("submit_lease_and_wait")?;
        let dispatch = lease.dispatch_selection();
        let op = CqBatchOp {
            core_mask: dispatch.to_bitmask(),
            cq_value: 0,
            flags: ARIES_OPEN_OP_WAIT_DONE,
            timeout_ms: 10_000,
        };
        let res = {
            let _pg = TraceGuard::npu_exec(
                self.prof(),
                &self.model_name,
                self.mode,
                lease.primary_core(),
                variant_name,
            );
            self.device.submit_batch(&[op])
        };
        self.imem_tracker.invalidate_cluster_locals_imem(dispatch);
        match res {
            Ok(1) => Ok(()),
            Ok(n) => {
                self.imem_tracker
                    .invalidate_rmi_for_selection(lease.selection());
                let msg = format!("device submitted {n} operations, expected 1");
                self.fault_guard.poison(msg.clone(), None);
                Err(RuntimeError::InvalidConfig(msg))
            }
            Err(e) => {
                self.imem_tracker
                    .invalidate_rmi_for_selection(lease.selection());
                self.fault_guard.poison(e.to_string(), None);
                Err(e.into())
            }
        }
    }

    /// Submit one input frame asynchronously into a ping-pong DDR arena (`quantize` + input DMA
    /// complete before returning, NPU compute overlaps with the caller's next frame).
    pub fn submit_f32_pipelined(self: &Arc<Self>, input: &[f32]) -> Result<PendingInfer> {
        self.fault_guard.check("submit_f32_pipelined")?;
        self.validate_float_io()?;
        let pp = self.memory_plan.ping_pong_pool().ok_or_else(|| {
            RuntimeError::InvalidConfig("model does not have ping-pong arenas".into())
        })?;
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
        let seq_len = infer_seq_len(in_desc, input.len());

        let prof = stage_profiling_enabled();
        let tq = if prof { Some(Instant::now()) } else { None };
        let (in_buf, in_dma_len) = {
            let _pg =
                TraceGuard::host_op(self.prof(), &self.model_name, "quantize_pack", input.len());
            self.prepare_input_buf(0, in_desc, input)
        };
        if let Some(ts) = tq {
            self.stage_profile
                .quant_ns
                .fetch_add(ts.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        let mut arena = pp.acquire();
        if prof {
            self.stage_profile.pp_calls.fetch_add(1, Ordering::Relaxed);
        }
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
        let tw = if prof { Some(Instant::now()) } else { None };
        let write_res = {
            let _pg = TraceGuard::dma_h2d(
                self.prof(),
                &self.model_name,
                in_dma_len,
                in_buf.dma_kind(in_dma_len),
            );
            in_buf.write_to_npu(self, in_addr, in_dma_len)
        };
        if let Some(ts) = tw {
            self.stage_profile
                .dma_w_ns
                .fetch_add(ts.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        in_buf.release(&self.dma_pool);
        write_res?;

        let ticket = pp.submit_async(
            &mut arena,
            Arc::clone(&self.device),
            Arc::clone(&self.scheduler),
            Arc::clone(&self.imem_tracker),
            self.model_uid,
            self.mode,
        );
        Ok(PendingInfer {
            model: Arc::clone(self),
            arena,
            ticket,
            out_addr,
            seq_len,
            logical_out,
        })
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
        self.fault_guard.check("infer_f32_into")?;
        self.validate_float_io()?;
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
        let prof = stage_profiling_enabled();
        let seq_len = infer_seq_len(in_desc, input.len());
        let tq = if prof { Some(Instant::now()) } else { None };
        let (in_buf, in_dma_len) = {
            let _pg =
                TraceGuard::host_op(self.prof(), &self.model_name, "quantize_pack", input.len());
            self.prepare_input_buf(0, in_desc, input)
        };
        if let Some(ts) = tq {
            self.stage_profile
                .quant_ns
                .fetch_add(ts.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }

        // 2. Minimal NPU critical section
        let mut out_buf;
        let out_dma_len;
        if let Some(pp) = self.memory_plan.ping_pong_pool() {
            if prof {
                self.stage_profile.pp_calls.fetch_add(1, Ordering::Relaxed);
            }
            let mut arena = pp.acquire();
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
            let tw = if prof { Some(Instant::now()) } else { None };
            let write_res = {
                let _pg = TraceGuard::dma_h2d(
                    self.prof(),
                    &self.model_name,
                    in_dma_len,
                    in_buf.dma_kind(in_dma_len),
                );
                in_buf.write_to_npu(self, in_addr, in_dma_len)
            };
            if let Some(ts) = tw {
                self.stage_profile
                    .dma_w_ns
                    .fetch_add(ts.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            in_buf.release(&self.dma_pool);
            write_res?;

            pp.execute_sync(
                &mut arena,
                &self.device,
                &self.scheduler,
                &self.imem_tracker,
                self.model_uid,
                self.mode,
            )?;

            (out_buf, out_dma_len) = self.acquire_output_buf(0, out_desc, seq_len);
            let tr = if prof { Some(Instant::now()) } else { None };
            let read_res = {
                let _pg = TraceGuard::dma_d2h(
                    self.prof(),
                    &self.model_name,
                    out_dma_len,
                    out_buf.dma_kind(out_dma_len),
                );
                out_buf.read_from_npu(self, out_addr, out_dma_len)
            };
            if let Some(ts) = tr {
                self.stage_profile
                    .dma_r_ns
                    .fetch_add(ts.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            drop(arena);
            read_res?;
        } else {
            if prof {
                self.stage_profile
                    .serial_calls
                    .fetch_add(1, Ordering::Relaxed);
            }
            (out_buf, out_dma_len) = self.acquire_output_buf(0, out_desc, seq_len);
            let lease = self
                .scheduler
                .acquire_topology(self.mode, &self.memory_plan.topology)?;
            let core_seq = lease.primary_core();
            let in_addr = self.resolve_tensor_addr(in_desc, core_seq);
            let out_addr = self.resolve_tensor_addr(out_desc, core_seq);

            let mut io_error = false;
            let device_res: Result<()> = (|| {
                {
                    let _pg = TraceGuard::scheduler(self.prof(), &self.model_name, "imem_switch");
                    self.memory_plan.ensure_imem_active(
                        self.device.as_ref(),
                        None,
                        core_seq,
                        self.model_uid,
                        &self.imem_tracker,
                    )?;
                }

                let tw = if prof { Some(Instant::now()) } else { None };
                let write_res = {
                    let _pg = TraceGuard::dma_h2d(
                        self.prof(),
                        &self.model_name,
                        in_dma_len,
                        in_buf.dma_kind(in_dma_len),
                    );
                    in_buf.write_to_npu(self, in_addr, in_dma_len)
                };
                if let Some(ts) = tw {
                    self.stage_profile
                        .dma_w_ns
                        .fetch_add(ts.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                in_buf.release(&self.dma_pool);
                write_res.inspect_err(|_| io_error = true)?;

                self.prepare_bar4_regs_for_lease(&lease, &[])?;

                let tn = if prof { Some(Instant::now()) } else { None };
                self.submit_lease_and_wait(&lease, None)?;
                if let Some(ts) = tn {
                    self.stage_profile
                        .npu_ns
                        .fetch_add(ts.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                let tr = if prof { Some(Instant::now()) } else { None };
                {
                    let _pg = TraceGuard::dma_d2h(
                        self.prof(),
                        &self.model_name,
                        out_dma_len,
                        out_buf.dma_kind(out_dma_len),
                    );
                    out_buf
                        .read_from_npu(self, out_addr, out_dma_len)
                        .inspect_err(|_| io_error = true)?;
                }
                if let Some(ts) = tr {
                    self.stage_profile
                        .dma_r_ns
                        .fetch_add(ts.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                Ok(())
            })();
            if let Err(err) = device_res {
                self.fault_guard.handle_lease_error(&err, lease, io_error);
                return Err(err);
            }
            drop(lease);
        }

        // 3. CPU SIMD dequantize directly into caller slice AFTER releasing the NPU
        let td = if prof { Some(Instant::now()) } else { None };
        {
            let _pg = TraceGuard::host_op(
                self.prof(),
                &self.model_name,
                "dequantize_unpack",
                logical_out,
            );
            dequantize_output_into(
                out_desc,
                &out_buf.as_slice()[..out_dma_len],
                seq_len,
                &mut out_first[..logical_out],
            );
        }
        if let Some(ts) = td {
            self.stage_profile
                .dequant_ns
                .fetch_add(ts.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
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
        self.fault_guard.check("infer_f32_with_regs_into")?;
        self.validate_float_io()?;
        let lease = self.acquire_lease_for_registers(reg_writes)?;
        match self.infer_f32_with_regs_leased_into(&lease, input, variant_id, reg_writes, out_first)
        {
            Ok(us) => Ok(us),
            Err(err) => {
                if self.fault_guard.check("post-error").is_err() {
                    self.fault_guard.poison(err.to_string(), Some(lease));
                }
                Err(err)
            }
        }
    }

    /// Same as `infer_f32_with_regs_into` reusing an already-held session `CoreLease`.
    pub fn infer_f32_with_regs_leased_into(
        &self,
        lease: &CoreLease,
        input: &[f32],
        variant_id: Option<u32>,
        reg_writes: &[(u64, u32)],
        out_first: &mut [f32],
    ) -> Result<u64> {
        self.fault_guard.check("infer_f32_with_regs_leased_into")?;
        self.validate_float_io()?;
        self.check_registers_are_leased(lease, reg_writes)?;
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
        let (in_buf, in_dma_len) = {
            let _pg =
                TraceGuard::host_op(self.prof(), &self.model_name, "quantize_pack", input.len());
            self.prepare_input_buf(0, in_desc, input)
        };
        let (mut out_buf, out_dma_len) = self.acquire_output_buf(0, out_desc, seq_len);

        let core_seq = lease.primary_core();
        let in_addr = self.resolve_tensor_addr(in_desc, core_seq);
        let out_addr = self.resolve_tensor_addr(out_desc, core_seq);

        {
            let _pg = TraceGuard::scheduler(self.prof(), &self.model_name, "imem_switch");
            self.memory_plan.ensure_imem_active(
                self.device.as_ref(),
                variant_id,
                core_seq,
                self.model_uid,
                &self.imem_tracker,
            )?;
        }

        let write_res = {
            let _pg = TraceGuard::dma_h2d(
                self.prof(),
                &self.model_name,
                in_dma_len,
                in_buf.dma_kind(in_dma_len),
            );
            in_buf.write_to_npu(self, in_addr, in_dma_len)
        };
        in_buf.release(&self.dma_pool);
        write_res?;

        self.prepare_bar4_regs_for_lease(lease, reg_writes)?;
        self.submit_lease_and_wait(lease, None)?;

        {
            let _pg = TraceGuard::dma_d2h(
                self.prof(),
                &self.model_name,
                out_dma_len,
                out_buf.dma_kind(out_dma_len),
            );
            out_buf.read_from_npu(self, out_addr, out_dma_len)?;
        }

        {
            let _pg = TraceGuard::host_op(
                self.prof(),
                &self.model_name,
                "dequantize_unpack",
                logical_out,
            );
            dequantize_output_into(
                out_desc,
                &out_buf.as_slice()[..out_dma_len],
                seq_len,
                &mut out_first[..logical_out],
            );
        }
        out_buf.release(&self.dma_pool);
        Ok(start.elapsed().as_micros() as u64)
    }

    /// Fused greedy INT8 decode step (single input) reusing a session `CoreLease`:
    /// runs AVX2 `argmax_i8_min_max` directly on the pinned output DMA buffer without dequantizing
    /// `vocab_size` floats. Mathematically bit-exact for per-tensor INT8 outputs with `scale > 0`.
    pub fn infer_greedy_i8_with_regs_leased(
        &self,
        lease: &CoreLease,
        input: &[f32],
        variant_id: Option<u32>,
        reg_writes: &[(u64, u32)],
    ) -> Result<GreedyStepOutput> {
        self.fault_guard.check("infer_greedy_i8_with_regs_leased")?;
        self.validate_float_io()?;
        self.check_registers_are_leased(lease, reg_writes)?;
        let start = Instant::now();
        let in_desc = self
            .inputs
            .first()
            .ok_or_else(|| RuntimeError::InvalidConfig("model declares no inputs".into()))?;
        let out_desc = self
            .outputs
            .first()
            .ok_or_else(|| RuntimeError::InvalidConfig("model declares no outputs".into()))?;
        let seq_len = infer_seq_len(in_desc, input.len());
        let logical_out = out_desc.logical_elements();
        let (in_buf, in_dma_len) = {
            let _pg =
                TraceGuard::host_op(self.prof(), &self.model_name, "quantize_pack", input.len());
            self.prepare_input_buf(0, in_desc, input)
        };
        let (mut out_buf, out_dma_len) = self.acquire_output_buf(0, out_desc, seq_len);

        let core_seq = lease.primary_core();
        let in_addr = self.resolve_tensor_addr(in_desc, core_seq);
        let out_addr = self.resolve_tensor_addr(out_desc, core_seq);

        {
            let _pg = TraceGuard::scheduler(self.prof(), &self.model_name, "imem_switch");
            self.memory_plan.ensure_imem_active(
                self.device.as_ref(),
                variant_id,
                core_seq,
                self.model_uid,
                &self.imem_tracker,
            )?;
        }

        let write_res = {
            let _pg = TraceGuard::dma_h2d(
                self.prof(),
                &self.model_name,
                in_dma_len,
                in_buf.dma_kind(in_dma_len),
            );
            in_buf.write_to_npu(self, in_addr, in_dma_len)
        };
        in_buf.release(&self.dma_pool);
        write_res?;

        self.prepare_bar4_regs_for_lease(lease, reg_writes)?;
        self.submit_lease_and_wait(lease, None)?;

        {
            let _pg = TraceGuard::dma_d2h(
                self.prof(),
                &self.model_name,
                out_dma_len,
                out_buf.dma_kind(out_dma_len),
            );
            out_buf.read_from_npu(self, out_addr, out_dma_len)?;
        }

        let raw = &out_buf.as_slice()[..out_dma_len];
        let res = {
            let _pg = TraceGuard::host_op(
                self.prof(),
                &self.model_name,
                "greedy_argmax_i8",
                logical_out,
            );
            greedy_i8_from_raw(
                out_desc,
                raw,
                seq_len,
                logical_out,
                start.elapsed().as_micros() as u64,
            )
        };
        out_buf.release(&self.dma_pool);
        res
    }

    /// Fused greedy INT8 multi-input decode step (for Qwen3-VL 5-input text decoder) reusing
    /// pre-pinned per-input pools and a session `CoreLease`.
    pub fn infer_multi_greedy_i8_with_regs_leased(
        &self,
        lease: &CoreLease,
        inputs: &[&[f32]],
        variant_id: Option<u32>,
        reg_writes: &[(u64, u32)],
    ) -> Result<GreedyStepOutput> {
        self.fault_guard
            .check("infer_multi_greedy_i8_with_regs_leased")?;
        self.validate_float_io()?;
        self.check_registers_are_leased(lease, reg_writes)?;
        let start = Instant::now();
        if inputs.len() != self.inputs.len() {
            return Err(RuntimeError::InvalidConfig(format!(
                "model expects {} inputs, got {}",
                self.inputs.len(),
                inputs.len()
            )));
        }
        let out_desc = self
            .outputs
            .first()
            .ok_or_else(|| RuntimeError::InvalidConfig("model declares no outputs".into()))?;
        let mut prepared = Vec::with_capacity(inputs.len());
        let mut in_seq_len = 1usize;
        {
            let total_elems: usize = inputs.iter().map(|s| s.len()).sum();
            let _pg =
                TraceGuard::host_op(self.prof(), &self.model_name, "quantize_pack", total_elems);
            for (idx, (in_desc, &data)) in self.inputs.iter().zip(inputs.iter()).enumerate() {
                if idx == 0 {
                    in_seq_len = infer_seq_len(in_desc, data.len());
                }
                prepared.push(self.prepare_input_buf(idx, in_desc, data));
            }
        }
        let logical_out = out_desc.logical_elements();
        let (mut out_buf, out_dma_len) = self.acquire_output_buf(0, out_desc, in_seq_len);

        let core_seq = lease.primary_core();
        {
            let _pg = TraceGuard::scheduler(self.prof(), &self.model_name, "imem_switch");
            self.memory_plan.ensure_imem_active(
                self.device.as_ref(),
                variant_id,
                core_seq,
                self.model_uid,
                &self.imem_tracker,
            )?;
        }
        for (in_desc, (in_buf, in_dma_len)) in self.inputs.iter().zip(prepared) {
            let in_addr = self.resolve_tensor_addr(in_desc, core_seq);
            let write_res = {
                let _pg = TraceGuard::dma_h2d(
                    self.prof(),
                    &self.model_name,
                    in_dma_len,
                    in_buf.dma_kind(in_dma_len),
                );
                in_buf.write_to_npu(self, in_addr, in_dma_len)
            };
            in_buf.release(&self.dma_pool);
            write_res?;
        }
        self.prepare_bar4_regs_for_lease(lease, reg_writes)?;
        self.submit_lease_and_wait(lease, None)?;

        let out_addr = self.resolve_tensor_addr(out_desc, core_seq);
        {
            let _pg = TraceGuard::dma_d2h(
                self.prof(),
                &self.model_name,
                out_dma_len,
                out_buf.dma_kind(out_dma_len),
            );
            out_buf.read_from_npu(self, out_addr, out_dma_len)?;
        }

        let raw = &out_buf.as_slice()[..out_dma_len];
        let res = {
            let _pg = TraceGuard::host_op(
                self.prof(),
                &self.model_name,
                "greedy_argmax_i8",
                logical_out,
            );
            greedy_i8_from_raw(
                out_desc,
                raw,
                in_seq_len,
                logical_out,
                start.elapsed().as_micros() as u64,
            )
        };
        out_buf.release(&self.dma_pool);
        res
    }

    /// Multi-input inference writing output 0 into caller-owned `out_first` reusing a session `CoreLease`.
    pub fn infer_multi_f32_with_regs_leased_into(
        &self,
        lease: &CoreLease,
        inputs: &[&[f32]],
        variant_id: Option<u32>,
        reg_writes: &[(u64, u32)],
        out_first: &mut [f32],
    ) -> Result<u64> {
        self.fault_guard
            .check("infer_multi_f32_with_regs_leased_into")?;
        self.validate_float_io()?;
        self.check_registers_are_leased(lease, reg_writes)?;
        let start = Instant::now();
        if inputs.len() != self.inputs.len() {
            return Err(RuntimeError::InvalidConfig(format!(
                "model expects {} inputs, got {}",
                self.inputs.len(),
                inputs.len()
            )));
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
        let mut prepared = Vec::with_capacity(inputs.len());
        let mut in_seq_len = 1usize;
        {
            let total_elems: usize = inputs.iter().map(|s| s.len()).sum();
            let _pg =
                TraceGuard::host_op(self.prof(), &self.model_name, "quantize_pack", total_elems);
            for (idx, (in_desc, &data)) in self.inputs.iter().zip(inputs.iter()).enumerate() {
                if idx == 0 {
                    in_seq_len = infer_seq_len(in_desc, data.len());
                }
                prepared.push(self.prepare_input_buf(idx, in_desc, data));
            }
        }
        let (mut out_buf, out_dma_len) = self.acquire_output_buf(0, out_desc, in_seq_len);

        let core_seq = lease.primary_core();
        {
            let _pg = TraceGuard::scheduler(self.prof(), &self.model_name, "imem_switch");
            self.memory_plan.ensure_imem_active(
                self.device.as_ref(),
                variant_id,
                core_seq,
                self.model_uid,
                &self.imem_tracker,
            )?;
        }
        for (in_desc, (in_buf, in_dma_len)) in self.inputs.iter().zip(prepared) {
            let in_addr = self.resolve_tensor_addr(in_desc, core_seq);
            let write_res = {
                let _pg = TraceGuard::dma_h2d(
                    self.prof(),
                    &self.model_name,
                    in_dma_len,
                    in_buf.dma_kind(in_dma_len),
                );
                in_buf.write_to_npu(self, in_addr, in_dma_len)
            };
            in_buf.release(&self.dma_pool);
            write_res?;
        }
        self.prepare_bar4_regs_for_lease(lease, reg_writes)?;
        self.submit_lease_and_wait(lease, None)?;

        let out_addr = self.resolve_tensor_addr(out_desc, core_seq);
        {
            let _pg = TraceGuard::dma_d2h(
                self.prof(),
                &self.model_name,
                out_dma_len,
                out_buf.dma_kind(out_dma_len),
            );
            out_buf.read_from_npu(self, out_addr, out_dma_len)?;
        }

        {
            let _pg = TraceGuard::host_op(
                self.prof(),
                &self.model_name,
                "dequantize_unpack",
                logical_out,
            );
            dequantize_output_into(
                out_desc,
                &out_buf.as_slice()[..out_dma_len],
                in_seq_len,
                &mut out_first[..logical_out],
            );
        }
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
        self.fault_guard.check("infer_f32_with_regs")?;
        self.validate_float_io()?;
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
        let (in_buf, in_dma_len) = {
            let _pg =
                TraceGuard::host_op(self.prof(), &self.model_name, "quantize_pack", input.len());
            self.prepare_input_buf(0, in_desc, input)
        };
        let mut out_bufs = Vec::with_capacity(self.outputs.len());
        for (out_idx, out_desc) in self.outputs.iter().enumerate() {
            out_bufs.push(self.acquire_output_buf(out_idx, out_desc, seq_len));
        }
        // 2. Minimal NPU critical section
        if variant_id.is_none()
            && reg_writes.is_empty()
            && let Some(pp) = self.memory_plan.ping_pong_pool()
        {
            let mut arena = pp.acquire();
            let in_addr = arena.translate_addr(
                in_desc
                    .addr_for_mode(self.mode)
                    .unwrap_or(aries_mxq::ARIES_DRAM_BASE),
            );

            // Overlapped DMA-write into this exclusive arena BEFORE acquiring CoreLease
            let write_res = {
                let _pg = TraceGuard::dma_h2d(
                    self.prof(),
                    &self.model_name,
                    in_dma_len,
                    in_buf.dma_kind(in_dma_len),
                );
                in_buf.write_to_npu(self, in_addr, in_dma_len)
            };
            in_buf.release(&self.dma_pool);
            write_res?;

            pp.execute_sync(
                &mut arena,
                &self.device,
                &self.scheduler,
                &self.imem_tracker,
                self.model_uid,
                self.mode,
            )?;

            for (out_idx, out_desc) in self.outputs.iter().enumerate() {
                let out_addr = arena.translate_addr(
                    out_desc
                        .addr_for_mode(self.mode)
                        .unwrap_or(aries_mxq::ARIES_DRAM_BASE),
                );
                let (ref mut buf, dma_len) = out_bufs[out_idx];
                let _pg = TraceGuard::dma_d2h(
                    self.prof(),
                    &self.model_name,
                    dma_len,
                    buf.dma_kind(dma_len),
                );
                buf.read_from_npu(self, out_addr, dma_len)?;
            }
            drop(arena);
        } else {
            let lease = self.acquire_lease_for_registers(reg_writes)?;
            let core_seq = lease.primary_core();
            let in_addr = self.resolve_tensor_addr(in_desc, core_seq);

            let mut io_error = false;
            let device_res: Result<()> = (|| {
                {
                    let _pg = TraceGuard::scheduler(self.prof(), &self.model_name, "imem_switch");
                    self.memory_plan.ensure_imem_active(
                        self.device.as_ref(),
                        variant_id,
                        core_seq,
                        self.model_uid,
                        &self.imem_tracker,
                    )?;
                }

                let write_res = {
                    let _pg = TraceGuard::dma_h2d(
                        self.prof(),
                        &self.model_name,
                        in_dma_len,
                        in_buf.dma_kind(in_dma_len),
                    );
                    in_buf.write_to_npu(self, in_addr, in_dma_len)
                };
                in_buf.release(&self.dma_pool);
                write_res.inspect_err(|_| io_error = true)?;

                self.prepare_bar4_regs_for_lease(&lease, reg_writes)?;
                self.submit_lease_and_wait(&lease, variant_name.as_deref())?;

                for (out_idx, out_desc) in self.outputs.iter().enumerate() {
                    let out_addr = self.resolve_tensor_addr(out_desc, core_seq);
                    let (ref mut buf, dma_len) = out_bufs[out_idx];
                    let _pg = TraceGuard::dma_d2h(
                        self.prof(),
                        &self.model_name,
                        dma_len,
                        buf.dma_kind(dma_len),
                    );
                    buf.read_from_npu(self, out_addr, dma_len)
                        .inspect_err(|_| io_error = true)?;
                }
                Ok(())
            })();
            if let Err(err) = device_res {
                self.fault_guard.handle_lease_error(&err, lease, io_error);
                return Err(err);
            }

            // Release core/cluster lease BEFORE CPU dequantization
            drop(lease);
        }

        // 3. Dequantize outputs on CPU while the next queued job already owns the NPU
        let mut decoded_outputs = Vec::with_capacity(self.outputs.len());
        {
            let total_out_elems: usize =
                self.outputs.iter().map(TensorDesc::logical_elements).sum();
            let _pg = TraceGuard::host_op(
                self.prof(),
                &self.model_name,
                "dequantize_unpack",
                total_out_elems,
            );
            for (out_desc, (buf, dma_len)) in self.outputs.iter().zip(out_bufs) {
                let logical_len = out_desc.logical_elements();
                let mut f32_out = vec![0.0f32; logical_len];
                dequantize_output_into(out_desc, &buf.as_slice()[..dma_len], seq_len, &mut f32_out);
                buf.release(&self.dma_pool);
                decoded_outputs.push(f32_out);
            }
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
        self.fault_guard.check("infer_multi_f32_with_regs")?;
        self.validate_float_io()?;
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
        {
            let total_elems: usize = inputs.iter().map(|s| s.len()).sum();
            let _pg =
                TraceGuard::host_op(self.prof(), &self.model_name, "quantize_pack", total_elems);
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
                prepared.push(self.prepare_input_buf(idx, in_desc, data));
            }
        }

        let out_seq = all_output_seq_len.unwrap_or(in_seq_len).max(1);
        let mut out_bufs = Vec::with_capacity(self.outputs.len());
        for (out_idx, out_desc) in self.outputs.iter().enumerate() {
            out_bufs.push(self.acquire_output_buf(out_idx, out_desc, out_seq));
        }

        let lease = self.acquire_lease_for_registers(reg_writes)?;
        let core_seq = lease.primary_core();

        let mut io_error = false;
        let device_res: Result<()> = (|| {
            {
                let _pg = TraceGuard::scheduler(self.prof(), &self.model_name, "imem_switch");
                self.memory_plan.ensure_imem_active(
                    self.device.as_ref(),
                    variant_id,
                    core_seq,
                    self.model_uid,
                    &self.imem_tracker,
                )?;
            }

            for (in_desc, (in_buf, in_dma_len)) in self.inputs.iter().zip(prepared) {
                let in_addr = self.resolve_tensor_addr(in_desc, core_seq);
                let write_res = {
                    let _pg = TraceGuard::dma_h2d(
                        self.prof(),
                        &self.model_name,
                        in_dma_len,
                        in_buf.dma_kind(in_dma_len),
                    );
                    in_buf.write_to_npu(self, in_addr, in_dma_len)
                };
                in_buf.release(&self.dma_pool);
                write_res.inspect_err(|_| io_error = true)?;
            }

            self.prepare_bar4_regs_for_lease(&lease, reg_writes)?;
            self.submit_lease_and_wait(&lease, variant_name.as_deref())?;

            for (out_idx, out_desc) in self.outputs.iter().enumerate() {
                let out_addr = self.resolve_tensor_addr(out_desc, core_seq);
                let (ref mut buf, dma_len) = out_bufs[out_idx];
                let _pg = TraceGuard::dma_d2h(
                    self.prof(),
                    &self.model_name,
                    dma_len,
                    buf.dma_kind(dma_len),
                );
                buf.read_from_npu(self, out_addr, dma_len)
                    .inspect_err(|_| io_error = true)?;
            }
            Ok(())
        })();
        if let Err(err) = device_res {
            self.fault_guard.handle_lease_error(&err, lease, io_error);
            return Err(err);
        }
        drop(lease);

        let tiled64 = use_tiled64_output();
        let mut decoded_outputs = Vec::with_capacity(self.outputs.len());
        {
            let total_out_elems: usize = self
                .outputs
                .iter()
                .map(|d| d.logical_elements().saturating_mul(out_seq))
                .sum();
            let _pg = TraceGuard::host_op(
                self.prof(),
                &self.model_name,
                "dequantize_unpack",
                total_out_elems,
            );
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
        self.infer_raw_with_timeout(input_bytes, 10_000)
    }

    /// Execute a raw byte buffer directly against the primary input/output DDR slots with a
    /// caller-specified `wait_done` timeout in milliseconds.
    ///
    /// Unconfirmed DMA, BAR4 write errors, ambiguous `post_infer` errors and `wait_done`
    /// failures retain the `CoreLease` across model drop and reload. Staging failures and
    /// DMA timeouts with a confirmed stop release the lease normally.
    pub fn infer_raw_with_timeout(&self, input_bytes: &[u8], timeout_ms: u64) -> Result<Vec<u8>> {
        self.fault_guard.check("infer_raw_with_timeout")?;
        let in_desc = self
            .inputs
            .first()
            .ok_or_else(|| RuntimeError::InvalidConfig("model declares no inputs".into()))?;
        let out_desc = self
            .outputs
            .first()
            .ok_or_else(|| RuntimeError::InvalidConfig("model declares no outputs".into()))?;
        if self.in_act_bits == 16 {
            let expected = in_desc.checked_s8s8_bytes().ok_or_else(|| {
                RuntimeError::InvalidConfig(
                    "input tensor layout does not match in_act_bits=16".into(),
                )
            })?;
            if input_bytes.len() != expected {
                return Err(RuntimeError::InvalidConfig(format!(
                    "A16 input requires {expected} bytes, got {}",
                    input_bytes.len()
                )));
            }
        } else if self.standalone_batched_planar_in {
            let expected = in_desc
                .checked_padded_elements()
                .and_then(|n| n.checked_mul(in_desc.elem_bytes()))
                .ok_or_else(|| {
                    RuntimeError::InvalidConfig("batched planar input byte length overflows".into())
                })?;
            if input_bytes.len() != expected {
                return Err(RuntimeError::InvalidConfig(format!(
                    "batched planar input requires {expected} bytes, got {}",
                    input_bytes.len()
                )));
            }
        }
        let out_bytes = if self.out_act_bits == 16 {
            out_desc.checked_s8s8_bytes().ok_or_else(|| {
                RuntimeError::InvalidConfig(
                    "output tensor layout does not match out_act_bits=16".into(),
                )
            })?
        } else if self.standalone_batched_planar_out {
            out_desc
                .checked_padded_elements()
                .and_then(|n| n.checked_mul(out_desc.elem_bytes()))
                .ok_or_else(|| {
                    RuntimeError::InvalidConfig(
                        "batched planar output byte length overflows".into(),
                    )
                })?
        } else {
            out_desc
                .checked_logical_elements()
                .and_then(|n| n.checked_mul(out_desc.elem_bytes()))
                .ok_or_else(|| RuntimeError::InvalidConfig("output byte length overflows".into()))?
        };

        let lease = self
            .scheduler
            .acquire_topology(self.mode, &self.memory_plan.topology)?;
        let core_seq = lease.primary_core();
        let in_addr = self.resolve_tensor_addr(in_desc, core_seq);
        let out_addr = self.resolve_tensor_addr(out_desc, core_seq);
        let dispatch = lease.dispatch_selection();
        let leased_cores = lease.selection();

        let mut lease = Some(lease);
        let quarantine_lease = |lease: &mut Option<CoreLease>| {
            self.imem_tracker.invalidate_rmi_for_selection(leased_cores);
            lease.take()
        };
        let mut dma_fault = false;
        let run_res = (|| -> Result<Vec<u8>> {
            if let Err(err) = self.memory_plan.ensure_imem_active(
                self.device.as_ref(),
                None,
                core_seq,
                self.model_uid,
                &self.imem_tracker,
            ) {
                dma_fault = true;
                return Err(err);
            }
            {
                let kind = if input_bytes.len() <= 65_536 {
                    DmaTransferKind::Polled
                } else {
                    DmaTransferKind::PldaSg
                };
                let _pg =
                    TraceGuard::dma_h2d(self.prof(), &self.model_name, input_bytes.len(), kind);
                self.fault_guard
                    .guard_dma_with_lease(
                        "raw inference input DMA",
                        || quarantine_lease(&mut lease),
                        || {
                            if input_bytes.len() <= 65_536 {
                                self.device.dma_write_fast(in_addr, input_bytes, 20_000)
                            } else {
                                self.device.dma_write(in_addr, input_bytes)
                            }
                            .map_err(RuntimeError::Ioctl)
                        },
                    )
                    .inspect_err(|_| dma_fault = true)?;
            }
            self.prepare_bar4_regs_for_lease(
                lease.as_ref().expect("active raw inference lease"),
                &[],
            )?;
            let exec_res = (|| -> Result<()> {
                let _pg =
                    TraceGuard::npu_exec(self.prof(), &self.model_name, self.mode, core_seq, None);
                self.device.post_infer(dispatch)?;
                self.device.wait_done(dispatch, timeout_ms)?;
                Ok(())
            })();
            self.imem_tracker.invalidate_cluster_locals_imem(dispatch);
            exec_res?;

            let mut out = vec![0u8; out_bytes];
            {
                let kind = if out.len() <= 65_536 {
                    DmaTransferKind::Polled
                } else {
                    DmaTransferKind::PldaSg
                };
                let _pg = TraceGuard::dma_d2h(self.prof(), &self.model_name, out.len(), kind);
                self.fault_guard
                    .guard_dma_with_lease(
                        "raw inference output DMA",
                        || quarantine_lease(&mut lease),
                        || {
                            if out.len() <= 65_536 {
                                self.device.dma_read_fast(out_addr, &mut out, 20_000)
                            } else {
                                self.device.dma_read(out_addr, &mut out)
                            }
                            .map_err(RuntimeError::Ioctl)
                        },
                    )
                    .inspect_err(|_| dma_fault = true)?;
            }
            Ok(out)
        })();

        match run_res {
            Ok(out) => Ok(out),
            Err(err) => {
                if let Some(lease) = lease {
                    self.imem_tracker.invalidate_rmi_for_selection(leased_cores);
                    self.fault_guard.handle_lease_error(&err, lease, dma_fault);
                }
                Err(err)
            }
        }
    }
}

fn greedy_i8_from_raw(
    out_desc: &TensorDesc,
    raw: &[u8],
    seq_len: usize,
    logical_out: usize,
    elapsed_us: u64,
) -> Result<GreedyStepOutput> {
    let scale = out_desc.scales.first().copied().unwrap_or(1.0);
    let zp = out_desc.zero_point;
    let tiled64 = use_tiled64_output();

    let (best_idx, min_i8, max_i8) = if out_desc.has_dynamic_axis() && seq_len > 1 {
        let last_t = seq_len - 1;
        if tiled64 && logical_out >= 64 && logical_out.is_multiple_of(64) {
            let blocks = logical_out / 64;
            let mut best_i = 0usize;
            let mut best_v = i8::MIN;
            let mut min_v = i8::MAX;
            let mut found = false;
            for blk in 0..blocks {
                let src_off = (blk * seq_len + last_t) * 64;
                if src_off + 64 <= raw.len()
                    && let Some((local_idx, b_min, b_max)) =
                        argmax_i8_min_max(&raw[src_off..src_off + 64])
                {
                    if !found || b_max > best_v {
                        best_v = b_max;
                        best_i = blk * 64 + local_idx;
                    }
                    if b_min < min_v {
                        min_v = b_min;
                    }
                    found = true;
                }
            }
            if !found {
                return Err(RuntimeError::InvalidConfig("empty logits output".into()));
            }
            (best_i, min_v, best_v)
        } else {
            let src_off = last_t * logical_out;
            let end = src_off.saturating_add(logical_out).min(raw.len());
            argmax_i8_min_max(&raw[src_off.min(raw.len())..end])
                .ok_or_else(|| RuntimeError::InvalidConfig("empty logits output".into()))?
        }
    } else {
        let n = logical_out.min(raw.len());
        argmax_i8_min_max(&raw[..n])
            .ok_or_else(|| RuntimeError::InvalidConfig("empty logits output".into()))?
    };

    let logits_min = (i32::from(min_i8) - zp) as f32 * scale;
    let logits_max = (i32::from(max_i8) - zp) as f32 * scale;
    if !logits_min.is_finite() || !logits_max.is_finite() {
        return Err(RuntimeError::InvalidConfig(
            "non-finite decoder logits".into(),
        ));
    }
    if logits_min >= logits_max {
        return Err(RuntimeError::InvalidConfig(
            "constant or empty decoder logits".into(),
        ));
    }
    Ok(GreedyStepOutput {
        token_id: best_idx as u32,
        logits_min,
        logits_max,
        elapsed_us,
    })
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
        let tiled64 = use_tiled64_output();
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

#[cfg(test)]
mod dma_fault_tests {
    use super::*;
    use crate::tests::{DmaFault, write_test_mxq};

    fn assert_inference_dma_fault(raw: bool, pooled: bool, completed: usize) {
        let path = std::env::temp_dir().join(format!(
            "aries-inference-dma-{}-{}.mxq",
            std::process::id(),
            std::thread::current().name().unwrap()
        ));
        write_test_mxq(&path, 512);
        for fault in DmaFault::CASES {
            let mock = Arc::new(MockDevice::with_strict_dma());
            let rt = AriesRuntime::from_device(mock.clone());
            let mut model = rt.load_mxq(&path, Some(CoreMode::Single)).unwrap();
            if pooled {
                let model = Arc::get_mut(&mut model).unwrap();
                model.in_pools.clear();
                model.out_pools.clear();
            }
            let before = mock.stats();
            let infer = || match raw {
                true => model.infer_raw(&[0; 192]).map(|_| ()),
                false => model
                    .infer_f32_into(&[0.0; 192], &mut [0.0; 10])
                    .map(|_| ()),
            };
            fault.arm(&mock, completed);
            fault.expect_failure(infer);
            let after = mock.stats();
            assert_eq!(after.dma_inflight, usize::from(fault.uncertain()));
            assert_eq!(after.dma_writes - before.dma_writes, completed as u64);
            assert_eq!(after.dma_reads, before.dma_reads);
            assert_eq!(after.infer_count - before.infer_count, completed as u64);
            if fault.uncertain() {
                let retry = infer().unwrap_err();
                assert!(retry.to_string().contains("poisoned"), "{retry}");
                assert_eq!(mock.stats().dma_pin_attempts, after.dma_pin_attempts);
                assert_eq!(
                    after.dma_host_releases - before.dma_host_releases,
                    if raw || pooled { completed as u64 } else { 0 }
                );
            }
            assert_eq!(rt.try_quiesce_quarantine(1).is_err(), fault.uncertain());
            drop(model);
            let stats = mock.stats();
            assert_eq!(
                mock.ddr_free_attempts(),
                if fault.uncertain() {
                    0
                } else {
                    stats.ddr_alloc_count
                }
            );
            assert_eq!(stats.ddr_free_count, mock.ddr_free_attempts());
            if !fault.uncertain() {
                assert_eq!(stats.dma_pin_count, stats.dma_unpin_count);
            }
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn dma_fault_pinned_input() {
        assert_inference_dma_fault(false, false, 0);
    }

    #[test]
    fn dma_fault_pinned_output() {
        assert_inference_dma_fault(false, false, 1);
    }

    #[test]
    fn dma_fault_pooled_input() {
        assert_inference_dma_fault(false, true, 0);
    }

    #[test]
    fn dma_fault_pooled_output() {
        assert_inference_dma_fault(false, true, 1);
    }

    #[test]
    fn dma_fault_raw_input() {
        assert_inference_dma_fault(true, false, 0);
    }

    #[test]
    fn dma_fault_raw_output() {
        assert_inference_dma_fault(true, false, 1);
    }
}
