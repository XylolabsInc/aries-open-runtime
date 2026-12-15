// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Core ARIES inference runtime engine (sync + async multi-cluster execution).

use crate::error::{Result, RuntimeError};
use crate::memory::{DmaBufferPool, LoadedMemoryStats, MxqMemoryPlan, PinnedHostBuffer};
use crate::scheduler::CoreScheduler;
use aries_ioctl::{
    ARIES_OPEN_OP_WAIT_DONE, AriesDevice, CqBatchOp, DmaDirection, DriverInfo, FastInfo,
    HardwareTelemetry, LinuxDevice, MockDevice,
};
use aries_mxq::{
    CoreMode, ModeVariantTable, MxqFile, MxqSummary, ScatterGatherMap, TensorDesc,
    select_variant_from_tables,
};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::Instant;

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
        let dma_pool = Arc::new(DmaBufferPool::new(16));
        Self {
            device,
            scheduler,
            dma_pool,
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
        let inputs = bundle.inputs.clone();
        let outputs = bundle.outputs.clone();
        let variant_tables = bundle.variant_tables.clone();
        let in_inv_scales: Vec<f32> = inputs
            .first()
            .map(|d| d.scales.iter().map(|&s| 1.0 / s).collect())
            .unwrap_or_default();
        let summary = archive.summary();
        let memory_plan = MxqMemoryPlan::load(self.device.clone(), &archive, mode)?;
        let pinned_in = inputs
            .first()
            .filter(|d| !d.has_dynamic_axis())
            .and_then(|d| {
                let len = input_dma_len(d);
                PinnedHostBuffer::new(self.device.clone(), len, DmaDirection::ToDevice).ok()
            })
            .map(Mutex::new);
        let pinned_outs: Vec<Option<Mutex<PinnedHostBuffer>>> = outputs
            .iter()
            .map(|d| {
                if d.has_dynamic_axis() {
                    return None;
                }
                let len = output_dma_len(d);
                PinnedHostBuffer::new(self.device.clone(), len, DmaDirection::FromDevice)
                    .ok()
                    .map(Mutex::new)
            })
            .collect();

        Ok(Arc::new(LoadedModel {
            file,
            mode,
            summary,
            inputs,
            outputs,
            in_inv_scales,
            variant_tables,
            memory_plan,
            pinned_in,
            pinned_outs,
            device: self.device.clone(),
            scheduler: self.scheduler.clone(),
            dma_pool: self.dma_pool.clone(),
        }))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferenceResult {
    pub outputs: Vec<Vec<f32>>,
    pub elapsed_us: u64,
    pub mode: CoreMode,
    pub variant: Option<String>,
}

/// Loaded `.mxq` model resident in on-card NPU DDR, ready for sync or async inference.
pub struct LoadedModel {
    file: MxqFile,
    mode: CoreMode,
    summary: MxqSummary,
    inputs: Vec<TensorDesc>,
    outputs: Vec<TensorDesc>,
    in_inv_scales: Vec<f32>,
    variant_tables: Vec<ModeVariantTable>,
    memory_plan: MxqMemoryPlan,
    pinned_in: Option<Mutex<PinnedHostBuffer>>,
    pinned_outs: Vec<Option<Mutex<PinnedHostBuffer>>>,
    device: Arc<dyn AriesDevice>,
    scheduler: Arc<CoreScheduler>,
    dma_pool: Arc<DmaBufferPool>,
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

    pub fn mxq_file(&self) -> &MxqFile {
        &self.file
    }

    pub fn translate_addr(&self, compiled_addr: u64) -> u64 {
        self.memory_plan.translate_addr(compiled_addr)
    }

    pub fn select_variant(&self, seq_len: u64, cache_len: u64) -> Option<(u32, String)> {
        select_variant_from_tables(&self.variant_tables, self.mode, seq_len, cache_len)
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

        let lease = self
            .scheduler
            .acquire_for_cores(self.mode, &self.memory_plan.dispatch_cores)?;
        let core_seq = lease.primary_core();
        let in_addr = self.translate_addr(
            in_desc
                .addr_for_mode_and_core(self.mode, core_seq)
                .unwrap_or(aries_mxq::ARIES_DRAM_BASE),
        );
        if let Some(vid) = variant_id {
            self.memory_plan.activate_variant(self.device.as_ref(), vid)?;
        }

        // Quantize input FP32 -> INT8 and upload via pre-pinned DMA buffer when available
        if let Some(ref pinned_lock) = self.pinned_in {
            let mut pbuf = pinned_lock.lock().expect("pinned_in lock");
            let dma_len = input_dma_len(in_desc);
            if !in_desc.has_dynamic_axis()
                && let Some(sg) = &in_desc.sg_map
            {
                // Pre-pinned buffer is zero-initialized once; scatter-quantize active slices in place.
                quantize_f32_to_i8_sg_inv(
                    input,
                    &self.in_inv_scales,
                    in_desc.zero_point,
                    sg,
                    &mut pbuf.as_mut_slice()[..dma_len],
                );
                pbuf.write_to_npu(in_addr, dma_len)?;
            } else {
                let len = input.len();
                quantize_f32_to_i8_inv(
                    input,
                    &self.in_inv_scales,
                    in_desc.zero_point,
                    &mut pbuf.as_mut_slice()[..len],
                );
                pbuf.write_to_npu(in_addr, len)?;
            }
        } else if !in_desc.has_dynamic_axis()
            && let Some(sg) = &in_desc.sg_map
        {
            let dma_len = input_dma_len(in_desc);
            let mut packed = self.dma_pool.acquire(dma_len);
            packed.fill(0);
            quantize_f32_to_i8_sg_inv(
                input,
                &self.in_inv_scales,
                in_desc.zero_point,
                sg,
                &mut packed,
            );
            if packed.len() <= 65_536 {
                self.device.dma_write_fast(in_addr, &packed, 20_000)?;
            } else {
                self.device.dma_write(in_addr, &packed)?;
            }
            self.dma_pool.release(packed);
        } else {
            let mut q_buf = self.dma_pool.acquire(input.len());
            quantize_f32_to_i8_inv(input, &self.in_inv_scales, in_desc.zero_point, &mut q_buf);
            if q_buf.len() <= 65_536 {
                self.device.dma_write_fast(in_addr, &q_buf, 20_000)?;
            } else {
                self.device.dma_write(in_addr, &q_buf)?;
            }
            self.dma_pool.release(q_buf);
        }

        for &(reg_addr, reg_val) in reg_writes {
            self.device.reg_write32(reg_addr, reg_val)?;
        }

        let dispatch = lease.dispatch_selection();
        let op = CqBatchOp {
            core_mask: dispatch.to_bitmask(),
            cq_value: 0,
            flags: ARIES_OPEN_OP_WAIT_DONE,
            timeout_ms: 10_000,
        };
        self.device.submit_batch(&[op])?;

        let mut decoded_outputs = Vec::with_capacity(self.outputs.len());
        for (out_idx, out_desc) in self.outputs.iter().enumerate() {
            let out_addr = self.translate_addr(
                out_desc
                    .addr_for_mode_and_core(self.mode, core_seq)
                    .unwrap_or(aries_mxq::ARIES_DRAM_BASE),
            );
            let pinned_slot = self.pinned_outs.get(out_idx).and_then(Option::as_ref);
            let f32_out = if !out_desc.has_dynamic_axis()
                && let Some(sg) = &out_desc.sg_map
            {
                let dma_len = output_dma_len(out_desc);
                let logical_len = out_desc.logical_elements();
                if let Some(plock) = pinned_slot {
                    let mut pbuf = plock.lock().expect("pinned_out lock");
                    pbuf.read_from_npu(out_addr, dma_len)?;
                    dequantize_i8_to_f32_sg(
                        &pbuf.as_slice()[..dma_len],
                        sg,
                        logical_len,
                        &out_desc.scales,
                        out_desc.zero_point,
                    )
                } else {
                    let mut raw_buf = self.dma_pool.acquire(dma_len);
                    if raw_buf.len() <= 65_536 {
                        self.device.dma_read_fast(out_addr, &mut raw_buf, 20_000)?;
                    } else {
                        self.device.dma_read(out_addr, &mut raw_buf)?;
                    }
                    let out_f32 = dequantize_i8_to_f32_sg(
                        &raw_buf,
                        sg,
                        logical_len,
                        &out_desc.scales,
                        out_desc.zero_point,
                    );
                    self.dma_pool.release(raw_buf);
                    out_f32
                }
            } else {
                let out_elems = out_desc.logical_elements();
                if let Some(plock) = pinned_slot {
                    let mut pbuf = plock.lock().expect("pinned_out lock");
                    pbuf.read_from_npu(out_addr, out_elems)?;
                    dequantize_i8_to_f32(
                        &pbuf.as_slice()[..out_elems],
                        &out_desc.scales,
                        out_desc.zero_point,
                    )
                } else {
                    let mut out_buf = self.dma_pool.acquire(out_elems);
                    if out_buf.len() <= 65_536 {
                        self.device.dma_read_fast(out_addr, &mut out_buf, 20_000)?;
                    } else {
                        self.device.dma_read(out_addr, &mut out_buf)?;
                    }
                    let out_f32 =
                        dequantize_i8_to_f32(&out_buf, &out_desc.scales, out_desc.zero_point);
                    self.dma_pool.release(out_buf);
                    out_f32
                }
            };
            decoded_outputs.push(f32_out);
        }

        drop(lease);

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
            .acquire_for_cores(self.mode, &self.memory_plan.dispatch_cores)?;
        let core_seq = lease.primary_core();
        let in_addr = self.translate_addr(
            in_desc
                .addr_for_mode_and_core(self.mode, core_seq)
                .unwrap_or(aries_mxq::ARIES_DRAM_BASE),
        );
        let out_addr = self.translate_addr(
            out_desc
                .addr_for_mode_and_core(self.mode, core_seq)
                .unwrap_or(aries_mxq::ARIES_DRAM_BASE),
        );
        if input_bytes.len() <= 65_536 {
            self.device.dma_write_fast(in_addr, input_bytes, 20_000)?;
        } else {
            self.device.dma_write(in_addr, input_bytes)?;
        }
        let dispatch = lease.dispatch_selection();
        self.device.post_infer(dispatch)?;
        self.device.wait_done(dispatch, 10_000)?;

        let mut out = vec![0u8; out_desc.num_elements()];
        if out.len() <= 65_536 {
            self.device.dma_read_fast(out_addr, &mut out, 20_000)?;
        } else {
            self.device.dma_read(out_addr, &mut out)?;
        }
        Ok(out)
    }
}

/// Lightweight multi-worker asynchronous inference executor (no async runtime bloat).
pub struct AsyncInferencePool {
    tx: Option<mpsc::Sender<AsyncJob>>,
    workers: Vec<thread::JoinHandle<()>>,
}

struct AsyncJob {
    model: Arc<LoadedModel>,
    input: Vec<f32>,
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
        let count = num_workers.clamp(1, 8);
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
        d.padded_elements().max(sg.max_dst_end())
    } else {
        d.logical_elements()
    }
}

fn output_dma_len(d: &TensorDesc) -> usize {
    if !d.has_dynamic_axis()
        && let Some(sg) = &d.sg_map
    {
        d.padded_elements().max(sg.max_src_end())
    } else {
        d.logical_elements()
    }
}

fn quantize_f32_to_i8_inv(input: &[f32], inv_scales: &[f32], zero_point: i32, dst: &mut [u8]) {
    let n_scales = inv_scales.len();
    let zp = zero_point as f32;
    if n_scales <= 1 {
        let inv = if n_scales == 1 { inv_scales[0] } else { 1.0 };
        for (o, &v) in dst.iter_mut().zip(input.iter()) {
            let q = (v * inv).round_ties_even() + zp;
            *o = q.clamp(-128.0, 127.0) as i8 as u8;
        }
    } else {
        for (in_chunk, out_chunk) in input
            .chunks(n_scales)
            .zip(dst.chunks_mut(n_scales))
        {
            for ((o, &v), &inv) in out_chunk
                .iter_mut()
                .zip(in_chunk.iter())
                .zip(inv_scales.iter())
            {
                let q = (v * inv).round_ties_even() + zp;
                *o = q.clamp(-128.0, 127.0) as i8 as u8;
            }
        }
    }
}

fn quantize_f32_to_i8_sg_inv(
    input: &[f32],
    inv_scales: &[f32],
    zero_point: i32,
    sg: &ScatterGatherMap,
    dst: &mut [u8],
) {
    let n_scales = inv_scales.len();
    let zp = zero_point as f32;
    if n_scales <= 1 {
        let inv = if n_scales == 1 { inv_scales[0] } else { 1.0 };
        for ((&so, &len), &doff) in sg
            .src_offsets
            .iter()
            .zip(sg.lengths.iter())
            .zip(sg.dst_offsets.iter())
        {
            let (s, d, l) = (so as usize, doff as usize, len as usize);
            if s.saturating_add(l) <= input.len() && d.saturating_add(l) <= dst.len() {
                for (o, &v) in dst[d..d + l].iter_mut().zip(input[s..s + l].iter()) {
                    let q = (v * inv).round_ties_even() + zp;
                    *o = q.clamp(-128.0, 127.0) as i8 as u8;
                }
            }
        }
    } else {
        for ((&so, &len), &doff) in sg
            .src_offsets
            .iter()
            .zip(sg.lengths.iter())
            .zip(sg.dst_offsets.iter())
        {
            let (s, d, l) = (so as usize, doff as usize, len as usize);
            if s.saturating_add(l) <= input.len() && d.saturating_add(l) <= dst.len() {
                if s.is_multiple_of(n_scales) {
                    for (in_ch, out_ch) in input[s..s + l]
                        .chunks(n_scales)
                        .zip(dst[d..d + l].chunks_mut(n_scales))
                    {
                        for ((o, &v), &inv) in out_ch
                            .iter_mut()
                            .zip(in_ch.iter())
                            .zip(inv_scales.iter())
                        {
                            let q = (v * inv).round_ties_even() + zp;
                            *o = q.clamp(-128.0, 127.0) as i8 as u8;
                        }
                    }
                } else {
                    let mut sc_i = s % n_scales;
                    for (o, &v) in dst[d..d + l].iter_mut().zip(input[s..s + l].iter()) {
                        let q = (v * inv_scales[sc_i]).round_ties_even() + zp;
                        *o = q.clamp(-128.0, 127.0) as i8 as u8;
                        sc_i += 1;
                        if sc_i == n_scales {
                            sc_i = 0;
                        }
                    }
                }
            }
        }
    }
}

pub fn quantize_f32_to_i8(input: &[f32], scales: &[f32], zero_point: i32, dst: &mut [u8]) {
    let inv_scales: Vec<f32> = scales.iter().map(|&s| 1.0 / s).collect();
    quantize_f32_to_i8_inv(input, &inv_scales, zero_point, dst);
}

fn dequantize_i8_to_f32_sg(
    raw: &[u8],
    sg: &ScatterGatherMap,
    logical_len: usize,
    scales: &[f32],
    zero_point: i32,
) -> Vec<f32> {
    let n_scales = scales.len();
    let mut out = vec![0.0f32; logical_len];
    if n_scales <= 1 {
        let scale = if n_scales == 1 { scales[0] } else { 1.0 };
        for ((&so, &len), &doff) in sg
            .src_offsets
            .iter()
            .zip(sg.lengths.iter())
            .zip(sg.dst_offsets.iter())
        {
            let (s, d, l) = (so as usize, doff as usize, len as usize);
            if s.saturating_add(l) <= raw.len() && d.saturating_add(l) <= logical_len {
                for (o, &b) in out[d..d + l].iter_mut().zip(raw[s..s + l].iter()) {
                    *o = (i32::from(b as i8) - zero_point) as f32 * scale;
                }
            }
        }
    } else {
        for ((&so, &len), &doff) in sg
            .src_offsets
            .iter()
            .zip(sg.lengths.iter())
            .zip(sg.dst_offsets.iter())
        {
            let (s, d, l) = (so as usize, doff as usize, len as usize);
            if s.saturating_add(l) <= raw.len() && d.saturating_add(l) <= logical_len {
                if d.is_multiple_of(n_scales) {
                    for (in_ch, out_ch) in raw[s..s + l]
                        .chunks(n_scales)
                        .zip(out[d..d + l].chunks_mut(n_scales))
                    {
                        for ((o, &b), &scale) in out_ch
                            .iter_mut()
                            .zip(in_ch.iter())
                            .zip(scales.iter())
                        {
                            *o = (i32::from(b as i8) - zero_point) as f32 * scale;
                        }
                    }
                } else {
                    let mut sc_i = d % n_scales;
                    for (o, &b) in out[d..d + l].iter_mut().zip(raw[s..s + l].iter()) {
                        *o = (i32::from(b as i8) - zero_point) as f32 * scales[sc_i];
                        sc_i += 1;
                        if sc_i == n_scales {
                            sc_i = 0;
                        }
                    }
                }
            }
        }
    }
    out
}

pub fn dequantize_i8_to_f32(raw: &[u8], scales: &[f32], zero_point: i32) -> Vec<f32> {
    let n_scales = scales.len();
    let mut out = vec![0.0f32; raw.len()];
    if n_scales <= 1 {
        let scale = if n_scales == 1 { scales[0] } else { 1.0 };
        for (o, &b) in out.iter_mut().zip(raw.iter()) {
            *o = (i32::from(b as i8) - zero_point) as f32 * scale;
        }
    } else {
        for (in_chunk, out_chunk) in raw.chunks(n_scales).zip(out.chunks_mut(n_scales)) {
            for ((o, &b), &scale) in out_chunk
                .iter_mut()
                .zip(in_chunk.iter())
                .zip(scales.iter())
            {
                *o = (i32::from(b as i8) - zero_point) as f32 * scale;
            }
        }
    }
    out
}
