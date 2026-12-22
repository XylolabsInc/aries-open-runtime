// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Zero-copy `SharedIoArena` and double-buffered async submission pipeline (`DoubleBufferedPipeline`)
//! across `Single`, `Multi`, `Global4`, and `Global8` core modes.

use crate::engine::{LoadedModel, PendingInfer};
use crate::error::{Result, RuntimeError};
use crate::memory::{DdrAllocation, DdrKeepSwitch, PinnedHostBuffer};
use crate::quant::{
    argmax_i8_min_max, dequantize_i8_to_f32_into, quantize_f32_to_i8, quantize_f32_to_i8_dynamic,
};
use aries_ioctl::{AriesDevice, DmaDirection};
use aries_mxq::CoreMode;
use std::sync::{Arc, mpsc};
use std::thread::{self, JoinHandle};

/// Zero-copy double-buffered pinned host + NPU DDR I/O arena eliminating per-step IOMMU pin/unpin
/// churn, `PinnedBufferPool` mutex locks, and heap allocations across repeated subgraph calls.
///
/// Calls that take their own device address (`dst_ddr`, `src_ddr`) don't protect that memory: its
/// owner must keep it after an unconfirmed transfer or a panic.
pub struct SharedIoArena {
    device: Arc<dyn AriesDevice>,
    keep: DdrKeepSwitch,
    in_ddr: [DdrAllocation; 2],
    out_ddr: [DdrAllocation; 2],
    in_pin: [PinnedHostBuffer; 2],
    out_pin: [PinnedHostBuffer; 2],
    imem_pin: PinnedHostBuffer,
    use_bar4_wc_imem: bool,
    max_in_bytes: usize,
    max_out_bytes: usize,
}

impl SharedIoArena {
    /// Allocate two page-aligned ping-pong I/O slot pairs in host pinned RAM and NPU DDR.
    pub fn new(
        device: Arc<dyn AriesDevice>,
        max_in_bytes: usize,
        max_out_bytes: usize,
        use_bar4_wc_imem: bool,
    ) -> Result<Self> {
        let in_cap = max_in_bytes.max(4096);
        let out_cap = max_out_bytes.max(4096);
        let keep = DdrKeepSwitch::new();
        let alloc = |cap| -> Result<_> {
            let mut ddr = DdrAllocation::alloc(device.clone(), cap as u64, 16, None)?;
            ddr.attach_keep_switch(keep.clone());
            Ok(ddr)
        };
        let pin = |cap, dir| -> Result<_> {
            Ok(PinnedHostBuffer::new(device.clone(), cap, dir)?.with_keep_switch(keep.clone()))
        };
        let in_ddr = [alloc(in_cap)?, alloc(in_cap)?];
        let out_ddr = [alloc(out_cap)?, alloc(out_cap)?];
        let in_pin = [
            pin(in_cap, DmaDirection::ToDevice)?,
            pin(in_cap, DmaDirection::ToDevice)?,
        ];
        let out_pin = [
            pin(out_cap, DmaDirection::FromDevice)?,
            pin(out_cap, DmaDirection::FromDevice)?,
        ];
        let imem_pin = pin(4096, DmaDirection::ToDevice)?;
        Ok(Self {
            device,
            keep,
            in_ddr,
            out_ddr,
            in_pin,
            out_pin,
            imem_pin,
            use_bar4_wc_imem,
            max_in_bytes: in_cap,
            max_out_bytes: out_cap,
        })
    }

    pub fn in_ddr_addr(&self, slot: usize) -> u64 {
        self.in_ddr[slot & 1].phy_addr()
    }

    pub fn out_ddr_addr(&self, slot: usize) -> u64 {
        self.out_ddr[slot & 1].phy_addr()
    }

    pub fn max_in_bytes(&self) -> usize {
        self.max_in_bytes
    }

    pub fn max_out_bytes(&self) -> usize {
        self.max_out_bytes
    }

    pub fn is_pinned(&self) -> bool {
        self.in_pin[0].is_pinned() && self.out_pin[0].is_pinned()
    }

    fn ensure_usable(&self) -> Result<()> {
        if self.keep.dma_uncertain() {
            return Err(RuntimeError::InvalidConfig(
                "SharedIoArena poisoned by a failed DMA transfer".into(),
            ));
        }
        Ok(())
    }

    /// SIMD-quantize `input` directly into pinned slot `slot & 1` and DMA-upload to `dst_ddr`
    /// (defaults to this slot's own DDR buffer when `dst_ddr` is `None`).
    pub fn quantize_and_upload(
        &mut self,
        slot: usize,
        input: &[f32],
        scales: &[f32],
        zero_point: i32,
        dst_ddr: Option<u64>,
    ) -> Result<()> {
        self.ensure_usable()?;
        let s = slot & 1;
        let len = input.len();
        if len > self.max_in_bytes {
            return Err(RuntimeError::InvalidConfig(format!(
                "SharedIoArena input {len} exceeds capacity {}",
                self.max_in_bytes
            )));
        }
        quantize_f32_to_i8(
            input,
            scales,
            zero_point,
            &mut self.in_pin[s].as_mut_slice()[..len],
        );
        let target = dst_ddr.unwrap_or_else(|| self.in_ddr[s].phy_addr());
        self.in_pin[s].write_to_npu(target, len)
    }

    /// Dynamic symmetric INT8 quantize + DMA upload directly from pinned slot `slot & 1`.
    /// Returns the effective scale factor applied.
    pub fn quantize_dynamic_and_upload(
        &mut self,
        slot: usize,
        input: &[f32],
        in_scale: f32,
        dst_ddr: Option<u64>,
    ) -> Result<f32> {
        self.ensure_usable()?;
        let s = slot & 1;
        let len = input.len();
        if len > self.max_in_bytes {
            return Err(RuntimeError::InvalidConfig(format!(
                "SharedIoArena input {len} exceeds capacity {}",
                self.max_in_bytes
            )));
        }
        let eff =
            quantize_f32_to_i8_dynamic(input, in_scale, &mut self.in_pin[s].as_mut_slice()[..len]);
        let target = dst_ddr.unwrap_or_else(|| self.in_ddr[s].phy_addr());
        self.in_pin[s].write_to_npu(target, len)?;
        Ok(eff)
    }

    /// DMA-read `len` INT8 bytes from `src_ddr` (defaulting to this slot's DDR buffer) into pinned
    /// slot `slot & 1` and SIMD-dequantize directly into `out`.
    pub fn download_and_dequantize(
        &mut self,
        slot: usize,
        src_ddr: Option<u64>,
        scales: &[f32],
        zero_point: i32,
        out: &mut [f32],
    ) -> Result<()> {
        self.ensure_usable()?;
        let s = slot & 1;
        let len = out.len();
        if len > self.max_out_bytes {
            return Err(RuntimeError::InvalidConfig(format!(
                "SharedIoArena output {len} exceeds capacity {}",
                self.max_out_bytes
            )));
        }
        let src = src_ddr.unwrap_or_else(|| self.out_ddr[s].phy_addr());
        self.out_pin[s].read_from_npu(src, len)?;
        dequantize_i8_to_f32_into(&self.out_pin[s].as_slice()[..len], scales, zero_point, out);
        Ok(())
    }

    /// Zero-dequant greedy argmax directly on the pinned output slot (`argmax_i8_min_max`).
    pub fn download_and_argmax_i8(
        &mut self,
        slot: usize,
        src_ddr: Option<u64>,
        len: usize,
    ) -> Result<(usize, i8, i8)> {
        self.ensure_usable()?;
        let s = slot & 1;
        if len > self.max_out_bytes {
            return Err(RuntimeError::InvalidConfig(format!(
                "SharedIoArena output {len} exceeds capacity {}",
                self.max_out_bytes
            )));
        }
        let src = src_ddr.unwrap_or_else(|| self.out_ddr[s].phy_addr());
        self.out_pin[s].read_from_npu(src, len)?;
        argmax_i8_min_max(&self.out_pin[s].as_slice()[..len])
            .ok_or_else(|| RuntimeError::InvalidConfig("empty output slice for argmax".into()))
    }

    /// Upload an IMEM bootstrap blob via 64-bit BAR4 WC burst writes when available, falling back
    /// transparently to the pre-pinned IMEM DMA buffer.
    pub fn upload_imem(&mut self, imem_addr: u64, bytes: &[u8]) -> Result<()> {
        self.ensure_usable()?;
        if self.use_bar4_wc_imem && self.device.bar4_write_cached(imem_addr, bytes)? {
            return Ok(());
        }
        if bytes.len() > self.imem_pin.len() {
            return Err(RuntimeError::InvalidConfig(format!(
                "IMEM blob {} exceeds 4 KiB SharedIoArena staging buffer",
                bytes.len()
            )));
        }
        self.imem_pin.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
        self.imem_pin.write_to_npu(imem_addr, bytes.len())
    }
}

/// Completion handle returned by `DoubleBufferedPipeline::submit`.
pub struct PipelineTicket {
    rx: mpsc::Receiver<Result<Vec<f32>>>,
}

impl PipelineTicket {
    pub fn wait(self) -> Result<Vec<f32>> {
        self.rx
            .recv()
            .map_err(|_| RuntimeError::InvalidConfig("pipeline worker terminated".into()))?
    }
}

struct PipeJob {
    input: Vec<f32>,
    resp: mpsc::Sender<Result<Vec<f32>>>,
}

/// Overlapped double-buffered async submission pipeline across all four ARIES core modes
/// (`Single`, `Multi`, `Global4`, `Global8`).
///
/// - When the loaded model has ping-pong DDR arenas (`model.supports_pipelined()`), the pipeline
///   keeps two frames in flight simultaneously using `LoadedModel::submit_f32_pipelined` so
///   host quantization + H2D DMA of frame `k+1` overlaps with NPU compute of frame `k` and
///   D2H DMA + dequantization of frame `k-1`.
/// - When the loaded model uses a single DDR arena (e.g. non-relocatable MXQ or multi-output),
///   the pipeline uses bounded depth-2 worker submission overlapping caller preparation with NPU
///   execution.
pub struct DoubleBufferedPipeline {
    mode: CoreMode,
    uses_ping_pong: bool,
    tx: Option<mpsc::SyncSender<PipeJob>>,
    worker: Option<JoinHandle<()>>,
}

impl DoubleBufferedPipeline {
    /// Spawn a double-buffered async submission pipeline for `model`.
    pub fn new(model: Arc<LoadedModel>) -> Self {
        let mode = model.mode();
        let uses_ping_pong = model.supports_pipelined();
        let out_len = model
            .output_descs()
            .first()
            .map(|d| d.logical_elements())
            .unwrap_or(0);
        // Bounded depth-2 channel provides natural backpressure while keeping 2 slots filled.
        let (tx, rx) = mpsc::sync_channel::<PipeJob>(2);

        let worker = thread::Builder::new()
            .name(format!("aries-dblpipe-{mode}"))
            .spawn(move || {
                if uses_ping_pong {
                    let mut in_flight: Option<(PendingInfer, mpsc::Sender<Result<Vec<f32>>>)> =
                        None;
                    for job in rx {
                        let submitted = model.submit_f32_pipelined(&job.input);
                        if let Some((prev_pending, prev_resp)) = in_flight.take() {
                            let mut out = vec![0.0f32; out_len];
                            let res = prev_pending.wait_into(&mut out).map(|_| out);
                            let _ = prev_resp.send(res);
                        }
                        match submitted {
                            Ok(pending) => {
                                in_flight = Some((pending, job.resp));
                            }
                            Err(e) => {
                                let _ = job.resp.send(Err(e));
                            }
                        }
                    }
                    if let Some((prev_pending, prev_resp)) = in_flight.take() {
                        let mut out = vec![0.0f32; out_len];
                        let res = prev_pending.wait_into(&mut out).map(|_| out);
                        let _ = prev_resp.send(res);
                    }
                } else {
                    for job in rx {
                        let mut out = vec![0.0f32; out_len];
                        let res = if out_len > 0 && model.output_descs().len() == 1 {
                            model.infer_f32_into(&job.input, &mut out).map(|_| out)
                        } else {
                            model
                                .infer_f32(&job.input, None, None)
                                .map(|r| r.outputs.into_iter().next().unwrap_or_default())
                        };
                        let _ = job.resp.send(res);
                    }
                }
            })
            .expect("spawn DoubleBufferedPipeline worker");

        Self {
            mode,
            uses_ping_pong,
            tx: Some(tx),
            worker: Some(worker),
        }
    }

    pub fn mode(&self) -> CoreMode {
        self.mode
    }

    pub fn uses_ping_pong(&self) -> bool {
        self.uses_ping_pong
    }

    /// Submit one input tensor asynchronously, returning a `PipelineTicket` without blocking
    /// until the bounded double-buffer queue is full.
    pub fn submit(&self, input: Vec<f32>) -> Result<PipelineTicket> {
        let tx = self
            .tx
            .as_ref()
            .ok_or_else(|| RuntimeError::InvalidConfig("pipeline shut down".into()))?;
        let (resp_tx, resp_rx) = mpsc::channel();
        tx.send(PipeJob {
            input,
            resp: resp_tx,
        })
        .map_err(|_| RuntimeError::InvalidConfig("pipeline worker channel closed".into()))?;
        Ok(PipelineTicket { rx: resp_rx })
    }

    /// Execute a batch of inputs with depth-2 overlap, preserving exact submission order.
    pub fn run_batch(&self, inputs: &[&[f32]]) -> Result<Vec<Vec<f32>>> {
        let mut results = Vec::with_capacity(inputs.len());
        let mut prev: Option<PipelineTicket> = None;
        for &inp in inputs {
            let cur = self.submit(inp.to_vec())?;
            if let Some(p) = prev.replace(cur) {
                results.push(p.wait()?);
            }
        }
        if let Some(p) = prev {
            results.push(p.wait()?);
        }
        Ok(results)
    }
}

impl Drop for DoubleBufferedPipeline {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::AriesRuntime;
    use aries_ioctl::{ARIES_DRAM_BASE_ADDR, IoctlError, MockDevice};
    use aries_mxq::{MXQ_MAGIC, MXQ_SENTINEL, mxq_byte_sum};

    fn write_all_modes_mxq(path: &std::path::Path) {
        let mut out = Vec::new();
        out.extend_from_slice(&MXQ_MAGIC);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&7u16.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.push(4);
        out.push(1);
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0x55AA_1234u32.to_le_bytes());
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
        out.extend_from_slice(&4u32.to_le_bytes());
        for (core, mask) in [(1i16, 0x20u32), (-2, 0x01), (-2, 0x03), (-2, 0x04)] {
            out.extend_from_slice(&core.to_le_bytes());
            out.extend_from_slice(&1u16.to_le_bytes());
            out.extend_from_slice(&mask.to_le_bytes());
            out.extend_from_slice(&MXQ_SENTINEL);
        }
        out.extend_from_slice(&MXQ_SENTINEL);

        // @IPT 1x1x16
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
        for d in [1u32, 1, 16, 1, 1, 16, 1, 1, 16] {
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

        // @OPT 1x1x16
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
        for d in [1u32, 1, 16, 1, 1, 16, 1, 1, 16] {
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
        out.extend_from_slice(b"@BIN");
        out.extend_from_slice(&0u32.to_le_bytes());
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

        let csum = mxq_byte_sum(&out[..0x14]).wrapping_add(mxq_byte_sum(&out[0x18..]));
        out[0x14..0x18].copy_from_slice(&csum.to_le_bytes());
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn failed_stop_keeps_both_io_slots_and_blocks_reuse() {
        let mock = Arc::new(MockDevice::with_strict_dma());
        let mut arena = SharedIoArena::new(mock.clone(), 4096, 4096, false).unwrap();
        mock.fail_next_dma_stop();
        assert!(arena.download_and_argmax_i8(0, None, 128).is_err());
        let err = arena
            .quantize_dynamic_and_upload(1, &[0.0], 1.0, None)
            .unwrap_err();
        assert!(err.to_string().contains("poisoned"));
        drop(arena);
        assert_eq!(mock.active_ddr_allocations(), 4);
        assert_eq!(mock.stats().dma_host_releases, 0);
        assert_eq!(mock.stats().dma_free_errors, 0);
        assert_eq!(Arc::strong_count(&mock), 1);
    }

    #[test]
    fn shared_io_arena_double_buffer_roundtrip_and_argmax() {
        let mock = Arc::new(MockDevice::new());
        let mut arena = SharedIoArena::new(mock.clone(), 4096, 4096, true).unwrap();
        assert!(arena.is_pinned());
        assert_ne!(arena.in_ddr_addr(0), arena.in_ddr_addr(1));
        assert_ne!(arena.out_ddr_addr(0), arena.out_ddr_addr(1));

        let x = vec![0.25f32, -0.5, 1.0, 2.0, -1.5, 0.0, 3.0, -0.25];
        let eff = arena
            .quantize_dynamic_and_upload(0, &x, 0.01, Some(arena.out_ddr_addr(0)))
            .unwrap();
        let mut roundtrip = vec![0.0f32; x.len()];
        arena
            .download_and_dequantize(0, None, &[eff], 0, &mut roundtrip)
            .unwrap();
        for (a, b) in x.iter().zip(&roundtrip) {
            assert!((a - b).abs() <= eff);
        }
        let (idx, min_v, max_v) = arena.download_and_argmax_i8(0, None, x.len()).unwrap();
        assert_eq!(idx, 6);
        assert_eq!(max_v, 127);
        assert!(min_v < 0);

        let imem_blob = vec![0x5Au8; 128];
        arena.upload_imem(0x1_0880_0000, &imem_blob).unwrap();
        drop(arena);
        assert_eq!(mock.active_ddr_allocations(), 0);
    }

    #[test]
    fn arena_can_retry_staging_after_validation_and_memlock_failures() {
        let mock = Arc::new(MockDevice::with_strict_dma());
        // Force the arena to use the staging fallback for all five buffers.
        mock.set_dma_limits(65_536, 65_536, Some(0), 0).unwrap();
        let mut arena = SharedIoArena::new(mock.clone(), 4096, 4096, false).unwrap();
        assert!(!arena.is_pinned());
        assert!(matches!(
            arena.download_and_argmax_i8(0, Some(u64::MAX), 2),
            Err(RuntimeError::InvalidConfig(_))
        ));
        assert!(matches!(
            arena.download_and_argmax_i8(0, None, 2),
            Err(RuntimeError::Ioctl(IoctlError::DmaResource { .. }))
        ));
        mock.set_dma_limits(65_536, 65_536, None, 0).unwrap();
        arena.download_and_argmax_i8(0, None, 2).unwrap();
        assert_eq!(mock.stats().dma_reads, 1);
        let released = mock.stats().dma_host_releases;
        drop(arena);
        assert_eq!(mock.stats().dma_host_releases, released + 5);
        assert_eq!(mock.active_ddr_allocations(), 0);
    }

    #[test]
    fn staging_enomem_allows_immediate_model_retry() {
        let tmp = std::env::temp_dir().join(format!("aries_staging_{}.mxq", std::process::id()));
        write_all_modes_mxq(&tmp);
        let mock = Arc::new(MockDevice::new());
        let rt = AriesRuntime::from_device(mock.clone());
        let model = rt.load_mxq(&tmp, Some(CoreMode::Single)).unwrap();
        std::fs::remove_file(tmp).unwrap();

        // The default mock stages even pinned transfers. Exhaust its memlock budget.
        let before = mock.stats();
        mock.set_dma_limits(65_536, 65_536, Some(0), 0).unwrap();
        let input = [1.0; 16];
        for variant in [None, Some(0)] {
            let err = model.infer_f32(&input, variant, None).unwrap_err();
            assert!(matches!(
                err,
                RuntimeError::Ioctl(IoctlError::DmaResource { .. })
            ));
        }
        assert!(matches!(
            model.infer_raw(&[1; 16]),
            Err(RuntimeError::Ioctl(IoctlError::DmaResource { .. }))
        ));
        assert_eq!(mock.stats().dma_writes, before.dma_writes);
        assert_eq!(mock.stats().dma_pin_count, before.dma_pin_count);
        mock.set_dma_limits(65_536, 65_536, None, 0).unwrap();
        model.infer_raw(&[1; 16]).unwrap();
        model.infer_f32(&input, Some(0), None).unwrap();
        drop(model);
        assert_eq!(mock.active_ddr_allocations(), 0);
    }

    #[test]
    fn failed_model_dma_cannot_be_cleared_by_a_core_wait() {
        let tmp = std::env::temp_dir().join(format!("aries_pool_stop_{}.mxq", std::process::id()));
        write_all_modes_mxq(&tmp);
        let mock = Arc::new(MockDevice::with_strict_dma());
        let rt = AriesRuntime::from_device(mock.clone());
        let model = rt.load_mxq(&tmp, Some(CoreMode::Single)).unwrap();
        let _ = std::fs::remove_file(&tmp);
        let before = mock.stats();
        mock.fail_next_dma_stop();
        assert!(model.infer_f32(&[1.0; 16], None, None).is_err());
        assert!(rt.try_quiesce_quarantine(100).is_err());
        assert!(model.infer_f32(&[1.0; 16], None, None).is_err());
        drop(model);
        drop(rt);
        assert_eq!(mock.stats().dma_inflight, 1);
        assert_eq!(mock.stats().ddr_free_count, before.ddr_free_count);
        assert_eq!(mock.stats().dma_host_releases, before.dma_host_releases);
        assert_eq!(Arc::strong_count(&mock), 1);
    }

    #[test]
    fn double_buffered_pipeline_runs_across_all_four_core_modes() {
        let tmp = std::env::temp_dir().join(format!("aries_dblpipe_{}.mxq", std::process::id()));
        write_all_modes_mxq(&tmp);

        for mode in [
            CoreMode::Single,
            CoreMode::Multi,
            CoreMode::Global4,
            CoreMode::Global8,
        ] {
            let mock = Arc::new(MockDevice::new());
            let rt = AriesRuntime::from_device(mock.clone());
            let model = rt.load_mxq(&tmp, Some(mode)).unwrap();
            let pipe = DoubleBufferedPipeline::new(model);
            assert_eq!(pipe.mode(), mode);

            let f0 = vec![0.5f32; 16];
            let f1 = vec![-0.25f32; 16];
            let f2 = vec![1.0f32; 16];
            let f3 = vec![0.1f32; 16];
            let outs = pipe.run_batch(&[&f0, &f1, &f2, &f3]).unwrap();
            assert_eq!(outs.len(), 4);
            assert!(outs.iter().all(|o| o.len() == 16));
            drop(pipe);
            assert_eq!(mock.active_ddr_allocations(), 0);
        }
        let _ = std::fs::remove_file(&tmp);
    }
}
