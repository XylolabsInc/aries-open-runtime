// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Full in-process `MockDevice` backend simulating Mobilint ARIES / MLA100 silicon.

use crate::abi::*;
use crate::device::{AriesDevice, CoreLockGrant, DmaDirection, HardwareTelemetry};
use crate::error::{IoctlError, Result};
use crate::transfer::{self, HostBuffer, Limits, TransferBackend};
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// Driver version reported by `MockDevice`: aries-open-driver's `MODULE_VERSION`
/// (`aries_main.c`) with a `-mock` suffix. Keep the two in step.
pub const MOCK_DRIVER_VERSION: &str = "1.15.0-open2-mock";

/// Sparse byte-backed simulated NPU memory (DDR + internal IMEM).
#[derive(Default)]
pub struct MockMemorySpace {
    regions: BTreeMap<u64, Vec<u8>>,
}

impl MockMemorySpace {
    pub fn write(&mut self, addr: u64, src: &[u8]) {
        const PAGE: usize = 4096;
        const ZERO: [u8; PAGE] = [0; PAGE];
        let mut offset = 0;
        while offset < src.len() {
            let address = addr + offset as u64;
            let base = address & !((PAGE as u64) - 1);
            let within = (address - base) as usize;
            let len = (PAGE - within).min(src.len() - offset);
            let bytes = &src[offset..offset + len];
            if bytes != &ZERO[..len] || self.regions.contains_key(&base) {
                let page = self.regions.entry(base).or_insert_with(|| vec![0; PAGE]);
                page[within..within + len].copy_from_slice(bytes);
                if page.as_slice() == ZERO {
                    self.regions.remove(&base);
                }
            }
            offset += len;
        }
    }

    pub fn read(&self, addr: u64, dst: &mut [u8]) {
        if dst.is_empty() {
            return;
        }
        dst.fill(0);
        let first = addr & !4095;
        let last = addr.saturating_add((dst.len() - 1) as u64);
        for (&base, page) in self.regions.range(first..=last) {
            let source = addr.saturating_sub(base) as usize;
            let target = base.saturating_sub(addr) as usize;
            let len = (page.len() - source).min(dst.len() - target);
            dst[target..target + len].copy_from_slice(&page[source..source + len]);
        }
    }

    pub fn region_count(&self) -> usize {
        self.regions.len()
    }
}

/// Optional callback invoked on `post_infer` / `post_infer_cq` to simulate compute outputs.
pub type MockComputeHook =
    Arc<dyn Fn(&CoreSelection, Option<u32>, &mut MockMemorySpace) + Send + Sync>;

#[derive(Debug, Clone)]
pub struct MockStats {
    pub ddr_alloc_count: u64,
    pub ddr_free_count: u64,
    pub dma_writes: u64,
    pub dma_reads: u64,
    pub dma_polled_ops: u64,
    pub dma_irq_ops: u64,
    pub dma_bytes_written: u64,
    pub dma_bytes_read: u64,
    pub dma_pin_attempts: u64,
    pub dma_pin_count: u64,
    pub dma_unpin_count: u64,
    pub dma_free_errors: u64,
    pub dma_host_releases: u64,
    pub dma_inflight: usize,
    pub dma_peak_inflight: usize,
    pub dma_peak_pinned_bytes: u64,
    pub dma_max_transfer_bytes: usize,
    pub infer_count: u64,
    pub cq_infer_count: u64,
    pub batch_submits: u64,
    pub core_infer_counts: [u64; ARIES_NUM_ALL_CORES],
}

impl Default for MockStats {
    fn default() -> Self {
        Self {
            ddr_alloc_count: 0,
            ddr_free_count: 0,
            dma_writes: 0,
            dma_reads: 0,
            dma_polled_ops: 0,
            dma_irq_ops: 0,
            dma_bytes_written: 0,
            dma_bytes_read: 0,
            dma_pin_attempts: 0,
            dma_pin_count: 0,
            dma_unpin_count: 0,
            dma_free_errors: 0,
            dma_host_releases: 0,
            dma_inflight: 0,
            dma_peak_inflight: 0,
            dma_peak_pinned_bytes: 0,
            dma_max_transfer_bytes: 0,
            infer_count: 0,
            cq_infer_count: 0,
            batch_submits: 0,
            core_infer_counts: [0; ARIES_NUM_ALL_CORES],
        }
    }
}

struct MockRegistration {
    size: u64,
    direction: DmaDirection,
    inflight: Option<Range<u64>>,
}

#[derive(Clone, Copy)]
enum MockDmaFault {
    FailedStop,
    Timeout,
    PartialWriteTimeout,
    Panic,
}

struct MockState {
    ddr_banks: u32,
    free_extents: BTreeMap<u64, u64>, // start -> len
    allocs: BTreeMap<u64, u64>,       // start -> len
    mem: MockMemorySpace,
    locked_cores: [bool; ARIES_NUM_ALL_CORES],
    core_lock_counts: [u64; ARIES_NUM_ALL_CORES],
    global_lock_count: u64,
    poll_threshold: u32,
    chunk_bytes: usize,
    max_dma_bytes: usize,
    memlock_bytes: Option<u64>,
    memlock_used: u64,
    registered: BTreeMap<u64, MockRegistration>,
    dma_dead: bool,
    dma_fault_after: Option<(usize, MockDmaFault)>,
    bar4_batch_fault: bool,
    wait_for_dma: usize,
    #[cfg(test)]
    register_failures: std::collections::VecDeque<i32>,
    #[cfg(test)]
    panic_unregister: bool,
    submit_failures: std::collections::VecDeque<i32>,
    telemetry: HardwareTelemetry,
    stats: MockStats,
    ddr_free_attempts: u64,
    hook: Option<MockComputeHook>,
    /// Simulated execution time of every core dispatch (`Duration::ZERO` = completes at submit).
    exec_time: Duration,
    /// Reject DMA transfers while any simulated dispatch is still executing.
    strict_busy_dma: bool,
    /// Per-core instant at which the driver would mark the last simulated dispatch done: its
    /// completion plus `irq_lag`. A submit to the core fails with `EBUSY` before it, and
    /// `wait_done` blocks until it.
    busy_until: [Option<Instant>; ARIES_NUM_ALL_CORES],
    /// Per-core instant at which the last simulated dispatch's program halts (its toggle bit
    /// flips); `strict_busy_dma` refuses DMA before it.
    exec_until: [Option<Instant>; ARIES_NUM_ALL_CORES],
    /// Time from a dispatch's completion to the driver's interrupt path marking it done.
    irq_lag: Duration,
    /// Simulated [`ARIES_REG_NPU_DONE_TOGGLE`] word and how it behaves.
    done_toggle: u32,
    done_toggle_mode: MockDoneToggle,
    /// Per-core instant at which the submitted dispatch flips its toggle bit (`None` = no flip due).
    toggle_due: [Option<Instant>; ARIES_NUM_ALL_CORES],
    /// Reads of the toggle word through [`AriesDevice::read_done_toggle`].
    toggle_reads: u64,
}

/// How the mock's completion toggle ([`AriesDevice::read_done_toggle`]) behaves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MockDoneToggle {
    /// Each submitted core flips its bit when its simulated dispatch completes.
    #[default]
    Flip,
    /// The backend has no mapped toggle (`Ok(None)`), as a driver that refuses the mapping.
    Unmapped,
    /// The word never changes, as a missed completion: callers must fall back to `wait_done`.
    Stuck,
    /// Reads return `0xFFFF_FFFF`, as a device that dropped off the bus.
    AllOnes,
}

/// Complete simulated Mobilint ARIES / MLA100 card (2 clusters x 5 cores, 16 GiB DDR default).
pub struct MockDevice {
    state: Mutex<MockState>,
    transfer_lock: Mutex<()>,
    strict_dma: bool,
    dma_ready: Condvar,
}

impl MockDevice {
    pub fn new() -> Self {
        Self::with_ddr_banks(4) // 16 GiB (4 x 4 GiB banks, matching MLA100)
    }

    pub fn with_ddr_banks(ddr_banks: u32) -> Self {
        let banks = ddr_banks.clamp(1, 8);
        let mut free_extents = BTreeMap::new();
        for i in 0..banks {
            let base = ARIES_DRAM_BASE_ADDR + ARIES_DRAM_BANK_SIZE * u64::from(i);
            free_extents.insert(base, ARIES_DRAM_BANK_SIZE);
        }
        Self {
            state: Mutex::new(MockState {
                ddr_banks: banks,
                free_extents,
                allocs: BTreeMap::new(),
                mem: MockMemorySpace::default(),
                locked_cores: [false; ARIES_NUM_ALL_CORES],
                core_lock_counts: [0; ARIES_NUM_ALL_CORES],
                global_lock_count: 0,
                poll_threshold: 65_536,
                chunk_bytes: transfer::DEFAULT_CHUNK_BYTES,
                max_dma_bytes: transfer::DEFAULT_MAX_DMA_BYTES,
                memlock_bytes: None,
                memlock_used: 0,
                registered: BTreeMap::new(),
                dma_dead: false,
                dma_fault_after: None,
                bar4_batch_fault: false,
                wait_for_dma: 0,
                #[cfg(test)]
                register_failures: std::collections::VecDeque::new(),
                #[cfg(test)]
                panic_unregister: false,
                submit_failures: std::collections::VecDeque::new(),
                telemetry: HardwareTelemetry {
                    temperature_c: 44,
                    temperature_misc_c: 39,
                    total_power_mw: 18_500,
                    total_voltage_mv: 12_040,
                    total_current_ma: 1_536,
                    extra_power_mw: 11_200,
                    extra_voltage_mv: 820,
                    extra_current_ma: 13_650,
                    npu_clock_mhz: 1250,
                    noc_clock_mhz: 1000,
                    fan_duty_percent: 35,
                    chip_id: 0,
                    fw_crc: 0xCCCC_0005,
                    active_fds: 1,
                },
                stats: MockStats::default(),
                ddr_free_attempts: 0,
                hook: None,
                exec_time: Duration::ZERO,
                strict_busy_dma: false,
                busy_until: [None; ARIES_NUM_ALL_CORES],
                exec_until: [None; ARIES_NUM_ALL_CORES],
                irq_lag: Duration::ZERO,
                done_toggle: 0,
                done_toggle_mode: MockDoneToggle::Flip,
                toggle_due: [None; ARIES_NUM_ALL_CORES],
                toggle_reads: 0,
            }),
            transfer_lock: Mutex::new(()),
            strict_dma: false,
            dma_ready: Condvar::new(),
        }
    }

    /// Model the driver's independent pinned registrations, bypassing the staging lock.
    pub fn with_strict_dma() -> Self {
        Self {
            strict_dma: true,
            ..Self::new()
        }
    }

    /// Hold the next jobs until this many distinct registrations are in flight together.
    pub fn require_concurrent_dma(&self, jobs: usize) {
        assert!(self.strict_dma && jobs > 1);
        self.state.lock().expect("mock lock").wait_for_dma = jobs;
    }

    /// Leave the next submitted transfer in flight permanently and fail all subsequent frees.
    pub fn fail_next_dma_stop(&self) {
        self.fail_dma_stop_after(0);
    }

    /// Let `jobs` transfers submit before simulating a failed stop on the next one.
    pub fn fail_dma_stop_after(&self, jobs: usize) {
        self.inject_dma_fault(jobs, MockDmaFault::FailedStop);
    }

    /// Report a timeout for the next transfer with its stop confirmed.
    pub fn timeout_next_dma(&self) {
        assert!(self.strict_dma);
        self.state
            .lock()
            .expect("mock lock")
            .submit_failures
            .push_back(libc::ETIMEDOUT);
    }

    /// Report a confirmed timeout after `jobs` completed submissions.
    pub fn timeout_dma_after(&self, jobs: usize) {
        self.inject_dma_fault(jobs, MockDmaFault::Timeout);
    }

    /// Copy half of the next write after `jobs` submissions, then report a confirmed stop.
    pub fn timeout_partial_dma_write_after(&self, jobs: usize) {
        self.inject_dma_fault(jobs, MockDmaFault::PartialWriteTimeout);
    }

    /// Panic after starting the transfer following `jobs` submissions, leaving it in flight.
    pub fn panic_dma_after(&self, jobs: usize) {
        self.inject_dma_fault(jobs, MockDmaFault::Panic);
    }

    /// Fail the next batched BAR4 write after its first block. Other batches are declined.
    pub fn fail_next_bar4_batch(&self) {
        self.state.lock().expect("mock lock").bar4_batch_fault = true;
    }

    fn inject_dma_fault(&self, jobs: usize, fault: MockDmaFault) {
        assert!(self.strict_dma);
        self.state.lock().expect("mock lock").dma_fault_after = Some((jobs, fault));
    }

    /// Configure the simulated maximum chunk, driver DMA limit, and process memlock budget.
    /// `memlock_used` models pages already locked by this process outside this device.
    pub fn set_dma_limits(
        &self,
        chunk_bytes: usize,
        max_dma_bytes: usize,
        memlock_bytes: Option<u64>,
        memlock_used: u64,
    ) -> Result<()> {
        transfer::validate_chunk_bytes(chunk_bytes)?;
        if max_dma_bytes < transfer::page_size()? || max_dma_bytes > 1024 * 1024 * 1024 {
            return Err(IoctlError::InvalidArgument(format!(
                "invalid mock driver DMA limit {max_dma_bytes}"
            )));
        }
        let _guard = self.transfer_lock.lock().expect("DMA transfer lock");
        let mut st = self.state.lock().expect("mock lock");
        st.chunk_bytes = chunk_bytes;
        st.max_dma_bytes = max_dma_bytes;
        st.memlock_bytes = memlock_bytes;
        st.memlock_used = memlock_used;
        Ok(())
    }

    /// Model a fixed execution time per core dispatch.
    ///
    /// Once set, `post_infer` marks the selected cores busy for `exec_time`, a second submit to a
    /// still-busy core fails with `EBUSY` (the driver's running-core check), and `wait_done` blocks
    /// until the dispatch completes. With `strict_busy_dma`, any DMA transfer issued while a
    /// dispatch is executing fails with `EBUSY`, which catches host code that reuses I/O buffers
    /// before waiting. `Duration::ZERO` restores instant completion.
    pub fn set_exec_model(&self, exec_time: Duration, strict_busy_dma: bool) {
        let mut st = self.state.lock().expect("mock lock");
        st.exec_time = exec_time;
        st.strict_busy_dma = strict_busy_dma && !exec_time.is_zero();
        st.busy_until = [None; ARIES_NUM_ALL_CORES];
        st.exec_until = [None; ARIES_NUM_ALL_CORES];
    }

    /// Choose how the completion toggle behaves (see [`MockDoneToggle`]).
    pub fn set_done_toggle(&self, mode: MockDoneToggle) {
        self.state.lock().expect("mock lock").done_toggle_mode = mode;
    }

    /// Reads of the completion toggle so far.
    pub fn done_toggle_reads(&self) -> u64 {
        self.state.lock().expect("mock lock").toggle_reads
    }

    /// Model the driver's interrupt path with an exec model: each dispatch's toggle bit flips
    /// when it completes, DMA is allowed from then on, and the cores stay busy for submits and
    /// `wait_done` for `lag` more.
    pub fn set_irq_lag(&self, lag: Duration) {
        self.state.lock().expect("mock lock").irq_lag = lag;
    }

    pub fn set_compute_hook(&self, hook: MockComputeHook) {
        let mut st = self.state.lock().expect("mock lock");
        st.hook = Some(hook);
    }

    pub fn stats(&self) -> MockStats {
        self.state.lock().expect("mock lock").stats.clone()
    }

    pub fn active_ddr_allocations(&self) -> usize {
        self.state.lock().expect("mock lock").allocs.len()
    }

    /// Includes rejected attempts, which leave the allocations in place.
    pub fn ddr_free_attempts(&self) -> u64 {
        self.state.lock().expect("mock lock").ddr_free_attempts
    }
}

impl Default for MockDevice {
    fn default() -> Self {
        Self::new()
    }
}

impl MockState {
    fn any_core_busy(&self, now: Instant) -> bool {
        self.exec_until.iter().flatten().any(|&t| t > now)
    }

    /// Mark `selection` busy for one simulated dispatch, rejecting cores still executing.
    fn start_dispatch(&mut self, selection: &CoreSelection, op: &'static str) -> Result<()> {
        let now = Instant::now();
        if self.exec_time.is_zero() {
            self.schedule_toggle(selection, now);
            return Ok(());
        }
        for i in 0..ARIES_NUM_ALL_CORES {
            if selection.cores[i] && self.busy_until[i].is_some_and(|t| t > now) {
                return Err(mock_errno(op, libc::EBUSY));
            }
        }
        let done = now + self.exec_time;
        for i in 0..ARIES_NUM_ALL_CORES {
            if selection.cores[i] {
                self.exec_until[i] = Some(done);
                self.busy_until[i] = Some(done + self.irq_lag);
            }
        }
        self.schedule_toggle(selection, done);
        Ok(())
    }

    /// Flip every selected core's toggle bit at `due` (a pending flip lands first).
    fn schedule_toggle(&mut self, selection: &CoreSelection, due: Instant) {
        self.settle_toggle(Instant::now());
        for i in 0..ARIES_NUM_ALL_CORES {
            if selection.cores[i] {
                self.toggle_due[i] = Some(due);
            }
        }
    }

    /// Apply the toggle flips due by `now`.
    fn settle_toggle(&mut self, now: Instant) {
        if self.done_toggle_mode == MockDoneToggle::Stuck {
            return;
        }
        for i in 0..ARIES_NUM_ALL_CORES {
            if self.toggle_due[i].is_some_and(|t| t <= now) {
                self.done_toggle ^= 1u32 << i;
                self.toggle_due[i] = None;
            }
        }
    }
}

/// Sleep until `deadline`, spinning for the final stretch so short simulated dispatches stay accurate.
fn wait_until(deadline: Instant) {
    loop {
        let now = Instant::now();
        if now >= deadline {
            return;
        }
        let left = deadline - now;
        if left > Duration::from_micros(200) {
            std::thread::sleep(left - Duration::from_micros(100));
        } else {
            std::hint::spin_loop();
        }
    }
}

fn align_up(v: u64, align: u64) -> u64 {
    if align <= 1 {
        return v;
    }
    (v + (align - 1)) & !(align - 1)
}

fn validate_lock_req(sel: &CoreSelection, mode: LockCoreMode) -> bool {
    let c0_g = sel.cores[0];
    let c1_g = sel.cores[5];
    let c0_any = sel.cores[1..5].iter().any(|&b| b);
    let c0_all = sel.cores[1..5].iter().all(|&b| b);
    let c1_any = sel.cores[6..10].iter().any(|&b| b);
    let c1_all = sel.cores[6..10].iter().all(|&b| b);

    match mode {
        LockCoreMode::Single => (c0_any || c1_any) && !c0_g && !c1_g,
        LockCoreMode::Cluster => (c0_g || c1_g) && (!c0_g || c0_all) && (!c1_g || c1_all),
        LockCoreMode::All => c0_g && c0_all && c1_g && c1_all,
    }
}

fn mock_errno(op: &'static str, errno: i32) -> IoctlError {
    IoctlError::Sys {
        op,
        errno,
        message: std::io::Error::from_raw_os_error(errno).to_string(),
    }
}

impl TransferBackend for MockDevice {
    fn limits(&self) -> Result<Limits> {
        let st = self.state.lock().expect("mock lock");
        Ok(Limits {
            max_dma_bytes: st.max_dma_bytes,
            max_dma_source: "mock FAST_INFO",
            memlock_bytes: st.memlock_bytes,
            fd_pinned_bytes: transfer::MAX_FD_PINNED_BYTES,
            global_pinned_bytes: None,
        })
    }

    fn register(&self, buf: &mut [u8], direction: DmaDirection) -> Result<()> {
        if buf.as_ptr().align_offset(transfer::page_size()?) != 0 {
            return Err(mock_errno("DMA_ALLOC", libc::EINVAL));
        }
        self.register_dma(buf.as_ptr() as u64, buf.len() as u64, direction)
    }

    fn unregister(&self, ptr: u64, size: usize, direction: DmaDirection) -> Result<()> {
        #[cfg(test)]
        {
            let panic = std::mem::take(&mut self.state.lock().unwrap().panic_unregister);
            assert!(!panic, "mock panic during DMA_FREE");
        }
        self.unregister_dma(ptr, size as u64, direction)
    }

    fn submit(
        &self,
        addr: u64,
        buf: &mut [u8],
        direction: DmaDirection,
        _poll_timeout_us: Option<u32>,
    ) -> Result<()> {
        let ptr = buf.as_ptr() as u64;
        let host = match direction {
            DmaDirection::ToDevice => HostBuffer::Upload(buf),
            DmaDirection::FromDevice => HostBuffer::Download(buf),
            DmaDirection::Bidirectional => return Err(mock_errno("DMA_TRANSACTION", libc::EINVAL)),
        };
        self.dma_job(addr, ptr, 0, host)
    }
}

impl MockDevice {
    fn register_dma(&self, ptr: u64, size: u64, direction: DmaDirection) -> Result<()> {
        let page = transfer::page_size()?;
        let mut st = self.state.lock().expect("mock lock");
        st.stats.dma_pin_attempts += 1;
        if st.dma_dead {
            return Err(mock_errno("DMA_ALLOC", libc::EIO));
        }
        #[cfg(test)]
        if let Some(errno) = st.register_failures.pop_front() {
            return Err(mock_errno("DMA_ALLOC", errno));
        }
        if size == 0 || size > st.max_dma_bytes as u64 || ptr.checked_add(size).is_none() {
            return Err(mock_errno("DMA_ALLOC", libc::EINVAL));
        }
        if st.registered.contains_key(&ptr) {
            return Err(mock_errno("DMA_ALLOC", libc::EBUSY));
        }
        let pinned = st
            .registered
            .values()
            .map(|r| r.size)
            .chain([size])
            .map(|s| s.next_multiple_of(page as u64))
            .sum::<u64>();
        if st
            .memlock_bytes
            .is_some_and(|limit| st.memlock_used.saturating_add(pinned) > limit)
        {
            return Err(mock_errno("DMA_ALLOC", libc::ENOMEM));
        }
        st.registered.insert(
            ptr,
            MockRegistration {
                size,
                direction,
                inflight: None,
            },
        );
        st.stats.dma_pin_count += 1;
        st.stats.dma_peak_pinned_bytes = st.stats.dma_peak_pinned_bytes.max(pinned);
        Ok(())
    }

    fn unregister_dma(&self, ptr: u64, size: u64, direction: DmaDirection) -> Result<()> {
        let mut st = self.state.lock().expect("mock lock");
        if st.dma_dead {
            st.stats.dma_free_errors += 1;
            return Err(mock_errno("DMA_FREE", libc::EIO));
        }
        let Some(reg) = st.registered.get(&ptr) else {
            return Err(mock_errno("DMA_FREE", libc::EINVAL));
        };
        if reg.size != size || reg.direction != direction {
            return Err(mock_errno("DMA_FREE", libc::EINVAL));
        }
        if reg.inflight.is_some() {
            return Err(mock_errno("DMA_FREE", libc::EBUSY));
        }
        st.registered.remove(&ptr);
        st.stats.dma_unpin_count += 1;
        Ok(())
    }

    fn dma_job(&self, addr: u64, base: u64, offset: u32, host: HostBuffer<'_>) -> Result<()> {
        let (ptr, len, dir) = match &host {
            HostBuffer::Upload(b) => (b.as_ptr(), b.len(), DmaDirection::ToDevice),
            HostBuffer::Download(b) => (b.as_ptr(), b.len(), DmaDirection::FromDevice),
        };
        let mut st = self.state.lock().expect("mock lock");
        if st.dma_dead {
            return Err(mock_errno("DMA_TRANSACTION", libc::EIO));
        }
        if let Some(errno) = st.submit_failures.pop_front() {
            return Err(mock_errno("DMA_TRANSACTION", errno));
        }
        if st.strict_busy_dma && st.any_core_busy(Instant::now()) {
            return Err(mock_errno("DMA_TRANSACTION", libc::EBUSY));
        }
        let fault_after = st.dma_fault_after;
        let reg = st
            .registered
            .get_mut(&base)
            .ok_or(IoctlError::DmaNotRegistered { ptr: base })?;
        if reg.inflight.is_some() {
            return Err(mock_errno("DMA_TRANSACTION", libc::EBUSY));
        }
        let offset = u64::from(offset);
        if base.checked_add(offset) != Some(ptr as u64)
            || len == 0
            || offset + len as u64 > reg.size
            || (reg.direction != DmaDirection::Bidirectional && reg.direction != dir)
        {
            return Err(mock_errno("DMA_TRANSACTION", libc::EINVAL));
        }
        let end = addr
            .checked_add(len as u64)
            .ok_or_else(|| mock_errno("DMA_TRANSACTION", libc::EINVAL))?;
        if matches!(fault_after, Some((0, MockDmaFault::Timeout))) {
            st.dma_fault_after = None;
            return Err(mock_errno("DMA_TRANSACTION", libc::ETIMEDOUT));
        }
        if matches!(fault_after, Some((0, MockDmaFault::PartialWriteTimeout))) {
            let HostBuffer::Upload(buf) = host else {
                panic!("partial DMA write timeout armed for a read");
            };
            st.dma_fault_after = None;
            st.mem.write(addr, &buf[..len / 2]);
            return Err(mock_errno("DMA_TRANSACTION", libc::ETIMEDOUT));
        }
        reg.inflight = Some(addr..end);
        st.stats.dma_inflight += 1;
        st.stats.dma_peak_inflight = st.stats.dma_peak_inflight.max(st.stats.dma_inflight);
        st.dma_fault_after = fault_after
            .and_then(|(jobs, fault)| jobs.checked_sub(1).map(|remaining| (remaining, fault)));
        if st.wait_for_dma != 0 {
            if st.stats.dma_inflight == st.wait_for_dma {
                st.wait_for_dma = 0;
                self.dma_ready.notify_all();
            } else {
                // Drop the state lock while waiting. Bound the wait so serialized jobs fail a test.
                let (guard, _) = self
                    .dma_ready
                    .wait_timeout_while(st, Duration::from_secs(5), |s| s.wait_for_dma != 0)
                    .expect("mock lock");
                st = guard;
                assert_eq!(st.wait_for_dma, 0, "expected concurrent DMA jobs");
            }
        }
        if let Some((0, fault)) = fault_after {
            st.dma_dead = true;
            if matches!(fault, MockDmaFault::Panic) {
                drop(st);
                panic!("mock panic with DMA in flight");
            }
            return Err(mock_errno("DMA_TRANSACTION", libc::EIO));
        }
        match host {
            HostBuffer::Upload(buf) => {
                st.mem.write(addr, buf);
                st.stats.dma_writes += 1;
                st.stats.dma_bytes_written += buf.len() as u64;
            }
            HostBuffer::Download(buf) => {
                st.mem.read(addr, buf);
                st.stats.dma_reads += 1;
                st.stats.dma_bytes_read += buf.len() as u64;
            }
        }
        st.registered
            .get_mut(&base)
            .expect("active registration")
            .inflight = None;
        st.stats.dma_inflight -= 1;
        st.stats.dma_max_transfer_bytes = st.stats.dma_max_transfer_bytes.max(len);
        if st.poll_threshold > 0 && len <= st.poll_threshold as usize {
            st.stats.dma_polled_ops += 1;
        } else {
            st.stats.dma_irq_ops += 1;
        }
        Ok(())
    }
}

impl AriesDevice for MockDevice {
    fn backend_name(&self) -> &'static str {
        "mock-aries-mla100"
    }

    fn driver_info(&self) -> Result<DriverInfo> {
        let st = self.state.lock().expect("mock lock");
        Ok(DriverInfo {
            vendor_id: 0x209F,
            device_id: 0x0000,
            subsystem_vendor_id: 0x209F,
            subsystem_device_id: 0x0100,
            device_index: 0,
            dram_gb: st.ddr_banks * 4,
            pcie_gen: 4,
            pcie_lanes: 8,
            driver_version: MOCK_DRIVER_VERSION.to_owned(),
            active_fds: 1,
            monitor_fds: 0,
        })
    }

    fn fast_info(&self) -> Result<Option<FastInfo>> {
        let st = self.state.lock().expect("mock lock");
        let total = u64::from(st.ddr_banks) * ARIES_DRAM_BANK_SIZE;
        let free: u64 = st.free_extents.values().copied().sum();
        Ok(Some(FastInfo {
            abi_version: ARIES_OPEN_FAST_ABI_VERSION,
            poll_dma_threshold: st.poll_threshold,
            feature_flags: ARIES_OPEN_FEAT_POLLED_DMA
                | ARIES_OPEN_FEAT_BATCH_CQ
                | ARIES_OPEN_FEAT_HWMON
                | ARIES_OPEN_FEAT_MSIX_MULTI
                | ARIES_OPEN_FEAT_HOTPLUG_SAFE,
            msi_vectors: 32,
            ddr_banks: st.ddr_banks,
            ddr_total_bytes: total,
            ddr_free_bytes: free,
            active_fds: 1,
            monitor_fds: 0,
            hwmon_registered: 1,
            max_dma_bytes: st.max_dma_bytes as u32,
            reserved: [0; 4],
        }))
    }

    fn telemetry(&self) -> Result<HardwareTelemetry> {
        Ok(self.state.lock().expect("mock lock").telemetry.clone())
    }

    fn alloc_ddr(&self, byte_size: u64, align_log2: u8, fixed_addr: Option<u64>) -> Result<u64> {
        if byte_size == 0 {
            return Err(IoctlError::InvalidArgument("byte_size must be > 0".into()));
        }
        let align = if align_log2 == 0 {
            1u64
        } else {
            1u64 << (align_log2 & 0x1f)
        };
        let mut st = self.state.lock().expect("mock lock");
        if st.dma_dead {
            return Err(mock_errno("ALLOC_NPU_DDR", libc::EIO));
        }

        let found = if let Some(target) = fixed_addr {
            st.free_extents
                .range(..=target)
                .next_back()
                .and_then(|(&start, &len)| {
                    let end = start + len;
                    if target >= start && target.checked_add(byte_size).is_some_and(|e| e <= end) {
                        Some((start, len, target))
                    } else {
                        None
                    }
                })
        } else {
            // Best-fit search across free extents
            let mut best: Option<(u64, u64, u64)> = None;
            for (&start, &len) in &st.free_extents {
                let end = start + len;
                let aligned = align_up(start, align);
                if aligned.checked_add(byte_size).is_some_and(|e| e <= end)
                    && best.is_none_or(|(_, best_len, _)| len < best_len)
                {
                    best = Some((start, len, aligned));
                }
            }
            best
        };

        let Some((ext_start, ext_len, alloc_addr)) = found else {
            return Err(IoctlError::OutOfMemory {
                requested: byte_size,
            });
        };

        st.free_extents.remove(&ext_start);
        let ext_end = ext_start + ext_len;
        if alloc_addr > ext_start {
            st.free_extents.insert(ext_start, alloc_addr - ext_start);
        }
        let alloc_end = alloc_addr + byte_size;
        if alloc_end < ext_end {
            st.free_extents.insert(alloc_end, ext_end - alloc_end);
        }

        st.allocs.insert(alloc_addr, byte_size);
        st.stats.ddr_alloc_count += 1;
        Ok(alloc_addr)
    }

    fn free_ddr(&self, phy_addr: u64) -> Result<()> {
        let mut st = self.state.lock().expect("mock lock");
        st.ddr_free_attempts += 1;
        let Some(&size) = st.allocs.get(&phy_addr) else {
            return Err(IoctlError::NotAllocated { addr: phy_addr });
        };
        if self.strict_dma {
            assert!(
                !st.registered
                    .values()
                    .filter_map(|r| r.inflight.as_ref())
                    .any(|r| phy_addr < r.end && r.start < phy_addr + size),
                "DDR released with DMA in flight"
            );
            if st.dma_dead {
                return Err(mock_errno("FREE_NPU_DDR", libc::EIO));
            }
        }
        st.allocs.remove(&phy_addr);

        let mut new_start = phy_addr;
        let mut new_len = size;

        // Coalesce with preceding extent in same bank
        if let Some((&prev_start, &prev_len)) = st.free_extents.range(..new_start).next_back()
            && prev_start + prev_len == new_start
            && (prev_start / ARIES_DRAM_BANK_SIZE) == (new_start / ARIES_DRAM_BANK_SIZE)
        {
            st.free_extents.remove(&prev_start);
            new_start = prev_start;
            new_len += prev_len;
        }
        // Coalesce with following extent in same bank
        let end = new_start + new_len;
        if let Some(&next_len) = st.free_extents.get(&end)
            && (end / ARIES_DRAM_BANK_SIZE) == (new_start / ARIES_DRAM_BANK_SIZE)
        {
            st.free_extents.remove(&end);
            new_len += next_len;
        }

        st.free_extents.insert(new_start, new_len);
        st.stats.ddr_free_count += 1;
        Ok(())
    }

    fn dma_write(&self, npu_phy_addr: u64, src: &[u8]) -> Result<()> {
        let _guard = self.transfer_lock.lock().expect("DMA transfer lock");
        let chunk = self.state.lock().expect("mock lock").chunk_bytes;
        transfer::write(self, chunk, npu_phy_addr, src, None)
    }

    fn dma_read(&self, npu_phy_addr: u64, dst: &mut [u8]) -> Result<()> {
        let _guard = self.transfer_lock.lock().expect("DMA transfer lock");
        let chunk = self.state.lock().expect("mock lock").chunk_bytes;
        transfer::read(self, chunk, npu_phy_addr, dst, None)
    }

    fn dma_write_fast(&self, npu_phy_addr: u64, src: &[u8], poll_timeout_us: u32) -> Result<()> {
        let _guard = self.transfer_lock.lock().expect("DMA transfer lock");
        let chunk = self.state.lock().expect("mock lock").chunk_bytes;
        transfer::write(self, chunk, npu_phy_addr, src, Some(poll_timeout_us))
    }

    fn dma_read_fast(&self, npu_phy_addr: u64, dst: &mut [u8], poll_timeout_us: u32) -> Result<()> {
        let _guard = self.transfer_lock.lock().expect("DMA transfer lock");
        let chunk = self.state.lock().expect("mock lock").chunk_bytes;
        transfer::read(self, chunk, npu_phy_addr, dst, Some(poll_timeout_us))
    }

    fn dma_pin(&self, ptr: u64, size: u64, dir: DmaDirection) -> Result<()> {
        if !self.strict_dma {
            return Ok(());
        }
        self.register_dma(ptr, size, dir)
    }

    fn dma_unpin(&self, ptr: u64, size: u64, dir: DmaDirection) -> Result<()> {
        if !self.strict_dma {
            return Ok(());
        }
        self.unregister_dma(ptr, size, dir)
    }

    fn dma_host_release(&self, ptr: u64, size: usize) {
        if self.strict_dma {
            let mut st = self.state.lock().expect("mock lock");
            assert!(
                !st.registered
                    .iter()
                    .any(|(&p, r)| ptr < p + r.size && p < ptr + size as u64),
                "host storage released while DMA registration is live"
            );
            st.stats.dma_host_releases += 1;
        }
    }

    fn dma_write_pinned(&self, addr: u64, base: u64, offset: u32, src: &[u8]) -> Result<()> {
        if !self.strict_dma {
            return self.dma_write(addr, src);
        }
        self.dma_job(addr, base, offset, HostBuffer::Upload(src))
    }

    fn dma_read_pinned(&self, addr: u64, base: u64, offset: u32, dst: &mut [u8]) -> Result<()> {
        if !self.strict_dma {
            return self.dma_read(addr, dst);
        }
        self.dma_job(addr, base, offset, HostBuffer::Download(dst))
    }

    fn lock_cores(&self, requested: CoreSelection, mode: LockCoreMode) -> Result<CoreLockGrant> {
        if !validate_lock_req(&requested, mode) {
            return Err(IoctlError::InvalidArgument(
                "invalid core selection for requested lock mode".into(),
            ));
        }

        let mut st = self.state.lock().expect("mock lock");
        let mut picked = CoreSelection::none();

        match mode {
            LockCoreMode::Single => {
                let Some(idx) =
                    (0..ARIES_NUM_ALL_CORES).find(|&i| requested.cores[i] && !st.locked_cores[i])
                else {
                    return Err(IoctlError::CoreBusy);
                };
                picked.cores[idx] = true;
            }
            LockCoreMode::Cluster => {
                if requested.cores[0] && st.locked_cores[0..5].iter().all(|&b| !b) {
                    for slot in picked.cores.iter_mut().take(5) {
                        *slot = true;
                    }
                } else if requested.cores[5] && st.locked_cores[5..10].iter().all(|&b| !b) {
                    for slot in picked.cores.iter_mut().skip(5) {
                        *slot = true;
                    }
                } else {
                    return Err(IoctlError::CoreBusy);
                }
            }
            LockCoreMode::All => {
                if st.locked_cores.iter().all(|&b| !b) {
                    picked = CoreSelection::all();
                } else {
                    return Err(IoctlError::CoreBusy);
                }
            }
        }

        st.global_lock_count += 1;
        let current = st.global_lock_count;
        let mut last = 0u64;
        for i in 0..ARIES_NUM_ALL_CORES {
            if picked.cores[i] {
                st.locked_cores[i] = true;
                last = last.max(st.core_lock_counts[i]);
                st.core_lock_counts[i] = current;
            }
        }

        Ok(CoreLockGrant {
            selection: picked,
            last_lock_count: last,
            current_lock_count: current,
        })
    }

    fn unlock_cores(&self, selection: CoreSelection) -> Result<()> {
        let mut st = self.state.lock().expect("mock lock");
        for i in 0..ARIES_NUM_ALL_CORES {
            if selection.cores[i] && !st.locked_cores[i] {
                return Err(IoctlError::CoreNotOwned { core: i });
            }
        }
        for i in 0..ARIES_NUM_ALL_CORES {
            if selection.cores[i] {
                st.locked_cores[i] = false;
            }
        }
        Ok(())
    }

    fn post_infer(&self, selection: CoreSelection) -> Result<()> {
        let mut st = self.state.lock().expect("mock lock");
        for i in 0..ARIES_NUM_ALL_CORES {
            if selection.cores[i] && !st.locked_cores[i] {
                return Err(IoctlError::CoreNotOwned { core: i });
            }
        }
        st.start_dispatch(&selection, "POST_INFER")?;
        for i in 0..ARIES_NUM_ALL_CORES {
            if selection.cores[i] {
                st.stats.core_infer_counts[i] += 1;
            }
        }
        st.stats.infer_count += 1;
        if let Some(hook) = st.hook.clone() {
            hook(&selection, None, &mut st.mem);
        }
        Ok(())
    }

    fn post_infer_cq(&self, selection: CoreSelection, cq_value: u32) -> Result<()> {
        let mut st = self.state.lock().expect("mock lock");
        for i in 0..ARIES_NUM_ALL_CORES {
            if selection.cores[i] && !st.locked_cores[i] {
                return Err(IoctlError::CoreNotOwned { core: i });
            }
        }
        st.start_dispatch(&selection, "POST_INFER_CQ")?;
        for i in 0..ARIES_NUM_ALL_CORES {
            if selection.cores[i] {
                st.stats.core_infer_counts[i] += 1;
            }
        }
        st.stats.cq_infer_count += 1;
        if let Some(hook) = st.hook.clone() {
            hook(&selection, Some(cq_value), &mut st.mem);
        }
        Ok(())
    }

    fn wait_done(&self, selection: CoreSelection, _timeout_ms: u64) -> Result<()> {
        let deadline = {
            let st = self.state.lock().expect("mock lock");
            (0..ARIES_NUM_ALL_CORES)
                .filter(|&i| selection.cores[i])
                .filter_map(|i| st.busy_until[i])
                .max()
        };
        if let Some(deadline) = deadline {
            wait_until(deadline);
        }
        Ok(())
    }

    fn submit_batch(&self, ops: &[CqBatchOp]) -> Result<u32> {
        if ops.is_empty() || ops.len() > ARIES_OPEN_MAX_BATCH_OPS {
            return Err(IoctlError::InvalidArgument(
                "batch count must be 1..=32".into(),
            ));
        }
        let mut submitted = 0u32;
        for op in ops {
            let sel = CoreSelection::from_bitmask(op.core_mask);
            if (op.flags & ARIES_OPEN_OP_USE_CQ) != 0 {
                self.post_infer_cq(sel, op.cq_value)?;
            } else {
                self.post_infer(sel)?;
            }
            submitted += 1;
            if (op.flags & ARIES_OPEN_OP_WAIT_DONE) != 0 {
                self.wait_done(sel, u64::from(op.timeout_ms.max(1)))?;
            }
        }
        self.state.lock().expect("mock lock").stats.batch_submits += 1;
        Ok(submitted)
    }

    fn process_snapshots(&self) -> Result<Vec<ProcessInfo>> {
        let st = self.state.lock().expect("mock lock");
        let used: u64 = st.allocs.values().copied().sum();
        Ok(vec![ProcessInfo {
            pid: std::process::id() as libc::c_int,
            count: (st.stats.infer_count + st.stats.cq_infer_count) as libc::c_int,
            mem_used: used,
        }])
    }

    fn read_done_toggle(&self) -> Result<Option<u32>> {
        let mut st = self.state.lock().expect("mock lock");
        st.toggle_reads += 1;
        match st.done_toggle_mode {
            MockDoneToggle::Unmapped => Ok(None),
            MockDoneToggle::AllOnes => Ok(Some(u32::MAX)),
            MockDoneToggle::Flip | MockDoneToggle::Stuck => {
                st.settle_toggle(Instant::now());
                Ok(Some(st.done_toggle))
            }
        }
    }

    fn reg_read32(&self, phys_off: u64) -> Result<u32> {
        if (phys_off & 3) != 0 {
            return Err(IoctlError::InvalidArgument(format!(
                "unaligned reg_read32 offset 0x{phys_off:x}"
            )));
        }
        let st = self.state.lock().expect("mock lock");
        let mut buf = [0u8; 4];
        st.mem.read(phys_off, &mut buf);
        Ok(u32::from_le_bytes(buf))
    }

    fn bar4_write_blocks_batch(&self, writes: &[(u64, &[u8])]) -> Result<bool> {
        let mut st = self.state.lock().expect("mock lock");
        if !std::mem::take(&mut st.bar4_batch_fault) {
            return Ok(false);
        }
        if let Some(&(addr, block)) = writes.first() {
            st.mem.write(addr, block);
        }
        Err(IoctlError::DeviceRemoved)
    }

    fn reg_write32(&self, phys_off: u64, val: u32) -> Result<()> {
        if (phys_off & 3) != 0 {
            return Err(IoctlError::InvalidArgument(format!(
                "unaligned reg_write32 offset 0x{phys_off:x}"
            )));
        }
        let mut st = self.state.lock().expect("mock lock");
        st.mem.write(phys_off, &val.to_le_bytes());
        Ok(())
    }
}

#[cfg(test)]
mod dma_tests {
    use super::*;

    #[test]
    fn dead_dma_rejects_free_of_both_failed_and_idle_registrations() {
        let buffers = [[1u8; 64], [2u8; 64]];
        let dev = MockDevice::with_strict_dma();
        let dir = DmaDirection::ToDevice;
        let [first, second] = buffers.each_ref().map(|buf| buf.as_ptr() as u64);
        for ptr in [first, second] {
            dev.dma_pin(ptr, 64, dir).unwrap();
        }
        dev.fail_next_dma_stop();
        assert!(matches!(
            dev.dma_write_pinned(ARIES_DRAM_BASE_ADDR, first, 4, &buffers[0][4..]),
            Err(IoctlError::Sys {
                errno: libc::EIO,
                ..
            })
        ));
        for ptr in [second, first] {
            assert!(matches!(
                dev.dma_unpin(ptr, 64, dir),
                Err(IoctlError::Sys {
                    op: "DMA_FREE",
                    errno: libc::EIO,
                    ..
                })
            ));
        }
        assert_eq!(dev.stats().dma_inflight, 1);
        assert_eq!(dev.stats().dma_free_errors, 2);
        assert_eq!(dev.stats().dma_unpin_count, 0);
        assert!(matches!(
            dev.alloc_ddr(4096, 12, None),
            Err(IoctlError::Sys {
                errno: libc::EIO,
                ..
            })
        ));
    }

    #[test]
    fn staging_error_keeps_storage_even_if_dma_free_reports_success() {
        let dev = MockDevice::with_strict_dma();
        dev.state
            .lock()
            .unwrap()
            .submit_failures
            .push_back(libc::EIO);
        assert!(dev.dma_write(ARIES_DRAM_BASE_ADDR, &[1; 64]).is_err());
        assert_eq!(dev.stats().dma_unpin_count, 1);
        assert_eq!(dev.stats().dma_host_releases, 0);
    }

    #[test]
    fn dma_fault_staging_unregister_panic_keeps_storage() {
        let dev = MockDevice::with_strict_dma();
        dev.fail_next_dma_stop();
        dev.state.lock().unwrap().panic_unregister = true;
        let panic = std::panic::catch_unwind(|| dev.dma_write(ARIES_DRAM_BASE_ADDR, &[1; 64]));
        let payload = panic.unwrap_err();
        assert_eq!(
            payload.downcast_ref::<&str>().copied(),
            Some("mock panic during DMA_FREE")
        );
        let stats = dev.stats();
        assert_eq!(stats.dma_inflight, 1);
        assert_eq!(stats.dma_unpin_count, 0);
        assert_eq!(stats.dma_host_releases, 0);
    }

    #[test]
    fn confirmed_dma_timeout_releases_staging_storage() {
        let dev = MockDevice::with_strict_dma();
        dev.timeout_next_dma();
        let err = dev.dma_write(ARIES_DRAM_BASE_ADDR, &[1; 64]).unwrap_err();
        assert!(matches!(
            err,
            IoctlError::Sys {
                errno: libc::ETIMEDOUT,
                ..
            }
        ));
        assert!(!err.dma_uncertain());
        assert_eq!(dev.stats().dma_unpin_count, 1);
        assert_eq!(dev.stats().dma_host_releases, 1);
    }

    #[test]
    fn dma_uncertainty_depends_on_operation_and_errno() {
        for errno in [libc::ENOMEM, libc::EINVAL, libc::EINTR, libc::EBUSY] {
            assert!(!mock_errno("DMA_TRANSACTION", errno).dma_uncertain());
            assert!(mock_errno("DMA_FREE", errno).dma_uncertain());
            assert!(mock_errno("ARIES_IOC_DMA_FREE", errno).dma_uncertain());
        }
        for errno in [libc::EIO, libc::ENODEV] {
            assert!(mock_errno("DMA_TRANSACTION", errno).dma_uncertain());
        }
        assert!(IoctlError::DeviceRemoved.dma_uncertain());
        assert!(!IoctlError::Timeout { timeout_ms: 1 }.dma_uncertain());
    }

    #[test]
    fn failed_staging_stop_leaks_storage_and_does_not_retry_dma_free() {
        let dev = MockDevice::with_strict_dma();
        dev.fail_next_dma_stop();
        let err = dev
            .dma_read(ARIES_DRAM_BASE_ADDR, &mut [0; 23])
            .unwrap_err();
        assert!(matches!(err, IoctlError::DmaCleanup { .. }));
        assert!(err.dma_uncertain());
        let stats = dev.stats();
        assert_eq!(stats.dma_free_errors, 1);
        assert_eq!(stats.dma_inflight, 1);
        assert_eq!(stats.dma_host_releases, 0);
    }

    #[test]
    #[should_panic(expected = "DDR released with DMA in flight")]
    fn strict_dma_catches_release_of_overlapping_ddr() {
        let dev = MockDevice::with_strict_dma();
        let addr = dev.alloc_ddr(4096, 12, None).unwrap();
        dev.fail_next_dma_stop();
        assert!(dev.dma_write(addr + 17, &[1; 16]).is_err());
        let _ = dev.free_ddr(addr);
    }

    #[test]
    #[should_panic(expected = "host storage released while DMA registration is live")]
    fn strict_dma_catches_host_release_after_failed_free() {
        let buf = [1u8; 64];
        let dev = MockDevice::with_strict_dma();
        let ptr = buf.as_ptr() as u64;
        let dir = DmaDirection::ToDevice;
        dev.dma_pin(ptr, 64, dir).unwrap();
        dev.fail_next_dma_stop();
        assert!(
            dev.dma_write_pinned(ARIES_DRAM_BASE_ADDR, ptr, 0, &buf)
                .is_err()
        );
        assert!(dev.dma_unpin(ptr, 64, dir).is_err());
        dev.dma_host_release(ptr, 64);
    }

    #[test]
    fn one_gib_upload_reuses_a_single_pin_and_preserves_card_bytes() {
        const MIB: usize = 1024 * 1024;
        const SIZE: usize = 1024 * MIB;
        let dev = MockDevice::new();
        dev.set_dma_limits(64 * MIB, 256 * MIB, Some((256 * MIB) as u64), 0)
            .unwrap();
        let mut source = vec![0u8; SIZE];
        for i in 0..1024 {
            source[i * MIB] = (i % 251 + 1) as u8;
            source[(i + 1) * MIB - 1] = (i % 239 + 1) as u8;
        }
        let addr = ARIES_DRAM_BASE_ADDR + 17;
        dev.dma_write_fast(addr, &source, 20_000).unwrap();
        let stats = dev.stats();
        assert_eq!(stats.dma_writes, 16);
        assert_eq!(stats.dma_bytes_written, SIZE as u64);
        assert_eq!(stats.dma_pin_count, 1);
        assert_eq!(stats.dma_unpin_count, 1);
        assert_eq!(stats.dma_peak_pinned_bytes, (64 * MIB) as u64);
        assert_eq!(stats.dma_max_transfer_bytes, 64 * MIB);

        // Read the simulated card memory directly in small windows, independently
        // of the DMA read path, and compare every byte of the 1 GiB payload.
        let st = dev.state.lock().unwrap();
        let mut readback = vec![0; MIB];
        for (i, expected) in source.chunks(MIB).enumerate() {
            st.mem.read(addr + (i * MIB) as u64, &mut readback);
            assert_eq!(readback, expected, "card bytes at MiB {i}");
        }
    }

    #[test]
    fn odd_tail_and_unaligned_addresses_round_trip_without_touching_neighbors() {
        let page = transfer::page_size().unwrap();
        let dev = MockDevice::new();
        dev.set_dma_limits(page * 3 + 7, page * 2 + 13, Some((page * 2) as u64), 0)
            .unwrap();
        let addr = ARIES_DRAM_BASE_ADDR + 7;
        let payload: Vec<u8> = (0..page * 5 + 37)
            .map(|i| (i.wrapping_mul(17) % 251) as u8)
            .collect();
        {
            let mut st = dev.state.lock().unwrap();
            st.mem.write(addr - 1, &[0x53]);
            st.mem.write(addr + payload.len() as u64, &[0xa7]);
        }
        dev.dma_write(addr, &payload).unwrap();
        let after_write = dev.stats();
        assert_eq!(after_write.dma_writes, 3);
        assert_eq!(after_write.dma_pin_count, 2);
        assert_eq!(after_write.dma_unpin_count, 2);
        assert_eq!(after_write.dma_peak_pinned_bytes, (page * 2) as u64);
        assert_eq!(after_write.dma_max_transfer_bytes, page * 2);
        let mut out = vec![0; payload.len()];
        dev.dma_read_fast(addr, &mut out, 20_000).unwrap();
        assert_eq!(out, payload);
        let st = dev.state.lock().unwrap();
        let mut before = [0];
        let mut after = [0];
        st.mem.read(addr - 1, &mut before);
        st.mem.read(addr + payload.len() as u64, &mut after);
        assert_eq!(before, [0x53]);
        assert_eq!(after, [0xa7]);
        assert_eq!(st.stats.dma_pin_count, st.stats.dma_unpin_count);
    }

    #[test]
    fn exhausted_memlock_reports_limit_and_requested_size() {
        let page = transfer::page_size().unwrap();
        let dev = MockDevice::new();
        let limit = (page * 4) as u64;
        dev.set_dma_limits(page * 8, page * 16, Some(limit), limit)
            .unwrap();
        let input = vec![7; page * 10 + 1];
        let err = dev.dma_write(ARIES_DRAM_BASE_ADDR, &input).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains(&format!("requested transfer {} bytes", input.len())),
            "{message}"
        );
        assert!(
            message.contains(&format!("RLIMIT_MEMLOCK {limit} bytes")),
            "{message}"
        );
        assert!(
            message.contains(&format!("staging attempt {page} bytes")),
            "{message}"
        );
        assert_eq!(dev.stats().dma_pin_count, 0);
        assert_eq!(dev.stats().dma_writes, 0);
    }

    #[test]
    fn transient_errors_retry_and_pressure_reduces_the_chunk() {
        let page = transfer::page_size().unwrap();
        let dev = MockDevice::new();
        dev.set_dma_limits(page * 8, page * 16, Some((page * 2) as u64), 0)
            .unwrap();
        {
            let mut st = dev.state.lock().unwrap();
            st.register_failures.extend([libc::EAGAIN, libc::ENOMEM]);
            st.submit_failures.push_back(libc::EAGAIN);
        }
        let source = vec![42; page * 5 + 1];
        dev.dma_write(ARIES_DRAM_BASE_ADDR, &source).unwrap();
        let stats = dev.stats();
        assert!(stats.dma_pin_attempts > stats.dma_pin_count);
        assert!(stats.dma_peak_pinned_bytes <= (page * 2) as u64);
        assert_eq!(stats.dma_pin_count, stats.dma_unpin_count);
        assert_eq!(stats.dma_bytes_written, source.len() as u64);
        let mut readback = vec![0; source.len()];
        dev.dma_read(ARIES_DRAM_BASE_ADDR, &mut readback).unwrap();
        assert_eq!(readback, source);
    }

    #[test]
    fn failed_transaction_releases_registration_and_checks_address_overflow() {
        let page = transfer::page_size().unwrap();
        let dev = MockDevice::new();
        dev.set_dma_limits(page * 2, page * 4, None, 0).unwrap();
        dev.state
            .lock()
            .unwrap()
            .submit_failures
            .push_back(libc::EIO);
        assert!(dev.dma_write(ARIES_DRAM_BASE_ADDR, &[1; 16]).is_err());
        assert_eq!(dev.stats().dma_pin_count, 1);
        assert_eq!(dev.stats().dma_unpin_count, 1);
        assert!(dev.dma_write(u64::MAX, &[1, 2]).is_err());
        dev.dma_write(ARIES_DRAM_BASE_ADDR, &[]).unwrap();
        assert_eq!(dev.stats().dma_pin_count, 1);
    }
}

#[cfg(test)]
mod exec_model_tests {
    use super::*;

    fn locked_mock() -> MockDevice {
        let dev = MockDevice::new();
        dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
            .unwrap();
        dev
    }

    #[test]
    fn zero_exec_time_keeps_instant_completion_and_allows_back_to_back_submits() {
        let dev = locked_mock();
        let sel = CoreSelection::from_bitmask(0b10_0001);
        let op = CqBatchOp {
            core_mask: sel.to_bitmask(),
            cq_value: 0,
            flags: 0,
            timeout_ms: 100,
        };
        assert_eq!(dev.submit_batch(&[op]).unwrap(), 1);
        assert_eq!(dev.submit_batch(&[op]).unwrap(), 1);
        dev.dma_write(ARIES_DRAM_BASE_ADDR, &[1, 2, 3]).unwrap();
        dev.wait_done(sel, 100).unwrap();
    }

    #[test]
    fn busy_core_rejects_resubmit_and_dma_until_wait_done_returns() {
        let dev = locked_mock();
        // Long enough for the steps up to `wait_done` to run while the core is busy on a loaded host.
        let exec = Duration::from_millis(500);
        dev.set_exec_model(exec, true);
        let sel = CoreSelection::from_bitmask(0b10_0001);
        let async_op = CqBatchOp {
            core_mask: sel.to_bitmask(),
            cq_value: 0,
            flags: 0,
            timeout_ms: 10_000,
        };
        let t0 = Instant::now();
        dev.submit_batch(&[async_op]).unwrap();
        assert!(t0.elapsed() < exec);
        let busy = dev.submit_batch(&[async_op]).unwrap_err();
        assert!(matches!(busy, IoctlError::Sys { errno, .. } if errno == libc::EBUSY));
        assert!(dev.dma_write(ARIES_DRAM_BASE_ADDR, &[7; 64]).is_err());
        dev.wait_done(sel, 10_000).unwrap();
        assert!(t0.elapsed() >= exec);
        dev.dma_write(ARIES_DRAM_BASE_ADDR, &[7; 64]).unwrap();

        // A blocking submit waits for its own dispatch before returning.
        let t1 = Instant::now();
        let blocking = CqBatchOp {
            flags: ARIES_OPEN_OP_WAIT_DONE,
            ..async_op
        };
        dev.submit_batch(&[blocking]).unwrap();
        assert!(t1.elapsed() >= exec);
        dev.dma_write(ARIES_DRAM_BASE_ADDR, &[9; 64]).unwrap();
    }

    #[test]
    fn non_strict_model_allows_dma_while_cores_execute() {
        let dev = locked_mock();
        dev.set_exec_model(Duration::from_millis(5), false);
        let sel = CoreSelection::from_bitmask(0b10);
        dev.post_infer(sel).unwrap();
        dev.dma_write(ARIES_DRAM_BASE_ADDR, &[3; 16]).unwrap();
        dev.wait_done(sel, 100).unwrap();
        dev.post_infer(sel).unwrap();
        dev.wait_done(sel, 100).unwrap();
    }
}
