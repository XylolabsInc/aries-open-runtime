// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Full in-process `MockDevice` backend simulating Mobilint ARIES / MLA100 silicon.

use crate::abi::*;
use crate::device::{AriesDevice, CoreLockGrant, HardwareTelemetry};
use crate::error::{IoctlError, Result};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

/// Sparse byte-backed simulated NPU memory (DDR + internal IMEM).
#[derive(Default)]
pub struct MockMemorySpace {
    regions: BTreeMap<u64, Vec<u8>>,
}

impl MockMemorySpace {
    pub fn write(&mut self, addr: u64, src: &[u8]) {
        if src.is_empty() {
            return;
        }
        // Check if write falls inside an existing region
        if let Some((&base, buf)) = self.regions.range_mut(..=addr).next_back() {
            let rel = (addr - base) as usize;
            if rel + src.len() <= buf.len() {
                buf[rel..rel + src.len()].copy_from_slice(src);
                return;
            }
        }
        self.regions.insert(addr, src.to_vec());
    }

    pub fn read(&self, addr: u64, dst: &mut [u8]) {
        if dst.is_empty() {
            return;
        }
        dst.fill(0);
        if let Some((&base, buf)) = self.regions.range(..=addr).next_back() {
            let rel = (addr - base) as usize;
            if rel < buf.len() {
                let avail = (buf.len() - rel).min(dst.len());
                dst[..avail].copy_from_slice(&buf[rel..rel + avail]);
            }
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
            infer_count: 0,
            cq_infer_count: 0,
            batch_submits: 0,
            core_infer_counts: [0; ARIES_NUM_ALL_CORES],
        }
    }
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
    telemetry: HardwareTelemetry,
    stats: MockStats,
    hook: Option<MockComputeHook>,
}

/// Complete simulated Mobilint ARIES / MLA100 card (2 clusters x 5 cores, 16 GiB DDR default).
pub struct MockDevice {
    state: Mutex<MockState>,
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
                hook: None,
            }),
        }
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
}

impl Default for MockDevice {
    fn default() -> Self {
        Self::new()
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
            driver_version: "1.15.0-open1-mock".to_owned(),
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
            max_dma_bytes: 256 * 1024 * 1024,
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
        let Some(size) = st.allocs.remove(&phy_addr) else {
            return Err(IoctlError::NotAllocated { addr: phy_addr });
        };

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
        let mut st = self.state.lock().expect("mock lock");
        st.mem.write(npu_phy_addr, src);
        st.stats.dma_writes += 1;
        st.stats.dma_bytes_written += src.len() as u64;
        if src.len() <= st.poll_threshold as usize {
            st.stats.dma_polled_ops += 1;
        } else {
            st.stats.dma_irq_ops += 1;
        }
        Ok(())
    }

    fn dma_read(&self, npu_phy_addr: u64, dst: &mut [u8]) -> Result<()> {
        let mut st = self.state.lock().expect("mock lock");
        st.mem.read(npu_phy_addr, dst);
        st.stats.dma_reads += 1;
        st.stats.dma_bytes_read += dst.len() as u64;
        if dst.len() <= st.poll_threshold as usize {
            st.stats.dma_polled_ops += 1;
        } else {
            st.stats.dma_irq_ops += 1;
        }
        Ok(())
    }

    fn dma_write_fast(&self, npu_phy_addr: u64, src: &[u8], _poll_timeout_us: u32) -> Result<()> {
        let mut st = self.state.lock().expect("mock lock");
        st.mem.write(npu_phy_addr, src);
        st.stats.dma_writes += 1;
        st.stats.dma_bytes_written += src.len() as u64;
        st.stats.dma_polled_ops += 1;
        Ok(())
    }

    fn dma_read_fast(
        &self,
        npu_phy_addr: u64,
        dst: &mut [u8],
        _poll_timeout_us: u32,
    ) -> Result<()> {
        let mut st = self.state.lock().expect("mock lock");
        st.mem.read(npu_phy_addr, dst);
        st.stats.dma_reads += 1;
        st.stats.dma_bytes_read += dst.len() as u64;
        st.stats.dma_polled_ops += 1;
        Ok(())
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
                let Some(idx) = (0..ARIES_NUM_ALL_CORES)
                    .find(|&i| requested.cores[i] && !st.locked_cores[i])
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

    fn wait_done(&self, _selection: CoreSelection, _timeout_ms: u64) -> Result<()> {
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
}
