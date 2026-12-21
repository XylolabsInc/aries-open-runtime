// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Hardware-agnostic trait for ARIES device backends (`LinuxDevice` and `MockDevice`).

use crate::abi::{CoreSelection, CqBatchOp, DriverInfo, FastInfo, LockCoreMode, ProcessInfo};
use crate::error::Result;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DmaDirection {
    Bidirectional,
    ToDevice,
    FromDevice,
}

impl DmaDirection {
    pub fn as_u32(self) -> u32 {
        match self {
            Self::Bidirectional => crate::abi::DMA_BIDIRECTIONAL,
            Self::ToDevice => crate::abi::DMA_TO_DEVICE,
            Self::FromDevice => crate::abi::DMA_FROM_DEVICE,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareTelemetry {
    pub temperature_c: i32,
    pub temperature_misc_c: i32,
    pub total_power_mw: i32,
    pub total_voltage_mv: i32,
    pub total_current_ma: i32,
    pub extra_power_mw: i32,
    pub extra_voltage_mv: i32,
    pub extra_current_ma: i32,
    pub npu_clock_mhz: i32,
    pub noc_clock_mhz: i32,
    pub fan_duty_percent: i32,
    pub chip_id: i32,
    pub fw_crc: u32,
    pub active_fds: i32,
}

#[derive(Debug, Clone, Copy)]
pub struct CoreLockGrant {
    pub selection: CoreSelection,
    pub last_lock_count: u64,
    pub current_lock_count: u64,
}

/// Safe Rust interface implemented by both `/dev/aries*` and `MockDevice`.
pub trait AriesDevice: Send + Sync {
    fn backend_name(&self) -> &'static str;

    fn driver_info(&self) -> Result<DriverInfo>;

    fn fast_info(&self) -> Result<Option<FastInfo>>;

    fn telemetry(&self) -> Result<HardwareTelemetry>;

    fn alloc_ddr(&self, byte_size: u64, align_log2: u8, fixed_addr: Option<u64>) -> Result<u64>;

    fn free_ddr(&self, phy_addr: u64) -> Result<()>;

    fn dma_write(&self, npu_phy_addr: u64, src: &[u8]) -> Result<()>;

    fn dma_read(&self, npu_phy_addr: u64, dst: &mut [u8]) -> Result<()>;

    /// Write via `FAST_ABI` polled DMA when supported, falling back cleanly to standard DMA.
    fn dma_write_fast(&self, npu_phy_addr: u64, src: &[u8], poll_timeout_us: u32) -> Result<()> {
        let _ = poll_timeout_us;
        self.dma_write(npu_phy_addr, src)
    }

    /// Read via `FAST_ABI` polled DMA when supported, falling back cleanly to standard DMA.
    fn dma_read_fast(&self, npu_phy_addr: u64, dst: &mut [u8], poll_timeout_us: u32) -> Result<()> {
        let _ = poll_timeout_us;
        self.dma_read(npu_phy_addr, dst)
    }

    /// Pin a reusable host DMA buffer once via `ARIES_IOC_DMA_ALLOC`.
    fn dma_pin(&self, user_ptr: u64, byte_size: u64, direction: DmaDirection) -> Result<()> {
        let _ = (user_ptr, byte_size, direction);
        Ok(())
    }

    /// Unpin a previously pinned host DMA buffer via `ARIES_IOC_DMA_FREE`.
    fn dma_unpin(&self, user_ptr: u64, byte_size: u64, direction: DmaDirection) -> Result<()> {
        let _ = (user_ptr, byte_size, direction);
        Ok(())
    }

    /// Notify backends that check host lifetimes before returning DMA storage to the allocator
    /// or reusing it for another registration. An attempted DMA_FREE alone does not imply this.
    fn dma_host_release(&self, _user_ptr: u64, _byte_size: usize) {}

    /// Transfer from a pre-pinned host buffer to NPU DDR without per-transfer pinning.
    fn dma_write_pinned(
        &self,
        npu_phy_addr: u64,
        pinned_base_ptr: u64,
        byte_offset: u32,
        src: &[u8],
    ) -> Result<()> {
        let _ = (pinned_base_ptr, byte_offset);
        self.dma_write(npu_phy_addr, src)
    }

    /// Transfer from NPU DDR into a pre-pinned host buffer without per-transfer pinning.
    fn dma_read_pinned(
        &self,
        npu_phy_addr: u64,
        pinned_base_ptr: u64,
        byte_offset: u32,
        dst: &mut [u8],
    ) -> Result<()> {
        let _ = (pinned_base_ptr, byte_offset);
        self.dma_read(npu_phy_addr, dst)
    }

    fn lock_cores(&self, requested: CoreSelection, mode: LockCoreMode) -> Result<CoreLockGrant>;

    fn unlock_cores(&self, selection: CoreSelection) -> Result<()>;

    fn post_infer(&self, selection: CoreSelection) -> Result<()>;

    fn post_infer_cq(&self, selection: CoreSelection, cq_value: u32) -> Result<()>;

    fn wait_done(&self, selection: CoreSelection, timeout_ms: u64) -> Result<()>;

    fn submit_batch(&self, ops: &[CqBatchOp]) -> Result<u32> {
        let mut submitted = 0u32;
        for op in ops {
            let sel = CoreSelection::from_bitmask(op.core_mask);
            if (op.flags & crate::abi::ARIES_OPEN_OP_USE_CQ) != 0 {
                self.post_infer_cq(sel, op.cq_value)?;
            } else {
                self.post_infer(sel)?;
            }
            submitted += 1;
            if (op.flags & crate::abi::ARIES_OPEN_OP_WAIT_DONE) != 0 {
                let timeout = if op.timeout_ms == 0 {
                    5000
                } else {
                    u64::from(op.timeout_ms)
                };
                self.wait_done(sel, timeout)?;
            }
        }
        Ok(submitted)
    }

    fn process_snapshots(&self) -> Result<Vec<ProcessInfo>>;

    /// Read a 32-bit device register at NPU physical address `phys_off` (BAR2/BAR4).
    fn reg_read32(&self, phys_off: u64) -> Result<u32> {
        let _ = phys_off;
        Ok(0)
    }

    /// Read [`crate::abi::ARIES_REG_NPU_DONE_TOGGLE`] without a system call, when the backend
    /// maps it. `Ok(None)` means there is no such path, and callers rely on [`Self::wait_done`].
    /// The read has no side effect: the driver keeps its own copy of the last value.
    fn read_done_toggle(&self) -> Result<Option<u32>> {
        Ok(None)
    }

    /// Write a 32-bit device register at NPU physical address `phys_off` (BAR2/BAR4).
    fn reg_write32(&self, phys_off: u64, val: u32) -> Result<()> {
        let _ = (phys_off, val);
        Ok(())
    }

    /// Write 32-bit aligned words directly to a cached BAR4 WC `mmap` page when supported.
    /// Returns `Ok(true)` if written via BAR4 MMIO or `Ok(false)` to fall back to DMA.
    fn bar4_write_cached(&self, phys_addr: u64, data: &[u8]) -> Result<bool> {
        let _ = (phys_addr, data);
        Ok(false)
    }

    /// Write a batch of `(phys_addr, val)` 32-bit BAR4 words using cached WC `mmap` pages,
    /// coalescing into a single WC fence and at most one PCIe readback per cluster.
    /// Returns `Ok(true)` if all writes completed via BAR4 MMIO or `Ok(false)` to fall back.
    fn bar4_write_regs_batch(&self, writes: &[(u64, u32)]) -> Result<bool> {
        let _ = writes;
        Ok(false)
    }

    /// Write a batch of 32-bit aligned `(phys_addr, bytes)` BAR4 blocks (e.g. multi-cluster IMEM
    /// bootstraps) using cached WC `mmap` pages with a single WC fence and at most one PCIe
    /// readback per touched cluster.
    /// Returns `Ok(true)` if all blocks were written via BAR4 MMIO or `Ok(false)` to fall back.
    fn bar4_write_blocks_batch(&self, writes: &[(u64, &[u8])]) -> Result<bool> {
        let _ = writes;
        Ok(false)
    }
}
