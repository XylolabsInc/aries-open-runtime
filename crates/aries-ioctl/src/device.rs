// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Hardware-agnostic trait for ARIES device backends (`LinuxDevice` and `MockDevice`).

use crate::abi::{
    CoreSelection, CqBatchOp, DriverInfo, FastInfo, LockCoreMode, ProcessInfo,
};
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
}
