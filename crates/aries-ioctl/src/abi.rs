// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Binary-compatible UAPI structs and ioctl numbers matching the public
//! `mobilint-aries-driver` 1.15 kernel ABI and `aries_open_uapi.h` `FAST_ABI v1`.

use serde::{Deserialize, Serialize};

pub const ARIES_IOC_MAGIC: u32 = b'A' as u32;
pub const ARIES_NUM_CLUSTERS: usize = 2;
pub const ARIES_NUM_CORES: usize = 5;
pub const ARIES_NUM_ALL_CORES: usize = ARIES_NUM_CLUSTERS * ARIES_NUM_CORES;
pub const TOTAL_TIME_QUEUE_ENTRIES: usize = 128;
pub const ARIES_OPEN_MAX_BATCH_OPS: usize = 32;

pub const ARIES_DRAM_BASE_ADDR: u64 = 0x8_0000_0000;
pub const ARIES_DRAM_BANK_SIZE: u64 = 0x1_0000_0000;
pub const ARIES_INTERNAL_START: u64 = 0x1_0000_0000;
pub const ARIES_INTERNAL_END: u64 = 0x1_2000_0000;
/// NPU register word with one completion bit per core: a core's bit flips each time a dispatch
/// on it completes. The open driver compares it with its last value to mark cores done.
pub const ARIES_REG_NPU_DONE_TOGGLE: u64 = 0x0_1030_207C;

pub const DMA_BIDIRECTIONAL: u32 = 0;
pub const DMA_TO_DEVICE: u32 = 1;
pub const DMA_FROM_DEVICE: u32 = 2;

pub const ARIES_OPEN_FAST_ABI_VERSION: u32 = 1;
pub const ARIES_OPEN_FEAT_POLLED_DMA: u64 = 1 << 0;
pub const ARIES_OPEN_FEAT_BATCH_CQ: u64 = 1 << 1;
pub const ARIES_OPEN_FEAT_HWMON: u64 = 1 << 2;
pub const ARIES_OPEN_FEAT_MSIX_MULTI: u64 = 1 << 3;
pub const ARIES_OPEN_FEAT_HOTPLUG_SAFE: u64 = 1 << 4;

pub const ARIES_OPEN_OP_USE_CQ: u32 = 1 << 0;
pub const ARIES_OPEN_OP_WAIT_DONE: u32 = 1 << 1;

pub const ARIES_OPEN_DMA_FORCE_IRQ: u32 = 1 << 0;
pub const ARIES_OPEN_DMA_FORCE_POLL: u32 = 1 << 1;

// Linux asm-generic/ioctl.h encoding
const IOC_NONE: u32 = 0;
const IOC_WRITE: u32 = 1;
const IOC_READ: u32 = 2;
const IOC_NRSHIFT: u32 = 0;
const IOC_TYPESHIFT: u32 = 8;
const IOC_SIZESHIFT: u32 = 16;
const IOC_DIRSHIFT: u32 = 30;

pub const fn ioc(dir: u32, ty: u32, nr: u32, size: usize) -> u32 {
    (dir << IOC_DIRSHIFT)
        | (ty << IOC_TYPESHIFT)
        | (nr << IOC_NRSHIFT)
        | ((size as u32) << IOC_SIZESHIFT)
}

pub const fn io(ty: u32, nr: u32) -> u32 {
    ioc(IOC_NONE, ty, nr, 0)
}

pub const fn ior<T>(ty: u32, nr: u32) -> u32 {
    ioc(IOC_READ, ty, nr, std::mem::size_of::<T>())
}

pub const fn iow<T>(ty: u32, nr: u32) -> u32 {
    ioc(IOC_WRITE, ty, nr, std::mem::size_of::<T>())
}

pub const fn iowr<T>(ty: u32, nr: u32) -> u32 {
    ioc(IOC_READ | IOC_WRITE, ty, nr, std::mem::size_of::<T>())
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DriverInfoRaw {
    pub card: [u32; 4],
    pub pcie: [u32; 4],
    pub driver: [u32; 8],
    pub slot: [u32; 4],
    pub reserved: [u32; 12],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DriverInfo {
    pub vendor_id: u16,
    pub device_id: u16,
    pub subsystem_vendor_id: u16,
    pub subsystem_device_id: u16,
    pub device_index: u8,
    pub dram_gb: u32,
    pub pcie_gen: u8,
    pub pcie_lanes: u8,
    pub driver_version: String,
    pub active_fds: u16,
    pub monitor_fds: u16,
}

impl DriverInfoRaw {
    pub fn decode(&self) -> DriverInfo {
        let vid = (self.card[0] & 0xFFFF) as u16;
        let did = ((self.card[0] >> 16) & 0xFFFF) as u16;
        let svid = (self.card[1] & 0xFFFF) as u16;
        let sdid = ((self.card[1] >> 16) & 0xFFFF) as u16;
        let dram_type = (self.card[1] >> 16) & 0x7;
        let device_index = (self.card[2] & 0xFF) as u8;
        let pcie_gen = (self.pcie[0] & 0xFF) as u8;
        let pcie_lanes = ((self.pcie[0] >> 8) & 0xFF) as u8;
        let drv_maj = (self.driver[0] & 0xFFFF) as u16;
        let drv_min = ((self.driver[0] >> 16) & 0xFFFF) as u16;
        let drv_patch = (self.driver[1] & 0xFFFF) as u16;
        let active_fds = (self.driver[4] & 0xFFFF) as u16;
        let monitor_fds = ((self.driver[4] >> 16) & 0xFFFF) as u16;

        DriverInfo {
            vendor_id: vid,
            device_id: did,
            subsystem_vendor_id: svid,
            subsystem_device_id: sdid,
            device_index,
            dram_gb: 1u32 << (dram_type + 1),
            pcie_gen,
            pcie_lanes,
            driver_version: format!("{drv_maj}.{drv_min}.{drv_patch}"),
            active_fds,
            monitor_fds,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoreSelection {
    pub cores: [bool; ARIES_NUM_ALL_CORES],
}

impl CoreSelection {
    pub fn none() -> Self {
        Self {
            cores: [false; ARIES_NUM_ALL_CORES],
        }
    }

    pub fn single_any() -> Self {
        let mut s = Self::none();
        for idx in [1, 2, 3, 4, 6, 7, 8, 9] {
            s.cores[idx] = true;
        }
        s
    }

    pub fn single_core(seq: usize) -> Self {
        let mut s = Self::none();
        if seq < ARIES_NUM_ALL_CORES {
            s.cores[seq] = true;
        }
        s
    }

    pub fn cluster(cluster_idx: usize) -> Self {
        let mut s = Self::none();
        let base = if cluster_idx == 0 { 0 } else { 5 };
        for slot in s.cores.iter_mut().skip(base).take(ARIES_NUM_CORES) {
            *slot = true;
        }
        s
    }

    pub fn all() -> Self {
        Self {
            cores: [true; ARIES_NUM_ALL_CORES],
        }
    }

    pub fn to_bitmask(&self) -> u32 {
        let mut mask = 0u32;
        for (i, &en) in self.cores.iter().enumerate() {
            if en {
                mask |= 1u32 << i;
            }
        }
        mask
    }

    pub fn from_bitmask(mask: u32) -> Self {
        let mut s = Self::none();
        for (i, slot) in s.cores.iter_mut().enumerate() {
            *slot = (mask & (1u32 << i)) != 0;
        }
        s
    }

    pub fn count(&self) -> usize {
        self.cores.iter().filter(|&&b| b).count()
    }
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LockCoreMode {
    Single = 0,
    Cluster = 1,
    All = 2,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CoreSelectionWithMode {
    pub selection: CoreSelection,
    pub mode: u32,
    pub last_lock_count: u64,
    pub current_lock_count: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CoreSelectionWithTimeout {
    pub selection: CoreSelection,
    pub timeout_ms: libc::c_long,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CoreSelectionWithValue {
    pub selection: CoreSelection,
    pub value: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct TimeEst {
    pub begin_time_us: i64,
    pub end_time_us: i64,
    pub pid: libc::c_int,
    pub _pad: libc::c_int,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CoreMonitorReq {
    pub npu_ts_us: *mut TimeEst,
    pub idx_head: [libc::c_int; ARIES_NUM_ALL_CORES],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct ProcessInfo {
    pub pid: libc::c_int,
    pub count: libc::c_int,
    pub mem_used: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SnapshotResult {
    pub eos: bool,
    pub info: ProcessInfo,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AriesMemory {
    pub handle: *mut libc::c_void,
    pub phy_addr: u64,
    pub byte_size: u64,
    pub byte_alignment_bits: u32,
    pub hash_code: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AriesDmaMemory {
    pub handle: *mut libc::c_void,
    pub user_ptr: u64,
    pub byte_size: u64,
    pub direction: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AriesDmaJob {
    pub handle: *mut libc::c_void,
    pub phy_addr: u64,
    pub user_ptr: u64,
    pub byte_size: u64,
    pub byte_offset: u32,
    pub direction: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct FastInfo {
    pub abi_version: u32,
    pub poll_dma_threshold: u32,
    pub feature_flags: u64,
    pub msi_vectors: u32,
    pub ddr_banks: u32,
    pub ddr_total_bytes: u64,
    pub ddr_free_bytes: u64,
    pub active_fds: u32,
    pub monitor_fds: u32,
    pub hwmon_registered: u32,
    /// Maximum DMA registration and transaction size, or zero on older drivers.
    pub max_dma_bytes: u32,
    pub reserved: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DmaPollJob {
    pub phy_addr: u64,
    pub user_ptr: u64,
    pub byte_size: u64,
    pub byte_offset: u32,
    pub direction: u32,
    pub poll_timeout_us: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct CqBatchOp {
    pub core_mask: u32,
    pub cq_value: u32,
    pub flags: u32,
    pub timeout_ms: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CqBatch {
    pub count: u32,
    pub submitted: u32,
    pub flags: u32,
    pub reserved: u32,
    pub ops: [CqBatchOp; ARIES_OPEN_MAX_BATCH_OPS],
}

impl Default for CqBatch {
    fn default() -> Self {
        Self {
            count: 0,
            submitted: 0,
            flags: 0,
            reserved: 0,
            ops: [CqBatchOp::default(); ARIES_OPEN_MAX_BATCH_OPS],
        }
    }
}

// Standard ioctl command codes
pub const ARIES_IOC_DRIVER_INFO: u32 = ior::<DriverInfoRaw>(ARIES_IOC_MAGIC, 1);
pub const ARIES_IOC_POST_INFER: u32 = iow::<CoreSelection>(ARIES_IOC_MAGIC, 4);
pub const ARIES_IOC_WAIT_DONE: u32 = iow::<CoreSelectionWithTimeout>(ARIES_IOC_MAGIC, 5);
pub const ARIES_IOC_GET_SIGNAL_TYPE: u32 = io(ARIES_IOC_MAGIC, 6);
pub const ARIES_IOC_GET_TEMPERATURE: u32 = io(ARIES_IOC_MAGIC, 7);
pub const ARIES_IOC_GET_CLOCK_NPU: u32 = io(ARIES_IOC_MAGIC, 8);
pub const ARIES_IOC_GET_CLOCK_NOC: u32 = io(ARIES_IOC_MAGIC, 9);
pub const ARIES_IOC_GET_CRC: u32 = io(ARIES_IOC_MAGIC, 11);
pub const ARIES_IOC_GET_TOTAL_POWER: u32 = io(ARIES_IOC_MAGIC, 14);
pub const ARIES_IOC_GET_TOTAL_CURRENT: u32 = io(ARIES_IOC_MAGIC, 15);
pub const ARIES_IOC_GET_EXTRA_POWER: u32 = io(ARIES_IOC_MAGIC, 16);
pub const ARIES_IOC_GET_EXTRA_CURRENT: u32 = io(ARIES_IOC_MAGIC, 17);
pub const ARIES_IOC_GET_MONITOR_INFO: u32 = iowr::<CoreMonitorReq>(ARIES_IOC_MAGIC, 23);
pub const ARIES_IOC_POST_INFER_CQ: u32 = iow::<CoreSelectionWithValue>(ARIES_IOC_MAGIC, 24);
pub const ARIES_IOC_GET_FD_COUNT: u32 = io(ARIES_IOC_MAGIC, 25);
pub const ARIES_IOC_SET_PMIC_ID: u32 = io(ARIES_IOC_MAGIC, 28);
pub const ARIES_IOC_GET_PMIC_ID: u32 = io(ARIES_IOC_MAGIC, 29);
pub const ARIES_IOC_GET_EXTRA_VOLTAGE: u32 = io(ARIES_IOC_MAGIC, 30);
pub const ARIES_IOC_GET_TOTAL_VOLTAGE: u32 = io(ARIES_IOC_MAGIC, 31);
pub const ARIES_IOC_GET_FAN_DUTY: u32 = io(ARIES_IOC_MAGIC, 32);
pub const ARIES_IOC_LOCK_CORES: u32 = iowr::<CoreSelectionWithMode>(ARIES_IOC_MAGIC, 33);
pub const ARIES_IOC_UNLOCK_CORES: u32 = iow::<CoreSelection>(ARIES_IOC_MAGIC, 34);
pub const ARIES_IOC_ALLOC_NPU_DDR: u32 = iowr::<AriesMemory>(ARIES_IOC_MAGIC, 35);
pub const ARIES_IOC_FREE_NPU_DDR: u32 = iow::<AriesMemory>(ARIES_IOC_MAGIC, 36);
pub const ARIES_IOC_CAPTURE_SNAPSHOT: u32 = io(ARIES_IOC_MAGIC, 37);
pub const ARIES_IOC_RELEASE_SNAPSHOT: u32 = io(ARIES_IOC_MAGIC, 38);
pub const ARIES_IOC_READ_SNAPSHOT: u32 = ior::<SnapshotResult>(ARIES_IOC_MAGIC, 39);
pub const ARIES_IOC_GET_TEMPERATURE_MISC: u32 = io(ARIES_IOC_MAGIC, 40);
pub const ARIES_IOC_GET_CHIP_ID: u32 = io(ARIES_IOC_MAGIC, 41);
pub const ARIES_IOC_DMA_ALLOC: u32 = iow::<AriesDmaMemory>(ARIES_IOC_MAGIC, 42);
pub const ARIES_IOC_DMA_FREE: u32 = iow::<AriesDmaMemory>(ARIES_IOC_MAGIC, 43);
pub const ARIES_IOC_DMA_TRANSACTION: u32 = iow::<AriesDmaJob>(ARIES_IOC_MAGIC, 44);

// Open FAST_ABI v1 ioctl command codes
pub const ARIES_OPEN_IOC_FAST_INFO: u32 = ior::<FastInfo>(ARIES_IOC_MAGIC, 0x80);
pub const ARIES_OPEN_IOC_DMA_POLL: u32 = iow::<DmaPollJob>(ARIES_IOC_MAGIC, 0x81);
pub const ARIES_OPEN_IOC_SUBMIT_BATCH: u32 = iowr::<CqBatch>(ARIES_IOC_MAGIC, 0x82);

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn uapi_struct_sizes_match_kernel_abi() {
        assert_eq!(size_of::<DriverInfoRaw>(), 128);
        assert_eq!(size_of::<CoreSelection>(), 10);
        assert_eq!(size_of::<TimeEst>(), 24);
        assert_eq!(size_of::<ProcessInfo>(), 16);
        assert_eq!(size_of::<SnapshotResult>(), 24);
        assert_eq!(size_of::<CoreMonitorReq>(), 48);
        assert_eq!(size_of::<AriesMemory>(), 32);
        assert_eq!(size_of::<AriesDmaMemory>(), 32);
        assert_eq!(size_of::<AriesDmaJob>(), 40);
        assert_eq!(size_of::<FastInfo>(), 72);
        assert_eq!(std::mem::offset_of!(FastInfo, max_dma_bytes), 52);
        assert_eq!(size_of::<DmaPollJob>(), 40);
        assert_eq!(size_of::<CqBatchOp>(), 16);
        assert_eq!(size_of::<CqBatch>(), 16 + 16 * 32);
    }
}
