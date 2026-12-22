// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Safe Rust ioctl/mmap wrappers for `aries_open.ko` and complete `MockDevice` simulator.

pub mod abi;
pub mod device;
pub mod error;
pub mod linux;
pub mod mock;
mod transfer;

pub use abi::*;
pub use device::{AriesDevice, CoreLockGrant, DmaDirection, HardwareTelemetry};
pub use error::{IoctlError, Result};
pub use linux::LinuxDevice;
#[cfg(target_os = "linux")]
pub use linux::MappedBarWindow;
pub use mock::{MockComputeHook, MockDevice, MockMemorySpace, MockStats};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mock_ddr_alloc_coalesce_and_dma_roundtrip() {
        let dev = MockDevice::new();
        let a = dev.alloc_ddr(4096, 12, None).expect("alloc a");
        let b = dev.alloc_ddr(8192, 12, None).expect("alloc b");
        assert_eq!(a % 4096, 0);
        assert_eq!(b % 4096, 0);
        assert_ne!(a, b);

        let payload: Vec<u8> = (0..4096).map(|i| (i & 0xFF) as u8).collect();
        dev.dma_write_fast(a, &payload, 5000).expect("dma write");
        let mut readback = vec![0u8; 4096];
        dev.dma_read_fast(a, &mut readback, 5000).expect("dma read");
        assert_eq!(payload, readback);

        dev.free_ddr(a).expect("free a");
        dev.free_ddr(b).expect("free b");
        assert_eq!(dev.active_ddr_allocations(), 0);
        let fi = dev.fast_info().unwrap().unwrap();
        assert_eq!(fi.ddr_free_bytes, fi.ddr_total_bytes);
    }

    #[test]
    fn mock_core_locking_and_batch_cq() {
        let dev = MockDevice::new();
        let grant = dev
            .lock_cores(CoreSelection::cluster(0), LockCoreMode::Cluster)
            .expect("lock cluster 0");
        assert_eq!(grant.selection, CoreSelection::cluster(0));

        // Locking all cores while cluster 0 is held must fail with CoreBusy
        assert!(matches!(
            dev.lock_cores(CoreSelection::all(), LockCoreMode::All),
            Err(IoctlError::CoreBusy)
        ));

        let ops = [
            CqBatchOp {
                core_mask: CoreSelection::single_core(0).to_bitmask(),
                cq_value: 0x100,
                flags: ARIES_OPEN_OP_USE_CQ | ARIES_OPEN_OP_WAIT_DONE,
                timeout_ms: 1000,
            },
            CqBatchOp {
                core_mask: CoreSelection::single_core(0).to_bitmask(),
                cq_value: 0x200,
                flags: ARIES_OPEN_OP_USE_CQ | ARIES_OPEN_OP_WAIT_DONE,
                timeout_ms: 1000,
            },
        ];
        let submitted = dev.submit_batch(&ops).expect("batch submit");
        assert_eq!(submitted, 2);
        assert_eq!(dev.stats().cq_infer_count, 2);
        assert_eq!(dev.stats().batch_submits, 1);

        dev.unlock_cores(grant.selection).expect("unlock cluster 0");
    }
}

/// `CLOCK_MONOTONIC` in seconds: the clock of Python's `time.monotonic()` on Linux.
pub fn monotonic_seconds() -> f64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid timespec for the call to fill.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec as f64 + ts.tv_nsec as f64 / 1e9
}
