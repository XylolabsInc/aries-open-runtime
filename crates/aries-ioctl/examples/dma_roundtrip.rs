// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Large-buffer DMA round trip on silicon or the mock.

use aries_ioctl::{AriesDevice, IoctlError, LinuxDevice, MockDevice};
use std::error::Error;

struct DeviceAllocation<'a> {
    device: &'a dyn AriesDevice,
    address: u64,
    keep: bool,
}

impl DeviceAllocation<'_> {
    fn transfer(
        &mut self,
        f: impl FnOnce(&dyn AriesDevice) -> aries_ioctl::Result<()>,
    ) -> aries_ioctl::Result<()> {
        // Keep the allocation if DMA unwinds before reporting its outcome.
        self.keep = true;
        let result = f(self.device);
        self.keep = result.as_ref().is_err_and(IoctlError::dma_uncertain);
        result
    }
}

impl Drop for DeviceAllocation<'_> {
    fn drop(&mut self) {
        if !self.keep
            && let Err(err) = self.device.free_ddr(self.address)
        {
            eprintln!("failed to free NPU DDR at 0x{:x}: {err}", self.address);
        }
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("usage: dma_roundtrip DEVICE BYTES")?;
    let size: usize = args
        .next()
        .ok_or("usage: dma_roundtrip DEVICE BYTES")?
        .parse()?;
    if size == 0 || args.next().is_some() {
        return Err("usage: dma_roundtrip DEVICE BYTES (BYTES must be nonzero)".into());
    }

    let device: Box<dyn AriesDevice> = if path == "--mock" {
        let mock = MockDevice::new();
        mock.set_dma_limits(65_536, 262_144, None, 0)?;
        Box::new(mock)
    } else {
        Box::new(LinuxDevice::open(path, false)?)
    };
    roundtrip(device.as_ref(), size)
}

fn roundtrip(device: &dyn AriesDevice, size: usize) -> Result<(), Box<dyn Error>> {
    let address = device.alloc_ddr(u64::try_from(size)?, 16, None)?;
    let mut allocation = DeviceAllocation {
        device,
        address,
        keep: false,
    };
    let mut input = Vec::new();
    input.try_reserve_exact(size)?;
    for i in 0..size {
        input.push(((i.wrapping_mul(37) ^ (i >> 12) ^ (i >> 21)) % 251) as u8);
    }
    allocation.transfer(|device| device.dma_write(address, &input))?;

    let window = size.min(8 * 1024 * 1024);
    let mut output = vec![0u8; window];
    for (index, expected) in input.chunks(window).enumerate() {
        let readback = &mut output[..expected.len()];
        allocation
            .transfer(|device| device.dma_read(address + (index * window) as u64, readback))?;
        if readback != expected {
            let difference = readback
                .iter()
                .zip(expected)
                .position(|(a, b)| a != b)
                .unwrap();
            return Err(format!(
                "DMA readback differs at byte {}",
                index * window + difference
            )
            .into());
        }
    }
    println!("DMA round trip verified {size} bytes at 0x{address:x}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_dma_fault(completed: usize) {
        for (uncertain, panic) in [(false, false), (true, false), (true, true)] {
            let mock = MockDevice::with_strict_dma();
            if panic {
                mock.panic_dma_after(completed);
            } else if uncertain {
                mock.fail_dma_stop_after(completed);
            } else {
                mock.timeout_dma_after(completed);
            }
            let result = std::panic::catch_unwind(|| roundtrip(&mock, 64));
            if panic {
                let payload = result.unwrap_err();
                assert_eq!(
                    payload.downcast_ref::<&str>().copied(),
                    Some("mock panic with DMA in flight")
                );
            } else {
                let error = result.unwrap().unwrap_err();
                assert_eq!(
                    error.downcast_ref::<IoctlError>().unwrap().dma_uncertain(),
                    uncertain
                );
            }
            let stats = mock.stats();
            assert_eq!(stats.dma_inflight, usize::from(uncertain));
            assert_eq!(stats.dma_writes, completed as u64);
            assert_eq!(mock.ddr_free_attempts(), u64::from(!uncertain));
            assert_eq!(stats.ddr_free_count, u64::from(!uncertain));
        }
    }

    #[test]
    fn dma_fault_roundtrip_write() {
        assert_dma_fault(0);
    }

    #[test]
    fn dma_fault_roundtrip_read() {
        assert_dma_fault(1);
    }
}
