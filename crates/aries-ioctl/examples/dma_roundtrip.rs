// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Large-buffer DMA round trip on silicon or the mock. NPU DDR is freed on exit.

use aries_ioctl::{AriesDevice, LinuxDevice, MockDevice};
use std::error::Error;

struct DeviceAllocation<'a> {
    device: &'a dyn AriesDevice,
    address: u64,
}

impl Drop for DeviceAllocation<'_> {
    fn drop(&mut self) {
        if let Err(err) = self.device.free_ddr(self.address) {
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
    let address = device.alloc_ddr(u64::try_from(size)?, 16, None)?;
    let _allocation = DeviceAllocation {
        device: device.as_ref(),
        address,
    };
    let mut input = Vec::new();
    input.try_reserve_exact(size)?;
    for i in 0..size {
        input.push(((i.wrapping_mul(37) ^ (i >> 12) ^ (i >> 21)) % 251) as u8);
    }
    device.dma_write(address, &input)?;

    let window = size.min(8 * 1024 * 1024);
    let mut output = vec![0u8; window];
    for (index, expected) in input.chunks(window).enumerate() {
        let readback = &mut output[..expected.len()];
        device.dma_read(address + (index * window) as u64, readback)?;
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
