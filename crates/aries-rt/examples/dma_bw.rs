// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Host <-> NPU DDR DMA bandwidth through the runtime's pinned-buffer path. No NPU program runs.
//!
//! usage: `dma_bw DEVICE|--mock ITERS`
//!
//! For each transfer size, the bench allocates two DDR regions (`A`, `B`) of that size and pins
//! host buffers with [`PinnedHostBuffer`], the same exact-size pins `SharedIoArena` uses. Set
//! `ARIES_NO_CHUNKED_POLL=1` to pin each buffer as one registration instead of 64 KiB polled
//! chunks. Cases, each `ITERS` timed transfers after one untimed warm-up:
//!
//! - `w1` / `r1`: one thread writes the whole buffer to `A`, then reads it back from `A`.
//! - `w2` / `r2`: two threads, each with its own pinned buffer, move one page-aligned half of the
//!   buffer to or from its own half of `A` at the same time.
//! - `wr`: one thread writes the buffer to `A` while another reads `B` (in plus out together).
//!
//! Every case ends with a read-back of `A` (and `B` for `wr`) compared byte for byte with what
//! was written, and the read buffer is poisoned before each read case. A final untimed check
//! writes 8 different patterns through the whole and the half buffers, reading each back before
//! the next, so a skipped transfer cannot pass. Any mismatch exits nonzero before the next size.

use aries_ioctl::{AriesDevice, DmaDirection, LinuxDevice, MockDevice};
use aries_rt::{DdrAllocation, DdrKeepSwitch, PinnedHostBuffer};
use std::error::Error;
use std::sync::{Arc, Barrier};
use std::time::Instant;

type BoxResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

const PAGE: usize = 4096;
const SIZES: [usize; 7] = [
    65_536, 262_144, 524_288, 786_432, 1_048_576, 1_572_864, 2_097_152,
];

fn fill(buf: &mut [u8], seed: u32) {
    for (i, b) in buf.iter_mut().enumerate() {
        let x = (i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed);
        *b = (x >> 13) as u8;
    }
}

fn check(label: &str, size: usize, got: &[u8], want: &[u8]) -> BoxResult<()> {
    if got != want {
        let at = got.iter().zip(want).position(|(a, b)| a != b).unwrap_or(0);
        return Err(format!("{label} size={size}: read-back differs at byte {at}").into());
    }
    Ok(())
}

fn gbps(bytes: usize, iters: usize, secs: f64) -> f64 {
    (bytes as f64 * iters as f64) / secs / 1e9
}

fn pin(
    dev: &Arc<dyn AriesDevice>,
    len: usize,
    dir: DmaDirection,
    keep: &DdrKeepSwitch,
) -> BoxResult<PinnedHostBuffer> {
    let buf = PinnedHostBuffer::new(dev.clone(), len, dir)?;
    if !buf.is_pinned() {
        return Err(format!("pin of {len} B failed").into());
    }
    Ok(buf.with_keep_switch(keep.clone()))
}

/// Write `tx[..len]` to `addr`, `iters` times on each of `threads` disjoint halves at once.
fn timed_writes(parts: &[(&PinnedHostBuffer, u64, usize)], iters: usize) -> BoxResult<f64> {
    let barrier = Barrier::new(parts.len());
    let t0 = Instant::now();
    std::thread::scope(|s| -> BoxResult<()> {
        let handles: Vec<_> = parts
            .iter()
            .map(|&(buf, addr, len)| {
                let barrier = &barrier;
                s.spawn(move || -> BoxResult<()> {
                    barrier.wait();
                    for _ in 0..iters {
                        buf.write_to_npu(addr, len)?;
                    }
                    Ok(())
                })
            })
            .collect();
        for h in handles {
            h.join().map_err(|_| "writer thread panicked")??;
        }
        Ok(())
    })?;
    Ok(t0.elapsed().as_secs_f64())
}

fn timed_reads(parts: &mut [(&mut PinnedHostBuffer, u64, usize)], iters: usize) -> BoxResult<f64> {
    let barrier = Barrier::new(parts.len());
    let t0 = Instant::now();
    std::thread::scope(|s| -> BoxResult<()> {
        let handles: Vec<_> = parts
            .iter_mut()
            .map(|(buf, addr, len)| {
                let barrier = &barrier;
                let (addr, len) = (*addr, *len);
                s.spawn(move || -> BoxResult<()> {
                    barrier.wait();
                    for _ in 0..iters {
                        buf.read_from_npu(addr, len)?;
                    }
                    Ok(())
                })
            })
            .collect();
        for h in handles {
            h.join().map_err(|_| "reader thread panicked")??;
        }
        Ok(())
    })?;
    Ok(t0.elapsed().as_secs_f64())
}

fn run_size(dev: &Arc<dyn AriesDevice>, size: usize, iters: usize) -> BoxResult<()> {
    let half = (size / 2) / PAGE * PAGE;
    let rest = size - half;
    let mut ddr_a = DdrAllocation::alloc(dev.clone(), size as u64, 12, None)?;
    let mut ddr_b = DdrAllocation::alloc(dev.clone(), size as u64, 12, None)?;
    let keep = DdrKeepSwitch::new();
    ddr_a.attach_keep_switch(keep.clone());
    ddr_b.attach_keep_switch(keep.clone());
    let (a, b) = (ddr_a.phy_addr(), ddr_b.phy_addr());

    let mut tx = pin(dev, size, DmaDirection::ToDevice, &keep)?;
    let mut rx = pin(dev, size, DmaDirection::FromDevice, &keep)?;
    let mut tx0 = pin(dev, half, DmaDirection::ToDevice, &keep)?;
    let mut tx1 = pin(dev, rest, DmaDirection::ToDevice, &keep)?;
    let mut rx0 = pin(dev, half, DmaDirection::FromDevice, &keep)?;
    let mut rx1 = pin(dev, rest, DmaDirection::FromDevice, &keep)?;

    // w1 / r1: one thread, whole buffer, region A.
    fill(tx.as_mut_slice(), size as u32);
    tx.write_to_npu(a, size)?;
    rx.read_from_npu(a, size)?;
    check("warm", size, rx.as_slice(), tx.as_slice())?;
    let w1 = timed_writes(&[(&tx, a, size)], iters)?;
    rx.as_mut_slice().fill(0xA5);
    let r1 = timed_reads(&mut [(&mut rx, a, size)], iters)?;
    check("w1/r1", size, rx.as_slice(), tx.as_slice())?;

    // w2 / r2: two threads, one page-aligned half each, A[0..half) and A[half..size).
    fill(tx0.as_mut_slice(), 0x1000 + size as u32);
    fill(tx1.as_mut_slice(), 0x2000 + size as u32);
    let w2 = timed_writes(&[(&tx0, a, half), (&tx1, a + half as u64, rest)], iters)?;
    rx0.as_mut_slice().fill(0xA5);
    rx1.as_mut_slice().fill(0xA5);
    let r2 = timed_reads(
        &mut [(&mut rx0, a, half), (&mut rx1, a + half as u64, rest)],
        iters,
    )?;
    check("w2/r2 lo", half, rx0.as_slice(), tx0.as_slice())?;
    check("w2/r2 hi", rest, rx1.as_slice(), tx1.as_slice())?;

    // wr: one thread writes A while another reads B. B holds the w1 pattern first.
    tx.write_to_npu(b, size)?;
    let want_b = tx.as_slice().to_vec();
    fill(tx.as_mut_slice(), 0x4000 + size as u32);
    rx.as_mut_slice().fill(0xA5);
    let barrier = Barrier::new(2);
    let t0 = Instant::now();
    std::thread::scope(|s| -> BoxResult<()> {
        let (txr, rxr, barrier) = (&tx, &mut rx, &barrier);
        let hw = s.spawn(move || -> BoxResult<()> {
            barrier.wait();
            for _ in 0..iters {
                txr.write_to_npu(a, size)?;
            }
            Ok(())
        });
        let hr = s.spawn(move || -> BoxResult<()> {
            barrier.wait();
            for _ in 0..iters {
                rxr.read_from_npu(b, size)?;
            }
            Ok(())
        });
        hw.join().map_err(|_| "wr writer panicked")??;
        hr.join().map_err(|_| "wr reader panicked")??;
        Ok(())
    })?;
    let wr = t0.elapsed().as_secs_f64();
    check("wr B", size, rx.as_slice(), &want_b)?;
    rx.as_mut_slice().fill(0xA5);
    rx.read_from_npu(a, size)?;
    check("wr A", size, rx.as_slice(), tx.as_slice())?;

    // Untimed: a new pattern every round, read back before the next one.
    for round in 0..8u32 {
        fill(tx.as_mut_slice(), 0x5000 + round * 7919 + size as u32);
        tx.write_to_npu(a, size)?;
        rx.as_mut_slice().fill(0xA5);
        rx.read_from_npu(a, size)?;
        check("seq whole", size, rx.as_slice(), tx.as_slice())?;
        fill(tx0.as_mut_slice(), 0x6000 + round * 7919 + size as u32);
        fill(tx1.as_mut_slice(), 0x7000 + round * 7919 + size as u32);
        timed_writes(&[(&tx0, a, half), (&tx1, a + half as u64, rest)], 1)?;
        rx0.as_mut_slice().fill(0xA5);
        rx1.as_mut_slice().fill(0xA5);
        timed_reads(
            &mut [(&mut rx0, a, half), (&mut rx1, a + half as u64, rest)],
            1,
        )?;
        check("seq lo", half, rx0.as_slice(), tx0.as_slice())?;
        check("seq hi", rest, rx1.as_slice(), tx1.as_slice())?;
    }

    println!(
        "size={size} half={half} iters={iters} chunks={} half_chunks={} w1={:.2} r1={:.2} w2={:.2} r2={:.2} wr_bidir={:.2} GB/s (per-op us: w1={:.1} r1={:.1}) VERIFY_OK",
        tx.pinned_chunk_count(),
        tx0.pinned_chunk_count(),
        gbps(size, iters, w1),
        gbps(size, iters, r1),
        gbps(size, iters, w2),
        gbps(size, iters, r2),
        gbps(2 * size, iters, wr),
        w1 / iters as f64 * 1e6,
        r1 / iters as f64 * 1e6,
    );
    Ok(())
}

fn main() -> BoxResult<()> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: dma_bw DEVICE|--mock ITERS";
    let path = args.next().ok_or(usage)?;
    let iters: usize = args.next().ok_or(usage)?.parse()?;
    if iters == 0 || iters > 10_000 || args.next().is_some() {
        return Err(usage.into());
    }
    let dev: Arc<dyn AriesDevice> = if path == "--mock" {
        Arc::new(MockDevice::new())
    } else {
        Arc::new(LinuxDevice::open(&path, false)?)
    };
    println!(
        "dma_bw backend={} chunked_poll={} poll_threshold={:?}",
        dev.backend_name(),
        std::env::var_os("ARIES_NO_CHUNKED_POLL").is_none(),
        dev.fast_info().ok().flatten().map(|f| f.poll_dma_threshold),
    );
    for size in SIZES {
        run_size(&dev, size, iters)?;
    }
    println!("DMA_BW_DONE");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dma_fault_bandwidth_main_and_worker_transfers() {
        for completed in 0..=3 {
            for (uncertain, panic) in [(false, false), (true, false), (true, true)] {
                let mock = Arc::new(MockDevice::with_strict_dma());
                let device: Arc<dyn AriesDevice> = mock.clone();
                if panic {
                    mock.panic_dma_after(completed);
                } else if uncertain {
                    mock.fail_dma_stop_after(completed);
                } else {
                    mock.timeout_dma_after(completed);
                }
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    run_size(&device, 65_536, 1)
                }));
                if panic && completed < 2 {
                    let payload = result.unwrap_err();
                    assert_eq!(
                        payload.downcast_ref::<&str>().copied(),
                        Some("mock panic with DMA in flight")
                    );
                } else {
                    let error = result.unwrap().unwrap_err();
                    assert!(!error.to_string().is_empty());
                }
                let stats = mock.stats();
                assert_eq!(stats.dma_inflight, usize::from(uncertain));
                assert_eq!(stats.dma_writes + stats.dma_reads, completed as u64);
                assert_eq!(mock.ddr_free_attempts(), if uncertain { 0 } else { 2 });
                assert_eq!(stats.ddr_free_count, mock.ddr_free_attempts());
                assert_eq!(stats.dma_host_releases, if uncertain { 0 } else { 6 });
            }
        }
    }
}
