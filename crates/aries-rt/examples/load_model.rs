// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Load and upload an MXQ without dispatching inference.

use aries_ioctl::ARIES_DRAM_BASE_ADDR;
use aries_mxq::{BlobKind, CoreMode};
use aries_rt::AriesRuntime;
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let device = args.next().ok_or("usage: load_model DEVICE MXQ MODE")?;
    let path = args.next().ok_or("usage: load_model DEVICE MXQ MODE")?;
    let mode_name = args.next().ok_or("usage: load_model DEVICE MXQ MODE")?;
    if args.next().is_some() {
        return Err("usage: load_model DEVICE MXQ MODE".into());
    }
    let mode = CoreMode::from_str_name(&mode_name).ok_or("invalid core mode")?;
    let runtime = if device == "--mock" {
        AriesRuntime::open_mock()
    } else {
        AriesRuntime::open_device(device)?
    };
    let model = runtime.load_mxq(path, Some(mode))?;
    let stats = model.memory_stats();
    let archive = model.mxq_file().parse()?;
    let largest_weight = archive
        .bundles
        .first()
        .into_iter()
        .flat_map(|bundle| &bundle.static_blobs)
        .filter(|blob| {
            blob.kind == BlobKind::Weights
                && blob
                    .addrs_for_mode(mode)
                    .iter()
                    .any(|&addr| addr >= ARIES_DRAM_BASE_ADDR)
        })
        .map(|blob| blob.data_len)
        .max()
        .unwrap_or(0);
    println!(
        "loaded {} static blobs ({} bytes), {} instruction blobs ({} bytes); DDR span {} bytes",
        stats.static_blobs_loaded,
        stats.static_bytes_loaded,
        stats.instruction_blobs_loaded,
        stats.instruction_bytes_loaded,
        stats.ddr_span_bytes
    );
    println!("largest uploaded weight blob: {largest_weight} bytes");
    Ok(())
}
