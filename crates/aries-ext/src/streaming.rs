// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Sequential and pipelined `<= 64 MiB` streaming chunk DMA uploader honoring `FAST_INFO.max_dma_bytes`.

use std::sync::mpsc;

use aries_ioctl::AriesDevice;
use serde::{Deserialize, Serialize};

use crate::archive::{MAX_STREAM_CHUNK_BYTES, MxqPackArchive, StreamChunkDesc};
use crate::error::{ExtRuntimeError, Result};

/// Upload statistics reported by `StreamingChunkUploader`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UploadStats {
    pub chunks_uploaded: usize,
    pub dma_transfers: usize,
    pub raw_bytes_uploaded: u64,
    pub stored_bytes_read: u64,
    pub max_dma_bytes_used: usize,
    pub pipelined: bool,
}

/// Streams `.mxqpack` `<= 64 MiB` chunks into an `AriesDevice` sequentially or via a
/// producer-consumer decompression + PCIe DMA pipeline.
///
/// The caller owns the target memory. After an error for which
/// [`dma_uncertain`](aries_ioctl::IoctlError::dma_uncertain) is true, or after a panic, a transfer
/// may still be running, so the caller must not free or reuse that memory.
pub struct StreamingChunkUploader {
    max_dma_bytes: usize,
    pipeline_depth: usize,
}

impl StreamingChunkUploader {
    /// Construct an uploader tuned to the target device's `FAST_INFO.max_dma_bytes` (capped at 64 MiB).
    pub fn for_device(device: &dyn AriesDevice) -> Result<Self> {
        let reported = device
            .fast_info()?
            .map(|fi| fi.max_dma_bytes as usize)
            .filter(|&b| b >= 4096)
            .unwrap_or(MAX_STREAM_CHUNK_BYTES as usize);
        let max_dma_bytes = reported.min(MAX_STREAM_CHUNK_BYTES as usize);
        Ok(Self {
            max_dma_bytes,
            pipeline_depth: 2,
        })
    }

    /// Construct with an explicit per-transfer DMA ceiling (clamped to `4096..=64 MiB`).
    pub fn with_max_dma_bytes(max_dma_bytes: usize) -> Self {
        Self {
            max_dma_bytes: max_dma_bytes.clamp(4096, MAX_STREAM_CHUNK_BYTES as usize),
            pipeline_depth: 2,
        }
    }

    pub fn with_pipeline_depth(mut self, depth: usize) -> Self {
        self.pipeline_depth = depth.clamp(1, 8);
        self
    }

    pub fn max_dma_bytes(&self) -> usize {
        self.max_dma_bytes
    }

    /// Upload an arbitrary byte buffer in slices strictly `<= self.max_dma_bytes`.
    pub fn dma_write_bounded(
        &self,
        device: &dyn AriesDevice,
        base_npu_addr: u64,
        data: &[u8],
    ) -> Result<usize> {
        if data.is_empty() {
            return Ok(0);
        }
        let mut transfers = 0usize;
        let mut off = 0usize;
        while off < data.len() {
            let end = (off + self.max_dma_bytes).min(data.len());
            let slice = &data[off..end];
            device.dma_write(base_npu_addr + off as u64, slice)?;
            transfers += 1;
            off = end;
        }
        Ok(transfers)
    }

    /// Read an arbitrary byte buffer in slices strictly `<= self.max_dma_bytes`.
    pub fn dma_read_bounded(
        &self,
        device: &dyn AriesDevice,
        base_npu_addr: u64,
        dst: &mut [u8],
    ) -> Result<usize> {
        if dst.is_empty() {
            return Ok(0);
        }
        let mut transfers = 0usize;
        let mut off = 0usize;
        while off < dst.len() {
            let end = (off + self.max_dma_bytes).min(dst.len());
            device.dma_read(base_npu_addr + off as u64, &mut dst[off..end])?;
            transfers += 1;
            off = end;
        }
        Ok(transfers)
    }

    /// Upload all chunks of a named `.mxqpack` entry sequentially into NPU DDR starting at `dst_npu_addr`.
    pub fn upload_entry_sequential(
        &self,
        archive: &MxqPackArchive,
        entry_name: &str,
        device: &dyn AriesDevice,
        dst_npu_addr: u64,
    ) -> Result<UploadStats> {
        let chunks = archive.manifest().chunks_for_entry(entry_name);
        if chunks.is_empty() {
            return Err(ExtRuntimeError::EntryNotFound(entry_name.to_owned()));
        }
        let mut stats = UploadStats {
            chunks_uploaded: 0,
            dma_transfers: 0,
            raw_bytes_uploaded: 0,
            stored_bytes_read: 0,
            max_dma_bytes_used: self.max_dma_bytes,
            pipelined: false,
        };
        for ch in chunks {
            let decoded = archive.read_chunk(ch)?;
            let xfers =
                self.dma_write_bounded(device, dst_npu_addr + ch.logical_offset, &decoded)?;
            stats.chunks_uploaded += 1;
            stats.dma_transfers += xfers;
            stats.raw_bytes_uploaded += decoded.len() as u64;
            stats.stored_bytes_read += ch.comp_len;
        }
        Ok(stats)
    }

    /// Upload all chunks of a named `.mxqpack` entry using a producer-consumer pipeline:
    /// a background worker decompresses and CRC-verifies chunk `i + 1` while the caller
    /// issues PCIe DMA transfers for chunk `i`.
    pub fn upload_entry_pipelined(
        &self,
        archive: &MxqPackArchive,
        entry_name: &str,
        device: &dyn AriesDevice,
        dst_npu_addr: u64,
    ) -> Result<UploadStats> {
        let chunks: Vec<StreamChunkDesc> = archive
            .manifest()
            .chunks_for_entry(entry_name)
            .into_iter()
            .cloned()
            .collect();
        if chunks.is_empty() {
            return Err(ExtRuntimeError::EntryNotFound(entry_name.to_owned()));
        }

        let depth = self.pipeline_depth;
        let (tx, rx) = mpsc::sync_channel::<Result<(u64, u64, Vec<u8>)>>(depth);

        let mut stats = UploadStats {
            chunks_uploaded: 0,
            dma_transfers: 0,
            raw_bytes_uploaded: 0,
            stored_bytes_read: 0,
            max_dma_bytes_used: self.max_dma_bytes,
            pipelined: true,
        };

        std::thread::scope(|s| {
            let producer = s.spawn(move || {
                for ch in &chunks {
                    let item = archive
                        .read_chunk(ch)
                        .map(|raw| (ch.logical_offset, ch.comp_len, raw));
                    let is_err = item.is_err();
                    if tx.send(item).is_err() || is_err {
                        break;
                    }
                }
            });

            let mut consumer_err: Option<ExtRuntimeError> = None;
            for msg in rx {
                match msg {
                    Ok((logical_off, comp_len, decoded)) => {
                        match self.dma_write_bounded(device, dst_npu_addr + logical_off, &decoded) {
                            Ok(xfers) => {
                                stats.chunks_uploaded += 1;
                                stats.dma_transfers += xfers;
                                stats.raw_bytes_uploaded += decoded.len() as u64;
                                stats.stored_bytes_read += comp_len;
                            }
                            Err(e) => {
                                consumer_err = Some(e);
                                break;
                            }
                        }
                    }
                    Err(e) => {
                        consumer_err = Some(e);
                        break;
                    }
                }
            }

            let _ = producer.join();
            if let Some(err) = consumer_err {
                return Err(err);
            }
            Ok(stats)
        })
    }
}
