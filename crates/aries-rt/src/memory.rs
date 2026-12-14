// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Host DMA buffer pool, RAII NPU DDR allocations, and `.mxq` weight/instruction loader.

use crate::error::{Result, RuntimeError};
use aries_ioctl::AriesDevice;
use aries_mxq::{
    ARIES_DRAM_BASE, BlobDesc, CoreMode, MxqArchive, RelocGroup,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

/// Reusable host byte buffer pool minimizing per-inference heap churn.
#[derive(Default)]
pub struct DmaBufferPool {
    buckets: Mutex<BTreeMap<usize, Vec<Vec<u8>>>>,
    max_per_bucket: usize,
}

impl DmaBufferPool {
    pub fn new(max_per_bucket: usize) -> Self {
        Self {
            buckets: Mutex::new(BTreeMap::new()),
            max_per_bucket: max_per_bucket.max(1),
        }
    }

    pub fn acquire(&self, min_len: usize) -> Vec<u8> {
        let cap = min_len.next_power_of_two().max(4096);
        let mut map = self.buckets.lock().expect("pool lock");
        if let Some(list) = map.get_mut(&cap)
            && let Some(mut buf) = list.pop()
        {
            buf.resize(min_len, 0);
            return buf;
        }
        vec![0u8; min_len]
    }

    pub fn release(&self, mut buf: Vec<u8>) {
        let cap = buf.capacity();
        if cap == 0 {
            return;
        }
        let mut map = self.buckets.lock().expect("pool lock");
        let list = map.entry(cap).or_default();
        if list.len() < self.max_per_bucket {
            buf.clear();
            list.push(buf);
        }
    }
}

/// RAII handle for an on-card NPU DDR region allocated via `ARIES_IOC_ALLOC_NPU_DDR`.
pub struct DdrAllocation {
    device: Arc<dyn AriesDevice>,
    phy_addr: u64,
    byte_size: u64,
}

impl DdrAllocation {
    pub fn alloc(
        device: Arc<dyn AriesDevice>,
        byte_size: u64,
        align_log2: u8,
        fixed_addr: Option<u64>,
    ) -> Result<Self> {
        let phy_addr = device.alloc_ddr(byte_size, align_log2, fixed_addr)?;
        Ok(Self {
            device,
            phy_addr,
            byte_size,
        })
    }

    pub fn phy_addr(&self) -> u64 {
        self.phy_addr
    }

    pub fn byte_size(&self) -> u64 {
        self.byte_size
    }
}

impl Drop for DdrAllocation {
    fn drop(&mut self) {
        let _ = self.device.free_ddr(self.phy_addr);
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoadedMemoryStats {
    pub ddr_base_addr: u64,
    pub ddr_span_bytes: u64,
    pub relocation_delta: i64,
    pub static_blobs_loaded: usize,
    pub static_bytes_loaded: u64,
    pub instruction_blobs_loaded: usize,
    pub instruction_bytes_loaded: u64,
    pub imem_blobs_loaded: usize,
    pub reloc_patches_applied: usize,
    pub kv_cache_buffers: usize,
    pub kv_cache_bytes: u64,
}

/// Loaded on-card NPU DDR allocation & address map for a compiled `.mxq` archive.
pub struct MxqMemoryPlan {
    pub ddr_region: DdrAllocation,
    pub original_base: u64,
    pub relocation_delta: i64,
    pub stats: LoadedMemoryStats,
}

impl MxqMemoryPlan {
    /// Allocate on-card NPU DDR, relocate instruction addresses if needed, and DMA-upload blobs.
    pub fn load(
        device: Arc<dyn AriesDevice>,
        archive: &MxqArchive<'_>,
        mode: CoreMode,
    ) -> Result<Self> {
        let bundle = archive.bundles.first().ok_or(RuntimeError::EmptyModel)?;
        let span = archive.ddr_required_bytes(mode).max(64 * 1024);
        // Align NPU DDR region to 64 KiB boundary (2^16)
        let aligned_span = (span + 0xFFFF) & !0xFFFF;
        let ddr_region = DdrAllocation::alloc(device.clone(), aligned_span, 16, None)?;
        let original_base = ARIES_DRAM_BASE;
        let relocation_delta = (ddr_region.phy_addr() as i128 - original_base as i128) as i64;

        let mut static_blobs_loaded = 0usize;
        let mut static_bytes_loaded = 0u64;
        let mut instruction_blobs_loaded = 0usize;
        let mut instruction_bytes_loaded = 0u64;
        let mut imem_blobs_loaded = 0usize;
        let mut reloc_patches_applied = 0usize;

        // Upload static blobs (@BIN) matching `mode` (or shared blobs)
        for blob in &bundle.static_blobs {
            let Some(target_addr) = select_blob_addr(blob, mode) else {
                continue;
            };
            let raw = archive.blob_bytes(blob);
            if target_addr >= ARIES_DRAM_BASE {
                let dst = apply_delta(target_addr, relocation_delta);
                if relocation_delta != 0 && blob.kind == aries_mxq::BlobKind::Instruction {
                    let mut patched = raw.to_vec();
                    for rg in &bundle.reloc_groups {
                        if rg.target_blobs.iter().any(|tb| tb.blob_addr == target_addr) {
                            reloc_patches_applied +=
                                apply_reloc_group(&mut patched, rg, relocation_delta);
                        }
                    }
                    upload_bytes(device.as_ref(), dst, &patched)?;
                } else {
                    upload_bytes(device.as_ref(), dst, raw)?;
                }
                static_blobs_loaded += 1;
                static_bytes_loaded += raw.len() as u64;
            } else {
                // Internal NPU IMEM bootstrap (BAR4 window)
                upload_bytes(device.as_ref(), target_addr, raw)?;
                imem_blobs_loaded += 1;
            }
        }

        // Upload dynamic instruction blobs (@INB) for MXQv8 models
        for blob in &bundle.instruction_blobs {
            let Some(target_addr) = select_blob_addr(blob, mode) else {
                continue;
            };
            let raw = archive.blob_bytes(blob);
            if target_addr >= ARIES_DRAM_BASE {
                let dst = apply_delta(target_addr, relocation_delta);
                if relocation_delta != 0
                    && let Some(rg) = &blob.inline_reloc
                {
                    let mut patched = raw.to_vec();
                    reloc_patches_applied += apply_reloc_group(&mut patched, rg, relocation_delta);
                    upload_bytes(device.as_ref(), dst, &patched)?;
                } else {
                    upload_bytes(device.as_ref(), dst, raw)?;
                }
                instruction_blobs_loaded += 1;
                instruction_bytes_loaded += raw.len() as u64;
            } else {
                upload_bytes(device.as_ref(), target_addr, raw)?;
                imem_blobs_loaded += 1;
            }
        }

        let kv_cache_buffers = bundle.kv_cache_buffers.len();
        let kv_cache_bytes = bundle.kv_cache_buffers.iter().map(|c| c.byte_size).sum();

        let stats = LoadedMemoryStats {
            ddr_base_addr: ddr_region.phy_addr(),
            ddr_span_bytes: aligned_span,
            relocation_delta,
            static_blobs_loaded,
            static_bytes_loaded,
            instruction_blobs_loaded,
            instruction_bytes_loaded,
            imem_blobs_loaded,
            reloc_patches_applied,
            kv_cache_buffers,
            kv_cache_bytes,
        };

        Ok(Self {
            ddr_region,
            original_base,
            relocation_delta,
            stats,
        })
    }

    pub fn translate_addr(&self, compiled_addr: u64) -> u64 {
        if compiled_addr >= ARIES_DRAM_BASE {
            apply_delta(compiled_addr, self.relocation_delta)
        } else {
            compiled_addr
        }
    }
}

fn select_blob_addr(blob: &BlobDesc, mode: CoreMode) -> Option<u64> {
    blob.addr_for_mode(mode)
        .or_else(|| (blob.locations.len() == 1).then(|| blob.locations[0].npu_addr))
}

fn apply_delta(addr: u64, delta: i64) -> u64 {
    (addr as i128 + delta as i128) as u64
}

fn upload_bytes(device: &dyn AriesDevice, dst_addr: u64, data: &[u8]) -> Result<()> {
    if data.len() <= 65_536 {
        device.dma_write_fast(dst_addr, data, 20_000)?;
    } else {
        device.dma_write(dst_addr, data)?;
    }
    Ok(())
}

/// Apply 32-bit `lo` immediate relocations to 64-bit ARIES instruction words (`index * 8`).
fn apply_reloc_group(blob: &mut [u8], rg: &RelocGroup, delta: i64) -> usize {
    let mut applied = 0usize;
    let delta_lo = (delta & 0xFFFF_FFFF) as u32;
    for patch in &rg.patches {
        for &word_idx in &patch.offset_lists[0] {
            let byte_off = (word_idx as usize).saturating_mul(8);
            if byte_off + 8 <= blob.len() {
                let cur = u32::from_le_bytes([
                    blob[byte_off],
                    blob[byte_off + 1],
                    blob[byte_off + 2],
                    blob[byte_off + 3],
                ]);
                let updated = cur.wrapping_add(delta_lo);
                blob[byte_off..byte_off + 4].copy_from_slice(&updated.to_le_bytes());
                applied += 1;
            }
        }
    }
    applied
}
