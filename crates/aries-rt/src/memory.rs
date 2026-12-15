// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Host DMA buffer pool, RAII NPU DDR allocations, and `.mxq` weight/instruction loader.

use crate::error::{Result, RuntimeError};
use aries_ioctl::{AriesDevice, DmaDirection};
use aries_mxq::{
    ARIES_DRAM_BASE, ARIES_INTERNAL_END, ARIES_INTERNAL_START, BlobKind, CoreMode, MxqArchive,
    RelocGroup,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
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

/// Reusable pre-pinned host DMA buffer (`ARIES_IOC_DMA_ALLOC` once, unpinned on drop).
pub struct PinnedHostBuffer {
    device: Arc<dyn AriesDevice>,
    buf: Box<[u8]>,
    dir: DmaDirection,
    pinned: bool,
}

impl PinnedHostBuffer {
    pub fn new(device: Arc<dyn AriesDevice>, byte_len: usize, dir: DmaDirection) -> Result<Self> {
        if byte_len == 0 {
            return Err(RuntimeError::InvalidConfig(
                "cannot pin zero-length DMA buffer".into(),
            ));
        }
        let buf = vec![0u8; byte_len].into_boxed_slice();
        let ptr = buf.as_ptr() as u64;
        let pinned = device.dma_pin(ptr, byte_len as u64, dir).is_ok();
        Ok(Self {
            device,
            buf,
            dir,
            pinned,
        })
    }

    pub fn len(&self) -> usize {
        self.buf.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.buf
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.buf
    }

    pub fn write_to_npu(&self, npu_phy_addr: u64, len: usize) -> Result<()> {
        let n = len.min(self.buf.len());
        let slice = &self.buf[..n];
        if self.pinned {
            self.device
                .dma_write_pinned(npu_phy_addr, self.buf.as_ptr() as u64, 0, slice)?;
        } else if n <= 65_536 {
            self.device.dma_write_fast(npu_phy_addr, slice, 20_000)?;
        } else {
            self.device.dma_write(npu_phy_addr, slice)?;
        }
        Ok(())
    }

    pub fn read_from_npu(&mut self, npu_phy_addr: u64, len: usize) -> Result<()> {
        let n = len.min(self.buf.len());
        let base_ptr = self.buf.as_ptr() as u64;
        let slice = &mut self.buf[..n];
        if self.pinned {
            self.device
                .dma_read_pinned(npu_phy_addr, base_ptr, 0, slice)?;
        } else if n <= 65_536 {
            self.device.dma_read_fast(npu_phy_addr, slice, 20_000)?;
        } else {
            self.device.dma_read(npu_phy_addr, slice)?;
        }
        Ok(())
    }
}

impl Drop for PinnedHostBuffer {
    fn drop(&mut self) {
        if self.pinned {
            let _ = self
                .device
                .dma_unpin(self.buf.as_ptr() as u64, self.buf.len() as u64, self.dir);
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
    /// Flat core sequence indices (`0..10`) whose `0xFF14` IMEM bootstrap was loaded for this mode.
    pub dispatch_cores: Vec<usize>,
    /// Per-variant `0xFF14` IMEM bootstrap blobs for MXQv8 dynamic switching (`variant_id -> [(imem_addr, bytes)]`).
    variant_imem: BTreeMap<u32, Vec<(u64, Vec<u8>)>>,
    active_variant: Mutex<Option<u32>>,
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
        let mut variant_imem: BTreeMap<u32, Vec<(u64, Vec<u8>)>> = BTreeMap::new();
        let mut dispatch_core_set: BTreeSet<usize> = BTreeSet::new();
        let archive_has_imem = bundle
            .static_blobs
            .iter()
            .chain(bundle.instruction_blobs.iter())
            .any(|b| b.kind == BlobKind::ImemBootstrap);

        // Upload static blobs (@BIN) matching `mode` ONLY (never overwrite with other modes)
        for blob in &bundle.static_blobs {
            let addrs = blob.addrs_for_mode(mode);
            if addrs.is_empty() {
                continue;
            }
            let raw = archive.blob_bytes(blob);
            for target_addr in addrs {
                if target_addr >= ARIES_DRAM_BASE {
                    let dst = apply_delta(target_addr, relocation_delta);
                    if relocation_delta != 0 && blob.kind == BlobKind::Instruction {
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
                    if blob.kind == BlobKind::Instruction {
                        instruction_blobs_loaded += 1;
                        instruction_bytes_loaded += raw.len() as u64;
                    } else {
                        static_blobs_loaded += 1;
                        static_bytes_loaded += raw.len() as u64;
                    }
                } else {
                    // Internal NPU IMEM bootstrap (0xFF14)
                    if relocation_delta != 0 && blob.kind == BlobKind::ImemBootstrap {
                        let mut patched = raw.to_vec();
                        for rg in &bundle.reloc_groups {
                            if rg.target_blobs.iter().any(|tb| tb.blob_addr == target_addr) {
                                reloc_patches_applied +=
                                    apply_reloc_group(&mut patched, rg, relocation_delta);
                            }
                        }
                        upload_bytes(device.as_ref(), target_addr, &patched)?;
                    } else {
                        upload_bytes(device.as_ref(), target_addr, raw)?;
                    }
                    if let Some(seq) = imem_addr_to_core_seq(target_addr) {
                        dispatch_core_set.insert(seq);
                    }
                    imem_blobs_loaded += 1;
                }
            }
        }

        // Upload dynamic instruction blobs (@INB) for MXQv8 models matching `mode` ONLY
        for blob in &bundle.instruction_blobs {
            let addrs = blob.addrs_for_mode(mode);
            if addrs.is_empty() {
                continue;
            }
            let raw = archive.blob_bytes(blob);
            for target_addr in addrs {
                let maybe_patched = if relocation_delta != 0
                    && let Some(rg) = &blob.inline_reloc
                {
                    let mut patched = raw.to_vec();
                    reloc_patches_applied += apply_reloc_group(&mut patched, rg, relocation_delta);
                    Some(patched)
                } else {
                    None
                };
                let bytes: &[u8] = maybe_patched.as_deref().unwrap_or(raw);

                if target_addr >= ARIES_DRAM_BASE {
                    let dst = apply_delta(target_addr, relocation_delta);
                    upload_bytes(device.as_ref(), dst, bytes)?;
                    instruction_blobs_loaded += 1;
                    instruction_bytes_loaded += bytes.len() as u64;
                } else if let Some(vid) = blob.variant_id {
                    if let Some(seq) = imem_addr_to_core_seq(target_addr) {
                        dispatch_core_set.insert(seq);
                    }
                    variant_imem
                        .entry(vid)
                        .or_default()
                        .push((target_addr, bytes.to_vec()));
                    imem_blobs_loaded += 1;
                } else {
                    if let Some(seq) = imem_addr_to_core_seq(target_addr) {
                        dispatch_core_set.insert(seq);
                    }
                    upload_bytes(device.as_ref(), target_addr, bytes)?;
                    imem_blobs_loaded += 1;
                }
            }
        }

        if archive_has_imem && imem_blobs_loaded == 0 {
            return Err(RuntimeError::InvalidConfig(format!(
                "no 0xFF14 IMEM bootstrap blob matched core mode {mode}"
            )));
        }

        // Pre-activate variant 0 (typically `decode`) if MXQv8 IMEM bootstraps were recorded
        let initial_variant = if let Some(first_vid) = variant_imem.keys().next().copied() {
            if let Some(entries) = variant_imem.get(&first_vid) {
                for (imem_addr, bytes) in entries {
                    upload_bytes(device.as_ref(), *imem_addr, bytes)?;
                }
            }
            Some(first_vid)
        } else {
            None
        };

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
            dispatch_cores: dispatch_core_set.into_iter().collect(),
            variant_imem,
            active_variant: Mutex::new(initial_variant),
        })
    }

    /// Ensure the `0xFF14` IMEM bootstrap for MXQv8 `variant_id` is currently loaded.
    pub fn activate_variant(&self, device: &dyn AriesDevice, variant_id: u32) -> Result<()> {
        let Some(entries) = self.variant_imem.get(&variant_id) else {
            return Ok(());
        };
        let mut active = self.active_variant.lock().expect("variant lock");
        if *active == Some(variant_id) {
            return Ok(());
        }
        for (imem_addr, bytes) in entries {
            upload_bytes(device, *imem_addr, bytes)?;
        }
        *active = Some(variant_id);
        Ok(())
    }

    pub fn translate_addr(&self, compiled_addr: u64) -> u64 {
        if compiled_addr >= ARIES_DRAM_BASE {
            apply_delta(compiled_addr, self.relocation_delta)
        } else {
            compiled_addr
        }
    }
}

fn apply_delta(addr: u64, delta: i64) -> u64 {
    (addr as i128 + delta as i128) as u64
}

/// Map a BAR4 internal IMEM address (`0x1_0080_0000` .. `0x1_1880_0000`) to flat core index `0..10`.
pub fn imem_addr_to_core_seq(addr: u64) -> Option<usize> {
    if !(ARIES_INTERNAL_START..ARIES_INTERNAL_END).contains(&addr) {
        return None;
    }
    let off = addr - ARIES_INTERNAL_START;
    let cluster = (off >> 28) as usize;
    if cluster >= 2 {
        return None;
    }
    let core_slot = ((off >> 24) & 0xF) as usize;
    match core_slot {
        8 => Some(cluster * 5),
        0..=3 => Some(cluster * 5 + 1 + core_slot),
        _ => None,
    }
}

fn upload_bytes(device: &dyn AriesDevice, dst_addr: u64, data: &[u8]) -> Result<()> {
    if data.len() <= 65_536 {
        device.dma_write_fast(dst_addr, data, 20_000)?;
    } else {
        device.dma_write(dst_addr, data)?;
    }
    Ok(())
}

/// Apply 32-bit `lo` immediate relocations (`L0`) and upper-nibble bank relocations (`L1`/`L2`)
/// to 64-bit ARIES instruction words (`index * 8`).
fn apply_reloc_group(blob: &mut [u8], rg: &RelocGroup, delta: i64) -> usize {
    let mut applied = 0usize;
    let delta_lo = (delta & 0xFFFF_FFFF) as u32;
    let bank_delta = ((delta >> 32) & 0xF) as u32;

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
        if bank_delta != 0 {
            // L1: DDR read high-nibble in lo[11:8]; L2: DDR write high-nibble in lo[3:0]
            for (list_idx, shift) in [(1usize, 8u32), (2usize, 0u32)] {
                for &word_idx in &patch.offset_lists[list_idx] {
                    let byte_off = (word_idx as usize).saturating_mul(8);
                    if byte_off + 8 <= blob.len() {
                        let cur = u32::from_le_bytes([
                            blob[byte_off],
                            blob[byte_off + 1],
                            blob[byte_off + 2],
                            blob[byte_off + 3],
                        ]);
                        let nibble = ((cur >> shift) & 0xF).wrapping_add(bank_delta) & 0xF;
                        let updated = (cur & !(0xFu32 << shift)) | (nibble << shift);
                        blob[byte_off..byte_off + 4].copy_from_slice(&updated.to_le_bytes());
                        applied += 1;
                    }
                }
            }
        }
    }
    applied
}
