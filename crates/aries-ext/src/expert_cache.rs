// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! LRU hot-expert DDR slot allocator and streaming prefetcher for MoE models on 16 GiB MLA100 cards.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

use aries_ioctl::AriesDevice;
use aries_rt::{DdrAllocation, DdrKeepSwitch};
use serde::{Deserialize, Serialize};

use crate::archive::{ExpertTable, MxqPackArchive, PAYLOAD_ALIGN};
use crate::error::{ExtRuntimeError, Result, guard_staged_dma};
use crate::streaming::StreamingChunkUploader;

/// Handle describing a currently resident MoE expert inside MLA100 NPU DDR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertResidency {
    pub layer_idx: u32,
    pub expert_idx: u32,
    pub slot_index: usize,
    pub npu_ddr_addr: u64,
    pub cache_hit: bool,
}

/// Telemetry counters tracked by `ExpertCacheManager`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpertCacheStats {
    pub capacity_slots: usize,
    pub resident_slots: usize,
    pub slot_stride_bytes: u64,
    pub total_ddr_bytes: u64,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub prefetches_completed: u64,
    pub prefetch_queue_len: usize,
    pub bytes_streamed: u64,
}

impl ExpertCacheStats {
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

struct CacheSlot {
    ddr_addr: u64,
    occupant: Option<(u32, u32)>,
    last_used_tick: u64,
}

/// Manages a fixed-budget LRU pool of resident MoE expert slots in MLA100 NPU DDR,
/// streaming cold experts over PCIe DMA from `.mxqpack`.
pub struct ExpertCacheManager {
    device: Arc<dyn AriesDevice>,
    uploader: StreamingChunkUploader,
    pool: DdrAllocation,
    keep: DdrKeepSwitch,
    slot_stride_bytes: u64,
    slots: Vec<CacheSlot>,
    resident_map: BTreeMap<(u32, u32), usize>,
    prefetch_queue: VecDeque<(u32, u32)>,
    tick: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    prefetches_completed: u64,
    bytes_streamed: u64,
}

impl ExpertCacheManager {
    /// Allocate an LRU hot-expert DDR pool sized from `ExpertTable` (clamped by `max_slots`).
    pub fn from_expert_table(
        device: Arc<dyn AriesDevice>,
        table: &ExpertTable,
        max_slots: Option<usize>,
    ) -> Result<Self> {
        let stride = table.slot_stride_bytes.max(PAYLOAD_ALIGN);
        let budget_slots = (table.hot_ddr_budget_bytes / stride).max(1) as usize;
        let capacity = match max_slots {
            Some(cap) => budget_slots.min(cap.max(1)),
            None => budget_slots.min(table.experts.len().max(1)),
        };
        Self::new(device, capacity, stride)
    }

    /// Allocate `capacity_slots` DDR slots of `slot_stride_bytes` each on `device`.
    pub fn new(
        device: Arc<dyn AriesDevice>,
        capacity_slots: usize,
        slot_stride_bytes: u64,
    ) -> Result<Self> {
        if capacity_slots == 0 || slot_stride_bytes == 0 {
            return Err(ExtRuntimeError::Validation(
                "expert cache capacity_slots and slot_stride_bytes must be > 0".into(),
            ));
        }
        let aligned_stride = (slot_stride_bytes + (PAYLOAD_ALIGN - 1)) & !(PAYLOAD_ALIGN - 1);
        let total_bytes = aligned_stride
            .checked_mul(capacity_slots as u64)
            .ok_or_else(|| ExtRuntimeError::Validation("expert DDR pool size overflow".into()))?;
        let mut pool = DdrAllocation::alloc(device.clone(), total_bytes, 12, None)?;
        let keep = DdrKeepSwitch::new();
        pool.attach_keep_switch(keep.clone());
        let uploader = StreamingChunkUploader::for_device(device.as_ref())?;

        let mut slots = Vec::with_capacity(capacity_slots);
        for i in 0..capacity_slots {
            slots.push(CacheSlot {
                ddr_addr: pool.phy_addr() + aligned_stride * (i as u64),
                occupant: None,
                last_used_tick: 0,
            });
        }

        Ok(Self {
            device,
            uploader,
            pool,
            keep,
            slot_stride_bytes: aligned_stride,
            slots,
            resident_map: BTreeMap::new(),
            prefetch_queue: VecDeque::new(),
            tick: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
            prefetches_completed: 0,
            bytes_streamed: 0,
        })
    }

    pub fn is_resident(&self, layer_idx: u32, expert_idx: u32) -> bool {
        !self.keep.dma_uncertain() && self.resident_map.contains_key(&(layer_idx, expert_idx))
    }

    pub fn enqueue_prefetch(&mut self, layer_idx: u32, expert_idx: u32) {
        let key = (layer_idx, expert_idx);
        if !self.keep.dma_uncertain()
            && !self.resident_map.contains_key(&key)
            && !self.prefetch_queue.contains(&key)
        {
            self.prefetch_queue.push_back(key);
        }
    }

    /// Ensure `(layer_idx, expert_idx)` is resident in NPU DDR, streaming it on a miss and
    /// evicting the least-recently-used expert if all slots are occupied.
    pub fn ensure_resident(
        &mut self,
        layer_idx: u32,
        expert_idx: u32,
        archive: &MxqPackArchive,
    ) -> Result<ExpertResidency> {
        self.check_usable()?;
        self.tick += 1;
        let key = (layer_idx, expert_idx);

        if let Some(&slot_idx) = self.resident_map.get(&key) {
            self.slots[slot_idx].last_used_tick = self.tick;
            self.hits += 1;
            return Ok(ExpertResidency {
                layer_idx,
                expert_idx,
                slot_index: slot_idx,
                npu_ddr_addr: self.slots[slot_idx].ddr_addr,
                cache_hit: true,
            });
        }

        self.misses += 1;
        let slot_idx = self.load_into_slot(key, archive)?;
        Ok(ExpertResidency {
            layer_idx,
            expert_idx,
            slot_index: slot_idx,
            npu_ddr_addr: self.slots[slot_idx].ddr_addr,
            cache_hit: false,
        })
    }

    /// Drain up to `max_count` queued prefetch requests into free or LRU DDR slots.
    pub fn drain_prefetch(&mut self, archive: &MxqPackArchive, max_count: usize) -> Result<usize> {
        self.check_usable()?;
        let mut done = 0usize;
        while done < max_count {
            let Some(key) = self.prefetch_queue.pop_front() else {
                break;
            };
            if self.resident_map.contains_key(&key) {
                continue;
            }
            self.tick += 1;
            self.load_into_slot(key, archive)?;
            self.prefetches_completed += 1;
            done += 1;
        }
        Ok(done)
    }

    fn check_usable(&self) -> Result<()> {
        if self.keep.dma_uncertain() {
            return Err(ExtRuntimeError::Validation(
                "expert cache unavailable after an unconfirmed DMA".into(),
            ));
        }
        Ok(())
    }

    fn load_into_slot(&mut self, key: (u32, u32), archive: &MxqPackArchive) -> Result<usize> {
        let raw = archive.read_expert(key.0, key.1)?;
        if raw.len() as u64 > self.slot_stride_bytes {
            return Err(ExtRuntimeError::Validation(format!(
                "expert L{}_E{} raw size {} exceeds DDR slot stride {}",
                key.0,
                key.1,
                raw.len(),
                self.slot_stride_bytes
            )));
        }

        // Pick first empty slot, or evict the least-recently-used slot.
        let slot_idx = if let Some(idx) = self.slots.iter().position(|s| s.occupant.is_none()) {
            idx
        } else {
            let victim_idx = self
                .slots
                .iter()
                .enumerate()
                .min_by_key(|(_, s)| s.last_used_tick)
                .map(|(i, _)| i)
                .expect("non-empty slots");
            if let Some(old_key) = self.slots[victim_idx].occupant.take() {
                self.resident_map.remove(&old_key);
                self.evictions += 1;
            }
            victim_idx
        };

        let dst_addr = self.slots[slot_idx].ddr_addr;
        guard_staged_dma(&self.keep, || {
            self.uploader
                .dma_write_bounded(self.device.as_ref(), dst_addr, &raw)
        })?;
        self.bytes_streamed += raw.len() as u64;
        self.slots[slot_idx].occupant = Some(key);
        self.slots[slot_idx].last_used_tick = self.tick;
        self.resident_map.insert(key, slot_idx);
        Ok(slot_idx)
    }

    pub fn stats(&self) -> ExpertCacheStats {
        ExpertCacheStats {
            capacity_slots: self.slots.len(),
            resident_slots: self.resident_map.len(),
            slot_stride_bytes: self.slot_stride_bytes,
            total_ddr_bytes: self.pool.byte_size(),
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            prefetches_completed: self.prefetches_completed,
            prefetch_queue_len: self.prefetch_queue.len(),
            bytes_streamed: self.bytes_streamed,
        }
    }
}
