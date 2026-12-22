// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Host DMA buffer pools, RAII NPU DDR allocations, and `.mxq` multi-replica loader.

use crate::error::{Result, RuntimeError};
use crate::scheduler::{CoreLease, CoreScheduler};
use aries_ioctl::{
    ARIES_OPEN_OP_WAIT_DONE, AriesDevice, CoreLockGrant, CoreSelection, CqBatchOp, DmaDirection,
    IoctlError,
};
use aries_mxq::reloc::{GroupRule, Placement, verify_archive};
use aries_mxq::{
    ARIES_DRAM_BASE, ARIES_INTERNAL_END, ARIES_INTERNAL_START, ARIES_MAX_DDR_BANKS, BlobKind,
    CoreMode, MxqArchive, RelocGroup, RmiEntry, SubgraphBundle,
};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

/// True when `ARIES_PROFILE_STAGES=1` is set in the environment (cached once, zero overhead when off).
#[inline]
pub fn stage_profiling_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("ARIES_PROFILE_STAGES").is_some_and(|v| v != "0" && !v.is_empty())
    })
}

/// Optional zero-overhead per-stage nanosecond counters for `ARIES_PROFILE_STAGES=1` diagnostics.
#[derive(Default)]
pub struct StageProfile {
    pub pp_calls: AtomicU64,
    pub serial_calls: AtomicU64,
    pub quant_ns: AtomicU64,
    pub dma_w_ns: AtomicU64,
    pub imem_ns: AtomicU64,
    pub rmi_ns: AtomicU64,
    pub npu_ns: AtomicU64,
    pub dma_r_ns: AtomicU64,
    pub dequant_ns: AtomicU64,
    pub arena0_npu_ns: AtomicU64,
    pub arena0_cnt: AtomicU64,
    pub arena1_npu_ns: AtomicU64,
    pub arena1_cnt: AtomicU64,
    pub bar4_imem_hits: AtomicU64,
    pub bar4_imem_fallbacks: AtomicU64,
    pub zero_bubble_launches: AtomicU64,
}

#[derive(Debug, Clone, Serialize)]
pub struct StageProfileSnapshot {
    pub pp_calls: u64,
    pub serial_calls: u64,
    pub quant_us: f64,
    pub dma_w_us: f64,
    pub imem_us: f64,
    pub rmi_us: f64,
    pub npu_us: f64,
    pub dma_r_us: f64,
    pub dequant_us: f64,
    pub arena0_npu_us: f64,
    pub arena1_npu_us: f64,
    pub bar4_imem_hits: u64,
    pub bar4_imem_fallbacks: u64,
    pub zero_bubble_launches: u64,
}

impl StageProfile {
    pub fn reset(&self) {
        self.pp_calls.store(0, Ordering::Relaxed);
        self.serial_calls.store(0, Ordering::Relaxed);
        self.quant_ns.store(0, Ordering::Relaxed);
        self.dma_w_ns.store(0, Ordering::Relaxed);
        self.imem_ns.store(0, Ordering::Relaxed);
        self.rmi_ns.store(0, Ordering::Relaxed);
        self.npu_ns.store(0, Ordering::Relaxed);
        self.dma_r_ns.store(0, Ordering::Relaxed);
        self.dequant_ns.store(0, Ordering::Relaxed);
        self.arena0_npu_ns.store(0, Ordering::Relaxed);
        self.arena0_cnt.store(0, Ordering::Relaxed);
        self.arena1_npu_ns.store(0, Ordering::Relaxed);
        self.arena1_cnt.store(0, Ordering::Relaxed);
        self.bar4_imem_hits.store(0, Ordering::Relaxed);
        self.bar4_imem_fallbacks.store(0, Ordering::Relaxed);
        self.zero_bubble_launches.store(0, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> StageProfileSnapshot {
        let pp = self.pp_calls.load(Ordering::Relaxed);
        let ser = self.serial_calls.load(Ordering::Relaxed);
        let total = (pp + ser).max(1) as f64;
        let a0 = self.arena0_cnt.load(Ordering::Relaxed).max(1) as f64;
        let a1 = self.arena1_cnt.load(Ordering::Relaxed).max(1) as f64;
        StageProfileSnapshot {
            pp_calls: pp,
            serial_calls: ser,
            quant_us: self.quant_ns.load(Ordering::Relaxed) as f64 / (total * 1000.0),
            dma_w_us: self.dma_w_ns.load(Ordering::Relaxed) as f64 / (total * 1000.0),
            imem_us: self.imem_ns.load(Ordering::Relaxed) as f64 / (total * 1000.0),
            rmi_us: self.rmi_ns.load(Ordering::Relaxed) as f64 / (total * 1000.0),
            npu_us: self.npu_ns.load(Ordering::Relaxed) as f64 / (total * 1000.0),
            dma_r_us: self.dma_r_ns.load(Ordering::Relaxed) as f64 / (total * 1000.0),
            dequant_us: self.dequant_ns.load(Ordering::Relaxed) as f64 / (total * 1000.0),
            arena0_npu_us: self.arena0_npu_ns.load(Ordering::Relaxed) as f64 / (a0 * 1000.0),
            arena1_npu_us: self.arena1_npu_ns.load(Ordering::Relaxed) as f64 / (a1 * 1000.0),
            bar4_imem_hits: self.bar4_imem_hits.load(Ordering::Relaxed),
            bar4_imem_fallbacks: self.bar4_imem_fallbacks.load(Ordering::Relaxed),
            zero_bubble_launches: self.zero_bubble_launches.load(Ordering::Relaxed),
        }
    }
}

/// Lock-free per-core on-chip `0xFF14` IMEM and static BAR4 RMI ownership tracker shared across
/// all `LoadedModel`s on an `AriesRuntime`. Each slot corresponds to flat core index `0..10`;
/// `CoreLease` serializes hardware access to every core, preventing cross-model IMEM clobbering
/// and stale BAR4 RMI state across post-reset first use or `Global4`/`Multi` <-> `Single` switches
/// with zero mutex contention on multi-core hot paths.
pub struct ImemTracker {
    core_tags: [AtomicU64; 10],
    /// Non-zero `model_uid` once static RMI registers (`0x1_xxc0_0000..`) on that core have been
    /// explicitly zeroed under `CoreLease` for `model_uid` and not clobbered since (`0` = unknown /
    /// potentially dirty from a prior process or dynamic model).
    rmi_clean_uid: [AtomicU64; 10],
    grants: Mutex<GrantHistory>,
}

/// The lock counts of this runtime's own core grants. The driver numbers all grants of a card in
/// one sequence, so a missing number belongs to another process.
#[derive(Default)]
struct GrantHistory {
    /// This runtime's latest count per core, `0` before its first grant.
    core_counts: [u64; 10],
    /// Own counts as sorted inclusive ranges.
    own: Vec<(u64, u64)>,
}

impl GrantHistory {
    /// Forgetting the oldest ranges only costs an extra upload.
    const MAX_RANGES: usize = 64;

    fn insert(&mut self, count: u64) {
        let i = self.own.partition_point(|&(_, end)| end < count);
        self.own.insert(i, (count, count));
        if self.own.get(i + 1).is_some_and(|next| next.0 == count + 1) {
            self.own[i].1 = self.own.remove(i + 1).1;
        }
        if i > 0 && self.own[i - 1].1 + 1 == count {
            self.own[i - 1].1 = self.own.remove(i).1;
        }
        if self.own.len() > Self::MAX_RANGES {
            self.own.remove(0);
        }
    }

    /// True if no other process can have held `core` since this runtime last did. `last` is the
    /// highest previous count of all cores in the grant, not of `core` alone.
    fn held_since(&self, core: usize, last: u64) -> bool {
        let count = self.core_counts[core];
        count != 0
            && (count == last
                || self
                    .own
                    .iter()
                    .any(|&(start, end)| start <= count && count < last && last <= end))
    }
}

impl Default for ImemTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl ImemTracker {
    pub fn new() -> Self {
        Self {
            core_tags: std::array::from_fn(|_| AtomicU64::new(0)),
            rmi_clean_uid: std::array::from_fn(|_| AtomicU64::new(0)),
            grants: Mutex::default(),
        }
    }

    /// Record a new core grant and forget the IMEM and RMI state of each core that another process
    /// may have held since this runtime's last grant of it.
    pub(crate) fn note_grant(&self, grant: &CoreLockGrant) {
        let mut grants = self.grants.lock().expect("core grant history lock");
        for (seq, _) in grant.selection.cores.iter().enumerate().filter(|c| *c.1) {
            if !grants.held_since(seq, grant.last_lock_count) {
                self.core_tags[seq].store(0, Ordering::Release);
                self.rmi_clean_uid[seq].store(0, Ordering::Release);
            }
            grants.core_counts[seq] = grant.current_lock_count;
        }
        grants.insert(grant.current_lock_count);
    }

    #[inline]
    pub fn make_tag(model_uid: u64, sub_id: u32) -> u64 {
        ((model_uid & 0xFFFF_FFFF) << 32) | u64::from(sub_id)
    }

    #[inline]
    pub fn is_resident(&self, imem_addr: u64, tag: u64) -> bool {
        imem_addr_to_core_seq(imem_addr)
            .is_some_and(|seq| self.core_tags[seq].load(Ordering::Acquire) == tag)
    }

    #[inline]
    pub fn is_same_model(&self, imem_addr: u64, model_uid: u64) -> bool {
        let want_hi = model_uid & 0xFFFF_FFFF;
        imem_addr_to_core_seq(imem_addr).is_some_and(|seq| {
            let cur = self.core_tags[seq].load(Ordering::Acquire);
            cur != 0 && (cur >> 32) == want_hi
        })
    }

    #[inline]
    pub fn record_upload(&self, imem_addr: u64, tag: u64) {
        if let Some(seq) = imem_addr_to_core_seq(imem_addr) {
            let prev = self.core_tags[seq].swap(tag, Ordering::AcqRel);
            self.record_upload_effects(seq, prev, tag);
        }
    }

    fn take_tag(&self, imem_addr: u64) -> Option<(usize, u64)> {
        imem_addr_to_core_seq(imem_addr)
            .map(|seq| (seq, self.core_tags[seq].swap(0, Ordering::AcqRel)))
    }

    fn record_upload_effects(&self, seq: usize, prev: u64, tag: u64) {
        let model_switched = prev == 0 || tag == 0 || (prev >> 32) != (tag >> 32);
        if model_switched {
            self.rmi_clean_uid[seq].store(0, Ordering::Release);
        }
        // A cluster's Global Core 0xFF40 program overwrites all 4 local cores' IMEMs and
        // broadcasts its Global RMI table to the cluster's local cores.
        if seq == 0 || seq == 5 {
            for loc in seq + 1..seq + 5 {
                self.core_tags[loc].store(0, Ordering::Release);
                if model_switched {
                    self.rmi_clean_uid[loc].store(0, Ordering::Release);
                }
            }
        }
    }

    /// Invalidate local-core IMEM tags on any cluster whose Global Core (`seq 0` or `seq 5`)
    /// just executed (`Global4`, `Global8`, or `Multi`), because the Global Core's `0xFF40`
    /// stream DMA-loads all 4 local cores' IMEMs with cluster-mode code.
    #[inline]
    pub fn invalidate_cluster_locals_imem(&self, dispatch: CoreSelection) {
        if dispatch.cores[0] {
            for slot in &self.core_tags[1..5] {
                slot.store(0, Ordering::Release);
            }
        }
        if dispatch.cores[5] {
            for slot in &self.core_tags[6..10] {
                slot.store(0, Ordering::Release);
            }
        }
    }

    /// Returns `true` iff every core in `sel` already has clean static RMI primed for `model_uid`.
    #[inline]
    pub fn is_rmi_clean_for_selection(&self, sel: CoreSelection, model_uid: u64) -> bool {
        if model_uid == 0 {
            return false;
        }
        for (seq, &selected) in sel.cores.iter().enumerate() {
            if selected && self.rmi_clean_uid[seq].load(Ordering::Acquire) != model_uid {
                return false;
            }
        }
        true
    }

    /// Mark all cores in `sel` as having clean static BAR4 RMI primed for `model_uid`.
    #[inline]
    pub fn record_rmi_clean_for_selection(&self, sel: CoreSelection, model_uid: u64) {
        for (seq, &selected) in sel.cores.iter().enumerate() {
            if selected {
                self.rmi_clean_uid[seq].store(model_uid, Ordering::Release);
            }
        }
    }

    /// Mark static BAR4 RMI dirty for all cores in `sel` (plus cluster local cores if a Global
    /// Core is included), forcing the next static inference to re-zero BAR4 RMI registers.
    #[inline]
    pub fn invalidate_rmi_for_selection(&self, sel: CoreSelection) {
        for (seq, &selected) in sel.cores.iter().enumerate() {
            if selected {
                self.rmi_clean_uid[seq].store(0, Ordering::Release);
            }
        }
        if sel.cores[0] {
            for slot in &self.rmi_clean_uid[1..5] {
                slot.store(0, Ordering::Release);
            }
        }
        if sel.cores[5] {
            for slot in &self.rmi_clean_uid[6..10] {
                slot.store(0, Ordering::Release);
            }
        }
    }
}

const MAX_REPLICATED_DDR_BYTES: u64 = 2 * 1024 * 1024 * 1024; // 2 GiB cap for auto-replication
const MAX_PINGPONG_DDR_BYTES: u64 = 1536 * 1024 * 1024; // 1.5 GiB cap for multi-unit ping-pong
const MAX_PINNED_POOL_BYTES: usize = 64 * 1024 * 1024; // 64 MiB per-tensor pin pool cap
const MAX_PINNED_POOL_SLOTS: usize = 24;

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

struct QuarantinedDdr {
    device: Arc<dyn AriesDevice>,
    phy_addr: u64,
    #[allow(dead_code)]
    byte_size: u64,
    released: bool,
}

impl QuarantinedDdr {
    fn release_now(&mut self) {
        if !self.released {
            let _ = self.device.free_ddr(self.phy_addr);
            self.released = true;
        }
    }

    fn disarm_keep_allocated(&mut self) {
        self.released = true;
    }
}

impl Drop for QuarantinedDdr {
    fn drop(&mut self) {
        if !self.released {
            let _ = self.device.free_ddr(self.phy_addr);
        }
    }
}

struct FaultGuardState {
    reason: String,
    /// `true` if a host<->device DMA fault occurred (no userspace DMA-drain ioctl exists).
    dma_uncertain: bool,
    /// `true` if a fault occurred on a caller-borrowed lease not owned by this guard.
    unowned_fault: bool,
    leases: Vec<CoreLease>,
    quarantined_ddr: Vec<QuarantinedDdr>,
}

impl Drop for FaultGuardState {
    fn drop(&mut self) {
        // Unquiesced teardown: hardware/DMA completion has NOT been confirmed (and any core unlock
        // could fail or leave an in-flight job referencing model DDR). Intentionally disarm both
        // retained leases and quarantined DDR allocations rather than unlocking cores or calling
        // `free_ddr` on memory the device may still own. On Linux the driver takes over on fd
        // close and holds quarantined resources until a verified reset.
        for lease in &mut self.leases {
            lease.disarm_keep_locked();
        }
        for ddr in &mut self.quarantined_ddr {
            ddr.disarm_keep_allocated();
        }
    }
}

/// Runtime-scoped quiescence guard retaining any `CoreLease` and model DDR allocations whose
/// hardware/DMA completion became uncertain, preventing core unlock, DDR free, or reuse even
/// across `LoadedModel` drop, reload, and unquiesced `AriesRuntime` teardown until completion and
/// unlock are explicitly confirmed (or the device fd closes / resets).
#[derive(Default)]
pub(crate) struct DeviceFaultGuard {
    state: Mutex<Option<FaultGuardState>>,
}

impl DeviceFaultGuard {
    pub(crate) fn new() -> Self {
        Self {
            state: Mutex::new(None),
        }
    }

    pub(crate) fn check(&self, context: &str) -> Result<()> {
        if let Some(ref st) = *self.state.lock().expect("device fault guard lock") {
            return Err(RuntimeError::InvalidConfig(format!(
                "device runtime poisoned after prior uncertain fault ({}); quiesce/reset device before {context}",
                st.reason
            )));
        }
        Ok(())
    }

    pub(crate) fn poison(&self, reason: String, lease: Option<CoreLease>) {
        self.poison_inner(reason, lease, false);
    }

    pub(crate) fn poison_dma(&self, err: &RuntimeError, lease: Option<CoreLease>) {
        if let RuntimeError::Ioctl(e) = err
            && e.dma_uncertain()
        {
            self.poison_inner(err.to_string(), lease, true);
        }
    }

    pub(crate) fn guard_dma<T>(&self, operation: &str, f: impl FnOnce() -> Result<T>) -> Result<T> {
        self.guard_dma_with_lease(operation, || None, f)
    }

    pub(crate) fn guard_dma_with_lease<T>(
        &self,
        operation: &str,
        quarantine_lease: impl FnOnce() -> Option<CoreLease>,
        f: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        self.check(operation)?;
        catch_staged_dma(
            |error| match error {
                Some(error) => self.poison_dma(error, quarantine_lease()),
                None => {
                    self.poison_inner(format!("{operation} panicked"), quarantine_lease(), true)
                }
            },
            f,
        )
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    }

    /// A rejected transfer can release its lease. An ambiguous compute failure
    /// still needs an explicit wait and unlock, regardless of its errno.
    pub(crate) fn handle_lease_error(&self, err: &RuntimeError, lease: CoreLease, dma: bool) {
        if dma {
            self.poison_dma(err, Some(lease));
        } else {
            self.poison(err.to_string(), Some(lease));
        }
    }

    fn poison_inner(&self, reason: String, lease: Option<CoreLease>, dma_uncertain: bool) {
        let unowned = lease.is_none();
        let mut guard = self.state.lock().expect("device fault guard lock");
        match *guard {
            Some(ref mut st) => {
                st.dma_uncertain |= dma_uncertain;
                st.unowned_fault |= unowned;
                if let Some(l) = lease {
                    st.leases.push(l);
                }
            }
            None => {
                let mut leases = Vec::new();
                if let Some(l) = lease {
                    leases.push(l);
                }
                *guard = Some(FaultGuardState {
                    reason,
                    dma_uncertain,
                    unowned_fault: unowned,
                    leases,
                    quarantined_ddr: Vec::new(),
                });
            }
        }
    }

    /// Attempt to explicitly confirm hardware quiescence (`wait_done` + `unlock_cores`) for every
    /// quarantined compute lease before releasing quarantined DDR allocations.
    ///
    /// Fails closed (retaining every lease and every DDR allocation) if a DMA fault occurred (no
    /// userspace DMA-drain ioctl), if an unowned lease faulted, if any `wait_done` fails, or if
    /// any `unlock_cores` fails.
    pub(crate) fn try_quiesce(&self, timeout_ms: u64) -> Result<()> {
        let mut guard = self.state.lock().expect("device fault guard lock");
        let Some(ref mut st) = *guard else {
            return Ok(());
        };
        if st.dma_uncertain {
            return Err(RuntimeError::InvalidConfig(format!(
                "cannot confirm DMA quiescence after fault ({}); keeping quarantined DDR and leases until fd close or device reset",
                st.reason
            )));
        }
        if st.unowned_fault {
            return Err(RuntimeError::InvalidConfig(format!(
                "cannot confirm quiescence for unowned lease fault ({}); keeping quarantined DDR until fd close or device reset",
                st.reason
            )));
        }

        let mut remaining = Vec::new();
        let mut first_err: Option<RuntimeError> = None;
        for mut lease in st.leases.drain(..) {
            if first_err.is_some() {
                remaining.push(lease);
                continue;
            }
            if let Err(e) = lease.wait_done(timeout_ms) {
                first_err = Some(RuntimeError::Ioctl(e));
                remaining.push(lease);
                continue;
            }
            if let Err(e) = lease.try_unlock() {
                first_err = Some(RuntimeError::Ioctl(e));
                remaining.push(lease);
            }
        }
        st.leases = remaining;
        if let Some(err) = first_err {
            return Err(err);
        }

        for ddr in &mut st.quarantined_ddr {
            ddr.release_now();
        }
        st.quarantined_ddr.clear();
        *guard = None;
        Ok(())
    }

    /// If the runtime is currently poisoned, take ownership of `phy_addr` so `DdrAllocation::drop`
    /// does not free device memory while unconfirmed work may still be reading or writing it.
    pub(crate) fn quarantine_ddr_if_poisoned(
        &self,
        device: Arc<dyn AriesDevice>,
        phy_addr: u64,
        byte_size: u64,
    ) -> bool {
        let mut guard = self.state.lock().expect("device fault guard lock");
        if let Some(ref mut st) = *guard {
            st.quarantined_ddr.push(QuarantinedDdr {
                device,
                phy_addr,
                byte_size,
                released: false,
            });
            true
        } else {
            false
        }
    }
}

/// Arm only after local validation. An ioctl error or a panic during the transfer
/// retires the buffer and holds any attached arena, including on a worker unwind.
struct DmaTransferGuard<'a> {
    transfer_uncertain: &'a AtomicBool,
    keep: Option<&'a DdrKeepSwitch>,
    pending: bool,
}

impl<'a> DmaTransferGuard<'a> {
    fn new(transfer_uncertain: &'a AtomicBool, keep: Option<&'a DdrKeepSwitch>) -> Self {
        Self {
            transfer_uncertain,
            keep,
            pending: true,
        }
    }

    fn finish(mut self, result: Result<()>) -> Result<()> {
        // Only an error that can leave a transfer running or its registration live
        // holds the buffer; setup, argument and timeout errors confirm the stop.
        self.pending = matches!(&result, Err(RuntimeError::Ioctl(e)) if e.dma_uncertain());
        result
    }
}

impl Drop for DmaTransferGuard<'_> {
    fn drop(&mut self) {
        if self.pending {
            self.transfer_uncertain.store(true, Ordering::Release);
            if let Some(keep) = self.keep {
                keep.keep_dma_buffers();
            }
        }
    }
}

/// Reusable pre-pinned host DMA buffer (`ARIES_IOC_DMA_ALLOC` once, unpinned on drop).
///
/// Backing storage is 4 KiB page-aligned in safe Rust. For mid-sized buffers exceeding the
/// driver's polled DMA threshold (e.g. `172 KiB` ImageNet inputs or `512 KiB` LLM `lm_head`
/// outputs > `64 KiB` poll cap, up to `16 * poll_threshold`), the contiguous slice is pinned as
/// page-aligned `<= poll_threshold` sub-chunks so every chunk hits the zero-repin polled DMA fast
/// path with zero DMA IRQs.
pub struct PinnedHostBuffer {
    device: Arc<dyn AriesDevice>,
    storage: Box<[u8]>,
    align_off: usize,
    byte_len: usize,
    dir: DmaDirection,
    pinned_chunks: Vec<(usize, usize)>,
    /// A failed DMA_FREE can have consumed the registration. A cleanup retry cannot undo it.
    leak_storage: AtomicBool,
    transfer_uncertain: AtomicBool,
    keep_switch: Option<DdrKeepSwitch>,
}

impl PinnedHostBuffer {
    pub fn new(device: Arc<dyn AriesDevice>, byte_len: usize, dir: DmaDirection) -> Result<Self> {
        Self::new_or_retain(device, byte_len, dir).map_err(|boxed| boxed.1)
    }

    /// Keep this backing allocation if any DMA in the same arena becomes unconfirmed.
    pub fn with_keep_switch(mut self, switch: DdrKeepSwitch) -> Self {
        self.keep_switch = Some(switch);
        self
    }

    /// A zero-length buffer with no registration, returned with an error when nothing was pinned.
    fn unpinned_empty(device: Arc<dyn AriesDevice>, dir: DmaDirection) -> Self {
        Self {
            device,
            storage: Box::new([]),
            align_off: 0,
            byte_len: 0,
            dir,
            pinned_chunks: Vec::new(),
            leak_storage: AtomicBool::new(false),
            transfer_uncertain: AtomicBool::new(false),
            keep_switch: None,
        }
    }

    /// Allocate a 4 KiB-aligned DMA buffer and attempt to pin it.
    ///
    /// - Full pin success: returns `Ok(buf)` with `buf.is_pinned() == true`.
    /// - Pin failure with clean rollback: returns `Ok(buf)` with `buf.is_pinned() == false`, so
    ///   callers may safely fall back to unpinned or base buffers.
    /// - Pin failure whose rollback `dma_unpin` fails: returns `Err(Box::new((buf, err)))`
    ///   retaining full ownership of the backing allocation, device handle, and remaining live
    ///   `pinned_chunks` until the caller retries `buf.try_unpin()` or tears down the device.
    pub fn new_or_retain(
        device: Arc<dyn AriesDevice>,
        byte_len: usize,
        dir: DmaDirection,
    ) -> std::result::Result<Self, Box<(Self, RuntimeError)>> {
        if byte_len == 0 {
            return Err(Box::new((
                Self::unpinned_empty(device, dir),
                RuntimeError::InvalidConfig("cannot pin zero-length DMA buffer".into()),
            )));
        }
        const PAGE_SIZE: usize = 4096;
        const MAX_POLL_CHUNKS: usize = 16;
        let poll_threshold = device
            .fast_info()
            .ok()
            .flatten()
            .map(|fi| fi.poll_dma_threshold as usize)
            .unwrap_or(0);
        let chunk_cap = (poll_threshold / PAGE_SIZE) * PAGE_SIZE;
        let use_chunked_poll = chunk_cap >= PAGE_SIZE
            && byte_len > poll_threshold
            && byte_len.div_ceil(chunk_cap) <= MAX_POLL_CHUNKS
            && std::env::var_os("ARIES_NO_CHUNKED_POLL").is_none();

        let planned_chunks: Vec<(usize, usize)> = if use_chunked_poll {
            let mut v = Vec::with_capacity(byte_len.div_ceil(chunk_cap));
            let mut off = 0usize;
            while off < byte_len {
                let clen = (byte_len - off).min(chunk_cap);
                v.push((off, clen));
                off += clen;
            }
            v
        } else {
            vec![(0, byte_len)]
        };
        Self::pin_planned(device, byte_len, dir, &planned_chunks)
    }

    /// Like [`Self::new_or_retain`], but pins the buffer as `parts` page-aligned registrations of
    /// near-equal size (the last takes the remainder), whatever the polled-DMA threshold. Each
    /// registration is then one driver DMA job, and [`Self::write_to_npu_with`] /
    /// [`Self::read_from_npu_with`] can run the jobs concurrently.
    pub fn new_split_or_retain(
        device: Arc<dyn AriesDevice>,
        byte_len: usize,
        dir: DmaDirection,
        parts: usize,
    ) -> std::result::Result<Self, Box<(Self, RuntimeError)>> {
        const PAGE_SIZE: usize = 4096;
        if byte_len == 0 || parts == 0 {
            return Self::new_or_retain(device, byte_len, dir);
        }
        let Some(piece) = byte_len
            .div_ceil(parts)
            .div_ceil(PAGE_SIZE)
            .checked_mul(PAGE_SIZE)
        else {
            return Err(Box::new((
                Self::unpinned_empty(device, dir),
                RuntimeError::InvalidConfig(format!(
                    "split pin of {byte_len} B in {parts} parts overflows the page rounding"
                )),
            )));
        };
        let mut planned_chunks = Vec::with_capacity(parts);
        let mut off = 0usize;
        while off < byte_len {
            let clen = (byte_len - off).min(piece);
            planned_chunks.push((off, clen));
            off += clen;
        }
        Self::pin_planned(device, byte_len, dir, &planned_chunks)
    }

    /// Allocate a 4 KiB-aligned buffer of `byte_len` bytes and pin it as `planned_chunks`
    /// (contiguous `(offset, len)` registrations covering the buffer), with the rollback contract
    /// of [`Self::new_or_retain`].
    fn pin_planned(
        device: Arc<dyn AriesDevice>,
        byte_len: usize,
        dir: DmaDirection,
        planned_chunks: &[(usize, usize)],
    ) -> std::result::Result<Self, Box<(Self, RuntimeError)>> {
        const PAGE_SIZE: usize = 4096;
        let Some(storage_len) = byte_len.checked_add(PAGE_SIZE) else {
            return Err(Box::new((
                Self::unpinned_empty(device, dir),
                RuntimeError::InvalidConfig(format!(
                    "DMA buffer of {byte_len} B overflows its alignment padding"
                )),
            )));
        };
        let storage = vec![0u8; storage_len].into_boxed_slice();
        let raw_ptr = storage.as_ptr() as usize;
        let align_off = (PAGE_SIZE - (raw_ptr & (PAGE_SIZE - 1))) & (PAGE_SIZE - 1);
        let base_ptr = (raw_ptr + align_off) as u64;

        let mut pinned_chunks = Vec::with_capacity(planned_chunks.len());
        let mut pin_ok = true;
        for &(off, clen) in planned_chunks {
            if device
                .dma_pin(base_ptr + off as u64, clen as u64, dir)
                .is_ok()
            {
                pinned_chunks.push((off, clen));
            } else {
                pin_ok = false;
                break;
            }
        }
        let mut buf = Self {
            device,
            storage,
            align_off,
            byte_len,
            dir,
            pinned_chunks,
            leak_storage: AtomicBool::new(false),
            transfer_uncertain: AtomicBool::new(false),
            keep_switch: None,
        };
        if !pin_ok && let Err(unpin_err) = buf.try_unpin() {
            return Err(Box::new((buf, unpin_err)));
        }
        Ok(buf)
    }

    /// Attempt to release every active DMA registration owned by this buffer.
    ///
    /// Failed chunks remain tracked for explicit cleanup. The buffer stays cleanup-only even
    /// if a later attempt releases all the remaining registrations.
    pub fn try_unpin(&mut self) -> Result<()> {
        if self.dma_uncertain() {
            return Err(RuntimeError::InvalidConfig(
                "cannot unpin buffers after an unconfirmed DMA".into(),
            ));
        }
        if self.pinned_chunks.is_empty() {
            return Ok(());
        }
        let base_ptr = self.as_slice().as_ptr() as u64;
        let mut remaining = Vec::new();
        let mut first_err: Option<RuntimeError> = None;
        for &(off, clen) in &self.pinned_chunks {
            match self
                .device
                .dma_unpin(base_ptr + off as u64, clen as u64, self.dir)
            {
                Ok(()) => {}
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(RuntimeError::Ioctl(e));
                    }
                    remaining.push((off, clen));
                }
            }
        }
        self.pinned_chunks = remaining;
        if let Some(err) = first_err {
            *self.leak_storage.get_mut() = true;
            Err(err)
        } else {
            Ok(())
        }
    }

    fn dma_uncertain(&self) -> bool {
        self.transfer_uncertain.load(Ordering::Acquire)
            || self
                .keep_switch
                .as_ref()
                .is_some_and(DdrKeepSwitch::dma_uncertain)
    }

    fn cleanup_only(&self) -> bool {
        self.leak_storage.load(Ordering::Acquire) || self.dma_uncertain()
    }

    pub fn is_pinned(&self) -> bool {
        !self.pinned_chunks.is_empty() && !self.cleanup_only()
    }

    fn verify_dma_coverage(&self, req_len: usize) -> Result<usize> {
        if self.cleanup_only() {
            return Err(RuntimeError::InvalidConfig(
                "DMA buffer is cleanup-only after an unconfirmed transfer or failed unpin".into(),
            ));
        }
        if req_len > self.byte_len {
            return Err(RuntimeError::InvalidConfig(format!(
                "DMA transfer length {req_len} B exceeds buffer capacity {} B",
                self.byte_len
            )));
        }
        if !self.pinned_chunks.is_empty() {
            let mut covered = 0usize;
            for &(off, clen) in &self.pinned_chunks {
                if off != covered {
                    return Err(RuntimeError::InvalidConfig(format!(
                        "pinned DMA chunks have gap at offset {covered} (next chunk at {off})"
                    )));
                }
                covered = covered.saturating_add(clen);
                if covered >= req_len {
                    break;
                }
            }
            if covered < req_len {
                return Err(RuntimeError::InvalidConfig(format!(
                    "pinned DMA chunks cover only {covered} B of requested {req_len} B"
                )));
            }
        }
        Ok(req_len)
    }

    pub fn pinned_chunk_count(&self) -> usize {
        self.pinned_chunks.len()
    }

    pub fn len(&self) -> usize {
        self.byte_len
    }

    pub fn is_empty(&self) -> bool {
        self.byte_len == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.storage[self.align_off..self.align_off + self.byte_len]
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.storage[self.align_off..self.align_off + self.byte_len]
    }

    pub fn write_to_npu(&self, npu_phy_addr: u64, len: usize) -> Result<()> {
        let n = self.verify_dma_coverage(len)?;
        check_npu_range(npu_phy_addr, n)?;
        let dma = DmaTransferGuard::new(&self.transfer_uncertain, self.keep_switch.as_ref());
        let slice = self.as_slice();
        let result = if !self.pinned_chunks.is_empty() {
            let base_ptr = slice.as_ptr() as u64;
            self.pinned_chunks
                .iter()
                .take_while(|&&(off, _)| off < n)
                .try_for_each(|&(off, clen)| {
                    let take = (n - off).min(clen);
                    self.device.dma_write_pinned(
                        npu_phy_addr + off as u64,
                        base_ptr + off as u64,
                        0,
                        &slice[off..off + take],
                    )
                })
        } else if n <= 65_536 {
            self.device
                .dma_write_fast(npu_phy_addr, &slice[..n], 20_000)
        } else {
            self.device.dma_write(npu_phy_addr, &slice[..n])
        };
        dma.finish(result.map_err(RuntimeError::Ioctl))
    }

    pub fn read_from_npu(&mut self, npu_phy_addr: u64, len: usize) -> Result<()> {
        let n = self.verify_dma_coverage(len)?;
        check_npu_range(npu_phy_addr, n)?;
        let dma = DmaTransferGuard::new(&self.transfer_uncertain, self.keep_switch.as_ref());
        let base_ptr = self.as_slice().as_ptr() as u64;
        let slice = &mut self.storage[self.align_off..self.align_off + n];
        let result = if !self.pinned_chunks.is_empty() {
            self.pinned_chunks
                .iter()
                .take_while(|&&(off, _)| off < n)
                .try_for_each(|&(off, clen)| {
                    let take = (n - off).min(clen);
                    self.device.dma_read_pinned(
                        npu_phy_addr + off as u64,
                        base_ptr + off as u64,
                        0,
                        &mut slice[off..off + take],
                    )
                })
        } else if n <= 65_536 {
            self.device.dma_read_fast(npu_phy_addr, slice, 20_000)
        } else {
            self.device.dma_read(npu_phy_addr, slice)
        };
        dma.finish(result.map_err(RuntimeError::Ioctl))
    }

    /// The `(offset, length)` pieces of a `len`-byte transfer, one per pinned registration.
    fn transfer_pieces(&self, len: usize) -> Vec<(usize, usize)> {
        self.pinned_chunks
            .iter()
            .take_while(|&&(off, _)| off < len)
            .map(|&(off, clen)| (off, (len - off).min(clen)))
            .collect()
    }

    /// Same transfer as [`Self::write_to_npu`]; when the buffer has two or more registrations,
    /// each registration's DMA job is handed to `run`, which may execute them concurrently. The
    /// bytes written and their device addresses are those of [`Self::write_to_npu`].
    pub fn write_to_npu_with(
        &self,
        npu_phy_addr: u64,
        len: usize,
        run: ChunkRunner<'_>,
    ) -> Result<()> {
        let n = self.verify_dma_coverage(len)?;
        check_npu_range(npu_phy_addr, n)?;
        let pieces = self.transfer_pieces(n);
        if pieces.len() < 2 {
            return self.write_to_npu(npu_phy_addr, len);
        }
        let dma = DmaTransferGuard::new(&self.transfer_uncertain, self.keep_switch.as_ref());
        let slice = self.as_slice();
        let base_ptr = slice.as_ptr() as u64;
        let jobs = JobLedger::new(pieces.len());
        run(pieces.len(), &|i| {
            if jobs.stopped() {
                return;
            }
            let Some(&(off, take)) = pieces.get(i) else {
                jobs.mark_bad_index();
                return;
            };
            let src = &slice[off..off + take];
            jobs.start();
            jobs.record(
                i,
                self.device.dma_write_pinned(
                    npu_phy_addr + off as u64,
                    base_ptr + off as u64,
                    0,
                    src,
                ),
            );
        });
        jobs.finish(dma)
    }

    /// Same transfer as [`Self::read_from_npu`], with the per-registration DMA jobs handed to
    /// `run` as in [`Self::write_to_npu_with`]. Each job fills its own disjoint byte range.
    pub fn read_from_npu_with(
        &mut self,
        npu_phy_addr: u64,
        len: usize,
        run: ChunkRunner<'_>,
    ) -> Result<()> {
        let n = self.verify_dma_coverage(len)?;
        check_npu_range(npu_phy_addr, n)?;
        let pieces = self.transfer_pieces(n);
        if pieces.len() < 2 {
            return self.read_from_npu(npu_phy_addr, len);
        }
        let dma = DmaTransferGuard::new(&self.transfer_uncertain, self.keep_switch.as_ref());
        let device = self.device.clone();
        let base_ptr = self.as_slice().as_ptr() as u64;
        let mut rest = &mut self.storage[self.align_off..self.align_off + n];
        let mut dsts = Vec::with_capacity(pieces.len());
        for &(_, take) in &pieces {
            let (head, tail) = rest.split_at_mut(take);
            dsts.push(Mutex::new(head));
            rest = tail;
        }
        let jobs = JobLedger::new(pieces.len());
        run(pieces.len(), &|i| {
            if jobs.stopped() {
                return;
            }
            let (Some(&(off, _)), Some(slot)) = (pieces.get(i), dsts.get(i)) else {
                jobs.mark_bad_index();
                return;
            };
            let mut dst = slot.lock().expect("dma piece");
            jobs.start();
            jobs.record(
                i,
                device.dma_read_pinned(
                    npu_phy_addr + off as u64,
                    base_ptr + off as u64,
                    0,
                    &mut dst,
                ),
            );
        });
        jobs.finish(dma)
    }
}

/// Reject a transfer whose last device byte would wrap past the end of the address space. Every
/// transfer checks its whole range here before it issues any job, so no piece of a wrapped range
/// reaches the driver.
fn check_npu_range(npu_phy_addr: u64, len: usize) -> Result<()> {
    if len == 0 {
        return Ok(());
    }
    u64::try_from(len - 1)
        .ok()
        .and_then(|last| npu_phy_addr.checked_add(last))
        .map(|_| ())
        .ok_or_else(|| {
            RuntimeError::InvalidConfig(format!(
                "DMA range 0x{npu_phy_addr:x} + {len} B wraps the device address space"
            ))
        })
}

/// Outcome of the DMA jobs of one [`ChunkRunner`] transfer: once a job fails, later jobs are
/// skipped, and [`JobLedger::finish`] reports the first error, or an error when the runner did
/// not run every job exactly once.
struct JobLedger {
    failed: AtomicBool,
    done: Vec<AtomicBool>,
    unsettled: AtomicUsize,
    misrun: AtomicBool,
    first_err: Mutex<Option<IoctlError>>,
}

impl JobLedger {
    fn new(jobs: usize) -> Self {
        Self {
            failed: AtomicBool::new(false),
            done: (0..jobs).map(|_| AtomicBool::new(false)).collect(),
            unsettled: AtomicUsize::new(0),
            misrun: AtomicBool::new(false),
            first_err: Mutex::new(None),
        }
    }

    fn stopped(&self) -> bool {
        self.failed.load(Ordering::Acquire)
    }

    /// The runner passed an index outside `0..jobs`.
    fn mark_bad_index(&self) {
        self.misrun.store(true, Ordering::Release);
        self.failed.store(true, Ordering::Release);
    }

    fn start(&self) {
        self.unsettled.fetch_add(1, Ordering::Relaxed);
    }

    fn record(&self, i: usize, res: aries_ioctl::Result<()>) {
        match res {
            Ok(()) => {
                if self.done[i].swap(true, Ordering::AcqRel) {
                    // The same job ran twice, so some other job may never have run.
                    self.misrun.store(true, Ordering::Release);
                }
            }
            Err(e) => {
                self.failed.store(true, Ordering::Release);
                let mut first = self.first_err.lock().expect("dma error slot");
                // A sibling job can fail after a timeout. Its unconfirmed transfer still
                // owns its registration and DDR range.
                if first
                    .as_ref()
                    .is_none_or(|previous| e.dma_uncertain() && !previous.dma_uncertain())
                {
                    *first = Some(e);
                }
            }
        }
        self.unsettled.fetch_sub(1, Ordering::Relaxed);
    }

    fn finish(self, dma: DmaTransferGuard<'_>) -> Result<()> {
        // The runner has joined all jobs. A device call that panicked never reached record(),
        // so keep the guard armed even if another job reported a confirmed timeout.
        let unsettled = self.unsettled.load(Ordering::Relaxed);
        let result = self.result();
        if unsettled == 0 {
            return dma.finish(result);
        }
        // Callers with their own guards only see the error, so it must count as uncertain.
        let transfer = match result {
            Err(RuntimeError::Ioctl(e)) if e.dma_uncertain() => return Err(e.into()),
            Err(e) => e.to_string(),
            Ok(()) => "no other error".into(),
        };
        Err(IoctlError::DmaCleanup {
            transfer,
            release: format!("not attempted, {unsettled} started jobs never returned"),
        }
        .into())
    }

    fn result(self) -> Result<()> {
        if let Some(e) = self.first_err.into_inner().expect("dma error slot") {
            return Err(e.into());
        }
        let jobs = self.done.len();
        if self.misrun.into_inner() {
            return Err(RuntimeError::InvalidConfig(format!(
                "DMA runner ran a job twice or outside 0..{jobs}"
            )));
        }
        let done = self
            .done
            .into_iter()
            .filter(|d| d.load(Ordering::Acquire))
            .count();
        if done != jobs {
            return Err(RuntimeError::InvalidConfig(format!(
                "DMA runner completed {done} of {jobs} jobs"
            )));
        }
        Ok(())
    }
}

/// Executes `job(i)` for every `i` in `0..n`, possibly on several threads at once, and returns
/// after all of them finished.
pub type ChunkRunner<'a> = &'a (dyn Fn(usize, &(dyn Fn(usize) + Sync)) + Sync);

impl Drop for PinnedHostBuffer {
    fn drop(&mut self) {
        if *self.leak_storage.get_mut() || self.try_unpin().is_err() {
            std::mem::forget(std::mem::take(&mut self.storage));
            let _ = writeln!(
                std::io::stderr(),
                "aries-rt: leaking {}-byte host buffer after unconfirmed DMA or DMA_FREE failure",
                self.byte_len
            );
        }
        if !self.storage.is_empty() {
            self.device
                .dma_host_release(self.as_slice().as_ptr() as u64, self.byte_len);
        }
    }
}

/// Pre-pinned `0xFF14` IMEM bootstrap buffer enabling microsecond ping-pong / variant switches
/// with zero per-swap `DMA_ALLOC`/`DMA_FREE` IOMMU churn (plus optional BAR4 WC `mmap` path).
pub struct PinnedImemBlob {
    pub imem_addr: u64,
    buf: PinnedHostBuffer,
    use_mmap: bool,
    fault_guard: Option<Arc<DeviceFaultGuard>>,
    /// Legacy compiler `0xFF14` bootstraps (> 128 B, e.g. 320 B) overwrite IMEM at `0x0880_0000`
    /// with the main `0xFF40` program without restoring an entry trampoline on halt, so they must
    /// be re-uploaded before each execution. Modern 128 B bootstraps stay reusable (`false`).
    pub always_reload: bool,
}

impl PinnedImemBlob {
    pub fn new(device: Arc<dyn AriesDevice>, imem_addr: u64, bytes: &[u8]) -> Result<Self> {
        let mut buf = PinnedHostBuffer::new(device, bytes.len(), DmaDirection::ToDevice)?;
        buf.as_mut_slice().copy_from_slice(bytes);
        // BAR4 write-combining mmap is enabled by default (zero syscalls, zero DMA channel lock
        // contention); transparently falls back to DMA when unsupported (e.g. MockDevice) or
        // explicitly disabled via `ARIES_NO_MMAP_IMEM=1`.
        let use_mmap = std::env::var_os("ARIES_NO_MMAP_IMEM").is_none();
        let always_reload = bytes.len() > 128;
        Ok(Self {
            imem_addr,
            buf,
            use_mmap,
            fault_guard: None,
            always_reload,
        })
    }

    fn with_fault_guard(mut self, fault_guard: &Arc<DeviceFaultGuard>) -> Self {
        self.fault_guard = Some(Arc::clone(fault_guard));
        self
    }

    pub fn upload(&self, device: &dyn AriesDevice) -> Result<()> {
        if let Some(guard) = &self.fault_guard {
            guard.check("uploading an IMEM bootstrap")?;
        }
        if self.use_mmap && device.bar4_write_cached(self.imem_addr, self.buf.as_slice())? {
            return Ok(());
        }
        let upload = || self.buf.write_to_npu(self.imem_addr, self.buf.len());
        if let Some(guard) = &self.fault_guard {
            // A failed DMA may still overwrite this core's fixed IMEM address.
            guard.guard_dma("IMEM bootstrap upload", upload)
        } else {
            upload()
        }
    }

    fn upload_tracked(
        &self,
        device: &dyn AriesDevice,
        tracker: &ImemTracker,
        tag: u64,
    ) -> Result<()> {
        let previous = tracker.take_tag(self.imem_addr);
        self.upload(device)?;
        if let Some((seq, prev)) = previous {
            tracker.core_tags[seq].store(tag, Ordering::Release);
            // Use the pre-upload tag so a successful same-model switch keeps its clean RMI.
            tracker.record_upload_effects(seq, prev, tag);
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct RegionEntry {
    pub orig_start: u64,
    pub orig_end: u64,
    pub new_start: u64,
}

/// Address mapping from compiled `.mxq` NPU DDR addresses to live on-card physical addresses.
#[derive(Debug, Clone)]
pub enum AddressMap {
    FlatDelta(i64),
    PerBank {
        bank_deltas: [Option<i64>; ARIES_MAX_DDR_BANKS],
    },
    Regions {
        entries: Vec<RegionEntry>,
        fallback_delta: i64,
    },
}

impl AddressMap {
    fn needs_reloc(&self) -> bool {
        match self {
            Self::FlatDelta(d) => *d != 0,
            Self::PerBank { bank_deltas } => bank_deltas.iter().flatten().any(|&d| d != 0),
            Self::Regions { .. } => true,
        }
    }

    fn translate(&self, compiled_addr: u64) -> u64 {
        if compiled_addr < ARIES_DRAM_BASE {
            return compiled_addr;
        }
        match self {
            Self::FlatDelta(d) => apply_delta(compiled_addr, *d),
            Self::PerBank { bank_deltas } => {
                let bank = ((compiled_addr - ARIES_DRAM_BASE) >> 32) as usize;
                let delta = bank_deltas.get(bank).and_then(|&d| d).unwrap_or(0);
                apply_delta(compiled_addr, delta)
            }
            Self::Regions {
                entries,
                fallback_delta,
            } => {
                let idx = entries.partition_point(|e| e.orig_start <= compiled_addr);
                if idx > 0 {
                    let e = &entries[idx - 1];
                    if compiled_addr < e.orig_end {
                        return e.new_start + (compiled_addr - e.orig_start);
                    }
                }
                apply_delta(compiled_addr, *fallback_delta)
            }
        }
    }

    fn delta_for(&self, base_addr: u64) -> (u32, u32) {
        match self {
            Self::FlatDelta(d) => ((*d & 0xFFFF_FFFF) as u32, ((*d >> 32) & 0xF) as u32),
            Self::PerBank { bank_deltas } => {
                let bank = ((base_addr.saturating_sub(ARIES_DRAM_BASE)) >> 32) as usize;
                let d = bank_deltas.get(bank).and_then(|&x| x).unwrap_or(0);
                ((d & 0xFFFF_FFFF) as u32, ((d >> 32) & 0xF) as u32)
            }
            Self::Regions {
                entries,
                fallback_delta,
            } => {
                let idx = entries.partition_point(|e| e.orig_start <= base_addr);
                if idx > 0 {
                    let e = &entries[idx - 1];
                    if base_addr < e.orig_end {
                        let delta_lo = (e.new_start as u32).wrapping_sub(e.orig_start as u32);
                        let bank_delta = (((e.new_start >> 32) as u32)
                            .wrapping_sub((e.orig_start >> 32) as u32))
                            & 0xF;
                        return (delta_lo, bank_delta);
                    }
                }
                (
                    (*fallback_delta & 0xFFFF_FFFF) as u32,
                    ((*fallback_delta >> 32) & 0xF) as u32,
                )
            }
        }
    }
}

struct AlignedRegionTemplate {
    entries: Vec<(u64, u64, u64)>, // (orig_start, orig_end, rel_off)
    total_span: u64,
}

impl AlignedRegionTemplate {
    fn instantiate(&self, arena_base: u64, original_base: u64) -> AddressMap {
        let fallback_delta = (arena_base as i128 - original_base as i128) as i64;
        let entries = self
            .entries
            .iter()
            .map(|&(orig_start, orig_end, rel_off)| RegionEntry {
                orig_start,
                orig_end,
                new_start: arena_base + rel_off,
            })
            .collect();
        AddressMap::Regions {
            entries,
            fallback_delta,
        }
    }
}

struct PinnedPoolState {
    free: Vec<PinnedHostBuffer>,
    allocated: usize,
}

/// Concurrent pool of pre-pinned `PinnedHostBuffer`s eliminating worker serialization.
///
/// Pre-pins `initial_slots` buffers at model load time and grows lazily up to `max_slots`
/// under concurrent multi-worker load. The internal lock is only held for pointer pop/push,
/// never during CPU quantize/dequantize or DMA I/O.
pub struct PinnedBufferPool {
    device: Arc<dyn AriesDevice>,
    byte_len: usize,
    dir: DmaDirection,
    max_slots: usize,
    state: Mutex<PinnedPoolState>,
}

impl PinnedBufferPool {
    pub fn new(
        device: Arc<dyn AriesDevice>,
        byte_len: usize,
        dir: DmaDirection,
        initial_slots: usize,
    ) -> Option<Arc<Self>> {
        if byte_len == 0 {
            return None;
        }
        let max_slots = (MAX_PINNED_POOL_BYTES / byte_len).clamp(1, MAX_PINNED_POOL_SLOTS);
        let init = initial_slots.clamp(1, max_slots);
        let mut free = Vec::with_capacity(init);
        for _ in 0..init {
            if let Ok(buf) = PinnedHostBuffer::new(device.clone(), byte_len, dir) {
                free.push(buf);
            } else {
                break;
            }
        }
        if free.is_empty() {
            return None;
        }
        let allocated = free.len();
        Some(Arc::new(Self {
            device,
            byte_len,
            dir,
            max_slots,
            state: Mutex::new(PinnedPoolState { free, allocated }),
        }))
    }

    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    pub fn acquire(self: &Arc<Self>) -> Option<PinnedBufferGuard> {
        let should_alloc = {
            let mut st = self.state.lock().expect("pinned pool lock");
            if let Some(buf) = st.free.pop() {
                return Some(PinnedBufferGuard {
                    pool: Arc::clone(self),
                    buf: Some(buf),
                });
            }
            if st.allocated < self.max_slots {
                st.allocated += 1;
                true
            } else {
                false
            }
        };

        if !should_alloc {
            return None;
        }

        match PinnedHostBuffer::new(self.device.clone(), self.byte_len, self.dir) {
            Ok(buf) => Some(PinnedBufferGuard {
                pool: Arc::clone(self),
                buf: Some(buf),
            }),
            Err(_) => {
                let mut st = self.state.lock().expect("pinned pool lock");
                st.allocated = st.allocated.saturating_sub(1);
                None
            }
        }
    }
}

/// RAII lease of a `PinnedHostBuffer` checked out from `PinnedBufferPool`.
pub struct PinnedBufferGuard {
    pool: Arc<PinnedBufferPool>,
    buf: Option<PinnedHostBuffer>,
}

impl PinnedBufferGuard {
    pub fn as_slice(&self) -> &[u8] {
        self.buf.as_ref().expect("guard active").as_slice()
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        self.buf.as_mut().expect("guard active").as_mut_slice()
    }

    pub fn write_to_npu(&self, npu_phy_addr: u64, len: usize) -> Result<()> {
        self.buf
            .as_ref()
            .expect("guard active")
            .write_to_npu(npu_phy_addr, len)
    }

    pub fn read_from_npu(&mut self, npu_phy_addr: u64, len: usize) -> Result<()> {
        self.buf
            .as_mut()
            .expect("guard active")
            .read_from_npu(npu_phy_addr, len)
    }
}

impl Drop for PinnedBufferGuard {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            let mut st = self.pool.state.lock().expect("pinned pool lock");
            if buf.cleanup_only() {
                st.allocated -= 1;
            } else {
                st.free.push(buf);
            }
        }
    }
}

/// Shared switch for `DdrAllocation`s that unconfirmed device work may still use.
///
/// Once [`DdrKeepSwitch::keep_allocated`] is called, every attached allocation skips `free_ddr`
/// when it drops but still releases its device reference, so the region stays allocated until the
/// driver can safely reclaim it. Unconfirmed DMA also keeps the attached host buffers.
#[derive(Clone, Default)]
pub struct DdrKeepSwitch(Arc<AtomicU8>);

impl DdrKeepSwitch {
    const KEEP_DDR: u8 = 1;
    const KEEP_DMA: u8 = 2;

    pub fn new() -> Self {
        Self::default()
    }

    /// Keep every attached allocation allocated when it drops.
    pub fn keep_allocated(&self) {
        self.0.fetch_or(Self::KEEP_DDR, Ordering::SeqCst);
    }

    /// A core wait cannot confirm a DMA stop. Keep both sides of the transfer until reset.
    pub fn keep_dma_buffers(&self) {
        self.0
            .fetch_or(Self::KEEP_DDR | Self::KEEP_DMA, Ordering::SeqCst);
    }

    pub fn dma_uncertain(&self) -> bool {
        self.0.load(Ordering::SeqCst) & Self::KEEP_DMA != 0
    }

    pub fn is_set(&self) -> bool {
        self.0.load(Ordering::SeqCst) & Self::KEEP_DDR != 0
    }
}

/// Notify the owner before an unconfirmed DMA error or panic reaches its buffers.
/// Hold a panic for callers that must also retire an arena before resuming it.
#[doc(hidden)]
pub fn catch_staged_dma<T, E: std::error::Error + 'static>(
    on_uncertain: impl FnOnce(Option<&E>),
    f: impl FnOnce() -> std::result::Result<T, E>,
) -> std::thread::Result<std::result::Result<T, E>> {
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    match &outcome {
        Ok(Err(error)) => {
            let causes =
                std::iter::successors(Some(error as &(dyn std::error::Error + 'static)), |cause| {
                    cause.source()
                });
            if causes
                .filter_map(|cause| cause.downcast_ref::<IoctlError>())
                .any(IoctlError::dma_uncertain)
            {
                on_uncertain(Some(error));
            }
        }
        Err(_) => on_uncertain(None),
        Ok(Ok(_)) => {}
    }
    outcome
}

/// Keep an arena that an unconfirmed transfer may still touch.
#[doc(hidden)]
pub fn guard_staged_dma<T, E: std::error::Error + 'static>(
    keep: &DdrKeepSwitch,
    f: impl FnOnce() -> std::result::Result<T, E>,
) -> std::result::Result<T, E> {
    catch_staged_dma(|_| keep.keep_dma_buffers(), f)
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
}

/// RAII handle for an on-card NPU DDR region allocated via `ARIES_IOC_ALLOC_NPU_DDR`
/// (freed automatically on Drop unless quarantined by an active `DeviceFaultGuard` or kept by a
/// set `DdrKeepSwitch`).
pub struct DdrAllocation {
    device: Arc<dyn AriesDevice>,
    phy_addr: u64,
    byte_size: u64,
    fault_guard: Option<Arc<DeviceFaultGuard>>,
    keep_switch: Option<DdrKeepSwitch>,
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
            fault_guard: None,
            keep_switch: None,
        })
    }

    pub(crate) fn attach_fault_guard(&mut self, fault_guard: Arc<DeviceFaultGuard>) {
        self.fault_guard = Some(fault_guard);
    }

    /// Free the region now and report the result; `Drop` then does nothing. A region held by its
    /// keep switch or fault guard stays allocated and returns `Ok`. On an error `Drop` tries again.
    pub fn try_free(&mut self) -> Result<()> {
        if self.keep_switch.as_ref().is_some_and(DdrKeepSwitch::is_set) {
            return Ok(());
        }
        if !self.quarantine_if_poisoned() {
            self.device.free_ddr(self.phy_addr)?;
        }
        let done = DdrKeepSwitch::new();
        done.keep_allocated();
        self.keep_switch = Some(done);
        self.fault_guard = None;
        Ok(())
    }

    /// Skip `free_ddr` on drop once `switch` is set (see [`DdrKeepSwitch`]).
    pub fn attach_keep_switch(&mut self, switch: DdrKeepSwitch) {
        self.keep_switch = Some(switch);
    }

    pub fn phy_addr(&self) -> u64 {
        self.phy_addr
    }

    pub fn byte_size(&self) -> u64 {
        self.byte_size
    }

    fn quarantine_if_poisoned(&self) -> bool {
        self.fault_guard.as_ref().is_some_and(|guard| {
            guard.quarantine_ddr_if_poisoned(self.device.clone(), self.phy_addr, self.byte_size)
        })
    }
}

impl Drop for DdrAllocation {
    fn drop(&mut self) {
        if self.keep_switch.as_ref().is_some_and(DdrKeepSwitch::is_set)
            || self.quarantine_if_poisoned()
        {
            return;
        }
        let _ = self.device.free_ddr(self.phy_addr);
    }
}

/// Execution scheduling topology derived from loaded `0xFF14` IMEM replicas.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScheduleTopology {
    /// Any one of the loaded local cores (`[1,2,3,4,6,7,8,9]` for replicated `Single`).
    SingleCorePool(Vec<usize>),
    /// Any one of the loaded clusters (`[0, 5]` for replicated `Global4`/`Multi`, or `[0]`/`[5]`).
    ClusterPool(Vec<usize>),
    /// Both clusters together (`Global8` locking all 10 cores and triggering cores `{0, 5}`).
    GlobalAll,
}

impl ScheduleTopology {
    /// The part of this topology whose leases hold every core that `reg_writes` address.
    ///
    /// Register addresses name a core. A run on another core would not see the values, and the
    /// writes would change registers of a core that the run does not hold.
    pub(crate) fn for_registers(&self, reg_writes: &[(u64, u32)]) -> Result<Cow<'_, Self>> {
        let (pool, is_cluster) = match self {
            Self::GlobalAll => return Ok(Cow::Borrowed(self)),
            Self::ClusterPool(pool) => (pool, true),
            Self::SingleCorePool(pool) => (pool, false),
        };
        let mut wanted = None;
        for &(addr, _) in reg_writes {
            let target = match internal_addr_to_core_seq(addr) {
                Some(seq) if is_cluster => seq / 5 * 5,
                Some(seq) => seq,
                // The caller chose an address outside the cores. It suits any core of the pool
                // only if there is no choice.
                None if pool.len() == 1 => continue,
                None => {
                    return Err(RuntimeError::InvalidConfig(format!(
                        "register {addr:#x} belongs to no known core, but the model has programs \
                         for {}; nothing was written",
                        self.describe()
                    )));
                }
            };
            if !pool.contains(&target) || wanted.is_some_and(|w| w != target) {
                return Err(RuntimeError::InvalidConfig(format!(
                    "register {addr:#x} belongs to {}, but the model has programs for {} and one \
                     run takes only one of them; nothing was written",
                    if is_cluster {
                        format!("cluster {}", target / 5)
                    } else {
                        format!("core {target}")
                    },
                    self.describe()
                )));
            }
            wanted = Some(target);
        }
        Ok(match wanted {
            Some(target) if pool.len() > 1 && is_cluster => {
                Cow::Owned(Self::ClusterPool(vec![target]))
            }
            Some(target) if pool.len() > 1 => Cow::Owned(Self::SingleCorePool(vec![target])),
            _ => Cow::Borrowed(self),
        })
    }

    fn describe(&self) -> String {
        match self {
            Self::GlobalAll => "all cores".into(),
            Self::ClusterPool(pool) => {
                let clusters: Vec<_> = pool.iter().map(|seq| seq / 5).collect();
                format!("clusters {clusters:?}")
            }
            Self::SingleCorePool(pool) => format!("cores {pool:?}"),
        }
    }
}

/// Per-replica on-card DDR arena and address map (including auxiliary banks for >4 GiB models).
pub struct ReplicaArena {
    pub primary_core: usize,
    pub ddr_region: DdrAllocation,
    pub extra_ddr_regions: Vec<DdrAllocation>,
    pub relocation_delta: i64,
    pub addr_map: AddressMap,
}

/// One DDR arena + pre-pinned relocated `0xFF14` IMEM bootstraps for DMA/compute ping-pong.
pub struct PingPongArena {
    pub unit_idx: usize,
    pub topology: ScheduleTopology,
    pub ddr_region: DdrAllocation,
    pub relocation_delta: i64,
    pub addr_map: AddressMap,
    pub imem_blobs: Vec<PinnedImemBlob>,
}

struct UnitExecState {
    queue: VecDeque<Arc<UnitTicket>>,
    /// Closed to submissions after pool shutdown or worker exit.
    shutdown: bool,
}

/// Completion ticket for one NPU execution queued on a `PingPongUnit`.
pub struct UnitTicket {
    arena_idx: usize,
    done: AtomicBool,
    result: Mutex<Option<Result<()>>>,
    cv: Condvar,
}

impl UnitTicket {
    fn new(arena_idx: usize) -> Self {
        Self {
            arena_idx,
            done: AtomicBool::new(false),
            result: Mutex::new(None),
            cv: Condvar::new(),
        }
    }

    fn complete(&self, res: Result<()>) {
        let mut g = self.result.lock().expect("ticket result lock");
        *g = Some(res);
        self.done.store(true, Ordering::Release);
        self.cv.notify_one();
    }

    pub fn wait(&self) -> Result<()> {
        if self.done.load(Ordering::Acquire) {
            let mut g = self.result.lock().expect("ticket result lock");
            return g.take().unwrap_or(Ok(()));
        }
        let mut g = self.result.lock().expect("ticket result lock");
        while g.is_none() {
            g = self.cv.wait(g).expect("ticket result cv");
        }
        g.take().unwrap_or(Ok(()))
    }
}

struct PingPongUnit {
    unit_idx: usize,
    topology: ScheduleTopology,
    static_rmi_writes: Vec<(u64, u32)>,
    always_write_rmi: bool,
    pending_npu: AtomicUsize,
    queued_count: AtomicUsize,
    worker_spawned: AtomicBool,
    /// Serializes inline `execute_sync` core leases and drains any in-flight inline call before
    /// spawning the persistent `unit_worker_loop`, guaranteeing strictly exclusive `CoreLease`
    /// handoff across the 1-in-flight -> multi-worker transition.
    inline_gate: Mutex<()>,
    exec: Mutex<UnitExecState>,
    exec_cv: Condvar,
    worker_handle: Mutex<Option<thread::JoinHandle<()>>>,
}

impl PingPongUnit {
    fn complete(&self, ticket: &UnitTicket, result: Result<()>) {
        self.pending_npu.fetch_sub(1, Ordering::AcqRel);
        ticket.complete(result);
    }

    fn disconnect(&self) {
        let queued = {
            let mut st = self.exec.lock().expect("unit exec lock");
            st.shutdown = true;
            let queued = std::mem::take(&mut st.queue);
            self.queued_count.store(0, Ordering::Release);
            self.exec_cv.notify_all();
            queued
        };
        // Publish shutdown and detach the queue under exec, then take ticket locks separately.
        for ticket in queued {
            self.complete(&ticket, Err(RuntimeError::WorkerDisconnected));
        }
    }
}

struct PoolFreeState {
    unit_free_slots: Vec<Vec<usize>>,
    unit_outstanding: Vec<usize>,
    rr_cursor: usize,
}

pub(crate) struct PingPongInner {
    arenas: Vec<PingPongArena>,
    units: Vec<Arc<PingPongUnit>>,
    free_state: Mutex<PoolFreeState>,
    free_cv: Condvar,
    profile: Arc<StageProfile>,
    profiler: Option<Arc<aries_prof::Profiler>>,
    model_name: String,
    fault_guard: Arc<DeviceFaultGuard>,
}

fn write_bar4_regs_device(device: &dyn AriesDevice, writes: &[(u64, u32)]) -> Result<()> {
    if writes.is_empty() {
        return Ok(());
    }
    if device.bar4_write_regs_batch(writes)? {
        return Ok(());
    }
    for &(reg_addr, reg_val) in writes {
        let bytes = reg_val.to_le_bytes();
        if !device.bar4_write_cached(reg_addr, &bytes)? {
            device.reg_write32(reg_addr, reg_val)?;
        }
    }
    Ok(())
}

/// Collect static BAR4 RMI word indices that must be zeroed before executing a static model.
///
/// Always includes declared `@RMI` `id=16` (`in_delta`) and `id=17` (`out_delta`) indices, plus
/// the first 16 runtime-parameter words (`0..16`, one 64-byte BAR4 WC cache line covering
/// `+0x00 in_delta`, `+0x04 out_delta`, `+0x08 seq_len`, `+0x0c cache_end`, and extended slots)
/// for static models so stale values left in BAR4 SRAM by a prior vendor `Global4` or dynamic
/// model (which survive PCIe Secondary Bus Reset) are always cleared on first use.
pub(crate) fn collect_static_rmi_indices(
    rmi_entries: &[RmiEntry],
    has_dynamic_seq: bool,
) -> Vec<u32> {
    let mut indices: Vec<u32> = rmi_entries
        .iter()
        .filter(|e| matches!(e.id, 16 | 17))
        .map(|e| e.index)
        .collect();
    if !has_dynamic_seq {
        indices.extend(0..16);
    }
    indices.sort_unstable();
    indices.dedup();
    indices
}

/// Build `(bar4_addr, 0)` writes covering every core owned by `sel` for `indices`.
pub(crate) fn static_rmi_writes_for_selection(
    sel: CoreSelection,
    indices: &[u32],
) -> Vec<(u64, u32)> {
    if indices.is_empty() {
        return Vec::new();
    }
    let mut writes = Vec::with_capacity(sel.count() * indices.len());
    for (seq, &selected) in sel.cores.iter().enumerate() {
        if selected && let Some(base) = core_seq_to_rmi_base(seq) {
            for &index in indices {
                writes.push((base + u64::from(index) * 4, 0));
            }
        }
    }
    writes
}

fn static_rmi_writes_for_topology(
    topology: &ScheduleTopology,
    rmi_entries: &[RmiEntry],
    has_dynamic_seq: bool,
) -> Vec<(u64, u32)> {
    let indices = collect_static_rmi_indices(rmi_entries, has_dynamic_seq);
    if indices.is_empty() {
        return Vec::new();
    }
    // Always cover every core owned by the topology's CoreLease (global + all 4 local cores per
    // cluster for Global4/Multi/Global8, or the leased local core(s) for Single). On compiler
    // >= 1.4 this runs ONCE per model load / mode switch (~1-2 us) and costs 0 ns in steady state.
    let core_seqs: Vec<usize> = match topology {
        ScheduleTopology::GlobalAll => (0..10).collect(),
        ScheduleTopology::ClusterPool(cs) => {
            let mut v = Vec::new();
            for &c in cs {
                if c < 5 {
                    v.extend(0..5);
                } else {
                    v.extend(5..10);
                }
            }
            v.sort_unstable();
            v.dedup();
            v
        }
        ScheduleTopology::SingleCorePool(cs) => cs.clone(),
    };
    let mut writes = Vec::with_capacity(core_seqs.len() * indices.len());
    for seq in core_seqs {
        if let Some(base) = core_seq_to_rmi_base(seq) {
            for &index in &indices {
                writes.push((base + u64::from(index) * 4, 0));
            }
        }
    }
    writes
}

impl PingPongInner {
    /// Ensure `arena_idx`'s `0xFF14` IMEM bootstrap blobs are resident on-chip, coalescing
    /// multi-cluster BAR4 WC writes into a single fence/readback. Returns `Ok(true)` when a
    /// different model (or uninitialized core) previously owned IMEM so callers can re-zero
    /// per-unit static RMI registers once on model switch.
    fn activate(
        &self,
        device: &dyn AriesDevice,
        arena_idx: usize,
        model_uid: u64,
        tracker: &ImemTracker,
    ) -> Result<bool> {
        let prof = stage_profiling_enabled();
        let t0 = if prof { Some(Instant::now()) } else { None };
        let tag = ImemTracker::make_tag(model_uid, 0x8000_0000 | (arena_idx as u32));
        let blobs = &self.arenas[arena_idx].imem_blobs;

        let mut model_changed = false;
        let mut pending: [usize; 10] = [0; 10];
        let mut pending_len = 0usize;
        let mut all_use_mmap = true;

        for (i, blob) in blobs.iter().enumerate() {
            if !tracker.is_same_model(blob.imem_addr, model_uid) {
                model_changed = true;
            }
            if blob.always_reload || !tracker.is_resident(blob.imem_addr, tag) {
                if pending_len < pending.len() {
                    pending[pending_len] = i;
                    pending_len += 1;
                    if !blob.use_mmap {
                        all_use_mmap = false;
                    }
                } else {
                    all_use_mmap = false;
                }
            }
        }

        if pending_len == 0 {
            return Ok(model_changed);
        }

        let _prof_imem = aries_prof::TraceGuard::scheduler(
            self.profiler.as_deref(),
            &self.model_name,
            "imem_switch",
        );

        let mut batched_ok = false;
        if all_use_mmap && pending_len <= 10 {
            let mut batch: [(u64, &[u8]); 10] = [(0, &[]); 10];
            let mut previous = [None; 10];
            for k in 0..pending_len {
                let b = &blobs[pending[k]];
                batch[k] = (b.imem_addr, b.buf.as_slice());
                previous[k] = tracker.take_tag(b.imem_addr);
            }
            batched_ok = device.bar4_write_blocks_batch(&batch[..pending_len])?;
            // Under the core lease, replay the original tag updates in blob order on success.
            // A declined batch wrote nothing. Restore its tags for the per-blob fallback too.
            for &(seq, tag) in previous[..pending_len].iter().rev().flatten() {
                tracker.core_tags[seq].store(tag, Ordering::Release);
            }
            if batched_ok {
                if prof {
                    self.profile
                        .bar4_imem_hits
                        .fetch_add(pending_len as u64, Ordering::Relaxed);
                }
                for k in 0..pending_len {
                    let b = &blobs[pending[k]];
                    tracker.record_upload(b.imem_addr, if b.always_reload { 0 } else { tag });
                }
            }
        }

        if !batched_ok {
            for blob in blobs {
                if blob.always_reload || !tracker.is_resident(blob.imem_addr, tag) {
                    blob.upload_tracked(device, tracker, if blob.always_reload { 0 } else { tag })?;
                    if prof {
                        self.profile
                            .bar4_imem_fallbacks
                            .fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }

        if let Some(ts) = t0 {
            self.profile
                .imem_ns
                .fetch_add(ts.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        Ok(model_changed)
    }

    fn ensure_unit_worker(
        self: &Arc<Self>,
        unit: &Arc<PingPongUnit>,
        device: Arc<dyn AriesDevice>,
        scheduler: Arc<CoreScheduler>,
        imem_tracker: Arc<ImemTracker>,
        model_uid: u64,
        mode: CoreMode,
    ) {
        if unit.worker_spawned.load(Ordering::Acquire) {
            return;
        }
        let mut handle_slot = unit.worker_handle.lock().expect("unit handle lock");
        if handle_slot.is_some() {
            return;
        }
        // Publish `worker_spawned = true` and drain any active inline `execute_sync` call BEFORE
        // starting the persistent unit worker, guaranteeing strictly exclusive `CoreLease` handoff.
        unit.worker_spawned.store(true, Ordering::Release);
        {
            let _drain_inline = unit.inline_gate.lock().expect("unit inline drain");
        }
        let inner = Arc::clone(self);
        let unit_arc = Arc::clone(unit);
        let unit_idx = unit.unit_idx;
        let handle = thread::Builder::new()
            .name(format!("aries-unit-{unit_idx}"))
            .spawn(move || {
                unit_worker_loop(
                    inner,
                    unit_arc,
                    device,
                    scheduler,
                    imem_tracker,
                    model_uid,
                    mode,
                );
            })
            .expect("spawn aries unit dispatcher");
        *handle_slot = Some(handle);
    }
}

fn record_npu_timing(profile: &StageProfile, arena_idx: usize, elapsed_ns: u64) {
    profile.npu_ns.fetch_add(elapsed_ns, Ordering::Relaxed);
    if (arena_idx & 1) == 0 {
        profile
            .arena0_npu_ns
            .fetch_add(elapsed_ns, Ordering::Relaxed);
        profile.arena0_cnt.fetch_add(1, Ordering::Relaxed);
    } else {
        profile
            .arena1_npu_ns
            .fetch_add(elapsed_ns, Ordering::Relaxed);
        profile.arena1_cnt.fetch_add(1, Ordering::Relaxed);
    }
}

struct UnitWorkerGuard<'a> {
    unit: &'a PingPongUnit,
    fault_guard: &'a DeviceFaultGuard,
    held_lease: Option<CoreLease>,
    current: Option<Arc<UnitTicket>>,
    prev_done: Option<Arc<UnitTicket>>,
}

impl UnitWorkerGuard<'_> {
    fn complete_previous(&mut self) {
        if let Some(ticket) = self.prev_done.take() {
            self.unit.complete(&ticket, Ok(()));
        }
    }
}

impl Drop for UnitWorkerGuard<'_> {
    fn drop(&mut self) {
        if thread::panicking()
            && let Some(lease) = self.held_lease.take()
        {
            // A panic in dispatch or wait can also leave hardware using the model's DDR.
            self.fault_guard
                .poison("ping-pong worker panicked".into(), Some(lease));
        }
        self.unit.disconnect();
        for ticket in self.current.take().into_iter().chain(self.prev_done.take()) {
            self.unit
                .complete(&ticket, Err(RuntimeError::WorkerDisconnected));
        }
    }
}

fn unit_worker_loop(
    inner: Arc<PingPongInner>,
    unit: Arc<PingPongUnit>,
    device: Arc<dyn AriesDevice>,
    scheduler: Arc<CoreScheduler>,
    imem_tracker: Arc<ImemTracker>,
    model_uid: u64,
    mode: CoreMode,
) {
    let mut worker = UnitWorkerGuard {
        unit: &unit,
        fault_guard: &inner.fault_guard,
        held_lease: None,
        current: None,
        prev_done: None,
    };
    let prof = stage_profiling_enabled();
    let mut rmi_primed = false;

    loop {
        // Zero-bubble fast path: if the previous frame succeeded and the next frame is ALREADY
        // queued in `unit.exec`, pop it immediately and launch it on silicon BEFORE waking the
        // previous frame's host worker (overlapping futex wake + 1 KiB output DMA with compute).
        let next_immediate =
            if worker.prev_done.is_some() && unit.queued_count.load(Ordering::Acquire) > 0 {
                let mut st = unit.exec.lock().expect("unit exec lock");
                if let Some(t) = st.queue.pop_front() {
                    unit.queued_count.fetch_sub(1, Ordering::AcqRel);
                    Some(t)
                } else {
                    None
                }
            } else {
                None
            };

        let ticket = if let Some(t) = next_immediate {
            Some(t)
        } else {
            worker.complete_previous();
            // Short lock-free spin while holding CoreLease and another worker is finishing DMA
            // upload (~5-15 us) to avoid a futex sleep/wake hop between back-to-back frames.
            if worker.held_lease.is_some()
                && unit.queued_count.load(Ordering::Acquire) == 0
                && unit.pending_npu.load(Ordering::Acquire) > 0
            {
                for _ in 0..128 {
                    if unit.queued_count.load(Ordering::Acquire) > 0
                        || unit.pending_npu.load(Ordering::Acquire) == 0
                    {
                        break;
                    }
                    std::hint::spin_loop();
                }
            }

            let mut st = unit.exec.lock().expect("unit exec lock");
            loop {
                if let Some(t) = st.queue.pop_front() {
                    unit.queued_count.fetch_sub(1, Ordering::AcqRel);
                    break Some(t);
                }
                if st.shutdown {
                    break None;
                }
                if worker.held_lease.is_some() {
                    if unit.pending_npu.load(Ordering::Acquire) == 0 {
                        drop(st);
                        worker.held_lease = None;
                        rmi_primed = false;
                        st = unit.exec.lock().expect("unit exec lock");
                        continue;
                    }
                    let (g, wait_res) = unit
                        .exec_cv
                        .wait_timeout(st, Duration::from_micros(250))
                        .expect("unit exec cv");
                    st = g;
                    if wait_res.timed_out() && st.queue.is_empty() {
                        drop(st);
                        worker.held_lease = None;
                        rmi_primed = false;
                        st = unit.exec.lock().expect("unit exec lock");
                    }
                } else {
                    st = unit.exec_cv.wait(st).expect("unit exec cv");
                }
            }
        };

        let Some(ticket) = ticket else {
            drop(worker.held_lease.take());
            break;
        };
        let arena_idx = ticket.arena_idx;
        worker.current = Some(ticket);

        let prep_res: Result<(CoreSelection, CoreSelection, usize)> = (|| {
            inner.fault_guard.check("ping-pong dispatch")?;
            if worker.held_lease.is_none() {
                worker.held_lease = Some(scheduler.acquire_topology(mode, &unit.topology)?);
                rmi_primed = false;
            }
            let lease = worker.held_lease.as_ref().expect("core lease active");
            let leased_cores = lease.selection();
            let model_changed =
                inner.activate(device.as_ref(), arena_idx, model_uid, &imem_tracker)?;
            let rmi_dirty = !imem_tracker.is_rmi_clean_for_selection(leased_cores, model_uid);
            if !unit.static_rmi_writes.is_empty()
                && (!rmi_primed || rmi_dirty || unit.always_write_rmi || model_changed)
            {
                let tr = if prof { Some(Instant::now()) } else { None };
                let _prof_rmi = aries_prof::TraceGuard::scheduler(
                    inner.profiler.as_deref(),
                    &inner.model_name,
                    "bar4_rmi",
                );
                write_bar4_regs_device(device.as_ref(), &unit.static_rmi_writes)?;
                if let Some(ts) = tr {
                    inner
                        .profile
                        .rmi_ns
                        .fetch_add(ts.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                imem_tracker.record_rmi_clean_for_selection(leased_cores, model_uid);
                rmi_primed = true;
            }
            Ok((
                leased_cores,
                lease.dispatch_selection(),
                lease.primary_core(),
            ))
        })();

        let res = match prep_res {
            Err(e) => {
                worker.complete_previous();
                Err(e)
            }
            Ok((leased_cores, dispatch, core_seq)) => {
                let tn = if prof { Some(Instant::now()) } else { None };
                let _prof_npu = aries_prof::TraceGuard::npu_exec(
                    inner.profiler.as_deref(),
                    &inner.model_name,
                    mode,
                    core_seq,
                    None,
                );
                let exec_res: Result<()> = if worker.prev_done.is_some() {
                    let post_res = device.post_infer(dispatch);
                    worker.complete_previous();
                    if prof {
                        inner
                            .profile
                            .zero_bubble_launches
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    match post_res {
                        Ok(()) => device.wait_done(dispatch, 10_000).map_err(Into::into),
                        Err(e) => Err(e.into()),
                    }
                } else {
                    let op = CqBatchOp {
                        core_mask: dispatch.to_bitmask(),
                        cq_value: 0,
                        flags: ARIES_OPEN_OP_WAIT_DONE,
                        timeout_ms: 10_000,
                    };
                    match device.submit_batch(&[op]) {
                        Ok(1) => Ok(()),
                        Ok(n) => Err(RuntimeError::InvalidConfig(format!(
                            "ping-pong worker submit_batch returned {n}, expected 1"
                        ))),
                        Err(e) => Err(e.into()),
                    }
                };
                imem_tracker.invalidate_cluster_locals_imem(dispatch);
                if exec_res.is_err() {
                    imem_tracker.invalidate_rmi_for_selection(leased_cores);
                }
                if let Some(ts) = tn {
                    record_npu_timing(&inner.profile, arena_idx, ts.elapsed().as_nanos() as u64);
                }
                exec_res
            }
        };

        if let Err(err) = res {
            let reason = err.to_string();
            if let Some(lease) = worker.held_lease.take() {
                inner.fault_guard.poison(reason, Some(lease));
            } else {
                inner.fault_guard.poison(reason, None);
            }
            rmi_primed = false;
            let ticket = worker.current.take().expect("current unit ticket");
            unit.complete(&ticket, Err(err));
        } else {
            worker.prev_done = worker.current.take();
        }
    }
}

/// Multi-unit ping-pong coordinator (`Global8`: 1 unit x 2 arenas; `Global4`/`Multi`: 2 cluster
/// units x 2 arenas = 4 arenas; `Single`: 8 local-core units x 2 arenas = 16 arenas) with
/// per-unit least-loaded scheduling and persistent zero-bubble `CoreLease` handoff.
pub struct PingPongPool {
    inner: Arc<PingPongInner>,
}

impl PingPongPool {
    #[allow(clippy::too_many_arguments)]
    fn new(
        arenas: Vec<PingPongArena>,
        num_units: usize,
        rmi_entries: &[RmiEntry],
        has_dynamic_seq: bool,
        legacy_local_rmi: bool,
        profile: Arc<StageProfile>,
        profiler: Option<Arc<aries_prof::Profiler>>,
        model_name: String,
        fault_guard: Arc<DeviceFaultGuard>,
    ) -> Self {
        let num_units = num_units.max(1);
        let mut unit_topologies: Vec<Option<ScheduleTopology>> = vec![None; num_units];
        let mut unit_free_slots: Vec<Vec<usize>> = vec![Vec::new(); num_units];
        for (idx, arena) in arenas.iter().enumerate() {
            let u = arena.unit_idx.min(num_units - 1);
            if unit_topologies[u].is_none() {
                unit_topologies[u] = Some(arena.topology.clone());
            }
            unit_free_slots[u].push(idx);
        }
        // Reverse each unit's free stack so slot 0 (pre-loaded IMEM) is popped first (zero IMEM
        // swaps on 1-in-flight).
        for slots in &mut unit_free_slots {
            slots.reverse();
        }
        let units: Vec<Arc<PingPongUnit>> = (0..num_units)
            .map(|u| {
                let topology = unit_topologies[u]
                    .clone()
                    .unwrap_or(ScheduleTopology::GlobalAll);
                let static_rmi_writes =
                    static_rmi_writes_for_topology(&topology, rmi_entries, has_dynamic_seq);
                Arc::new(PingPongUnit {
                    unit_idx: u,
                    topology,
                    static_rmi_writes,
                    always_write_rmi: legacy_local_rmi,
                    pending_npu: AtomicUsize::new(0),
                    queued_count: AtomicUsize::new(0),
                    worker_spawned: AtomicBool::new(false),
                    inline_gate: Mutex::new(()),
                    exec: Mutex::new(UnitExecState {
                        queue: VecDeque::with_capacity(4),
                        shutdown: false,
                    }),
                    exec_cv: Condvar::new(),
                    worker_handle: Mutex::new(None),
                })
            })
            .collect();

        Self {
            inner: Arc::new(PingPongInner {
                arenas,
                units,
                free_state: Mutex::new(PoolFreeState {
                    unit_free_slots,
                    unit_outstanding: vec![0; num_units],
                    rr_cursor: 0,
                }),
                free_cv: Condvar::new(),
                profile,
                profiler,
                model_name,
                fault_guard,
            }),
        }
    }

    pub fn len(&self) -> usize {
        self.inner.arenas.len()
    }

    pub fn is_empty(&self) -> bool {
        self.inner.arenas.is_empty()
    }

    pub fn num_units(&self) -> usize {
        self.inner.units.len()
    }

    /// Check out an exclusive DDR arena from the least-loaded execution unit (blocks only if
    /// all arenas across every unit are simultaneously in use).
    pub fn acquire(&self) -> PingPongLease {
        let num_units = self.inner.units.len();
        let mut guard = self.inner.free_state.lock().expect("ping-pong free lock");
        let (unit_idx, idx) = loop {
            let total_outstanding: usize = guard.unit_outstanding.iter().sum();
            let start = if total_outstanding == 0 {
                0
            } else {
                guard.rr_cursor % num_units
            };
            let mut best_u: Option<usize> = None;
            let mut best_load = usize::MAX;
            for step in 0..num_units {
                let u = (start + step) % num_units;
                if !guard.unit_free_slots[u].is_empty() && guard.unit_outstanding[u] < best_load {
                    best_load = guard.unit_outstanding[u];
                    best_u = Some(u);
                    if best_load == 0 {
                        break;
                    }
                }
            }
            if let Some(u) = best_u {
                let arena_idx = guard.unit_free_slots[u].pop().expect("non-empty unit slot");
                guard.unit_outstanding[u] += 1;
                if total_outstanding > 0 {
                    guard.rr_cursor = (u + 1) % num_units;
                }
                self.inner.units[u]
                    .pending_npu
                    .fetch_add(1, Ordering::AcqRel);
                break (u, arena_idx);
            }
            guard = self.inner.free_cv.wait(guard).expect("ping-pong condvar");
        };
        PingPongLease {
            inner: Arc::clone(&self.inner),
            unit_idx,
            idx,
            npu_pending_armed: true,
        }
    }

    /// Submit `lease` to its unit's persistent zero-bubble dispatcher thread (spawning it lazily
    /// on first use) and return a `UnitTicket` immediately without blocking on NPU execution.
    pub fn submit_async(
        &self,
        lease: &mut PingPongLease,
        device: Arc<dyn AriesDevice>,
        scheduler: Arc<CoreScheduler>,
        imem_tracker: Arc<ImemTracker>,
        model_uid: u64,
        mode: CoreMode,
    ) -> Arc<UnitTicket> {
        let unit = &self.inner.units[lease.unit_idx];
        self.inner
            .ensure_unit_worker(unit, device, scheduler, imem_tracker, model_uid, mode);
        let ticket = Arc::new(UnitTicket::new(lease.idx));
        {
            let mut st = unit.exec.lock().expect("unit exec lock");
            if !st.shutdown {
                // Transfer `pending_npu` accounting to the unit worker thread.
                lease.npu_pending_armed = false;
                st.queue.push_back(Arc::clone(&ticket));
                unit.queued_count.fetch_add(1, Ordering::AcqRel);
                unit.exec_cv.notify_one();
                return ticket;
            }
        }
        lease.disarm_npu_pending();
        ticket.complete(Err(RuntimeError::WorkerDisconnected));
        ticket
    }

    /// Execute `lease` synchronously on its unit:
    /// - 1-in-flight (`pending_npu == 1 && !worker_spawned`): runs inline on the caller thread
    ///   with zero thread hops and zero extra threads.
    /// - Multi-worker (`pending_npu > 1 || worker_spawned`): hands off to the persistent
    ///   zero-bubble unit dispatcher holding `CoreLease` continuously across back-to-back frames.
    pub fn execute_sync(
        &self,
        lease: &mut PingPongLease,
        device: &Arc<dyn AriesDevice>,
        scheduler: &Arc<CoreScheduler>,
        imem_tracker: &Arc<ImemTracker>,
        model_uid: u64,
        mode: CoreMode,
    ) -> Result<()> {
        self.inner.fault_guard.check("ping-pong execute_sync")?;
        let unit = &self.inner.units[lease.unit_idx];
        if !unit.worker_spawned.load(Ordering::Acquire)
            && unit.pending_npu.load(Ordering::Acquire) <= 1
        {
            let inline_guard = unit.inline_gate.lock().expect("unit inline gate");
            if !unit.worker_spawned.load(Ordering::Acquire) {
                self.inner.fault_guard.check("ping-pong execute_sync")?;
                let prof = stage_profiling_enabled();
                let core_lease = scheduler.acquire_topology(mode, &unit.topology)?;
                let leased_cores = core_lease.selection();
                let res = (|| -> Result<()> {
                    let model_changed =
                        self.inner
                            .activate(device.as_ref(), lease.idx, model_uid, imem_tracker)?;
                    let rmi_dirty =
                        !imem_tracker.is_rmi_clean_for_selection(leased_cores, model_uid);
                    if !unit.static_rmi_writes.is_empty()
                        && (rmi_dirty || unit.always_write_rmi || model_changed)
                    {
                        let tr = if prof { Some(Instant::now()) } else { None };
                        let _prof_rmi = aries_prof::TraceGuard::scheduler(
                            self.inner.profiler.as_deref(),
                            &self.inner.model_name,
                            "bar4_rmi",
                        );
                        write_bar4_regs_device(device.as_ref(), &unit.static_rmi_writes)?;
                        if let Some(ts) = tr {
                            self.inner
                                .profile
                                .rmi_ns
                                .fetch_add(ts.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        }
                        imem_tracker.record_rmi_clean_for_selection(leased_cores, model_uid);
                    }
                    let dispatch = core_lease.dispatch_selection();
                    let core_seq = core_lease.primary_core();
                    let op = CqBatchOp {
                        core_mask: dispatch.to_bitmask(),
                        cq_value: 0,
                        flags: ARIES_OPEN_OP_WAIT_DONE,
                        timeout_ms: 10_000,
                    };
                    let tn = if prof { Some(Instant::now()) } else { None };
                    let submit_res = {
                        let _prof_npu = aries_prof::TraceGuard::npu_exec(
                            self.inner.profiler.as_deref(),
                            &self.inner.model_name,
                            mode,
                            core_seq,
                            None,
                        );
                        device.submit_batch(&[op])
                    };
                    imem_tracker.invalidate_cluster_locals_imem(dispatch);
                    let checked: Result<()> = match submit_res {
                        Ok(1) => Ok(()),
                        Ok(n) => {
                            imem_tracker.invalidate_rmi_for_selection(leased_cores);
                            Err(RuntimeError::InvalidConfig(format!(
                                "ping-pong inline submit_batch returned {n}, expected 1"
                            )))
                        }
                        Err(e) => {
                            imem_tracker.invalidate_rmi_for_selection(leased_cores);
                            Err(e.into())
                        }
                    };
                    checked?;
                    if let Some(ts) = tn {
                        record_npu_timing(
                            &self.inner.profile,
                            lease.idx,
                            ts.elapsed().as_nanos() as u64,
                        );
                    }
                    Ok(())
                })();
                if let Err(ref err) = res {
                    self.inner
                        .fault_guard
                        .poison(err.to_string(), Some(core_lease));
                } else {
                    drop(core_lease);
                }
                drop(inline_guard);
                lease.disarm_npu_pending();
                return res;
            }
            drop(inline_guard);
        }
        let ticket = self.submit_async(
            lease,
            Arc::clone(device),
            Arc::clone(scheduler),
            Arc::clone(imem_tracker),
            model_uid,
            mode,
        );
        ticket.wait()
    }

    /// Ensure `arena_idx`'s `0xFF14` IMEM bootstraps are active on its target execution unit.
    /// Must only be called while holding `CoreLease` for `arena.topology()`.
    pub fn activate(
        &self,
        device: &dyn AriesDevice,
        arena_idx: usize,
        model_uid: u64,
        tracker: &ImemTracker,
    ) -> Result<()> {
        self.inner
            .activate(device, arena_idx, model_uid, tracker)
            .map(|_| ())
    }

    /// Ensure slot-0 IMEM for `core_seq` (defense-in-depth for non-ping-pong callers such as
    /// `infer_f32_with_regs` on a model that allocated ping-pong arenas).
    pub fn activate_slot0_for_core(
        &self,
        device: &dyn AriesDevice,
        core_seq: usize,
        model_uid: u64,
        tracker: &ImemTracker,
    ) -> Result<()> {
        let arena_idx = self
            .inner
            .arenas
            .iter()
            .position(|a| {
                a.imem_blobs
                    .iter()
                    .any(|b| imem_addr_to_core_seq(b.imem_addr) == Some(core_seq))
            })
            .unwrap_or(0);
        if arena_idx < self.inner.arenas.len() {
            self.inner
                .activate(device, arena_idx, model_uid, tracker)
                .map(|_| ())?;
        }
        Ok(())
    }
}

impl Drop for PingPongPool {
    fn drop(&mut self) {
        for unit in &self.inner.units {
            unit.disconnect();
            let handle = unit.worker_handle.lock().expect("unit handle lock").take();
            if let Some(handle) = handle {
                let _ = handle.join();
            }
        }
    }
}

/// Owned RAII lease of one ping-pong DDR arena.
pub struct PingPongLease {
    inner: Arc<PingPongInner>,
    unit_idx: usize,
    idx: usize,
    npu_pending_armed: bool,
}

impl PingPongLease {
    pub fn index(&self) -> usize {
        self.idx
    }

    pub fn unit_idx(&self) -> usize {
        self.unit_idx
    }

    pub fn topology(&self) -> &ScheduleTopology {
        &self.inner.arenas[self.idx].topology
    }

    pub fn relocation_delta(&self) -> i64 {
        self.inner.arenas[self.idx].relocation_delta
    }

    pub fn translate_addr(&self, compiled_addr: u64) -> u64 {
        self.inner.arenas[self.idx]
            .addr_map
            .translate(compiled_addr)
    }

    fn disarm_npu_pending(&mut self) {
        if self.npu_pending_armed {
            self.npu_pending_armed = false;
            self.inner.units[self.unit_idx]
                .pending_npu
                .fetch_sub(1, Ordering::AcqRel);
        }
    }
}

impl Drop for PingPongLease {
    fn drop(&mut self) {
        self.disarm_npu_pending();
        let mut guard = self.inner.free_state.lock().expect("ping-pong free lock");
        guard.unit_free_slots[self.unit_idx].push(self.idx);
        guard.unit_outstanding[self.unit_idx] =
            guard.unit_outstanding[self.unit_idx].saturating_sub(1);
        self.inner.free_cv.notify_one();
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoadedMemoryStats {
    pub ddr_base_addr: u64,
    pub ddr_span_bytes: u64,
    pub relocation_delta: i64,
    pub replica_count: usize,
    pub ping_pong_arenas: usize,
    pub static_blobs_loaded: usize,
    pub static_bytes_loaded: u64,
    pub instruction_blobs_loaded: usize,
    pub instruction_bytes_loaded: u64,
    pub imem_blobs_loaded: usize,
    pub reloc_patches_applied: usize,
    pub kv_cache_buffers: usize,
    pub kv_cache_bytes: u64,
}

/// Loaded on-card NPU DDR allocation(s) & address map for a compiled `.mxq` archive.
pub struct MxqMemoryPlan {
    pub replicas: Vec<ReplicaArena>,
    replicated: bool,
    ping_pong: Option<PingPongPool>,
    core_maps: [Option<AddressMap>; 10],
    primary_map: AddressMap,
    pub original_base: u64,
    pub relocation_delta: i64,
    pub stats: LoadedMemoryStats,
    /// Flat core sequence indices (`0..10`) whose `0xFF14` IMEM bootstrap was loaded for this mode.
    pub dispatch_cores: Vec<usize>,
    /// Exact scheduling topology matching the loaded replicas.
    pub topology: ScheduleTopology,
    /// Pre-pinned static `0xFF14` IMEM bootstrap blobs (MXQv7 / non-variant models) for instant
    /// cross-model switching when multiple models (e.g. VLM vision + text, ASR encoder + decoder)
    /// share the same ARIES device.
    static_imem: Vec<PinnedImemBlob>,
    /// Pre-pinned per-variant `0xFF14` IMEM bootstrap blobs for MXQv8 dynamic switching.
    variant_imem: BTreeMap<u32, Vec<PinnedImemBlob>>,
}

impl MxqMemoryPlan {
    /// Allocate on-card NPU DDR (replicating static `Single`/`Multi`/`Global4` models across
    /// all available cores/clusters when `@RLC` relocation metadata is complete), align
    /// individual `@RLC` regions to AXI4 4 KiB / 64 KiB boundaries, relocate instruction
    /// addresses, and DMA-upload all blobs except the IMEM bootstraps.
    ///
    /// A load holds no cores, so writing IMEM here could overwrite a program that is running. The
    /// first run uploads it under its [`CoreLease`], so `model_uid` and `imem_tracker` are unused here.
    pub fn load(
        device: Arc<dyn AriesDevice>,
        archive: &MxqArchive<'_>,
        mode: CoreMode,
        model_uid: u64,
        imem_tracker: &ImemTracker,
        profile: Arc<StageProfile>,
    ) -> Result<Self> {
        Self::load_with_profiler(
            device,
            archive,
            mode,
            model_uid,
            imem_tracker,
            profile,
            None,
            String::new(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_with_profiler(
        device: Arc<dyn AriesDevice>,
        archive: &MxqArchive<'_>,
        mode: CoreMode,
        model_uid: u64,
        imem_tracker: &ImemTracker,
        profile: Arc<StageProfile>,
        profiler: Option<Arc<aries_prof::Profiler>>,
        model_name: String,
    ) -> Result<Self> {
        let _ = (model_uid, imem_tracker);
        Self::load_with_profiler_and_fault_guard(
            device,
            archive,
            mode,
            profile,
            profiler,
            model_name,
            Arc::new(DeviceFaultGuard::new()),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_with_profiler_and_fault_guard(
        device: Arc<dyn AriesDevice>,
        archive: &MxqArchive<'_>,
        mode: CoreMode,
        profile: Arc<StageProfile>,
        profiler: Option<Arc<aries_prof::Profiler>>,
        model_name: String,
        fault_guard: Arc<DeviceFaultGuard>,
    ) -> Result<Self> {
        let bundle = archive.bundles.first().ok_or(RuntimeError::EmptyModel)?;
        // Checked before any device memory is allocated.
        archive.verify_checksums()?;
        let placement = verify_archive(archive, mode, GroupRule::AllOfMode)?;
        let legacy_local_rmi =
            archive.header.compiler_major == 1 && archive.header.compiler_minor < 4;
        let bank_spans = archive.ddr_bank_spans(mode);
        let multi_bank = bank_spans[1..].iter().any(|&s| s > 0);
        let aligned_template = if multi_bank {
            None
        } else {
            build_aligned_region_template(bundle, mode)
        };
        let span = if multi_bank {
            bank_spans
                .iter()
                .map(|&s| {
                    if s == 0 {
                        0
                    } else {
                        ((s + 0xFFFF) & !0xFFFF).min(aries_mxq::ARIES_DRAM_BANK_BYTES)
                    }
                })
                .sum::<u64>()
                .max(64 * 1024)
        } else {
            aligned_template
                .as_ref()
                .map(|t| t.total_span)
                .unwrap_or_else(|| archive.ddr_required_bytes(mode))
                .max(64 * 1024)
        };
        // Align NPU DDR region to 64 KiB boundary (2^16)
        let aligned_span = (span + 0xFFFF) & !0xFFFF;
        let original_base = ARIES_DRAM_BASE;

        let num_banks = device
            .fast_info()
            .ok()
            .flatten()
            .map(|fi| fi.ddr_banks as usize)
            .filter(|&b| b > 0)
            .unwrap_or(if multi_bank { 4 } else { 1 })
            .min(ARIES_MAX_DDR_BANKS);

        let pp_plan = if multi_bank {
            None
        } else {
            compute_ping_pong_plan(device.as_ref(), bundle, mode, aligned_span)
        };
        let replica_targets = if multi_bank || pp_plan.is_some() {
            vec![0]
        } else {
            compute_replica_targets(device.as_ref(), bundle, mode, aligned_span)
        };

        let mut replicas = Vec::with_capacity(replica_targets.len());
        let mut ping_pong_arenas_vec = Vec::new();
        let mut ping_pong_units = 0usize;
        let mut core_maps: [Option<AddressMap>; 10] = std::array::from_fn(|_| None);
        let mut static_blobs_loaded = 0usize;
        let mut static_bytes_loaded = 0u64;
        let mut instruction_blobs_loaded = 0usize;
        let mut instruction_bytes_loaded = 0u64;
        let mut imem_blobs_loaded = 0usize;
        let mut reloc_patches_applied = 0usize;
        let mut static_imem: Vec<PinnedImemBlob> = Vec::new();
        let mut variant_imem: BTreeMap<u32, Vec<PinnedImemBlob>> = BTreeMap::new();
        let mut dispatch_core_set: BTreeSet<usize> = BTreeSet::new();

        let archive_has_imem = bundle
            .static_blobs
            .iter()
            .chain(bundle.instruction_blobs.iter())
            .any(|b| b.kind == BlobKind::ImemBootstrap);
        let replicated =
            replica_targets.len() > 1 || pp_plan.as_ref().is_some_and(|p| p.num_units > 1);

        if let Some(plan) = pp_plan {
            ping_pong_units = plan.num_units;
            for spec in &plan.specs {
                let mut ddr_region =
                    alloc_ddr_in_bank(device.clone(), aligned_span, spec.bank_hint, num_banks)?;
                ddr_region.attach_fault_guard(Arc::clone(&fault_guard));
                let relocation_delta =
                    (ddr_region.phy_addr() as i128 - original_base as i128) as i64;
                let addr_map = match &aligned_template {
                    Some(tpl) => tpl.instantiate(ddr_region.phy_addr(), original_base),
                    None => AddressMap::FlatDelta(relocation_delta),
                };
                check_placement(placement, &addr_map)?;
                let mut imem_blobs = Vec::new();

                for blob in &bundle.static_blobs {
                    let addrs = blob.addrs_for_mode(mode);
                    if addrs.is_empty() {
                        continue;
                    }
                    let raw = archive.blob_bytes(blob);
                    for target_addr in addrs {
                        if target_addr >= ARIES_DRAM_BASE {
                            let dst = addr_map.translate(target_addr);
                            if addr_map.needs_reloc() && blob.kind == BlobKind::Instruction {
                                let mut patched = raw.to_vec();
                                reloc_patches_applied += apply_matching_relocs(
                                    &mut patched,
                                    &bundle.reloc_groups,
                                    target_addr,
                                    mode,
                                    &addr_map,
                                );
                                upload_bytes(device.as_ref(), dst, &patched, &fault_guard)?;
                            } else {
                                upload_bytes(device.as_ref(), dst, raw, &fault_guard)?;
                            }
                            if blob.kind == BlobKind::Instruction {
                                instruction_blobs_loaded += 1;
                                instruction_bytes_loaded += raw.len() as u64;
                            } else {
                                static_blobs_loaded += 1;
                                static_bytes_loaded += raw.len() as u64;
                            }
                        } else {
                            let dst_imem = if let Some(core_override) = spec.imem_core_override {
                                core_seq_to_imem_addr(core_override).unwrap_or(target_addr)
                            } else {
                                target_addr
                            };
                            let bytes =
                                if addr_map.needs_reloc() && blob.kind == BlobKind::ImemBootstrap {
                                    let mut patched = raw.to_vec();
                                    reloc_patches_applied += apply_matching_relocs(
                                        &mut patched,
                                        &bundle.reloc_groups,
                                        target_addr,
                                        mode,
                                        &addr_map,
                                    );
                                    patched
                                } else {
                                    raw.to_vec()
                                };
                            let pinned_imem =
                                PinnedImemBlob::new(device.clone(), dst_imem, &bytes)?
                                    .with_fault_guard(&fault_guard);
                            if spec.first_slot {
                                if let Some(seq) = imem_addr_to_core_seq(dst_imem) {
                                    dispatch_core_set.insert(seq);
                                }
                                imem_blobs_loaded += 1;
                            }
                            imem_blobs.push(pinned_imem);
                        }
                    }
                }

                if spec.first_slot {
                    let core_key = spec.imem_core_override.unwrap_or(0);
                    if core_key < core_maps.len() {
                        core_maps[core_key] = Some(addr_map.clone());
                    }
                }
                ping_pong_arenas_vec.push(PingPongArena {
                    unit_idx: spec.unit_idx,
                    topology: spec.topology.clone(),
                    ddr_region,
                    relocation_delta,
                    addr_map,
                    imem_blobs,
                });
            }
        } else {
            // Cluster-local 4-bank striping: Cluster 0 local cores [1..4] hit banks [0,1,0,1]
            // and Cluster 1 local cores [6..9] hit banks [2,3,2,3] (2 cores/bank, 100% local).
            const SINGLE_BANK_ORDER: [usize; 8] = [0, 1, 0, 1, 2, 3, 2, 3];
            for (rep_idx, &replica_core) in replica_targets.iter().enumerate() {
                let (ddr_region, extra_ddr_regions, relocation_delta, addr_map) = if multi_bank {
                    let mut bank_deltas = [None; ARIES_MAX_DDR_BANKS];
                    let mut allocs = Vec::new();
                    for (bank_idx, &b_raw) in bank_spans.iter().enumerate() {
                        if b_raw == 0 {
                            continue;
                        }
                        if b_raw > aries_mxq::ARIES_DRAM_BANK_BYTES {
                            return Err(RuntimeError::InvalidConfig(format!(
                                "compiled bank {bank_idx} span {b_raw} exceeds 4 GiB bank size"
                            )));
                        }
                        let b_span = ((b_raw + 0xFFFF) & !0xFFFF)
                            .clamp(64 * 1024, aries_mxq::ARIES_DRAM_BANK_BYTES);
                        let mut alloc =
                            alloc_ddr_in_bank(device.clone(), b_span, bank_idx, num_banks)?;
                        alloc.attach_fault_guard(Arc::clone(&fault_guard));
                        let compiled_bank_base =
                            ARIES_DRAM_BASE + (bank_idx as u64) * aries_mxq::ARIES_DRAM_BANK_BYTES;
                        let delta = (alloc.phy_addr() as i128 - compiled_bank_base as i128) as i64;
                        bank_deltas[bank_idx] = Some(delta);
                        allocs.push(alloc);
                    }
                    let mut iter = allocs.into_iter();
                    let primary = iter.next().ok_or_else(|| {
                        RuntimeError::InvalidConfig("multi-bank model has zero DDR span".into())
                    })?;
                    let extra: Vec<DdrAllocation> = iter.collect();
                    let primary_delta = bank_deltas.iter().flatten().copied().next().unwrap_or(0);
                    (
                        primary,
                        extra,
                        primary_delta,
                        AddressMap::PerBank { bank_deltas },
                    )
                } else {
                    let mut ddr_region = if replicated && num_banks > 1 {
                        let bank_hint = match mode {
                            CoreMode::Single => {
                                SINGLE_BANK_ORDER[rep_idx % SINGLE_BANK_ORDER.len()]
                            }
                            CoreMode::Global4 | CoreMode::Multi => (rep_idx * 2) % num_banks,
                            CoreMode::Global8 => 0,
                        };
                        alloc_ddr_in_bank(device.clone(), aligned_span, bank_hint, num_banks)?
                    } else {
                        DdrAllocation::alloc(device.clone(), aligned_span, 16, None)?
                    };
                    ddr_region.attach_fault_guard(Arc::clone(&fault_guard));
                    let relocation_delta =
                        (ddr_region.phy_addr() as i128 - original_base as i128) as i64;
                    let addr_map = match &aligned_template {
                        Some(tpl) => tpl.instantiate(ddr_region.phy_addr(), original_base),
                        None => AddressMap::FlatDelta(relocation_delta),
                    };
                    (ddr_region, Vec::new(), relocation_delta, addr_map)
                };

                check_placement(placement, &addr_map)?;

                // Upload static blobs (@BIN) matching `mode` ONLY (never overwrite with other modes)
                for blob in &bundle.static_blobs {
                    let addrs = blob.addrs_for_mode(mode);
                    if addrs.is_empty() {
                        continue;
                    }
                    let raw = archive.blob_bytes(blob);
                    for target_addr in addrs {
                        if target_addr >= ARIES_DRAM_BASE {
                            let dst = addr_map.translate(target_addr);
                            if addr_map.needs_reloc() && blob.kind == BlobKind::Instruction {
                                let mut patched = raw.to_vec();
                                reloc_patches_applied += apply_matching_relocs(
                                    &mut patched,
                                    &bundle.reloc_groups,
                                    target_addr,
                                    mode,
                                    &addr_map,
                                );
                                upload_bytes(device.as_ref(), dst, &patched, &fault_guard)?;
                            } else {
                                upload_bytes(device.as_ref(), dst, raw, &fault_guard)?;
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
                            let dst_imem = if replicated {
                                core_seq_to_imem_addr(replica_core).unwrap_or(target_addr)
                            } else {
                                target_addr
                            };
                            let imem_bytes =
                                if addr_map.needs_reloc() && blob.kind == BlobKind::ImemBootstrap {
                                    let mut patched = raw.to_vec();
                                    reloc_patches_applied += apply_matching_relocs(
                                        &mut patched,
                                        &bundle.reloc_groups,
                                        target_addr,
                                        mode,
                                        &addr_map,
                                    );
                                    patched
                                } else {
                                    raw.to_vec()
                                };
                            let pinned =
                                PinnedImemBlob::new(device.clone(), dst_imem, &imem_bytes)?
                                    .with_fault_guard(&fault_guard);
                            static_imem.push(pinned);
                            if let Some(seq) = imem_addr_to_core_seq(dst_imem) {
                                dispatch_core_set.insert(seq);
                            }
                            imem_blobs_loaded += 1;
                        }
                    }
                }

                // Upload dynamic instruction blobs (@INB) for MXQv8 models (always single replica)
                for blob in &bundle.instruction_blobs {
                    let addrs = blob.addrs_for_mode(mode);
                    if addrs.is_empty() {
                        continue;
                    }
                    let raw = archive.blob_bytes(blob);
                    for target_addr in addrs {
                        let maybe_patched = if addr_map.needs_reloc()
                            && let Some(rg) = &blob.inline_reloc
                        {
                            let mut patched = raw.to_vec();
                            reloc_patches_applied += apply_reloc_group(&mut patched, rg, &addr_map);
                            Some(patched)
                        } else {
                            None
                        };
                        let bytes: &[u8] = maybe_patched.as_deref().unwrap_or(raw);

                        if target_addr >= ARIES_DRAM_BASE {
                            let dst = addr_map.translate(target_addr);
                            upload_bytes(device.as_ref(), dst, bytes, &fault_guard)?;
                            instruction_blobs_loaded += 1;
                            instruction_bytes_loaded += bytes.len() as u64;
                        } else if let Some(vid) = blob.variant_id {
                            if let Some(seq) = imem_addr_to_core_seq(target_addr) {
                                dispatch_core_set.insert(seq);
                            }
                            let pinned = PinnedImemBlob::new(device.clone(), target_addr, bytes)?
                                .with_fault_guard(&fault_guard);
                            variant_imem.entry(vid).or_default().push(pinned);
                            imem_blobs_loaded += 1;
                        } else {
                            if let Some(seq) = imem_addr_to_core_seq(target_addr) {
                                dispatch_core_set.insert(seq);
                            }
                            let pinned = PinnedImemBlob::new(device.clone(), target_addr, bytes)?
                                .with_fault_guard(&fault_guard);
                            static_imem.push(pinned);
                            imem_blobs_loaded += 1;
                        }
                    }
                }

                if replica_core < core_maps.len() {
                    core_maps[replica_core] = Some(addr_map.clone());
                }
                replicas.push(ReplicaArena {
                    primary_core: replica_core,
                    ddr_region,
                    extra_ddr_regions,
                    relocation_delta,
                    addr_map,
                });
            }
        }

        if archive_has_imem && imem_blobs_loaded == 0 {
            return Err(RuntimeError::InvalidConfig(format!(
                "no 0xFF14 IMEM bootstrap blob matched core mode {mode}"
            )));
        }

        let dispatch_cores: Vec<usize> = dispatch_core_set.into_iter().collect();
        let topology = build_topology(mode, &dispatch_cores, replicated);

        let (primary_base, primary_delta, primary_map, replica_count, ping_pong_count, ping_pong) =
            if !ping_pong_arenas_vec.is_empty() {
                let base = ping_pong_arenas_vec[0].ddr_region.phy_addr();
                let delta = ping_pong_arenas_vec[0].relocation_delta;
                let map = ping_pong_arenas_vec[0].addr_map.clone();
                let cnt = ping_pong_arenas_vec.len();
                (
                    base,
                    delta,
                    map,
                    ping_pong_units.max(1),
                    cnt,
                    Some(PingPongPool::new(
                        ping_pong_arenas_vec,
                        ping_pong_units,
                        &bundle.rmi_entries,
                        bundle.has_dynamic_seq,
                        legacy_local_rmi,
                        profile,
                        profiler,
                        model_name,
                        fault_guard,
                    )),
                )
            } else {
                let p = &replicas[0];
                (
                    p.ddr_region.phy_addr(),
                    p.relocation_delta,
                    p.addr_map.clone(),
                    replicas.len(),
                    0usize,
                    None,
                )
            };
        let kv_cache_buffers = bundle.kv_cache_buffers.len();
        let kv_cache_bytes = bundle.kv_cache_buffers.iter().map(|c| c.byte_size).sum();

        let stats = LoadedMemoryStats {
            ddr_base_addr: primary_base,
            ddr_span_bytes: aligned_span,
            relocation_delta: primary_delta,
            replica_count,
            ping_pong_arenas: ping_pong_count,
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
            relocation_delta: primary_delta,
            replicas,
            replicated,
            ping_pong,
            core_maps,
            primary_map,
            original_base,
            stats,
            dispatch_cores,
            topology,
            static_imem,
            variant_imem,
        })
    }

    pub fn replica_count(&self) -> usize {
        self.stats.replica_count
    }

    pub fn ping_pong_pool(&self) -> Option<&PingPongPool> {
        self.ping_pong.as_ref()
    }

    /// Ensure this model's `0xFF14` IMEM bootstrap (MXQv8 `variant_id` or MXQv7 static IMEM) is
    /// resident on-chip for the active core(s). Must only be called while holding `CoreLease`.
    ///
    /// Fast-path costs a single lock-free `AtomicU64::load(Acquire)` per core (zero DMA calls on
    /// repeated single-model runs), while guaranteeing zero IMEM clobbering when multiple models
    /// (e.g. VLM vision + text, ASR encoder + decoder) are concurrently resident on the same card.
    ///
    /// Uploads only to the cores that a lease on `core_seq` holds. A file can have programs for
    /// more clusters or cores than one run takes, and those may be running another model.
    pub fn ensure_imem_active(
        &self,
        device: &dyn AriesDevice,
        variant_id: Option<u32>,
        core_seq: usize,
        model_uid: u64,
        tracker: &ImemTracker,
    ) -> Result<()> {
        if let Some(ref pp) = self.ping_pong {
            return pp.activate_slot0_for_core(device, core_seq, model_uid, tracker);
        }
        let named = variant_id.and_then(|vid| self.variant_imem.get_key_value(&vid));
        let variant = named.or_else(|| self.variant_imem.first_key_value());
        let in_variant = |addr| variant.is_some_and(|v| v.1.iter().any(|b| b.imem_addr == addr));
        let in_static = |addr| self.static_imem.iter().any(|b| b.imem_addr == addr);

        let tag = ImemTracker::make_tag(model_uid, u32::MAX);
        for blob in &self.static_imem {
            if !self.leases_imem(blob.imem_addr, core_seq)
                || (named.is_some() && in_variant(blob.imem_addr))
            {
                continue;
            }
            if blob.always_reload || !tracker.is_resident(blob.imem_addr, tag) {
                blob.upload_tracked(device, tracker, if blob.always_reload { 0 } else { tag })?;
            }
        }

        let Some((&vid, entries)) = variant else {
            return Ok(());
        };
        // Without a named variant, the static blobs win and the cores that only variants use keep
        // the variant that ran last. On a first use they start with the lowest variant.
        let wanted = |b: &&PinnedImemBlob| {
            self.leases_imem(b.imem_addr, core_seq) && (named.is_some() || !in_static(b.imem_addr))
        };
        if named.is_none()
            && entries
                .iter()
                .filter(wanted)
                .all(|b| tracker.is_same_model(b.imem_addr, model_uid))
        {
            return Ok(());
        }
        let tag = ImemTracker::make_tag(model_uid, vid);
        for blob in entries.iter().filter(wanted) {
            if !tracker.is_resident(blob.imem_addr, tag) {
                blob.upload_tracked(device, tracker, tag)?;
            }
        }
        Ok(())
    }

    /// True if a lease on `core_seq`, taken for this plan's topology, holds the core whose program
    /// memory is at `imem_addr`. Each replica has its own program for exactly one core.
    fn leases_imem(&self, imem_addr: u64, core_seq: usize) -> bool {
        let Some(seq) = imem_addr_to_core_seq(imem_addr) else {
            return !self.replicated;
        };
        match self.topology {
            _ if self.replicated => seq == core_seq,
            ScheduleTopology::GlobalAll => true,
            ScheduleTopology::ClusterPool(_) => seq / 5 == core_seq / 5,
            ScheduleTopology::SingleCorePool(_) => seq == core_seq,
        }
    }

    pub fn translate_addr(&self, compiled_addr: u64) -> u64 {
        self.primary_map.translate(compiled_addr)
    }

    /// Translate a compiled DDR address into the NPU physical DDR arena bound to `core_seq`.
    #[inline]
    pub fn translate_addr_for_core(&self, compiled_addr: u64, core_seq: usize) -> u64 {
        if compiled_addr < ARIES_DRAM_BASE {
            return compiled_addr;
        }
        if let Some(Some(map)) = self.core_maps.get(core_seq) {
            map.translate(compiled_addr)
        } else {
            self.primary_map.translate(compiled_addr)
        }
    }
}

fn build_topology(mode: CoreMode, dispatch_cores: &[usize], replicated: bool) -> ScheduleTopology {
    if dispatch_cores.is_empty() {
        return match mode {
            CoreMode::Single => ScheduleTopology::SingleCorePool(vec![1]),
            CoreMode::Multi => ScheduleTopology::SingleCorePool(vec![1, 2, 3, 4, 6, 7, 8, 9]),
            CoreMode::Global4 => ScheduleTopology::ClusterPool(vec![0]),
            CoreMode::Global8 => ScheduleTopology::GlobalAll,
        };
    }

    let has_c0_global = dispatch_cores.contains(&0);
    let has_c1_global = dispatch_cores.contains(&5);

    if has_c0_global && has_c1_global {
        if mode == CoreMode::Global8 && !replicated {
            ScheduleTopology::GlobalAll
        } else {
            ScheduleTopology::ClusterPool(vec![0, 5])
        }
    } else if has_c0_global {
        ScheduleTopology::ClusterPool(vec![0])
    } else if has_c1_global {
        ScheduleTopology::ClusterPool(vec![5])
    } else {
        ScheduleTopology::SingleCorePool(dispatch_cores.to_vec())
    }
}

struct PingPongArenaSpec {
    unit_idx: usize,
    topology: ScheduleTopology,
    imem_core_override: Option<usize>,
    bank_hint: usize,
    first_slot: bool,
}

struct PingPongPlan {
    num_units: usize,
    specs: Vec<PingPongArenaSpec>,
}

/// Prefer the requested 4 GiB bank and fall back to dynamic allocation when full.
fn alloc_ddr_in_bank(
    device: Arc<dyn AriesDevice>,
    aligned_span: u64,
    bank_hint: usize,
    num_banks: usize,
) -> Result<DdrAllocation> {
    const BANK_STRIDE: u64 = 0x1_0000_0000;
    if num_banks > 1 && aligned_span < BANK_STRIDE / 4 {
        let bank = (bank_hint % num_banks) as u64;
        let region_base = ARIES_DRAM_BASE + bank * BANK_STRIDE;
        let max_slots = (BANK_STRIDE / aligned_span).min(8);
        for slot in 0..max_slots {
            let addr = region_base + slot * aligned_span;
            if let Ok(alloc) = DdrAllocation::alloc(device.clone(), aligned_span, 16, Some(addr)) {
                return Ok(alloc);
            }
        }
    }
    DdrAllocation::alloc(device, aligned_span, 16, None)
}

/// Build a bank-striped ping-pong plan for static relocatable `Global8` (2 arenas on banks 0 & 2)
/// or `Global4`/`Multi` (4 arenas = 2 clusters x 2 arenas across all 4 banks 0, 2, 1, 3).
fn compute_ping_pong_plan(
    device: &dyn AriesDevice,
    bundle: &SubgraphBundle,
    mode: CoreMode,
    aligned_span: u64,
) -> Option<PingPongPlan> {
    if bundle.has_dynamic_seq
        || !bundle.instruction_blobs.is_empty()
        || bundle.reloc_groups.is_empty()
    {
        return None;
    }

    let mut imem_addrs = Vec::new();
    let mut reloc_targets = Vec::new();
    for blob in &bundle.static_blobs {
        if blob.kind != BlobKind::ImemBootstrap && blob.kind != BlobKind::Instruction {
            continue;
        }
        for addr in blob.addrs_for_mode(mode) {
            if blob.kind == BlobKind::ImemBootstrap {
                imem_addrs.push(addr);
            }
            reloc_targets.push(addr);
        }
    }
    if imem_addrs.is_empty() || reloc_targets.is_empty() {
        return None;
    }

    let mode_nibble = mode.mode_nibble();
    let all_relocatable = reloc_targets.iter().all(|&addr| {
        bundle.reloc_groups.iter().any(|rg| {
            !rg.patches.is_empty()
                && rg
                    .target_blobs
                    .iter()
                    .any(|tb| tb.blob_addr == addr && (tb.blob_slot & 0x0F) == mode_nibble)
        })
    });
    if !all_relocatable {
        return None;
    }

    let ddr_free = device
        .fast_info()
        .ok()
        .flatten()
        .map(|fi| fi.ddr_free_bytes)
        .unwrap_or(4 * 1024 * 1024 * 1024);
    let budget = (ddr_free / 2).min(MAX_PINGPONG_DDR_BYTES);

    match mode {
        CoreMode::Global8 => {
            if aligned_span.saturating_mul(2) > budget {
                return None;
            }
            Some(PingPongPlan {
                num_units: 1,
                specs: vec![
                    PingPongArenaSpec {
                        unit_idx: 0,
                        topology: ScheduleTopology::GlobalAll,
                        imem_core_override: None,
                        bank_hint: 0,
                        first_slot: true,
                    },
                    PingPongArenaSpec {
                        unit_idx: 0,
                        topology: ScheduleTopology::GlobalAll,
                        imem_core_override: None,
                        bank_hint: 2,
                        first_slot: false,
                    },
                ],
            })
        }
        CoreMode::Global4 | CoreMode::Multi => {
            if imem_addrs.len() != 1
                || imem_addr_to_core_seq(imem_addrs[0]) != Some(0)
                || aligned_span.saturating_mul(4) > budget
            {
                return None;
            }
            // Interleaved ordering [C0-slot0, C1-slot0, C0-slot1, C1-slot1] across banks [0, 2, 1, 3]:
            // - 1-in-flight uses C0-slot0 (bank 0, 0 IMEM swaps)
            // - 2-in-flight uses C0-slot0 + C1-slot0 (banks 0 & 2, 0 IMEM swaps)
            // - 4+ workers saturate both clusters with overlapped DMA on banks 1 & 3
            Some(PingPongPlan {
                num_units: 2,
                specs: vec![
                    PingPongArenaSpec {
                        unit_idx: 0,
                        topology: ScheduleTopology::ClusterPool(vec![0]),
                        imem_core_override: Some(0),
                        bank_hint: 0,
                        first_slot: true,
                    },
                    PingPongArenaSpec {
                        unit_idx: 1,
                        topology: ScheduleTopology::ClusterPool(vec![5]),
                        imem_core_override: Some(5),
                        bank_hint: 2,
                        first_slot: true,
                    },
                    PingPongArenaSpec {
                        unit_idx: 0,
                        topology: ScheduleTopology::ClusterPool(vec![0]),
                        imem_core_override: Some(0),
                        bank_hint: 1,
                        first_slot: false,
                    },
                    PingPongArenaSpec {
                        unit_idx: 1,
                        topology: ScheduleTopology::ClusterPool(vec![5]),
                        imem_core_override: Some(5),
                        bank_hint: 3,
                        first_slot: false,
                    },
                ],
            })
        }
        CoreMode::Single => {
            if imem_addrs.len() != 1
                || imem_addr_to_core_seq(imem_addrs[0]) != Some(1)
                || aligned_span.saturating_mul(16) > budget
            {
                return None;
            }
            // 8 local cores x 2 ping-pong arenas = 16 arenas striped across cluster-local DDR
            // banks: Cluster 0 cores [1..4] alternate banks (0,1), Cluster 1 cores [6..9]
            // alternate banks (2,3) so input/output DMA and compute hit distinct local banks.
            const LOCAL_CORES: [usize; 8] = [1, 2, 3, 4, 6, 7, 8, 9];
            const SLOT0_BANKS: [usize; 8] = [0, 1, 0, 1, 2, 3, 2, 3];
            let mut specs = Vec::with_capacity(16);
            // Push all 8 Slot-0 arenas first (0-offset bank starts), followed
            // by all 8 Slot-1 ping-pong arenas on each cluster's paired local bank (`b0 ^ 1`).
            for (unit_idx, &core_seq) in LOCAL_CORES.iter().enumerate() {
                specs.push(PingPongArenaSpec {
                    unit_idx,
                    topology: ScheduleTopology::SingleCorePool(vec![core_seq]),
                    imem_core_override: Some(core_seq),
                    bank_hint: SLOT0_BANKS[unit_idx],
                    first_slot: true,
                });
            }
            for (unit_idx, &core_seq) in LOCAL_CORES.iter().enumerate() {
                specs.push(PingPongArenaSpec {
                    unit_idx,
                    topology: ScheduleTopology::SingleCorePool(vec![core_seq]),
                    imem_core_override: Some(core_seq),
                    bank_hint: SLOT0_BANKS[unit_idx] ^ 1,
                    first_slot: false,
                });
            }
            Some(PingPongPlan {
                num_units: 8,
                specs,
            })
        }
    }
}

/// Decide the primary core sequence IDs to instantiate for `mode`.
///
/// Static `Single` models replicate across all 8 local cores (`1,2,3,4,6,7,8,9`) and static
/// `Multi`/`Global4` models replicate across both clusters (`0, 5`) whenever complete mode-matched
/// `@RLC` relocation groups are present and on-card DDR has headroom.
fn compute_replica_targets(
    device: &dyn AriesDevice,
    bundle: &SubgraphBundle,
    mode: CoreMode,
    aligned_span: u64,
) -> Vec<usize> {
    let default_primary = match mode {
        CoreMode::Single => 1,
        CoreMode::Multi | CoreMode::Global4 | CoreMode::Global8 => 0,
    };

    if mode == CoreMode::Global8
        || bundle.has_dynamic_seq
        || !bundle.instruction_blobs.is_empty()
        || bundle.reloc_groups.is_empty()
    {
        return vec![default_primary];
    }

    // Collect every 0xFF14 and 0xFF40 target address for `mode` and verify 100% mode-matched @RLC coverage.
    let mut imem_addrs = Vec::new();
    let mut reloc_targets = Vec::new();
    for blob in &bundle.static_blobs {
        if blob.kind != BlobKind::ImemBootstrap && blob.kind != BlobKind::Instruction {
            continue;
        }
        for addr in blob.addrs_for_mode(mode) {
            if blob.kind == BlobKind::ImemBootstrap {
                imem_addrs.push(addr);
            }
            reloc_targets.push(addr);
        }
    }

    if imem_addrs.len() != 1 || reloc_targets.is_empty() {
        return vec![default_primary];
    }

    let mode_nibble = mode.mode_nibble();
    let all_relocatable = reloc_targets.iter().all(|&addr| {
        bundle.reloc_groups.iter().any(|rg| {
            !rg.patches.is_empty()
                && rg
                    .target_blobs
                    .iter()
                    .any(|tb| tb.blob_addr == addr && (tb.blob_slot & 0x0F) == mode_nibble)
        })
    });
    if !all_relocatable {
        return vec![default_primary];
    }

    let candidate_cores: &[usize] = match (mode, imem_addr_to_core_seq(imem_addrs[0])) {
        (CoreMode::Single, Some(1)) => &[1, 2, 3, 4, 6, 7, 8, 9],
        (CoreMode::Global4 | CoreMode::Multi, Some(0)) => &[0, 5],
        _ => return vec![default_primary],
    };

    let ddr_free = device
        .fast_info()
        .ok()
        .flatten()
        .map(|fi| fi.ddr_free_bytes)
        .unwrap_or(4 * 1024 * 1024 * 1024);
    let budget = (ddr_free / 2).min(MAX_REPLICATED_DDR_BYTES);
    let max_fit = (budget / aligned_span.max(1)) as usize;
    let count = max_fit.clamp(1, candidate_cores.len());
    candidate_cores[..count].to_vec()
}

/// Build a per-region 4 KiB / 64 KiB AXI4-aligned arena layout template when every static
/// `@BIN` blob, `@RLC` patch, and `@IPT`/`@OPT` tensor for `mode` is 100% covered by a single
/// non-overlapping `@RLC` region table and at least one region is misaligned.
fn build_aligned_region_template(
    bundle: &SubgraphBundle,
    mode: CoreMode,
) -> Option<AlignedRegionTemplate> {
    if bundle.has_dynamic_seq
        || !bundle.instruction_blobs.is_empty()
        || bundle.reloc_groups.is_empty()
        || std::env::var_os("ARIES_NO_REGION_ALIGN").is_some()
    {
        return None;
    }

    let mode_nibble = mode.mode_nibble();
    let mut mode_groups = Vec::new();
    for rg in &bundle.reloc_groups {
        if rg
            .target_blobs
            .iter()
            .any(|tb| (tb.blob_slot & 0x0F) == mode_nibble)
        {
            mode_groups.push(rg);
        }
    }
    if mode_groups.is_empty() {
        return None;
    }

    // All mode-matched relocation groups must agree on one consistent region table.
    let first_regs = &mode_groups[0].regions;
    if first_regs.is_empty() {
        return None;
    }
    let mut sorted: Vec<(u64, u64, u32)> = first_regs
        .iter()
        .map(|r| (r.addr, r.size, r.kind))
        .collect();
    sorted.sort_unstable_by_key(|r| r.0);

    for rg in &mode_groups[1..] {
        if rg.regions.len() != sorted.len() {
            return None;
        }
        let mut other: Vec<(u64, u64, u32)> = rg
            .regions
            .iter()
            .map(|r| (r.addr, r.size, r.kind))
            .collect();
        other.sort_unstable_by_key(|r| r.0);
        if other != sorted {
            return None;
        }
    }

    // Verify zero overlaps, valid DDR range, and check whether any region needs alignment.
    let mut needs_align = false;
    for (idx, &(addr, size, kind)) in sorted.iter().enumerate() {
        if addr < ARIES_DRAM_BASE || size == 0 {
            return None;
        }
        let end = addr.checked_add(size)?;
        if idx > 0 {
            let (prev_addr, prev_size, _) = sorted[idx - 1];
            if prev_addr + prev_size > addr {
                return None;
            }
        }
        let want_align = if kind == 5 && size >= 65_536 {
            65_536u64
        } else {
            4096u64
        };
        if (addr & (want_align - 1)) != 0 {
            needs_align = true;
        }
        let _ = end;
    }
    if !needs_align {
        return None;
    }

    // Verify 100% of mode-matched @BIN DDR blobs, @RLC patches, and @IPT/@OPT addresses fall inside sorted regions.
    let contains_range = |addr: u64, len: u64| -> bool {
        let idx = sorted.partition_point(|r| r.0 <= addr);
        if idx == 0 {
            return false;
        }
        let (r_addr, r_size, _) = sorted[idx - 1];
        addr.checked_add(len).is_some_and(|e| e <= r_addr + r_size)
    };
    let contains_addr = |addr: u64| -> bool {
        let idx = sorted.partition_point(|r| r.0 <= addr);
        if idx == 0 {
            return false;
        }
        let (r_addr, r_size, _) = sorted[idx - 1];
        addr < r_addr + r_size
    };

    for blob in &bundle.static_blobs {
        for target_addr in blob.addrs_for_mode(mode) {
            if target_addr >= ARIES_DRAM_BASE {
                if !contains_range(target_addr, blob.data_len as u64) {
                    return None;
                }
                if blob.kind == BlobKind::Instruction
                    && !mode_groups
                        .iter()
                        .any(|rg| rg.target_blobs.iter().any(|tb| tb.blob_addr == target_addr))
                {
                    return None;
                }
            } else if blob.kind == BlobKind::ImemBootstrap
                && !mode_groups
                    .iter()
                    .any(|rg| rg.target_blobs.iter().any(|tb| tb.blob_addr == target_addr))
            {
                return None;
            }
        }
    }
    for rg in &mode_groups {
        for patch in &rg.patches {
            if !contains_addr(patch.base_addr) {
                return None;
            }
        }
    }
    for tensor in bundle.inputs.iter().chain(bundle.outputs.iter()) {
        if let Some(addr) = tensor.addr_for_mode(mode)
            && addr >= ARIES_DRAM_BASE
            && !contains_addr(addr)
        {
            return None;
        }
    }

    // Assign clean 4 KiB / 64 KiB aligned relative offsets inside one contiguous arena.
    let mut entries = Vec::with_capacity(sorted.len());
    let mut cursor = 0u64;
    for (addr, size, kind) in sorted {
        let align = if kind == 5 && size >= 65_536 {
            65_536u64
        } else {
            4096u64
        };
        let rel_off = (cursor + align - 1) & !(align - 1);
        cursor = rel_off.checked_add(size)?;
        entries.push((addr, addr + size, rel_off));
    }
    let total_span = ((cursor + 0xFFFF) & !0xFFFF).max(64 * 1024);
    // Keep per-region AXI4 repacking focused on compact vision models (<= 128 MiB); large VLM/ASR
    // encoders keep their native compiled DDR layout when loaded at delta == 0.
    if total_span > 128 * 1024 * 1024 {
        return None;
    }

    Some(AlignedRegionTemplate {
        entries,
        total_span,
    })
}

/// Refuse a file without address patches at any address but the one it was compiled for. There its
/// programs would run on whatever the first model has at those addresses.
fn check_placement(placement: Placement, addr_map: &AddressMap) -> Result<()> {
    if placement == Placement::Fixed && addr_map.needs_reloc() {
        return Err(RuntimeError::InvalidConfig(
            "this model has no relocation table, so it cannot be moved in device memory: it must be the first model on the card. Unload the other models, or close the programs that use the card, and load it again"
                .into(),
        ));
    }
    Ok(())
}

fn apply_matching_relocs(
    patched: &mut [u8],
    reloc_groups: &[RelocGroup],
    target_addr: u64,
    mode: CoreMode,
    addr_map: &AddressMap,
) -> usize {
    let mode_nibble = mode.mode_nibble();
    let mut applied = 0usize;
    let mut matched_mode = false;

    for rg in reloc_groups {
        if rg
            .target_blobs
            .iter()
            .any(|tb| tb.blob_addr == target_addr && (tb.blob_slot & 0x0F) == mode_nibble)
        {
            applied += apply_reloc_group(patched, rg, addr_map);
            matched_mode = true;
        }
    }

    // Fallback for synthetic/legacy archives that leave blob_slot = 0 for all modes
    if !matched_mode {
        for rg in reloc_groups {
            if rg.target_blobs.iter().any(|tb| tb.blob_addr == target_addr) {
                applied += apply_reloc_group(patched, rg, addr_map);
                break;
            }
        }
    }

    applied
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
    if (off & 0x00ff_ffff) != 0x0080_0000 {
        return None;
    }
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

/// Map a flat core index (`0..10`) to its BAR4 internal IMEM base address.
pub fn core_seq_to_imem_addr(seq: usize) -> Option<u64> {
    if seq >= 10 {
        return None;
    }
    let cluster = (seq / 5) as u64;
    let local = seq % 5;
    let slot = if local == 0 { 8u64 } else { (local - 1) as u64 };
    Some(ARIES_INTERNAL_START | (cluster << 28) | (slot << 24) | 0x0080_0000)
}

/// Map any address in a core's BAR4 window (program memory or registers) to its flat core index.
pub(crate) fn internal_addr_to_core_seq(addr: u64) -> Option<usize> {
    if !(ARIES_INTERNAL_START..ARIES_INTERNAL_END).contains(&addr) {
        return None;
    }
    let off = addr - ARIES_INTERNAL_START;
    let cluster = (off >> 28) as usize;
    match (cluster, (off >> 24) & 0xF) {
        (0 | 1, 8) => Some(cluster * 5),
        (0 | 1, core @ 0..=3) => Some(cluster * 5 + 1 + core as usize),
        _ => None,
    }
}

/// Map a flat core index (`0..10`) to its BAR4 internal RMI register base (`0x1_xxc0_0000`).
pub fn core_seq_to_rmi_base(seq: usize) -> Option<u64> {
    if seq >= 10 {
        return None;
    }
    let cluster = (seq / 5) as u64;
    let local = seq % 5;
    let slot = if local == 0 { 8u64 } else { (local - 1) as u64 };
    Some(ARIES_INTERNAL_START | (cluster << 28) | (slot << 24) | 0x00C0_0000)
}

fn upload_bytes(
    device: &dyn AriesDevice,
    dst_addr: u64,
    data: &[u8],
    fault_guard: &DeviceFaultGuard,
) -> Result<()> {
    fault_guard.guard_dma("MXQ DDR upload", || {
        if data.len() <= 65_536 {
            device.dma_write_fast(dst_addr, data, 20_000)?;
        } else {
            device.dma_write(dst_addr, data)?;
        }
        Ok(())
    })
}

/// Apply 32-bit `lo` immediate relocations (`L0`) and upper-nibble bank relocations (`L1`/`L2`)
/// to 64-bit ARIES instruction words (`index * 8`) using per-region or flat `AddressMap`.
fn apply_reloc_group(blob: &mut [u8], rg: &RelocGroup, addr_map: &AddressMap) -> usize {
    let mut applied = 0usize;

    for patch in &rg.patches {
        let (delta_lo, bank_delta) = addr_map.delta_for(patch.base_addr);
        if delta_lo != 0 {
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

#[cfg(test)]
mod ping_pong_worker_tests {
    use super::*;
    use aries_ioctl::MockDevice;
    use std::sync::mpsc;

    #[test]
    fn worker_panic_disconnects_previous_current_queued_and_late_tickets() {
        const TIMEOUT: Duration = Duration::from_secs(5);
        let (finished, finished_rx) = mpsc::channel();
        // Bound teardown too. A deadlocked pool must fail the test, even if its Drop blocks.
        let test = thread::spawn(move || {
            let mock = Arc::new(MockDevice::with_strict_dma());
            let device: Arc<dyn AriesDevice> = mock.clone();
            let fault_guard = Arc::new(DeviceFaultGuard::new());
            let arenas = (0..3)
                .map(|idx| {
                    let mut ddr_region =
                        DdrAllocation::alloc(device.clone(), 4096, 12, None).unwrap();
                    ddr_region.attach_fault_guard(fault_guard.clone());
                    let imem_blobs = if idx == 1 {
                        vec![
                            PinnedImemBlob::new(device.clone(), 0x1_0880_0000, &[0; 64])
                                .unwrap()
                                .with_fault_guard(&fault_guard),
                        ]
                    } else {
                        Vec::new()
                    };
                    PingPongArena {
                        unit_idx: 0,
                        topology: ScheduleTopology::GlobalAll,
                        ddr_region,
                        relocation_delta: 0,
                        addr_map: AddressMap::FlatDelta(0),
                        imem_blobs,
                    }
                })
                .collect();
            let pool = PingPongPool::new(
                arenas,
                1,
                &[],
                false,
                false,
                Arc::new(StageProfile::default()),
                None,
                "worker panic".into(),
                fault_guard,
            );
            let scheduler = Arc::new(CoreScheduler::new(device.clone()));
            let tracker = Arc::new(ImemTracker::new());
            let submit = |lease: &mut PingPongLease| {
                pool.submit_async(
                    lease,
                    device.clone(),
                    scheduler.clone(),
                    tracker.clone(),
                    1,
                    CoreMode::Global8,
                )
            };

            let (entered, entered_rx) = mpsc::channel();
            let (resume, resume_rx) = mpsc::channel();
            let resume_rx = Mutex::new(resume_rx);
            mock.set_compute_hook(Arc::new(move |_, _, _| {
                let _ = entered.send(());
                let _ = resume_rx.lock().unwrap().recv_timeout(TIMEOUT);
            }));
            // The first frame reaches compute without an IMEM upload. Hold it there until the
            // next two frames queue, then panic during the second frame's IMEM upload.
            mock.panic_dma_after(0);
            let (completed, completed_rx) = mpsc::channel();
            let wait = |name, ticket: Arc<UnitTicket>| {
                let completed = completed.clone();
                thread::spawn(move || {
                    let _ = completed.send((name, ticket.wait()));
                });
            };
            let mut first = pool.acquire();
            wait("previous", submit(&mut first));
            entered_rx
                .recv_timeout(TIMEOUT)
                .expect("first frame did not dispatch");
            let mut second = pool.acquire();
            wait("current", submit(&mut second));
            let mut third = pool.acquire();
            wait("queued", submit(&mut third));
            resume.send(()).unwrap();

            for _ in 0..3 {
                let (name, result) = completed_rx
                    .recv_timeout(TIMEOUT)
                    .expect("a queued frame hung");
                assert!(
                    matches!(result, Err(RuntimeError::WorkerDisconnected)),
                    "{name}: {result:?}"
                );
            }
            drop(first);
            let mut late = pool.acquire();
            wait("late", submit(&mut late));
            let (_, result) = completed_rx
                .recv_timeout(TIMEOUT)
                .expect("late submission hung");
            assert!(matches!(result, Err(RuntimeError::WorkerDisconnected)));
            assert_eq!(pool.inner.units[0].pending_npu.load(Ordering::Acquire), 0);
            assert_eq!(pool.inner.units[0].queued_count.load(Ordering::Acquire), 0);

            drop((second, third, late));
            drop(pool);
            assert_eq!(mock.stats().infer_count, 1);
            assert_eq!(mock.stats().dma_inflight, 1);
            assert_eq!(mock.ddr_free_attempts(), 0);
            assert!(
                matches!(
                    scheduler.acquire(CoreMode::Global8),
                    Err(RuntimeError::Ioctl(IoctlError::CoreBusy))
                ),
                "the panicking worker released its cores"
            );
            finished.send(()).unwrap();
        });
        finished_rx
            .recv_timeout(TIMEOUT * 3)
            .expect("ping-pong panic test did not finish");
        test.join().unwrap();
    }
}

#[cfg(test)]
mod keep_switch_tests {
    use super::*;
    use aries_ioctl::MockDevice;

    #[test]
    fn validation_errors_return_the_same_registration_to_the_pool() {
        let mock = Arc::new(MockDevice::with_strict_dma());
        let addr = mock.alloc_ddr(4096, 12, None).unwrap();
        let pool =
            PinnedBufferPool::new(mock.clone(), 4096, DmaDirection::Bidirectional, 1).unwrap();
        let mut buf = pool.acquire().unwrap();
        let ptr = buf.as_slice().as_ptr();
        assert!(matches!(
            buf.write_to_npu(addr, 4097),
            Err(RuntimeError::InvalidConfig(_))
        ));
        assert!(matches!(
            buf.read_from_npu(u64::MAX, 2),
            Err(RuntimeError::InvalidConfig(_))
        ));
        drop(buf);
        assert_eq!(mock.stats().dma_writes + mock.stats().dma_reads, 0);
        let mut buf = pool.acquire().unwrap();
        assert_eq!(buf.as_slice().as_ptr(), ptr);
        buf.as_mut_slice()[0] = 42;
        buf.write_to_npu(addr, 1).unwrap();
        buf.as_mut_slice()[0] = 0;
        buf.read_from_npu(addr, 1).unwrap();
        assert_eq!(buf.as_slice()[0], 42);
        drop(buf);
        drop(pool);
        mock.free_ddr(addr).unwrap();
        let stats = mock.stats();
        assert_eq!(stats.dma_pin_count, 1);
        assert_eq!(stats.dma_unpin_count, 1);
        assert_eq!(stats.dma_host_releases, 1);
    }

    #[test]
    fn failed_dma_free_keeps_the_failed_and_peer_host_buffers() {
        let mock = Arc::new(MockDevice::with_strict_dma());
        let mut failed =
            PinnedHostBuffer::new(mock.clone(), 8192, DmaDirection::FromDevice).unwrap();
        let peer = PinnedHostBuffer::new(mock.clone(), 4096, DmaDirection::ToDevice).unwrap();
        let addr = mock.alloc_ddr(8192, 12, None).unwrap();
        mock.fail_next_dma_stop();
        assert!(failed.read_from_npu(addr, 42).is_err());
        assert!(failed.try_unpin().is_err());
        drop(failed);
        drop(peer);
        let stats = mock.stats();
        assert_eq!(stats.dma_free_errors, 1);
        assert_eq!(stats.dma_unpin_count, 0);
        assert_eq!(stats.dma_host_releases, 0);
        assert_eq!(Arc::strong_count(&mock), 1);
    }

    #[test]
    fn dma_fault_split_transfer_reports_uncertain_sibling_after_a_timeout() {
        assert_split_dma_sibling_after_timeout(false);
    }

    #[test]
    fn split_transfer_keeps_unsettled_sibling_after_a_timeout() {
        assert_split_dma_sibling_after_timeout(true);
    }

    fn assert_split_dma_sibling_after_timeout(panics: bool) {
        let mock = Arc::new(MockDevice::with_strict_dma());
        let keep = DdrKeepSwitch::new();
        let mut region = DdrAllocation::alloc(mock.clone(), 8192, 12, None).unwrap();
        region.attach_keep_switch(keep.clone());
        let buf =
            PinnedHostBuffer::new_split_or_retain(mock.clone(), 8192, DmaDirection::ToDevice, 2)
                .map_err(|boxed| boxed.1)
                .unwrap()
                .with_keep_switch(keep.clone());
        let dma = DmaTransferGuard::new(&buf.transfer_uncertain, Some(&keep));
        let jobs = JobLedger::new(2);
        let (first_chunk, second_chunk) = buf.as_slice().split_at(4096);
        let submit = |i: u64, bytes: &[u8]| {
            jobs.start();
            mock.dma_write_pinned(
                region.phy_addr() + i * 4096,
                bytes.as_ptr() as u64,
                0,
                bytes,
            )
        };
        // Both jobs can be admitted before the first failure reaches the ledger.
        mock.timeout_next_dma();
        let first = submit(0, first_chunk);
        if panics {
            mock.panic_dma_after(0);
        } else {
            mock.fail_next_dma_stop();
        }
        let later =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| submit(1, second_chunk)));
        jobs.record(0, first);
        if let Ok(later) = later {
            jobs.record(1, later);
        }
        let result = jobs.finish(dma);
        let retained = keep.dma_uncertain();
        if !retained {
            keep.keep_allocated();
        }
        drop(buf);
        drop(region);
        assert!(matches!(&result, Err(RuntimeError::Ioctl(e)) if e.dma_uncertain()));
        if panics {
            let error = result.unwrap_err().to_string();
            assert!(error.contains("1 started jobs never returned"), "{error}");
            assert!(
                error.contains("DMA_TRANSACTION"),
                "the timeout is lost: {error}"
            );
        }
        assert!(retained);
        assert_eq!(mock.stats().dma_inflight, 1);
        assert_eq!(mock.stats().dma_host_releases, 0);
        assert_eq!(mock.ddr_free_attempts(), 0);
    }

    fn assert_swallowed_panic_retires_split_transfer(write: bool) {
        let mock = Arc::new(MockDevice::with_strict_dma());
        let keep = DdrKeepSwitch::new();
        let mut region = DdrAllocation::alloc(mock.clone(), 8192, 12, None).unwrap();
        region.attach_keep_switch(keep.clone());
        let mut buf = PinnedHostBuffer::new_split_or_retain(
            mock.clone(),
            8192,
            DmaDirection::Bidirectional,
            2,
        )
        .map_err(|boxed| boxed.1)
        .unwrap()
        .with_keep_switch(keep.clone());
        let run: ChunkRunner<'_> = &|n, job| {
            assert_eq!(n, 2);
            job(0);
            assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job(1))).is_err());
        };

        mock.panic_dma_after(1);
        let result = if write {
            buf.write_to_npu_with(region.phy_addr(), 8192, run)
        } else {
            buf.read_from_npu_with(region.phy_addr(), 8192, run)
        };
        let retained = keep.dma_uncertain();
        let retired = buf.transfer_uncertain.load(Ordering::Acquire);
        if !retained {
            // Let a regression fail the assertion without a strict-mock panic during DDR drop.
            keep.keep_allocated();
        }
        drop(buf);
        drop(region);

        assert!(matches!(result, Err(RuntimeError::Ioctl(e)) if e.dma_uncertain()));
        assert!(
            retained && retired,
            "DMA still owns the DDR and host buffer"
        );
        assert_eq!(mock.stats().dma_inflight, 1);
        assert_eq!(mock.stats().dma_host_releases, 0);
        assert_eq!(mock.ddr_free_attempts(), 0);
    }

    #[test]
    fn split_write_keeps_dma_buffers_after_a_swallowed_panic() {
        assert_swallowed_panic_retires_split_transfer(true);
    }

    #[test]
    fn split_read_keeps_dma_buffers_after_a_swallowed_panic() {
        assert_swallowed_panic_retires_split_transfer(false);
    }

    #[test]
    fn dma_fault_explicit_ddr_free_checks_the_fault_guard() {
        use crate::tests::DmaFault;
        for fault in DmaFault::CASES {
            let mock = Arc::new(MockDevice::with_strict_dma());
            let guard = Arc::new(DeviceFaultGuard::new());
            let mut region = DdrAllocation::alloc(mock.clone(), 4096, 12, None).unwrap();
            region.attach_fault_guard(guard.clone());
            fault.arm(&mock, 0);
            fault.expect_failure(|| {
                guard.guard_dma("test upload", || {
                    Ok(mock.dma_write(region.phy_addr(), &[1; 64])?)
                })
            });
            region.try_free().unwrap();
            drop(region);
            assert_eq!(mock.ddr_free_attempts(), u64::from(!fault.uncertain()));
            assert_eq!(mock.stats().ddr_free_count, u64::from(!fault.uncertain()));
        }
    }

    #[test]
    fn only_dma_uncertainty_keeps_host_storage_even_when_unpin_would_succeed() {
        for dma in [false, true] {
            let mock = Arc::new(MockDevice::with_strict_dma());
            let switch = DdrKeepSwitch::new();
            let mut buf = PinnedHostBuffer::new(mock.clone(), 8192, DmaDirection::FromDevice)
                .unwrap()
                .with_keep_switch(switch.clone());
            if dma {
                switch.keep_dma_buffers();
                assert!(buf.read_from_npu(0, 64).is_err());
                assert_eq!(mock.stats().dma_reads, 0);
            }
            switch.keep_allocated();
            assert_eq!(buf.try_unpin().is_err(), dma);
            drop(buf);
            let stats = mock.stats();
            assert_eq!(stats.dma_host_releases, u64::from(!dma));
            assert_eq!(stats.dma_unpin_count, u64::from(!dma));
            assert_eq!(stats.dma_free_errors, 0);
        }
    }

    #[test]
    fn set_keep_switch_skips_free_and_releases_the_device() {
        let mock = Arc::new(MockDevice::new());
        let dev: Arc<dyn AriesDevice> = mock.clone();
        let switch = DdrKeepSwitch::new();
        let mut freed = DdrAllocation::alloc(dev.clone(), 1 << 16, 16, None).unwrap();
        freed.attach_keep_switch(switch.clone());
        let mut kept = DdrAllocation::alloc(dev.clone(), 1 << 16, 16, None).unwrap();
        kept.attach_keep_switch(switch.clone());
        let (freed_addr, kept_addr) = (freed.phy_addr(), kept.phy_addr());
        drop(freed);
        switch.keep_allocated();
        drop(kept);
        assert!(dev.alloc_ddr(1 << 16, 16, Some(kept_addr)).is_err());
        assert!(dev.alloc_ddr(1 << 16, 16, Some(freed_addr)).is_ok());
        drop(dev);
        assert_eq!(Arc::strong_count(&mock), 1);
    }
}

#[cfg(test)]
mod split_pin_tests {
    use super::*;
    use aries_ioctl::MockDevice;

    fn fill(buf: &mut [u8], seed: u32) {
        for (i, b) in buf.iter_mut().enumerate() {
            *b = ((i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed) >> 13) as u8;
        }
    }

    #[test]
    fn a_foreign_grant_clears_the_imem_and_rmi_state_of_its_cores() {
        let tracker = ImemTracker::new();
        let selection = CoreSelection::single_core(1);
        let imem = core_seq_to_imem_addr(1).unwrap();
        for (last, current, kept) in [(0, 1, false), (1, 2, true), (3, 4, false)] {
            tracker.record_upload(imem, 7);
            tracker.record_rmi_clean_for_selection(selection, 1);
            tracker.note_grant(&CoreLockGrant {
                selection,
                last_lock_count: last,
                current_lock_count: current,
            });
            assert_eq!(tracker.is_resident(imem, 7), kept, "{last}");
            assert_eq!(tracker.is_rmi_clean_for_selection(selection, 1), kept);
        }
    }

    #[test]
    fn grant_history_finds_every_foreign_count() {
        let mut grants = GrantHistory::default();
        assert!(!grants.held_since(1, 0), "never held");
        for count in [2, 3, 5, 4] {
            grants.insert(count);
        }
        assert_eq!(grants.own, [(2, 5)]);
        grants.core_counts[1] = 2;
        assert!(grants.held_since(1, 2));
        assert!(grants.held_since(1, 5));
        assert!(!grants.held_since(1, 6), "6 is foreign");
        grants.insert(7);
        assert!(!grants.held_since(1, 7), "6 is still foreign");
        grants.insert(6);
        assert!(grants.held_since(1, 7), "6 was recorded late");
        // A backend without counts never proves anything.
        grants.core_counts[1] = 0;
        assert!(!grants.held_since(1, 0));
        for count in (10..1000).step_by(2) {
            grants.insert(count);
        }
        assert_eq!(grants.own.len(), GrantHistory::MAX_RANGES);
        grants.core_counts[1] = 2;
        assert!(grants.held_since(1, 2), "nobody else since");
        assert!(!grants.held_since(1, 7), "forgotten");
    }

    #[test]
    fn split_pins_are_page_aligned_and_cover_the_buffer() {
        let dev: Arc<dyn AriesDevice> = Arc::new(MockDevice::new());
        for (len, parts) in [(786_432, 2), (1_572_864, 2), (300_001, 3), (8_192, 4)] {
            let buf = PinnedHostBuffer::new_split_or_retain(
                dev.clone(),
                len,
                DmaDirection::ToDevice,
                parts,
            )
            .map_err(|b| b.1)
            .unwrap();
            assert!(buf.is_pinned());
            assert!(buf.pinned_chunk_count() <= parts);
            let mut covered = 0usize;
            for &(off, clen) in &buf.pinned_chunks {
                assert_eq!(off, covered);
                assert_eq!(off % 4096, 0);
                assert!(clen > 0);
                covered += clen;
            }
            assert_eq!(covered, len);
            // A full-length transfer issues exactly one job per registration, each covering
            // its whole registration (the driver's pre-mapped path).
            assert_eq!(buf.transfer_pieces(len), buf.pinned_chunks);
        }
    }

    #[test]
    fn wrapped_device_ranges_fail_before_any_job() {
        let dev: Arc<dyn AriesDevice> = Arc::new(MockDevice::new());
        let mut buf =
            PinnedHostBuffer::new_split_or_retain(dev.clone(), 8_192, DmaDirection::ToDevice, 2)
                .map_err(|b| b.1)
                .unwrap();
        assert_eq!(buf.pinned_chunk_count(), 2);
        let calls = AtomicUsize::new(0);
        let run: ChunkRunner<'_> = &|n, job| {
            for i in 0..n {
                calls.fetch_add(1, Ordering::SeqCst);
                job(i);
            }
        };
        let wrap = 0xffff_ffff_ffff_f800u64;
        assert!(buf.write_to_npu_with(wrap, 8_192, run).is_err());
        assert!(buf.read_from_npu_with(wrap, 8_192, run).is_err());
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert!(buf.write_to_npu(wrap, 8_192).is_err());
        assert!(buf.read_from_npu(wrap, 8_192).is_err());
        // The last byte of the address space is still a valid end.
        assert!(check_npu_range(u64::MAX - 8_191, 8_192).is_ok());
        assert!(check_npu_range(u64::MAX, 0).is_ok());
    }

    #[test]
    fn a_runner_must_run_every_job_exactly_once() {
        let dev: Arc<dyn AriesDevice> = Arc::new(MockDevice::new());
        let len = 8_192usize;
        let addr = dev.alloc_ddr(len as u64, 12, None).unwrap();
        let buf =
            PinnedHostBuffer::new_split_or_retain(dev.clone(), len, DmaDirection::ToDevice, 2)
                .map_err(|b| b.1)
                .unwrap();
        let twice: ChunkRunner<'_> = &|_, job| {
            job(0);
            job(0);
        };
        let err = buf.write_to_npu_with(addr, len, twice).unwrap_err();
        assert!(err.to_string().contains("twice"), "{err}");
        let outside: ChunkRunner<'_> = &|n, job| {
            for i in 0..n {
                job(i + 1);
            }
        };
        assert!(buf.write_to_npu_with(addr, len, outside).is_err());
        let skip: ChunkRunner<'_> = &|_, job| job(1);
        let err = buf.write_to_npu_with(addr, len, skip).unwrap_err();
        assert!(err.to_string().contains("1 of 2"), "{err}");
        let all: ChunkRunner<'_> = &|n, job| (0..n).for_each(job);
        buf.write_to_npu_with(addr, len, all).unwrap();
    }

    #[test]
    fn split_pin_of_an_unrepresentable_length_fails_cleanly() {
        let dev: Arc<dyn AriesDevice> = Arc::new(MockDevice::new());
        let (buf, err) =
            *PinnedHostBuffer::new_split_or_retain(dev, usize::MAX - 10, DmaDirection::ToDevice, 1)
                .err()
                .expect("overflow must fail");
        assert!(!buf.is_pinned());
        assert!(err.to_string().contains("overflows"), "{err}");
    }

    #[test]
    fn threaded_split_transfers_move_the_same_bytes_as_sequential_ones() {
        let dev: Arc<dyn AriesDevice> = Arc::new(MockDevice::new());
        let run: ChunkRunner<'_> = &|n, job| {
            std::thread::scope(|s| {
                for i in 0..n {
                    s.spawn(move || job(i));
                }
            });
        };
        for (len, parts) in [(786_432, 2), (1_572_864, 2), (300_001, 3)] {
            let a = dev.alloc_ddr(len as u64, 12, None).unwrap();
            let b = dev.alloc_ddr(len as u64, 12, None).unwrap();
            let mut tx = PinnedHostBuffer::new_split_or_retain(
                dev.clone(),
                len,
                DmaDirection::ToDevice,
                parts,
            )
            .map_err(|b| b.1)
            .unwrap();
            fill(tx.as_mut_slice(), len as u32);
            // Threaded write, sequential read-back.
            tx.write_to_npu_with(a, len, run).unwrap();
            let mut seq_rx =
                PinnedHostBuffer::new(dev.clone(), len, DmaDirection::FromDevice).unwrap();
            seq_rx.read_from_npu(a, len).unwrap();
            assert_eq!(seq_rx.as_slice(), tx.as_slice());
            // Sequential write, threaded read-back.
            fill(tx.as_mut_slice(), 7 + len as u32);
            tx.write_to_npu(b, len).unwrap();
            let mut par_rx = PinnedHostBuffer::new_split_or_retain(
                dev.clone(),
                len,
                DmaDirection::FromDevice,
                parts,
            )
            .map_err(|b| b.1)
            .unwrap();
            par_rx.read_from_npu_with(b, len, run).unwrap();
            assert_eq!(par_rx.as_slice(), tx.as_slice());
            // A shorter transfer touches only its prefix.
            let short = len - 5_000;
            fill(tx.as_mut_slice(), 11 + len as u32);
            tx.write_to_npu_with(a, short, run).unwrap();
            seq_rx.read_from_npu(a, len).unwrap();
            assert_eq!(&seq_rx.as_slice()[..short], &tx.as_slice()[..short]);
            dev.free_ddr(a).unwrap();
            dev.free_ddr(b).unwrap();
        }
    }

    #[test]
    fn runner_receives_one_job_per_registration_and_single_pins_bypass_it() {
        let dev: Arc<dyn AriesDevice> = Arc::new(MockDevice::new());
        let seen = Mutex::new(Vec::new());
        let run: ChunkRunner<'_> = &|n, job| {
            seen.lock().unwrap().push(n);
            for i in 0..n {
                job(i);
            }
        };
        let addr = dev.alloc_ddr(1 << 20, 12, None).unwrap();
        let split =
            PinnedHostBuffer::new_split_or_retain(dev.clone(), 1 << 20, DmaDirection::ToDevice, 4)
                .map_err(|b| b.1)
                .unwrap();
        split.write_to_npu_with(addr, 1 << 20, run).unwrap();
        let single =
            PinnedHostBuffer::new_split_or_retain(dev.clone(), 1 << 20, DmaDirection::ToDevice, 1)
                .map_err(|b| b.1)
                .unwrap();
        assert_eq!(single.pinned_chunk_count(), 1);
        single.write_to_npu_with(addr, 1 << 20, run).unwrap();
        assert_eq!(*seen.lock().unwrap(), vec![4]);
    }

    #[test]
    fn a_runner_that_skips_jobs_fails_the_transfer() {
        let dev: Arc<dyn AriesDevice> = Arc::new(MockDevice::new());
        let only_first: ChunkRunner<'_> = &|_n, job| job(0);
        let addr = dev.alloc_ddr(1 << 20, 12, None).unwrap();
        let tx =
            PinnedHostBuffer::new_split_or_retain(dev.clone(), 1 << 20, DmaDirection::ToDevice, 2)
                .map_err(|b| b.1)
                .unwrap();
        let err = tx.write_to_npu_with(addr, 1 << 20, only_first).unwrap_err();
        assert!(err.to_string().contains("completed 1 of 2 jobs"), "{err}");
        let mut rx = PinnedHostBuffer::new_split_or_retain(
            dev.clone(),
            1 << 20,
            DmaDirection::FromDevice,
            2,
        )
        .map_err(|b| b.1)
        .unwrap();
        let err = rx
            .read_from_npu_with(addr, 1 << 20, only_first)
            .unwrap_err();
        assert!(err.to_string().contains("completed 1 of 2 jobs"), "{err}");
    }
}
