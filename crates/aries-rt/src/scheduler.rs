// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Multi-cluster (2 clusters x 4 local + 1 global cores) allocation scheduler.

use crate::error::Result;
use crate::memory::ScheduleTopology;
use aries_ioctl::{AriesDevice, CoreLockGrant, CoreSelection, LockCoreMode};
use aries_mxq::CoreMode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Local compute core indices across both ARIES clusters (excluding global indices 0 and 5).
pub const LOCAL_CORE_INDICES: [usize; 8] = [1, 2, 3, 4, 6, 7, 8, 9];

/// RAII lease for locked ARIES compute cores; unlocks automatically on drop unless explicitly
/// released or retained by a fault quarantine or an unconfirmed DMA stop.
pub struct CoreLease {
    device: Arc<dyn AriesDevice>,
    grant: CoreLockGrant,
    mode: CoreMode,
    dispatch: CoreSelection,
    primary_core: usize,
    dma_uncertain: Option<Arc<AtomicBool>>,
    released: bool,
}

impl CoreLease {
    pub fn selection(&self) -> CoreSelection {
        self.grant.selection
    }

    /// Selection mask of the trigger core(s) to kick for `post_infer` / `post_infer_cq`.
    pub fn dispatch_selection(&self) -> CoreSelection {
        self.dispatch
    }

    /// Primary flat core index (`0..10`) for this lease.
    pub fn primary_core(&self) -> usize {
        self.primary_core
    }

    pub fn mode(&self) -> CoreMode {
        self.mode
    }

    pub fn last_lock_count(&self) -> u64 {
        self.grant.last_lock_count
    }

    pub fn current_lock_count(&self) -> u64 {
        self.grant.current_lock_count
    }

    /// Wait for hardware completion on this lease's dispatch cores.
    pub(crate) fn wait_done(&self, timeout_ms: u64) -> aries_ioctl::Result<()> {
        self.device.wait_done(self.dispatch, timeout_ms)
    }

    /// Attempt to unlock the leased cores, propagating any backend error instead of discarding it.
    pub(crate) fn try_unlock(&mut self) -> aries_ioctl::Result<()> {
        if self.released {
            return Ok(());
        }
        self.device.unlock_cores(self.grant.selection)?;
        self.released = true;
        Ok(())
    }

    /// Disarm automatic `unlock_cores` on Drop, intentionally keeping the cores locked in the
    /// backend until explicit reset or fd teardown.
    pub(crate) fn disarm_keep_locked(&mut self) {
        self.released = true;
    }
}

impl Drop for CoreLease {
    fn drop(&mut self) {
        if !self.released
            && !self
                .dma_uncertain
                .as_ref()
                .is_some_and(|flag| flag.load(Ordering::Acquire))
        {
            let _ = self.device.unlock_cores(self.grant.selection);
        }
    }
}

/// Core scheduler supporting `SingleCore`, `MultiCore`, `Global4`, and `Global8` modes.
pub struct CoreScheduler {
    device: Arc<dyn AriesDevice>,
    dma_uncertain: Option<Arc<AtomicBool>>,
    local_rr: AtomicUsize,
    cluster_rr: AtomicUsize,
}

impl CoreScheduler {
    pub fn new(device: Arc<dyn AriesDevice>) -> Self {
        Self {
            device,
            dma_uncertain: None,
            local_rr: AtomicUsize::new(0),
            cluster_rr: AtomicUsize::new(0),
        }
    }

    pub(crate) fn with_dma_fault_flag(mut self, flag: Arc<AtomicBool>) -> Self {
        self.dma_uncertain = Some(flag);
        self
    }

    /// Acquire the next available core or cluster replica matching `topology` using kernel-level
    /// dynamic FIFO selection (zero user-space round-robin head-of-line blocking).
    pub fn acquire_topology(
        &self,
        mode: CoreMode,
        topology: &ScheduleTopology,
    ) -> Result<CoreLease> {
        match topology {
            ScheduleTopology::GlobalAll => {
                let grant = self
                    .device
                    .lock_cores(CoreSelection::all(), LockCoreMode::All)?;
                let mut dispatch = CoreSelection::none();
                dispatch.cores[0] = true;
                dispatch.cores[5] = true;
                Ok(CoreLease {
                    device: self.device.clone(),
                    grant,
                    mode,
                    dispatch,
                    primary_core: 0,
                    dma_uncertain: self.dma_uncertain.clone(),
                    released: false,
                })
            }
            ScheduleTopology::ClusterPool(globals) => {
                let mut requested = CoreSelection::none();
                if globals.contains(&0) {
                    for slot in requested.cores.iter_mut().take(5) {
                        *slot = true;
                    }
                }
                if globals.contains(&5) {
                    for slot in requested.cores.iter_mut().skip(5) {
                        *slot = true;
                    }
                }
                if !requested.cores[0] && !requested.cores[5] {
                    requested = CoreSelection::cluster(0);
                }
                let grant = self.device.lock_cores(requested, LockCoreMode::Cluster)?;
                let primary_core = if grant.selection.cores[0] { 0 } else { 5 };
                Ok(CoreLease {
                    device: self.device.clone(),
                    grant,
                    mode,
                    dispatch: CoreSelection::single_core(primary_core),
                    primary_core,
                    dma_uncertain: self.dma_uncertain.clone(),
                    released: false,
                })
            }
            ScheduleTopology::SingleCorePool(cores) => {
                let mut requested = CoreSelection::none();
                for &seq in cores {
                    if seq < requested.cores.len() {
                        requested.cores[seq] = true;
                    }
                }
                let grant = self.device.lock_cores(requested, LockCoreMode::Single)?;
                let primary_core = grant
                    .selection
                    .cores
                    .iter()
                    .position(|&b| b)
                    .unwrap_or_else(|| cores.first().copied().unwrap_or(1));
                Ok(CoreLease {
                    device: self.device.clone(),
                    grant,
                    mode,
                    dispatch: CoreSelection::single_core(primary_core),
                    primary_core,
                    dma_uncertain: self.dma_uncertain.clone(),
                    released: false,
                })
            }
        }
    }

    /// Acquire cores strictly matching the `0xFF14` IMEM targets loaded for this model,
    /// falling back to `acquire(mode)` when no IMEM targets exist (e.g. synthetic mock tests).
    pub fn acquire_for_cores(&self, mode: CoreMode, dispatch_cores: &[usize]) -> Result<CoreLease> {
        if dispatch_cores.is_empty() {
            return self.acquire(mode);
        }

        let has_c0_global = dispatch_cores.contains(&0);
        let has_c1_global = dispatch_cores.contains(&5);

        let topology = if has_c0_global && has_c1_global {
            if mode == CoreMode::Global8 {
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
        };
        self.acquire_topology(mode, &topology)
    }

    pub fn acquire(&self, mode: CoreMode) -> Result<CoreLease> {
        let (requested, lock_mode, dispatch, primary_core) = match mode {
            // Single-core compiled MXQ IMEM targets C0.Core0 (seq 1)
            CoreMode::Single => {
                let sel = CoreSelection::single_core(1);
                (sel, LockCoreMode::Single, sel, 1)
            }
            CoreMode::Multi => {
                // Round-robin across the 4 local cores in cluster 0 (or 8 across both clusters)
                let idx = self.local_rr.fetch_add(1, Ordering::Relaxed) % LOCAL_CORE_INDICES.len();
                let seq = LOCAL_CORE_INDICES[idx];
                let preferred = CoreSelection::single_core(seq);
                if let Ok(grant) = self.device.lock_cores(preferred, LockCoreMode::Single) {
                    return Ok(CoreLease {
                        device: self.device.clone(),
                        grant,
                        mode,
                        dispatch: grant.selection,
                        primary_core: seq,
                        dma_uncertain: self.dma_uncertain.clone(),
                        released: false,
                    });
                }
                let grant = self
                    .device
                    .lock_cores(CoreSelection::single_any(), LockCoreMode::Single)?;
                let picked = grant.selection.cores.iter().position(|&b| b).unwrap_or(1);
                return Ok(CoreLease {
                    device: self.device.clone(),
                    grant,
                    mode,
                    dispatch: grant.selection,
                    primary_core: picked,
                    dma_uncertain: self.dma_uncertain.clone(),
                    released: false,
                });
            }
            // Global4 compiled MXQ IMEM targets Cluster 0 (seq 0..5)
            CoreMode::Global4 => {
                let _ = self.cluster_rr.fetch_add(1, Ordering::Relaxed);
                (
                    CoreSelection::cluster(0),
                    LockCoreMode::Cluster,
                    CoreSelection::single_core(0),
                    0,
                )
            }
            CoreMode::Global8 => {
                let mut disp = CoreSelection::none();
                disp.cores[0] = true;
                disp.cores[5] = true;
                (CoreSelection::all(), LockCoreMode::All, disp, 0)
            }
        };

        let grant = self.device.lock_cores(requested, lock_mode)?;
        Ok(CoreLease {
            device: self.device.clone(),
            grant,
            mode,
            dispatch,
            primary_core,
            dma_uncertain: self.dma_uncertain.clone(),
            released: false,
        })
    }
}
