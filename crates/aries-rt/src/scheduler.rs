// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Multi-cluster (2 clusters x 4 local + 1 global cores) allocation scheduler.

use crate::error::Result;
use aries_ioctl::{AriesDevice, CoreLockGrant, CoreSelection, LockCoreMode};
use aries_mxq::CoreMode;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Local compute core indices across both ARIES clusters (excluding global indices 0 and 5).
pub const LOCAL_CORE_INDICES: [usize; 8] = [1, 2, 3, 4, 6, 7, 8, 9];

/// RAII lease for locked ARIES compute cores; unlocks automatically on drop.
pub struct CoreLease {
    device: Arc<dyn AriesDevice>,
    grant: CoreLockGrant,
    mode: CoreMode,
    dispatch: CoreSelection,
    primary_core: usize,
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
}

impl Drop for CoreLease {
    fn drop(&mut self) {
        let _ = self.device.unlock_cores(self.grant.selection);
    }
}

/// Core scheduler supporting `SingleCore`, `MultiCore`, `Global4`, and `Global8` modes.
pub struct CoreScheduler {
    device: Arc<dyn AriesDevice>,
    local_rr: AtomicUsize,
    cluster_rr: AtomicUsize,
}

impl CoreScheduler {
    pub fn new(device: Arc<dyn AriesDevice>) -> Self {
        Self {
            device,
            local_rr: AtomicUsize::new(0),
            cluster_rr: AtomicUsize::new(0),
        }
    }

    /// Acquire cores strictly matching the `0xFF14` IMEM targets loaded for this model,
    /// falling back to `acquire(mode)` when no IMEM targets exist (e.g. synthetic mock tests).
    pub fn acquire_for_cores(
        &self,
        mode: CoreMode,
        dispatch_cores: &[usize],
    ) -> Result<CoreLease> {
        if dispatch_cores.is_empty() {
            return self.acquire(mode);
        }

        let has_c0_global = dispatch_cores.contains(&0);
        let has_c1_global = dispatch_cores.contains(&5);

        let (requested, lock_mode, dispatch, primary_core) = if has_c0_global && has_c1_global {
            let mut disp = CoreSelection::none();
            disp.cores[0] = true;
            disp.cores[5] = true;
            (CoreSelection::all(), LockCoreMode::All, disp, 0)
        } else if has_c0_global {
            (
                CoreSelection::cluster(0),
                LockCoreMode::Cluster,
                CoreSelection::single_core(0),
                0,
            )
        } else if has_c1_global {
            (
                CoreSelection::cluster(1),
                LockCoreMode::Cluster,
                CoreSelection::single_core(5),
                5,
            )
        } else {
            let idx = self.local_rr.fetch_add(1, Ordering::Relaxed) % dispatch_cores.len();
            let seq = dispatch_cores[idx];
            let sel = CoreSelection::single_core(seq);
            (sel, LockCoreMode::Single, sel, seq)
        };

        let grant = self.device.lock_cores(requested, lock_mode)?;
        Ok(CoreLease {
            device: self.device.clone(),
            grant,
            mode,
            dispatch,
            primary_core,
        })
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
        })
    }
}
