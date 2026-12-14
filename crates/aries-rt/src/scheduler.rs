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
}

impl CoreLease {
    pub fn selection(&self) -> CoreSelection {
        self.grant.selection
    }

    /// Selection mask of the trigger core(s) to kick for `post_infer` / `post_infer_cq`.
    pub fn dispatch_selection(&self) -> CoreSelection {
        match self.mode {
            CoreMode::Single | CoreMode::Multi => self.grant.selection,
            CoreMode::Global4 => {
                if self.grant.selection.cores[0] {
                    CoreSelection::single_core(0)
                } else {
                    CoreSelection::single_core(5)
                }
            }
            CoreMode::Global8 => {
                let mut sel = CoreSelection::none();
                sel.cores[0] = true;
                sel.cores[5] = true;
                sel
            }
        }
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

    pub fn acquire(&self, mode: CoreMode) -> Result<CoreLease> {
        let (requested, lock_mode) = match mode {
            CoreMode::Single => (CoreSelection::single_any(), LockCoreMode::Single),
            CoreMode::Multi => {
                // Round-robin across the 8 local cores across clusters 0 and 1
                let idx = self.local_rr.fetch_add(1, Ordering::Relaxed) % LOCAL_CORE_INDICES.len();
                let preferred = CoreSelection::single_core(LOCAL_CORE_INDICES[idx]);
                match self.device.lock_cores(preferred, LockCoreMode::Single) {
                    Ok(grant) => {
                        return Ok(CoreLease {
                            device: self.device.clone(),
                            grant,
                            mode,
                        });
                    }
                    Err(_) => (CoreSelection::single_any(), LockCoreMode::Single),
                }
            }
            CoreMode::Global4 => {
                let cl = self.cluster_rr.fetch_add(1, Ordering::Relaxed) % 2;
                let preferred = CoreSelection::cluster(cl);
                match self.device.lock_cores(preferred, LockCoreMode::Cluster) {
                    Ok(grant) => {
                        return Ok(CoreLease {
                            device: self.device.clone(),
                            grant,
                            mode,
                        });
                    }
                    Err(_) => (CoreSelection::all(), LockCoreMode::Cluster),
                }
            }
            CoreMode::Global8 => (CoreSelection::all(), LockCoreMode::All),
        };

        let grant = self.device.lock_cores(requested, lock_mode)?;
        Ok(CoreLease {
            device: self.device.clone(),
            grant,
            mode,
        })
    }
}
