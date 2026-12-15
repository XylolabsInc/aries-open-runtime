// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Declarative BAR4 dynamic parameter register writer driven by `@MMA` `xylo_dyn_params`.

use std::collections::BTreeMap;

use aries_ioctl::AriesDevice;

use crate::error::{ExtRuntimeError, Result};
use crate::schema::{DynParamBinding, XyloDynParams};

/// Dynamic runtime values supplied before dispatching an NPU inference step.
#[derive(Debug, Clone, Default)]
pub struct DynParamValues {
    pub in_delta: u32,
    pub out_delta: u32,
    pub seq_len: u32,
    pub cache_size: u32,
    pub named: BTreeMap<String, u32>,
}

impl DynParamValues {
    pub fn new(in_delta: u32, out_delta: u32, seq_len: u32, cache_size: u32) -> Self {
        Self {
            in_delta,
            out_delta,
            seq_len,
            cache_size,
            named: BTreeMap::new(),
        }
    }

    pub fn with_named(mut self, key: impl Into<String>, value: u32) -> Self {
        self.named.insert(key.into(), value);
        self
    }
}

/// Writes declarative `xylo_dyn_params` BAR4 register slots to an `AriesDevice`.
#[derive(Debug, Clone)]
pub struct DynParamWriter {
    spec: XyloDynParams,
}

impl DynParamWriter {
    pub fn new(spec: XyloDynParams) -> Self {
        Self { spec }
    }

    /// Default MLA100 2-cluster BAR4 register bindings (`0x1_08c0_0000` and `0x1_18c0_0000`).
    pub fn aries_default() -> Self {
        Self {
            spec: XyloDynParams::aries_mla100_default(),
        }
    }

    pub fn spec(&self) -> &XyloDynParams {
        &self.spec
    }

    /// Resolve all `(phys_addr, value)` writes for the given runtime values without issuing MMIO.
    pub fn resolve_writes(&self, vals: &DynParamValues) -> Result<Vec<(u64, u32)>> {
        let mut writes = Vec::with_capacity(self.spec.clusters.len() * self.spec.slots.len());
        for cluster in &self.spec.clusters {
            let bit = 1u32.checked_shl(cluster.cluster_id).unwrap_or(0);
            for slot in &self.spec.slots {
                if (slot.cluster_mask & bit) == 0 {
                    continue;
                }
                let value = match &slot.binding {
                    DynParamBinding::InDelta => vals.in_delta,
                    DynParamBinding::OutDelta => vals.out_delta,
                    DynParamBinding::SeqLen => vals.seq_len,
                    DynParamBinding::CacheSizePlusSeqLen => {
                        vals.cache_size.wrapping_add(vals.seq_len)
                    }
                    DynParamBinding::CachePos => vals.cache_size,
                    DynParamBinding::Const(c) => *c,
                    DynParamBinding::Named(key) => *vals
                        .named
                        .get(key)
                        .ok_or_else(|| ExtRuntimeError::MissingDynParam(key.clone()))?,
                };
                let phys_addr = cluster.bar4_base + u64::from(slot.offset);
                writes.push((phys_addr, value));
            }
        }
        Ok(writes)
    }

    /// Write all resolved BAR4 dynamic parameter registers via `AriesDevice::reg_write32`.
    pub fn write_to_device(
        &self,
        device: &dyn AriesDevice,
        vals: &DynParamValues,
    ) -> Result<Vec<(u64, u32)>> {
        let writes = self.resolve_writes(vals)?;
        for &(addr, val) in &writes {
            device.reg_write32(addr, val)?;
        }
        Ok(writes)
    }
}
