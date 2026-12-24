// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Multi-card (`/dev/aries0..N`, 1-8 MLA100 cards) Tensor-Parallel and Pipeline-Parallel
//! partition planner and collective reduction executor (`MeshCoordinator`).

use std::sync::Arc;

use aries_ioctl::{ARIES_DRAM_BASE_ADDR, AriesDevice, MockDevice};
use serde::{Deserialize, Serialize};

use crate::error::{ExtRuntimeError, Result};
use crate::schema::{CollectiveOp, MeshCollectiveSpec, XyloMesh};

pub const MAX_MESH_CARDS: u32 = 8;

/// Role assigned to a single MLA100 card within a TP x PP mesh.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CardPartition {
    pub card_index: u32,
    pub device_path: String,
    pub tp_rank: u32,
    pub pp_stage: u32,
    pub assigned_layers: [u32; 2],
    pub ddr_budget_bytes: u64,
}

/// Validated multi-card Tensor-Parallel / Pipeline-Parallel execution plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeshPlan {
    pub cards: u32,
    pub tp: u32,
    pub pp: u32,
    pub partitions: Vec<CardPartition>,
}

impl MeshPlan {
    pub fn from_spec(spec: &XyloMesh) -> Result<Self> {
        if spec.cards == 0 || spec.cards > MAX_MESH_CARDS {
            return Err(ExtRuntimeError::InvalidMesh(format!(
                "mesh card count {} out of supported range 1..={MAX_MESH_CARDS}",
                spec.cards
            )));
        }
        if spec.tp == 0 || spec.pp == 0 || spec.tp.saturating_mul(spec.pp) != spec.cards {
            return Err(ExtRuntimeError::InvalidMesh(format!(
                "invalid TP ({}) x PP ({}) grid for {} cards",
                spec.tp, spec.pp, spec.cards
            )));
        }

        for b in &spec.per_card_budgets {
            if !b.fits_in_ddr() {
                return Err(ExtRuntimeError::InvalidMesh(format!(
                    "card {} budget {} bytes exceeds DDR capacity {} bytes",
                    b.card_index,
                    b.total_used_bytes(),
                    b.ddr_total_bytes
                )));
            }
        }

        let mut partitions = Vec::with_capacity(spec.cards as usize);
        for c in 0..spec.cards {
            let pp_stage = c / spec.tp;
            let tp_rank = c % spec.tp;
            let device_path = spec
                .device_paths
                .get(c as usize)
                .cloned()
                .unwrap_or_else(|| format!("/dev/aries{c}"));
            let budget = spec.per_card_budgets.iter().find(|b| b.card_index == c);
            let assigned_layers = budget.map(|b| b.assigned_layers).unwrap_or([0, 0]);
            let ddr_budget_bytes = budget.map(|b| b.total_used_bytes()).unwrap_or(0);
            partitions.push(CardPartition {
                card_index: c,
                device_path,
                tp_rank,
                pp_stage,
                assigned_layers,
                ddr_budget_bytes,
            });
        }

        Ok(Self {
            cards: spec.cards,
            tp: spec.tp,
            pp: spec.pp,
            partitions,
        })
    }

    /// Return the card indices participating in the same Tensor-Parallel group as `pp_stage`.
    pub fn tp_group(&self, pp_stage: u32) -> Vec<u32> {
        self.partitions
            .iter()
            .filter(|p| p.pp_stage == pp_stage)
            .map(|p| p.card_index)
            .collect()
    }

    /// Return the pipeline stage chain for a given `tp_rank`.
    pub fn pp_chain(&self, tp_rank: u32) -> Vec<u32> {
        self.partitions
            .iter()
            .filter(|p| p.tp_rank == tp_rank)
            .map(|p| p.card_index)
            .collect()
    }
}

/// Coordinates multi-card MLA100 devices and executes host-assisted collective operations
/// (`AllReduceSum`, `AllReduceAvg`, `AllGather`, `SendRecv`).
pub struct MeshCoordinator {
    plan: MeshPlan,
    devices: Vec<Arc<dyn AriesDevice>>,
}

/// Buffers used by a mesh collective.
pub enum MeshCollectiveInput<'a> {
    /// Host shards for all-reduce and all-gather.
    HostShards(&'a [Vec<f32>]),
    /// Caller-owned DDR ranges for SendRecv. The spec gives the length.
    Ddr { src_addr: u64, dst_addr: u64 },
}

fn ddr_capacity(dev: &dyn AriesDevice) -> Result<(u64, u64)> {
    if let Some(info) = dev.fast_info()? {
        Ok((info.ddr_total_bytes, info.ddr_free_bytes))
    } else {
        let total = u64::from(dev.driver_info()?.dram_gb) * 1024 * 1024 * 1024;
        Ok((total, total))
    }
}

impl MeshCoordinator {
    pub fn new(spec: &XyloMesh, devices: Vec<Arc<dyn AriesDevice>>) -> Result<Self> {
        let plan = MeshPlan::from_spec(spec)?;
        if devices.len() != plan.cards as usize {
            return Err(ExtRuntimeError::InvalidMesh(format!(
                "expected {} devices for mesh, got {}",
                plan.cards,
                devices.len()
            )));
        }
        Ok(Self { plan, devices })
    }

    /// Create a simulated multi-card mesh backed by `spec.cards` independent `MockDevice`s.
    pub fn from_mock_mesh(spec: &XyloMesh) -> Result<Self> {
        let plan = MeshPlan::from_spec(spec)?;
        let devices: Vec<Arc<dyn AriesDevice>> = (0..plan.cards)
            .map(|_| Arc::new(MockDevice::new()) as Arc<dyn AriesDevice>)
            .collect();
        Ok(Self { plan, devices })
    }

    pub fn plan(&self) -> &MeshPlan {
        &self.plan
    }

    pub fn devices(&self) -> &[Arc<dyn AriesDevice>] {
        &self.devices
    }

    /// Query live `(card_index, total_ddr_bytes, free_ddr_bytes)` across every card in the mesh.
    pub fn card_ddr_summary(&self) -> Result<Vec<(usize, u64, u64)>> {
        let mut out = Vec::with_capacity(self.devices.len());
        for (idx, dev) in self.devices.iter().enumerate() {
            let (total, free) = ddr_capacity(dev.as_ref())?;
            out.push((idx, total, free));
        }
        Ok(out)
    }

    pub fn all_reduce_sum(&self, shards: &[Vec<f32>]) -> Result<Vec<f32>> {
        if shards.is_empty() {
            return Err(ExtRuntimeError::InvalidMesh(
                "all_reduce_sum requires at least 1 shard".into(),
            ));
        }
        let len = shards[0].len();
        if shards.iter().any(|s| s.len() != len) {
            return Err(ExtRuntimeError::InvalidMesh(
                "all_reduce_sum shard lengths differ".into(),
            ));
        }
        let mut acc = vec![0.0f64; len];
        for shard in shards {
            for (dst, &v) in acc.iter_mut().zip(shard.iter()) {
                *dst += f64::from(v);
            }
        }
        Ok(acc.into_iter().map(|v| v as f32).collect())
    }

    pub fn all_reduce_avg(&self, shards: &[Vec<f32>]) -> Result<Vec<f32>> {
        let summed = self.all_reduce_sum(shards)?;
        let inv = 1.0 / (shards.len() as f32);
        Ok(summed.into_iter().map(|v| v * inv).collect())
    }

    pub fn all_gather(&self, shards: &[Vec<f32>]) -> Result<Vec<f32>> {
        let total: usize = shards.iter().map(Vec::len).sum();
        let mut out = Vec::with_capacity(total);
        for shard in shards {
            out.extend_from_slice(shard);
        }
        Ok(out)
    }

    /// Copy bytes between caller-owned DDR ranges through a single host staging buffer.
    /// After an error the destination range may be partly written. Keep both ranges allocated if the
    /// call panics or returns an `ExtRuntimeError::Ioctl` whose `dma_uncertain()` is true, because a
    /// transfer may still be running.
    pub fn send_recv(
        &self,
        src_card: usize,
        dst_card: usize,
        src_addr: u64,
        dst_addr: u64,
        byte_len: usize,
    ) -> Result<()> {
        if src_card >= self.devices.len() || dst_card >= self.devices.len() {
            return Err(ExtRuntimeError::InvalidMesh(format!(
                "send_recv card index out of range: src={src_card}, dst={dst_card}, cards={}",
                self.devices.len()
            )));
        }
        let src = &self.devices[src_card];
        let dst = &self.devices[dst_card];
        if Arc::ptr_eq(src, dst) {
            return Err(ExtRuntimeError::InvalidMesh(
                "send_recv requires two different devices".into(),
            ));
        }
        if byte_len == 0 {
            return Err(ExtRuntimeError::InvalidMesh(
                "send_recv needs a positive byte length".into(),
            ));
        }
        for (dev, addr) in [(src, src_addr), (dst, dst_addr)] {
            let (capacity, _) = ddr_capacity(dev.as_ref())?;
            if addr
                .checked_sub(ARIES_DRAM_BASE_ADDR)
                .and_then(|offset| offset.checked_add(byte_len as u64))
                .is_none_or(|end| end > capacity)
            {
                return Err(ExtRuntimeError::InvalidMesh(format!(
                    "send_recv range at {addr:#x} for {byte_len} bytes exceeds device DDR"
                )));
            }
        }
        let mut raw = Vec::new();
        raw.try_reserve_exact(byte_len).map_err(|e| {
            ExtRuntimeError::InvalidMesh(format!("send_recv cannot stage {byte_len} bytes: {e}"))
        })?;
        raw.resize(byte_len, 0);
        src.dma_read(src_addr, &mut raw)?;
        dst.dma_write(dst_addr, &raw)?;
        Ok(())
    }

    /// Execute a collective. Host collectives return their output and SendRecv writes to DDR.
    /// For SendRecv, [`Self::send_recv`] says when the caller must keep its DDR ranges.
    pub fn execute_collective(
        &self,
        spec: &MeshCollectiveSpec,
        input: MeshCollectiveInput<'_>,
    ) -> Result<Option<Vec<f32>>> {
        for &c in &spec.participating_cards {
            if c >= self.plan.cards {
                return Err(ExtRuntimeError::InvalidMesh(format!(
                    "collective '{}' references card {c} >= {}",
                    spec.stage_name, self.plan.cards
                )));
            }
        }
        match (spec.op, input) {
            (CollectiveOp::AllReduceSum, MeshCollectiveInput::HostShards(shards)) => {
                self.all_reduce_sum(shards).map(Some)
            }
            (CollectiveOp::AllReduceAvg, MeshCollectiveInput::HostShards(shards)) => {
                self.all_reduce_avg(shards).map(Some)
            }
            (CollectiveOp::AllGather, MeshCollectiveInput::HostShards(shards)) => {
                self.all_gather(shards).map(Some)
            }
            (CollectiveOp::SendRecv, MeshCollectiveInput::Ddr { src_addr, dst_addr }) => {
                let &[src, dst] = spec.participating_cards.as_slice() else {
                    return Err(ExtRuntimeError::InvalidMesh(format!(
                        "SendRecv '{}' requires [src, dst] participating_cards",
                        spec.stage_name
                    )));
                };
                let byte_len = spec
                    .tensor_elements
                    .checked_mul(u64::from(spec.dtype_bytes))
                    .and_then(|len| usize::try_from(len).ok())
                    .ok_or_else(|| {
                        ExtRuntimeError::InvalidMesh("SendRecv byte length overflows".into())
                    })?;
                self.send_recv(src as usize, dst as usize, src_addr, dst_addr, byte_len)?;
                Ok(None)
            }
            _ => Err(ExtRuntimeError::InvalidMesh(format!(
                "collective '{}' received the wrong buffer type",
                spec.stage_name
            ))),
        }
    }

    /// Execute a Tensor-Parallel collective and replicate the reduced tensor across all TP ranks.
    pub fn execute_tp_step(&self, shards: &[Vec<f32>], op: CollectiveOp) -> Result<Vec<Vec<f32>>> {
        let reduced = match op {
            CollectiveOp::AllReduceSum => self.all_reduce_sum(shards)?,
            CollectiveOp::AllReduceAvg => self.all_reduce_avg(shards)?,
            CollectiveOp::AllGather => self.all_gather(shards)?,
            CollectiveOp::SendRecv => {
                return Err(ExtRuntimeError::InvalidMesh(
                    "SendRecv is a pipeline-parallel op, not a TP collective".into(),
                ));
            }
        };
        Ok(vec![reduced; shards.len()])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aries_rt::DdrAllocation;

    fn coordinator(devices: Vec<Arc<dyn AriesDevice>>) -> MeshCoordinator {
        let spec = XyloMesh {
            cards: 2,
            tp: 1,
            pp: 2,
            device_paths: Vec::new(),
            collectives: Vec::new(),
            per_card_budgets: Vec::new(),
        };
        MeshCoordinator::new(&spec, devices).unwrap()
    }

    fn pair() -> (MeshCoordinator, Arc<MockDevice>, Arc<MockDevice>) {
        let src = Arc::new(MockDevice::new());
        let dst = Arc::new(MockDevice::new());
        (coordinator(vec![src.clone(), dst.clone()]), src, dst)
    }

    #[test]
    fn send_recv_copies_an_unaligned_byte_range_between_cards() {
        let (mesh, src, dst) = pair();
        let a = DdrAllocation::alloc(src.clone(), 8, 12, None).unwrap();
        let b = DdrAllocation::alloc(dst.clone(), 8, 12, None).unwrap();
        let data = [1, 2, 3, 4, 5, 6, 7, 8];
        src.dma_write(a.phy_addr(), &data).unwrap();
        dst.dma_write(b.phy_addr(), &[0xca; 8]).unwrap();
        mesh.send_recv(0, 1, a.phy_addr() + 1, b.phy_addr() + 3, 5)
            .unwrap();
        let mut readback = [0; 8];
        dst.dma_read(b.phy_addr(), &mut readback).unwrap();
        assert_eq!(readback, [0xca, 0xca, 0xca, 2, 3, 4, 5, 6]);
        src.dma_read(a.phy_addr(), &mut readback).unwrap();
        assert_eq!(readback, data);
        assert_eq!(src.stats().ddr_alloc_count, 1);
        assert_eq!(dst.stats().ddr_alloc_count, 1);
    }

    /// A transfer that fails, confirmed or not, reports which, and the copy stops there.
    fn assert_dma_fault(on_source: bool) {
        for uncertain in [false, true] {
            let src = Arc::new(MockDevice::with_strict_dma());
            let dst = Arc::new(MockDevice::with_strict_dma());
            let mesh = coordinator(vec![src.clone(), dst.clone()]);
            let a = DdrAllocation::alloc(src.clone(), 8, 12, None).unwrap();
            let b = DdrAllocation::alloc(dst.clone(), 8, 12, None).unwrap();
            src.dma_write(a.phy_addr(), &[7; 8]).unwrap();
            let faulty = if on_source { &src } else { &dst };
            if uncertain {
                faulty.fail_next_dma_stop();
            } else {
                faulty.timeout_next_dma();
            }
            let err = mesh
                .send_recv(0, 1, a.phy_addr(), b.phy_addr(), 8)
                .unwrap_err();
            assert!(matches!(&err, ExtRuntimeError::Ioctl(e) if e.dma_uncertain() == uncertain));
            assert_eq!(dst.stats().dma_writes, 0);
            assert_eq!(faulty.stats().dma_inflight, usize::from(uncertain));
            // The ranges belong to the caller, so the copy never frees them.
            assert_eq!(src.ddr_free_attempts() + dst.ddr_free_attempts(), 0);
            if uncertain {
                // The caller keeps both ranges, because the transfer may still run.
                std::mem::forget((a, b));
            }
        }
    }

    #[test]
    fn dma_fault_mesh_read() {
        assert_dma_fault(true);
    }

    #[test]
    fn dma_fault_mesh_write() {
        assert_dma_fault(false);
    }

    #[test]
    fn send_recv_rejects_bad_ranges_and_propagates_dma_failures() {
        let (mesh, src, dst) = pair();
        let a = DdrAllocation::alloc(src.clone(), 8, 12, None).unwrap();
        let b = DdrAllocation::alloc(dst.clone(), 8, 12, None).unwrap();
        let (a_addr, b_addr) = (a.phy_addr(), b.phy_addr());
        for args in [
            (0, 0, a_addr, b_addr, 8),
            (0, 2, a_addr, b_addr, 8),
            (0, 1, a_addr, b_addr, 0),
            (0, 1, a_addr, b_addr, usize::MAX),
            (0, 1, 0, b_addr, 8),
            (0, 1, a_addr, u64::MAX, 8),
        ] {
            let (s, d, a, b, len) = args;
            assert!(mesh.send_recv(s, d, a, b, len).is_err());
        }
        let oversized = MeshCollectiveSpec {
            stage_name: "oversized".into(),
            op: CollectiveOp::SendRecv,
            participating_cards: vec![0, 1],
            tensor_elements: u64::MAX,
            dtype_bytes: 4,
        };
        assert!(
            mesh.execute_collective(
                &oversized,
                MeshCollectiveInput::Ddr {
                    src_addr: a_addr,
                    dst_addr: b_addr,
                }
            )
            .is_err()
        );
        src.dma_write(a_addr, &[7; 8]).unwrap();
        dst.dma_write(b_addr, &[42; 8]).unwrap();
        src.set_dma_limits(65536, 65536, Some(0), 0).unwrap();
        assert!(mesh.send_recv(0, 1, a_addr, b_addr, 8).is_err());
        let mut sent = [0; 8];
        dst.dma_read(b_addr, &mut sent).unwrap();
        assert_eq!(sent, [42; 8]);
        src.set_dma_limits(65536, 65536, None, 0).unwrap();
        dst.set_dma_limits(65536, 65536, Some(0), 0).unwrap();
        assert!(mesh.send_recv(0, 1, a_addr, b_addr, 8).is_err());
        drop((a, b));
        for dev in [src, dst] {
            assert_eq!(dev.active_ddr_allocations(), 0);
            assert_eq!(dev.stats().ddr_alloc_count, 1);
            assert_eq!(dev.stats().dma_pin_count, dev.stats().dma_unpin_count);
        }
    }
}
