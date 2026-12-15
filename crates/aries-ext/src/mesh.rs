// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Multi-card (`/dev/aries0..N`, 1-8 MLA100 cards) Tensor-Parallel and Pipeline-Parallel
//! partition planner and collective reduction executor (`MeshCoordinator`).

use std::sync::Arc;

use aries_ioctl::{AriesDevice, MockDevice};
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
            let budget = spec
                .per_card_budgets
                .iter()
                .find(|b| b.card_index == c);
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
            if let Some(fi) = dev.fast_info()? {
                out.push((idx, fi.ddr_total_bytes, fi.ddr_free_bytes));
            } else {
                let info = dev.driver_info()?;
                let total = u64::from(info.dram_gb) * 1024 * 1024 * 1024;
                out.push((idx, total, total));
            }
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

    /// Transfer an FP32 activation buffer from `src_card` to `dst_card` (staging via NPU DDR
    /// round-trip on the destination device to mirror host-mediated PCIe P2P transfer).
    pub fn send_recv(
        &self,
        src_card: usize,
        dst_card: usize,
        payload: &[f32],
    ) -> Result<Vec<f32>> {
        if src_card >= self.devices.len() || dst_card >= self.devices.len() {
            return Err(ExtRuntimeError::InvalidMesh(format!(
                "send_recv card index out of range: src={src_card}, dst={dst_card}, cards={}",
                self.devices.len()
            )));
        }
        if payload.is_empty() {
            return Ok(Vec::new());
        }
        let byte_len = payload.len() * 4;
        let mut raw = Vec::with_capacity(byte_len);
        for &v in payload {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let dst_dev = &self.devices[dst_card];
        let addr = dst_dev.alloc_ddr(byte_len as u64, 12, None)?;
        let xfer_res = (|| -> Result<Vec<f32>> {
            dst_dev.dma_write(addr, &raw)?;
            let mut back = vec![0u8; byte_len];
            dst_dev.dma_read(addr, &mut back)?;
            let mut out = Vec::with_capacity(payload.len());
            for ch in back.as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(*ch));
            }
            Ok(out)
        })();
        let _ = dst_dev.free_ddr(addr);
        xfer_res
    }

    /// Execute a declared `MeshCollectiveSpec` over per-card shard vectors.
    pub fn execute_collective(
        &self,
        spec: &MeshCollectiveSpec,
        shards: &[Vec<f32>],
    ) -> Result<Vec<f32>> {
        for &c in &spec.participating_cards {
            if c >= self.plan.cards {
                return Err(ExtRuntimeError::InvalidMesh(format!(
                    "collective '{}' references card {c} >= {}",
                    spec.stage_name, self.plan.cards
                )));
            }
        }
        match spec.op {
            CollectiveOp::AllReduceSum => self.all_reduce_sum(shards),
            CollectiveOp::AllReduceAvg => self.all_reduce_avg(shards),
            CollectiveOp::AllGather => self.all_gather(shards),
            CollectiveOp::SendRecv => {
                if spec.participating_cards.len() != 2 || shards.is_empty() {
                    return Err(ExtRuntimeError::InvalidMesh(format!(
                        "SendRecv '{}' requires [src, dst] participating_cards and >= 1 payload",
                        spec.stage_name
                    )));
                }
                self.send_recv(
                    spec.participating_cards[0] as usize,
                    spec.participating_cards[1] as usize,
                    &shards[0],
                )
            }
        }
    }

    /// Execute a Tensor-Parallel collective and replicate the reduced tensor across all TP ranks.
    pub fn execute_tp_step(
        &self,
        shards: &[Vec<f32>],
        op: CollectiveOp,
    ) -> Result<Vec<Vec<f32>>> {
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
