// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use std::cell::Cell;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::pack_llm::DispatchPhaseReport;

/// Exclusive wall-clock intervals for one stage of Nemotron-H generation, in milliseconds.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct NemotronHPhaseReport {
    pub mamba_conv_ms: f64,
    pub mamba_ssm_ms: f64,
    /// Mamba gate and group norm plus decoder pre-norms and final norm.
    pub gate_norm_ms: f64,
    pub attention_ms: f64,
    pub router_ms: f64,
    pub hadamard_ms: f64,
    pub quantize_ms: f64,
    pub dequantize_ms: f64,
    pub input_dma_ms: f64,
    pub output_dma_ms: f64,
    /// Host copies of expert instruction and bootstrap bytes.
    #[serde(default)]
    pub expert_slot_copy_ms: f64,
    /// Host relocation or application of prepared expert program bytes.
    pub expert_slot_patch_ms: f64,
    /// DDR instruction uploads, including any DMA staging work.
    #[serde(default)]
    pub expert_slot_upload_ms: f64,
    /// Blocking submit or polling and driver confirmation, including any device execution.
    pub npu_wait_ms: f64,
    pub imem_ms: f64,
    /// Projection validation, dispatch setup and bookkeeping between the measured transfers.
    pub dispatch_overhead_ms: f64,
    /// CpuSim projection work, including its quantization and dequantization.
    pub cpu_sim_projection_ms: f64,
    /// Embeddings, residual updates, MoE activation and accumulation, and loop bookkeeping.
    pub other_host_ms: f64,
}

/// Stage totals emitted by Nemotron-H generation with `ARIES_NEMOTRON_PHASE_TIMING=1`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct NemotronHPhaseTimings {
    pub prefill: NemotronHPhaseReport,
    pub decode: NemotronHPhaseReport,
}

#[derive(Clone, Copy)]
pub(crate) enum Phase {
    MambaConv,
    MambaSsm,
    GateNorm,
    Attention,
    Router,
    Hadamard,
    ExpertSlotCopy,
    ExpertSlotPatch,
    ExpertSlotUpload,
    Projection,
    OtherHost,
}

/// Only the caller's wall clock advances, including when it waits for host-pool tasks.
/// Each switch ends one phase and starts the next at the same timestamp.
pub(crate) struct PhaseTimer {
    current: Cell<(Instant, Phase)>,
    elapsed: [Cell<Duration>; Phase::OtherHost as usize + 1],
}

impl PhaseTimer {
    pub(crate) fn new(start: Instant) -> Self {
        Self {
            current: Cell::new((start, Phase::OtherHost)),
            elapsed: Default::default(),
        }
    }

    fn switch(&self, now: Instant, next: Phase) -> Phase {
        let (start, phase) = self.current.replace((now, next));
        let elapsed = &self.elapsed[phase as usize];
        elapsed.set(elapsed.get() + now.duration_since(start));
        phase
    }

    #[inline]
    pub(crate) fn measure<T>(timer: Option<&Self>, phase: Phase, f: impl FnOnce() -> T) -> T {
        let Some(timer) = timer else {
            return f();
        };
        let previous = timer.switch(Instant::now(), phase);
        let result = f();
        timer.switch(Instant::now(), previous);
        result
    }

    pub(crate) fn finish(
        self,
        end: Instant,
        dispatch: &DispatchPhaseReport,
        npu_ns: u64,
        cpu_sim: bool,
    ) -> NemotronHPhaseReport {
        self.switch(end, Phase::OtherHost);
        let ms = |phase: Phase| self.elapsed[phase as usize].get().as_secs_f64() * 1e3;
        let npu_wait_ms = npu_ns as f64 / 1e6;
        let projection_ms = ms(Phase::Projection);
        let dispatch_overhead_ms = if cpu_sim {
            0.0
        } else {
            projection_ms - (dispatch.quant_ms + dispatch.dequant_ms + dispatch.io_ms + npu_wait_ms)
        };
        NemotronHPhaseReport {
            mamba_conv_ms: ms(Phase::MambaConv),
            mamba_ssm_ms: ms(Phase::MambaSsm),
            gate_norm_ms: ms(Phase::GateNorm),
            attention_ms: ms(Phase::Attention),
            router_ms: ms(Phase::Router),
            hadamard_ms: ms(Phase::Hadamard),
            quantize_ms: dispatch.quant_ms,
            dequantize_ms: dispatch.dequant_ms,
            input_dma_ms: dispatch.dma_in_ms.unwrap_or_default(),
            output_dma_ms: dispatch.dma_out_ms.unwrap_or_default(),
            expert_slot_copy_ms: ms(Phase::ExpertSlotCopy),
            expert_slot_patch_ms: ms(Phase::ExpertSlotPatch),
            expert_slot_upload_ms: ms(Phase::ExpertSlotUpload),
            npu_wait_ms,
            imem_ms: dispatch.imem_ms.unwrap_or_default(),
            dispatch_overhead_ms,
            cpu_sim_projection_ms: if cpu_sim { projection_ms } else { 0.0 },
            other_host_ms: ms(Phase::OtherHost),
        }
    }
}
