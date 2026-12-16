// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Perfetto / Chrome Trace Event Format (`traceEvents`) schema and lane layout.

use aries_mxq::CoreMode;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeMap;

/// Perfetto process ID for Mobilint ARIES NPU execution lanes.
pub const PID_NPU: u32 = 1;
/// Perfetto process ID for Host DMA and CPU operator lanes.
pub const PID_HOST: u32 = 2;
/// Perfetto process ID for synchronized power, clock, thermal, and efficiency counter tracks.
pub const PID_TELEMETRY: u32 = 3;

// NPU lane thread IDs (0..=9 mirror hardware flat core sequence 0..=9; 10..=11 are multi-cluster).
pub const TID_NPU_C0_GLOBAL: u32 = 0;
pub const TID_NPU_C0_CORE0: u32 = 1;
pub const TID_NPU_C0_CORE1: u32 = 2;
pub const TID_NPU_C0_CORE2: u32 = 3;
pub const TID_NPU_C0_CORE3: u32 = 4;
pub const TID_NPU_C1_GLOBAL: u32 = 5;
pub const TID_NPU_C1_CORE0: u32 = 6;
pub const TID_NPU_C1_CORE1: u32 = 7;
pub const TID_NPU_C1_CORE2: u32 = 8;
pub const TID_NPU_C1_CORE3: u32 = 9;
pub const TID_NPU_GLOBAL4: u32 = 10;
pub const TID_NPU_GLOBAL8: u32 = 11;

// Host lane thread IDs.
pub const TID_HOST_DMA_H2D: u32 = 100;
pub const TID_HOST_DMA_D2H: u32 = 101;
pub const TID_HOST_OPS: u32 = 102;
pub const TID_HOST_SCHED: u32 = 103;

// Telemetry counter track thread IDs.
pub const TID_TELEM_POWER: u32 = 200;
pub const TID_TELEM_CLOCK: u32 = 201;
pub const TID_TELEM_THERMAL: u32 = 202;
pub const TID_TELEM_EFFICIENCY: u32 = 203;

/// Execution phase category recorded on a span.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhaseKind {
    DmaH2d,
    NpuExec,
    DmaD2h,
    HostOp,
    Scheduler,
}

impl PhaseKind {
    pub fn category(self) -> &'static str {
        match self {
            Self::DmaH2d => "dma_h2d",
            Self::NpuExec => "npu_exec",
            Self::DmaD2h => "dma_d2h",
            Self::HostOp => "host_ops",
            Self::Scheduler => "scheduler",
        }
    }

    pub fn from_category(cat: &str) -> Option<Self> {
        match cat {
            "dma_h2d" => Some(Self::DmaH2d),
            "npu_exec" => Some(Self::NpuExec),
            "dma_d2h" => Some(Self::DmaD2h),
            "host_ops" => Some(Self::HostOp),
            "scheduler" => Some(Self::Scheduler),
            _ => None,
        }
    }
}

/// DMA transport mechanism tag attached to `dma_h2d` / `dma_d2h` spans.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DmaTransferKind {
    Polled,
    PldaSg,
    Pinned,
}

impl DmaTransferKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Polled => "polled",
            Self::PldaSg => "plda_sg",
            Self::Pinned => "pinned",
        }
    }
}

/// Map `(CoreMode, flat core_seq 0..10)` to a Perfetto NPU lane `tid`.
#[inline]
pub fn npu_lane_tid(mode: CoreMode, core_seq: usize) -> u32 {
    match mode {
        CoreMode::Global8 => TID_NPU_GLOBAL8,
        CoreMode::Global4 => {
            if core_seq < 5 {
                TID_NPU_C0_GLOBAL
            } else if core_seq < 10 {
                TID_NPU_C1_GLOBAL
            } else {
                TID_NPU_GLOBAL4
            }
        }
        CoreMode::Single | CoreMode::Multi => {
            if core_seq < 10 {
                core_seq as u32
            } else {
                TID_NPU_C0_CORE0
            }
        }
    }
}

/// Human-readable lane name for a given `(pid, tid)`.
pub fn lane_name(pid: u32, tid: u32) -> &'static str {
    match (pid, tid) {
        (PID_NPU, TID_NPU_C0_GLOBAL) => "cluster0_global",
        (PID_NPU, TID_NPU_C0_CORE0) => "cluster0_core0",
        (PID_NPU, TID_NPU_C0_CORE1) => "cluster0_core1",
        (PID_NPU, TID_NPU_C0_CORE2) => "cluster0_core2",
        (PID_NPU, TID_NPU_C0_CORE3) => "cluster0_core3",
        (PID_NPU, TID_NPU_C1_GLOBAL) => "cluster1_global",
        (PID_NPU, TID_NPU_C1_CORE0) => "cluster1_core0",
        (PID_NPU, TID_NPU_C1_CORE1) => "cluster1_core1",
        (PID_NPU, TID_NPU_C1_CORE2) => "cluster1_core2",
        (PID_NPU, TID_NPU_C1_CORE3) => "cluster1_core3",
        (PID_NPU, TID_NPU_GLOBAL4) => "global4",
        (PID_NPU, TID_NPU_GLOBAL8) => "global8",
        (PID_HOST, TID_HOST_DMA_H2D) => "dma_h2d",
        (PID_HOST, TID_HOST_DMA_D2H) => "dma_d2h",
        (PID_HOST, TID_HOST_OPS) => "host_ops",
        (PID_HOST, TID_HOST_SCHED) => "scheduler",
        (PID_TELEMETRY, TID_TELEM_POWER) => "power",
        (PID_TELEMETRY, TID_TELEM_CLOCK) => "clocks",
        (PID_TELEMETRY, TID_TELEM_THERMAL) => "thermal",
        (PID_TELEMETRY, TID_TELEM_EFFICIENCY) => "efficiency",
        _ => "unknown",
    }
}

/// Single Chrome Trace Event Format record (`ph = "M" | "X" | "C"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceEvent {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cat: Option<String>,
    pub ph: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ts: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dur: Option<f64>,
    pub pid: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tid: Option<u32>,
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub args: Map<String, Value>,
}

impl TraceEvent {
    pub fn process_name(pid: u32, name: &str) -> Self {
        let mut args = Map::new();
        args.insert("name".to_owned(), Value::String(name.to_owned()));
        Self {
            name: "process_name".to_owned(),
            cat: None,
            ph: "M".to_owned(),
            ts: None,
            dur: None,
            pid,
            tid: None,
            args,
        }
    }

    pub fn thread_name(pid: u32, tid: u32, name: &str) -> Self {
        let mut args = Map::new();
        args.insert("name".to_owned(), Value::String(name.to_owned()));
        Self {
            name: "thread_name".to_owned(),
            cat: None,
            ph: "M".to_owned(),
            ts: None,
            dur: None,
            pid,
            tid: Some(tid),
            args,
        }
    }

    pub fn complete(
        name: impl Into<String>,
        cat: &'static str,
        ts_us: f64,
        dur_us: f64,
        pid: u32,
        tid: u32,
        args: Map<String, Value>,
    ) -> Self {
        Self {
            name: name.into(),
            cat: Some(cat.to_owned()),
            ph: "X".to_owned(),
            ts: Some(ts_us),
            dur: Some(dur_us),
            pid,
            tid: Some(tid),
            args,
        }
    }

    pub fn counter(
        name: impl Into<String>,
        ts_us: f64,
        pid: u32,
        tid: u32,
        args: Map<String, Value>,
    ) -> Self {
        Self {
            name: name.into(),
            cat: Some("telemetry".to_owned()),
            ph: "C".to_owned(),
            ts: Some(ts_us),
            dur: None,
            pid,
            tid: Some(tid),
            args,
        }
    }
}

/// Static workload profile for a compiled subgraph or layer used by the roofline analyzer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SubgraphWorkload {
    pub name: String,
    /// Weight + descriptor + LUT bytes read from on-card DDR per execution.
    pub weight_bytes: u64,
    /// Input + output activation bytes transferred across DDR/DMA per execution.
    pub io_bytes: u64,
    /// Optional KV cache bytes touched per execution (for LLM/VLM/ASR decode).
    #[serde(default)]
    pub kv_bytes: u64,
    /// Estimated or exact multiply-accumulate operations (1 MAC = 2 OPs).
    pub macs: u64,
    /// Optional layer count inside the subgraph.
    #[serde(default)]
    pub layer_count: u32,
    /// Active core mode (`single`, `multi`, `global4`, `global8`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub core_mode: Option<String>,
}

impl SubgraphWorkload {
    /// Derive a baseline workload model from an `.mxq` container's `MxqSummary`.
    pub fn from_mxq_summary(name: impl Into<String>, summary: &aries_mxq::MxqSummary) -> Self {
        let weight_bytes = summary.static_blob_bytes;
        let in_bytes: u64 = summary
            .inputs
            .iter()
            .map(|t| u64::from(t.shape[0]) * u64::from(t.shape[1]) * u64::from(t.shape[2]))
            .sum();
        let out_bytes: u64 = summary
            .outputs
            .iter()
            .map(|t| u64::from(t.shape[0]) * u64::from(t.shape[1]) * u64::from(t.shape[2]))
            .sum();
        let io_bytes = in_bytes.saturating_add(out_bytes);
        let spatial_pos: u64 = summary
            .outputs
            .first()
            .map(|t| (u64::from(t.shape[0]) * u64::from(t.shape[1])).max(1))
            .unwrap_or(1);
        // Conservative lower-bound INT8 MAC estimate: each weight byte participates in at least
        // one MAC per spatial output position (exact for batch-1 GEMM/linear decoders).
        let macs = weight_bytes.saturating_mul(spatial_pos);
        Self {
            name: name.into(),
            weight_bytes,
            io_bytes,
            kv_bytes: summary.kv_cache_total_bytes,
            macs,
            layer_count: 1,
            core_mode: summary.supported_modes.last().map(ToString::to_string),
        }
    }

    pub fn total_ddr_bytes(&self) -> u64 {
        self.weight_bytes
            .saturating_add(self.io_bytes)
            .saturating_add(self.kv_bytes)
    }
}

/// Hardware roofline ceiling parameters for Mobilint ARIES (MLA100).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RooflineSpec {
    /// Peak INT8 throughput across all 8 MLA100 cores (TOPS).
    pub peak_tops_int8: f64,
    /// Peak on-card LPDDR bandwidth (GB/s).
    pub peak_ddr_bw_gbs: f64,
    /// Peak host-to-device PCIe DMA throughput (GB/s).
    pub peak_pcie_dma_gbs: f64,
    /// Total compute cores on the card (8 for MLA100: 2 clusters x 4 cores).
    pub total_cores: u32,
}

impl Default for RooflineSpec {
    fn default() -> Self {
        Self::mla100_default()
    }
}

impl RooflineSpec {
    /// Default roofline specification for a single Mobilint ARIES MLA100 PCIe card:
    /// - `peak_tops_int8 = 80.0`: published peak INT8 throughput across 8 cores
    ///   (`mobilint.com/aries/mla100` / `docs.mobilint.com` MLA100 product page).
    /// - `peak_ddr_bw_gbs = 66.7`: published on-card LPDDR4X bandwidth (Mobilint public exhibitor
    ///   listing).
    /// - `peak_pcie_dma_gbs = 15.75`: PCIe 4.0 x8 theoretical arithmetic (`8 * 16 GT/s * 128/130 / 8`).
    pub const fn mla100_default() -> Self {
        Self {
            peak_tops_int8: 80.0,
            peak_ddr_bw_gbs: 66.7,
            peak_pcie_dma_gbs: 15.75,
            total_cores: 8,
        }
    }

    /// Scale peak TOPS to the active core allocation mode.
    pub fn effective_peak_tops(&self, mode: Option<&str>) -> f64 {
        let active_cores = match mode.map(str::to_ascii_lowercase).as_deref() {
            Some("single") => 1.0,
            Some("global4") | Some("multi") => 4.0,
            Some("global8") | None => f64::from(self.total_cores.max(1)),
            _ => f64::from(self.total_cores.max(1)),
        };
        let frac = (active_cores / f64::from(self.total_cores.max(1))).clamp(0.125, 1.0);
        self.peak_tops_int8 * frac
    }

    /// Operational intensity ridge point (`OPs / byte`) separating DDR-bound from Compute-bound.
    pub fn ridge_point_ops_per_byte(&self, mode: Option<&str>) -> f64 {
        if self.peak_ddr_bw_gbs <= 0.0 {
            return 0.0;
        }
        (self.effective_peak_tops(mode) * 1000.0) / self.peak_ddr_bw_gbs
    }
}

/// Auxiliary metadata embedded in `ChromeTrace.otherData` for lossless offline analysis.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TraceMetadata {
    pub profiler: String,
    #[serde(default)]
    pub backend: String,
    #[serde(default)]
    pub roofline_spec: RooflineSpec,
    #[serde(default)]
    pub workloads: BTreeMap<String, SubgraphWorkload>,
    #[serde(default)]
    pub tokens_generated: u64,
    #[serde(default)]
    pub frames_completed: u64,
    #[serde(default)]
    pub wall_duration_us: f64,
}

/// Top-level Perfetto / Chrome Trace Event JSON container.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChromeTrace {
    #[serde(rename = "traceEvents")]
    pub trace_events: Vec<TraceEvent>,
    #[serde(rename = "displayTimeUnit")]
    pub display_time_unit: String,
    #[serde(rename = "otherData", default)]
    pub other_data: TraceMetadata,
}
