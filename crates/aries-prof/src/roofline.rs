// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Per-subgraph roofline correlation, bottleneck classifier, latency percentiles, and CLI table.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{ProfError, Result};
use crate::trace::{ChromeTrace, PhaseKind, RooflineSpec, SubgraphWorkload};

/// Dominant execution bottleneck classified from phase share and roofline intensity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BottleneckKind {
    #[serde(rename = "Compute-bound")]
    ComputeBound,
    #[serde(rename = "DDR-bound")]
    DdrBound,
    #[serde(rename = "DMA-bound")]
    DmaBound,
    #[serde(rename = "Host-bound")]
    HostBound,
    #[serde(rename = "Balanced")]
    Balanced,
}

impl BottleneckKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ComputeBound => "Compute-bound",
            Self::DdrBound => "DDR-bound",
            Self::DmaBound => "DMA-bound",
            Self::HostBound => "Host-bound",
            Self::Balanced => "Balanced",
        }
    }
}

impl std::fmt::Display for BottleneckKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Distribution summary in microseconds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct LatencyPercentiles {
    pub count: usize,
    pub min_us: f64,
    pub mean_us: f64,
    pub p50_us: f64,
    pub p95_us: f64,
    pub p99_us: f64,
    pub max_us: f64,
}

impl LatencyPercentiles {
    pub fn from_samples(samples: &[f64]) -> Self {
        if samples.is_empty() {
            return Self::default();
        }
        let mut sorted = samples.to_vec();
        sorted.sort_by(f64::total_cmp);
        let sum: f64 = sorted.iter().sum();
        Self {
            count: sorted.len(),
            min_us: sorted[0],
            mean_us: sum / (sorted.len() as f64),
            p50_us: percentile_sorted(&sorted, 50.0),
            p95_us: percentile_sorted(&sorted, 95.0),
            p99_us: percentile_sorted(&sorted, 99.0),
            max_us: *sorted.last().expect("non-empty"),
        }
    }
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let rank = (p.clamp(0.0, 100.0) / 100.0) * ((sorted.len() - 1) as f64);
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    let frac = rank - (lo as f64);
    sorted[lo] + (sorted[hi] - sorted[lo]) * frac
}

/// Per-host-operator breakdown entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HostOpBreakdown {
    pub op: String,
    pub calls: usize,
    pub total_us: f64,
    pub mean_us: f64,
    pub share_of_host_pct: f64,
}

/// Synchronized power, clock, thermal, and efficiency telemetry summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TelemetrySummary {
    pub samples: usize,
    pub avg_power_total_w: f64,
    pub avg_power_npu_w: f64,
    pub peak_power_total_w: f64,
    pub avg_clock_npu_mhz: f64,
    pub avg_clock_noc_mhz: f64,
    pub max_temp_npu_c: f64,
    pub total_energy_mj: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mj_per_token: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mw_per_fps: Option<f64>,
}

/// Roofline, phase share, bandwidth, TOPS, and latency summary for one subgraph/layer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SubgraphSummary {
    pub name: String,
    pub calls: usize,
    pub core_mode: Option<String>,
    pub total_us: f64,
    pub npu_us: f64,
    pub dma_h2d_us: f64,
    pub dma_d2h_us: f64,
    pub host_us: f64,
    pub npu_active_pct: f64,
    pub dma_overhead_pct: f64,
    pub host_bubble_pct: f64,
    pub weight_bytes: u64,
    pub io_bytes: u64,
    pub kv_bytes: u64,
    pub macs: u64,
    pub ops_per_byte: f64,
    pub achieved_ddr_gbs: f64,
    pub effective_tops: f64,
    pub ddr_utilization_pct: f64,
    pub compute_utilization_pct: f64,
    pub bottleneck: BottleneckKind,
    pub latency: LatencyPercentiles,
}

/// Aggregate profiler report combining roofline, phase shares, percentiles, Top-N, and telemetry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProfileSummary {
    pub backend: String,
    pub roofline_spec: RooflineSpec,
    pub total_wall_us: f64,
    pub total_attributed_us: f64,
    pub total_npu_us: f64,
    pub total_dma_h2d_us: f64,
    pub total_dma_d2h_us: f64,
    pub total_host_us: f64,
    pub npu_active_pct: f64,
    pub dma_overhead_pct: f64,
    pub host_bubble_pct: f64,
    pub achieved_ddr_gbs: f64,
    pub effective_tops: f64,
    pub overall_bottleneck: BottleneckKind,
    pub aggregate_latency: LatencyPercentiles,
    pub tokens_generated: u64,
    pub frames_completed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub telemetry: Option<TelemetrySummary>,
    pub host_op_breakdown: Vec<HostOpBreakdown>,
    pub top_slowest: Vec<SubgraphSummary>,
    pub subgraphs: Vec<SubgraphSummary>,
}

#[derive(Default)]
struct SubgraphAcc {
    calls: usize,
    core_mode: Option<String>,
    npu_us: f64,
    dma_h2d_us: f64,
    dma_d2h_us: f64,
    host_us: f64,
    observed_dma_bytes: u64,
    npu_samples: Vec<f64>,
    weight_bytes: Option<u64>,
    io_bytes: Option<u64>,
    macs: Option<u64>,
}

struct BottleneckInput<'a> {
    npu_us: f64,
    dma_us: f64,
    host_us: f64,
    ops_per_byte: f64,
    ddr_bytes: u64,
    macs: u64,
    spec: &'a RooflineSpec,
    mode: Option<&'a str>,
}

fn classify_bottleneck(input: &BottleneckInput<'_>) -> BottleneckKind {
    let total = input.npu_us + input.dma_us + input.host_us;
    if total <= 0.0 {
        return BottleneckKind::Balanced;
    }
    let host_pct = 100.0 * input.host_us / total;
    let dma_pct = 100.0 * input.dma_us / total;

    if host_pct >= 35.0 && input.host_us >= input.npu_us && input.host_us >= input.dma_us {
        return BottleneckKind::HostBound;
    }
    if dma_pct >= 35.0 && input.dma_us >= input.npu_us {
        return BottleneckKind::DmaBound;
    }
    if input.macs > 0 && input.ddr_bytes > 0 {
        let ridge = input.spec.ridge_point_ops_per_byte(input.mode);
        if input.ops_per_byte >= ridge {
            BottleneckKind::ComputeBound
        } else {
            BottleneckKind::DdrBound
        }
    } else if input.ddr_bytes > 0 {
        BottleneckKind::DdrBound
    } else if input.npu_us > 0.0 {
        BottleneckKind::ComputeBound
    } else {
        BottleneckKind::Balanced
    }
}

fn arg_str<'a>(args: &'a serde_json::Map<String, Value>, key: &str) -> Option<&'a str> {
    args.get(key).and_then(Value::as_str)
}

fn arg_u64(args: &serde_json::Map<String, Value>, key: &str) -> Option<u64> {
    args.get(key).and_then(Value::as_u64)
}

fn arg_f64(args: &serde_json::Map<String, Value>, key: &str) -> Option<f64> {
    args.get(key).and_then(Value::as_f64)
}

impl ProfileSummary {
    /// Load a Perfetto / Chrome Trace JSON file from disk and build a `ProfileSummary`.
    pub fn from_trace_file<P: AsRef<Path>>(path: P, top_n: usize) -> Result<Self> {
        let raw = std::fs::read(path)?;
        let trace: ChromeTrace = serde_json::from_slice(&raw)?;
        if trace.trace_events.is_empty() && trace.other_data.profiler.is_empty() {
            return Err(ProfError::InvalidTrace(
                "traceEvents array is empty and profiler metadata is missing".into(),
            ));
        }
        Ok(Self::from_chrome_trace(&trace, top_n))
    }

    /// Analyze a parsed `ChromeTrace` and produce roofline, bottleneck, latency, and energy stats.
    pub fn from_chrome_trace(trace: &ChromeTrace, top_n: usize) -> Self {
        let spec = trace.other_data.roofline_spec;
        let workloads = &trace.other_data.workloads;

        let mut sg_map: BTreeMap<String, SubgraphAcc> = BTreeMap::new();
        let mut host_ops: BTreeMap<String, (usize, f64)> = BTreeMap::new();
        let mut all_npu_samples: Vec<f64> = Vec::new();

        // Telemetry counter accumulators keyed by timestamp.
        let mut power_pts: Vec<(f64, f64, f64)> = Vec::new(); // (ts_us, total_w, npu_w)
        let mut clock_pts: Vec<(f64, f64)> = Vec::new(); // (npu_mhz, noc_mhz)
        let mut temp_pts: Vec<f64> = Vec::new();

        let mut min_ts = f64::INFINITY;
        let mut max_end = 0.0f64;

        for ev in &trace.trace_events {
            match ev.ph.as_str() {
                "X" => {
                    let ts = ev.ts.unwrap_or(0.0);
                    let dur = ev.dur.unwrap_or(0.0).max(0.0);
                    min_ts = min_ts.min(ts);
                    max_end = max_end.max(ts + dur);

                    let phase = ev
                        .cat
                        .as_deref()
                        .and_then(PhaseKind::from_category)
                        .unwrap_or(PhaseKind::HostOp);
                    let sg_name = arg_str(&ev.args, "subgraph")
                        .unwrap_or(ev.name.as_str())
                        .to_owned();
                    let acc = sg_map.entry(sg_name).or_default();

                    match phase {
                        PhaseKind::NpuExec => {
                            acc.calls += 1;
                            acc.npu_us += dur;
                            acc.npu_samples.push(dur);
                            all_npu_samples.push(dur);
                            if acc.core_mode.is_none()
                                && let Some(m) = arg_str(&ev.args, "mode")
                            {
                                acc.core_mode = Some(m.to_owned());
                            }
                            if acc.weight_bytes.is_none() {
                                acc.weight_bytes = arg_u64(&ev.args, "weight_bytes");
                            }
                            if acc.io_bytes.is_none() {
                                acc.io_bytes = arg_u64(&ev.args, "io_bytes");
                            }
                            if acc.macs.is_none() {
                                acc.macs = arg_u64(&ev.args, "macs");
                            }
                        }
                        PhaseKind::DmaH2d => {
                            acc.dma_h2d_us += dur;
                            if let Some(b) = arg_u64(&ev.args, "bytes") {
                                acc.observed_dma_bytes = acc.observed_dma_bytes.saturating_add(b);
                            }
                        }
                        PhaseKind::DmaD2h => {
                            acc.dma_d2h_us += dur;
                            if let Some(b) = arg_u64(&ev.args, "bytes") {
                                acc.observed_dma_bytes = acc.observed_dma_bytes.saturating_add(b);
                            }
                        }
                        PhaseKind::HostOp | PhaseKind::Scheduler => {
                            acc.host_us += dur;
                            let entry = host_ops.entry(ev.name.clone()).or_insert((0, 0.0));
                            entry.0 += 1;
                            entry.1 += dur;
                        }
                    }
                }
                "C" => {
                    let ts = ev.ts.unwrap_or(0.0);
                    min_ts = min_ts.min(ts);
                    max_end = max_end.max(ts);
                    if let Some(ptot) = arg_f64(&ev.args, "power_total_w") {
                        let pnpu = arg_f64(&ev.args, "power_npu_w").unwrap_or(0.0);
                        power_pts.push((ts, ptot, pnpu));
                    }
                    if let Some(c_npu) = arg_f64(&ev.args, "clock_npu_mhz") {
                        let c_noc = arg_f64(&ev.args, "clock_noc_mhz").unwrap_or(0.0);
                        clock_pts.push((c_npu, c_noc));
                    }
                    if let Some(temp) = arg_f64(&ev.args, "temp_npu_c") {
                        temp_pts.push(temp);
                    }
                }
                _ => {}
            }
        }

        let total_wall_us = if trace.other_data.wall_duration_us > 0.0 {
            trace.other_data.wall_duration_us
        } else if min_ts.is_finite() && max_end >= min_ts {
            max_end - min_ts
        } else {
            0.0
        };

        let mut total_npu_us = 0.0;
        let mut total_dma_h2d_us = 0.0;
        let mut total_dma_d2h_us = 0.0;
        let mut total_host_us = 0.0;
        let mut total_ddr_bytes_all = 0u64;
        let mut total_macs_all = 0u64;
        let mut dominant_mode: Option<String> = None;

        let mut subgraphs = Vec::with_capacity(sg_map.len());
        for (name, acc) in sg_map {
            let wl: Option<&SubgraphWorkload> = workloads.get(&name);
            let calls = acc.calls.max(1);
            let core_mode = acc
                .core_mode
                .or_else(|| wl.and_then(|w| w.core_mode.clone()));
            if dominant_mode.is_none() {
                dominant_mode.clone_from(&core_mode);
            }

            let weight_bytes = wl
                .map(|w| w.weight_bytes)
                .or(acc.weight_bytes)
                .unwrap_or(0);
            let io_bytes = wl
                .map(|w| w.io_bytes)
                .or(acc.io_bytes)
                .unwrap_or_else(|| acc.observed_dma_bytes / (calls as u64));
            let kv_bytes = wl.map(|w| w.kv_bytes).unwrap_or(0);
            let macs = wl.map(|w| w.macs).or(acc.macs).unwrap_or(0);

            let per_call_ddr_bytes = weight_bytes
                .saturating_add(io_bytes)
                .saturating_add(kv_bytes);
            let total_sg_ddr_bytes = per_call_ddr_bytes.saturating_mul(acc.calls as u64);
            let total_sg_macs = macs.saturating_mul(acc.calls as u64);

            let dma_us = acc.dma_h2d_us + acc.dma_d2h_us;
            let total_us = acc.npu_us + dma_us + acc.host_us;
            let denom = if total_us > 0.0 { total_us } else { 1.0 };
            let npu_active_pct = 100.0 * acc.npu_us / denom;
            let dma_overhead_pct = 100.0 * dma_us / denom;
            let host_bubble_pct = 100.0 * acc.host_us / denom;

            let npu_s = acc.npu_us / 1_000_000.0;
            let achieved_ddr_gbs = if npu_s > 0.0 && total_sg_ddr_bytes > 0 {
                (total_sg_ddr_bytes as f64) / (npu_s * 1e9)
            } else {
                0.0
            };
            let effective_tops = if npu_s > 0.0 && total_sg_macs > 0 {
                (2.0 * (total_sg_macs as f64)) / (npu_s * 1e12)
            } else {
                0.0
            };
            let ops_per_byte = if per_call_ddr_bytes > 0 {
                (2.0 * (macs as f64)) / (per_call_ddr_bytes as f64)
            } else {
                0.0
            };
            let eff_peak_tops = spec.effective_peak_tops(core_mode.as_deref());
            let ddr_utilization_pct = if spec.peak_ddr_bw_gbs > 0.0 {
                100.0 * achieved_ddr_gbs / spec.peak_ddr_bw_gbs
            } else {
                0.0
            };
            let compute_utilization_pct = if eff_peak_tops > 0.0 {
                100.0 * effective_tops / eff_peak_tops
            } else {
                0.0
            };

            let bottleneck = classify_bottleneck(&BottleneckInput {
                npu_us: acc.npu_us,
                dma_us,
                host_us: acc.host_us,
                ops_per_byte,
                ddr_bytes: per_call_ddr_bytes,
                macs,
                spec: &spec,
                mode: core_mode.as_deref(),
            });

            total_npu_us += acc.npu_us;
            total_dma_h2d_us += acc.dma_h2d_us;
            total_dma_d2h_us += acc.dma_d2h_us;
            total_host_us += acc.host_us;
            total_ddr_bytes_all = total_ddr_bytes_all.saturating_add(total_sg_ddr_bytes);
            total_macs_all = total_macs_all.saturating_add(total_sg_macs);

            subgraphs.push(SubgraphSummary {
                name,
                calls: acc.calls,
                core_mode,
                total_us,
                npu_us: acc.npu_us,
                dma_h2d_us: acc.dma_h2d_us,
                dma_d2h_us: acc.dma_d2h_us,
                host_us: acc.host_us,
                npu_active_pct,
                dma_overhead_pct,
                host_bubble_pct,
                weight_bytes,
                io_bytes,
                kv_bytes,
                macs,
                ops_per_byte,
                achieved_ddr_gbs,
                effective_tops,
                ddr_utilization_pct,
                compute_utilization_pct,
                bottleneck,
                latency: LatencyPercentiles::from_samples(&acc.npu_samples),
            });
        }

        // Sort subgraphs by descending total time so top_slowest picks the heaviest hotspots.
        subgraphs.sort_by(|a, b| b.total_us.total_cmp(&a.total_us).then_with(|| a.name.cmp(&b.name)));
        let top_limit = top_n.max(1);
        let top_slowest: Vec<SubgraphSummary> =
            subgraphs.iter().take(top_limit).cloned().collect();

        let total_dma_us = total_dma_h2d_us + total_dma_d2h_us;
        let total_attributed_us = total_npu_us + total_dma_us + total_host_us;
        let agg_denom = if total_attributed_us > 0.0 {
            total_attributed_us
        } else {
            1.0
        };
        let npu_active_pct = 100.0 * total_npu_us / agg_denom;
        let dma_overhead_pct = 100.0 * total_dma_us / agg_denom;
        let host_bubble_pct = 100.0 * total_host_us / agg_denom;

        let total_npu_s = total_npu_us / 1_000_000.0;
        let achieved_ddr_gbs = if total_npu_s > 0.0 && total_ddr_bytes_all > 0 {
            (total_ddr_bytes_all as f64) / (total_npu_s * 1e9)
        } else {
            0.0
        };
        let effective_tops = if total_npu_s > 0.0 && total_macs_all > 0 {
            (2.0 * (total_macs_all as f64)) / (total_npu_s * 1e12)
        } else {
            0.0
        };
        let agg_oi = if total_ddr_bytes_all > 0 {
            (2.0 * (total_macs_all as f64)) / (total_ddr_bytes_all as f64)
        } else {
            0.0
        };
        let overall_bottleneck = classify_bottleneck(&BottleneckInput {
            npu_us: total_npu_us,
            dma_us: total_dma_us,
            host_us: total_host_us,
            ops_per_byte: agg_oi,
            ddr_bytes: total_ddr_bytes_all,
            macs: total_macs_all,
            spec: &spec,
            mode: dominant_mode.as_deref(),
        });

        let mut host_op_breakdown: Vec<HostOpBreakdown> = host_ops
            .into_iter()
            .map(|(op, (calls, total_us))| HostOpBreakdown {
                op,
                calls,
                total_us,
                mean_us: if calls > 0 {
                    total_us / (calls as f64)
                } else {
                    0.0
                },
                share_of_host_pct: if total_host_us > 0.0 {
                    100.0 * total_us / total_host_us
                } else {
                    0.0
                },
            })
            .collect();
        host_op_breakdown.sort_by(|a, b| b.total_us.total_cmp(&a.total_us));

        let telemetry = build_telemetry_summary(
            &mut power_pts,
            &clock_pts,
            &temp_pts,
            total_wall_us,
            trace.other_data.tokens_generated,
            trace.other_data.frames_completed,
        );

        Self {
            backend: trace.other_data.backend.clone(),
            roofline_spec: spec,
            total_wall_us,
            total_attributed_us,
            total_npu_us,
            total_dma_h2d_us,
            total_dma_d2h_us,
            total_host_us,
            npu_active_pct,
            dma_overhead_pct,
            host_bubble_pct,
            achieved_ddr_gbs,
            effective_tops,
            overall_bottleneck,
            aggregate_latency: LatencyPercentiles::from_samples(&all_npu_samples),
            tokens_generated: trace.other_data.tokens_generated,
            frames_completed: trace.other_data.frames_completed,
            telemetry,
            host_op_breakdown,
            top_slowest,
            subgraphs,
        }
    }

    /// Write machine-readable JSON summary to `path`.
    pub fn write_json<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        let p = path.as_ref();
        if let Some(parent) = p.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let bytes = serde_json::to_vec_pretty(self)?;
        std::fs::write(p, bytes)?;
        Ok(())
    }

    /// Render a human-readable ASCII summary table with roofline, bottleneck, and Top-N hotspots.
    pub fn render_table(&self, top_n: usize) -> String {
        let mut out = String::with_capacity(2048);
        let _ = writeln!(out, "=== ARIES Open Profiler v1 Summary ===");
        let _ = writeln!(
            out,
            "Backend: {} | Wall: {:.2} ms | Attributed: {:.2} ms | Bottleneck: {}",
            if self.backend.is_empty() {
                "unknown"
            } else {
                &self.backend
            },
            self.total_wall_us / 1000.0,
            self.total_attributed_us / 1000.0,
            self.overall_bottleneck,
        );
        let _ = writeln!(
            out,
            "Phases:  NPU active {:.1}% ({:.2} ms) | DMA overhead {:.1}% (H2D {:.2} ms, D2H {:.2} ms) | Host bubble {:.1}% ({:.2} ms)",
            self.npu_active_pct,
            self.total_npu_us / 1000.0,
            self.dma_overhead_pct,
            self.total_dma_h2d_us / 1000.0,
            self.total_dma_d2h_us / 1000.0,
            self.host_bubble_pct,
            self.total_host_us / 1000.0,
        );
        let _ = writeln!(
            out,
            "Roofline: achieved DDR BW {:.2} GB/s | effective {:.3} TOPS | NPU latency p50={:.1} us p95={:.1} us p99={:.1} us (n={})",
            self.achieved_ddr_gbs,
            self.effective_tops,
            self.aggregate_latency.p50_us,
            self.aggregate_latency.p95_us,
            self.aggregate_latency.p99_us,
            self.aggregate_latency.count,
        );
        if let Some(ref tel) = self.telemetry {
            let mut eff = String::new();
            if let Some(mj) = tel.mj_per_token {
                let _ = write!(eff, " | {:.2} mJ/tok", mj);
            }
            if let Some(mw) = tel.mw_per_fps {
                let _ = write!(eff, " | {:.2} mW/FPS", mw);
            }
            let _ = writeln!(
                out,
                "Power/Thermal ({} samples): total {:.2} W (peak {:.2} W, NPU {:.2} W) | NPU {:.0} MHz / NoC {:.0} MHz | max {:.1} C | energy {:.2} mJ{}",
                tel.samples,
                tel.avg_power_total_w,
                tel.peak_power_total_w,
                tel.avg_power_npu_w,
                tel.avg_clock_npu_mhz,
                tel.avg_clock_noc_mhz,
                tel.max_temp_npu_c,
                tel.total_energy_mj,
                eff,
            );
        }

        let limit = top_n.max(1);
        let shown = self.subgraphs.iter().take(limit).collect::<Vec<_>>();
        if !shown.is_empty() {
            let _ = writeln!(out, "\nTop-{} Slowest Subgraphs / Layers:", shown.len());
            let _ = writeln!(
                out,
                "{:<24} {:>5} {:>9} {:>6} {:>6} {:>6} {:>9} {:>8} {:>9} {:>9} {:<13}",
                "Subgraph",
                "Calls",
                "Total(ms)",
                "NPU%",
                "DMA%",
                "Host%",
                "p50(us)",
                "p99(us)",
                "DDR(GB/s)",
                "TOPS",
                "Bottleneck"
            );
            let _ = writeln!(out, "{}", "-".repeat(116));
            for sg in shown {
                let label = if sg.name.len() > 24 {
                    format!("{}...", &sg.name[..21])
                } else {
                    sg.name.clone()
                };
                let _ = writeln!(
                    out,
                    "{:<24} {:>5} {:>9.3} {:>5.1}% {:>5.1}% {:>5.1}% {:>9.1} {:>8.1} {:>9.2} {:>9.3} {:<13}",
                    label,
                    sg.calls,
                    sg.total_us / 1000.0,
                    sg.npu_active_pct,
                    sg.dma_overhead_pct,
                    sg.host_bubble_pct,
                    sg.latency.p50_us,
                    sg.latency.p99_us,
                    sg.achieved_ddr_gbs,
                    sg.effective_tops,
                    sg.bottleneck.as_str(),
                );
            }
        }

        if !self.host_op_breakdown.is_empty() {
            let _ = writeln!(out, "\nHost CPU Operator Breakdown:");
            for h in self.host_op_breakdown.iter().take(8) {
                let _ = writeln!(
                    out,
                    "  {:<22} {:>5} calls | {:>8.2} ms total ({:>7.1} us/call, {:>5.1}% of host)",
                    h.op,
                    h.calls,
                    h.total_us / 1000.0,
                    h.mean_us,
                    h.share_of_host_pct,
                );
            }
        }

        out
    }
}

fn build_telemetry_summary(
    power_pts: &mut [(f64, f64, f64)],
    clock_pts: &[(f64, f64)],
    temp_pts: &[f64],
    total_wall_us: f64,
    tokens_generated: u64,
    frames_completed: u64,
) -> Option<TelemetrySummary> {
    if power_pts.is_empty() && clock_pts.is_empty() && temp_pts.is_empty() {
        return None;
    }
    power_pts.sort_by(|a, b| a.0.total_cmp(&b.0));

    let samples = power_pts.len().max(clock_pts.len()).max(temp_pts.len());
    let avg_power_total_w = if power_pts.is_empty() {
        0.0
    } else {
        power_pts.iter().map(|p| p.1).sum::<f64>() / (power_pts.len() as f64)
    };
    let avg_power_npu_w = if power_pts.is_empty() {
        0.0
    } else {
        power_pts.iter().map(|p| p.2).sum::<f64>() / (power_pts.len() as f64)
    };
    let peak_power_total_w = power_pts
        .iter()
        .map(|p| p.1)
        .fold(0.0f64, f64::max);

    let avg_clock_npu_mhz = if clock_pts.is_empty() {
        0.0
    } else {
        clock_pts.iter().map(|c| c.0).sum::<f64>() / (clock_pts.len() as f64)
    };
    let avg_clock_noc_mhz = if clock_pts.is_empty() {
        0.0
    } else {
        clock_pts.iter().map(|c| c.1).sum::<f64>() / (clock_pts.len() as f64)
    };
    let max_temp_npu_c = temp_pts.iter().copied().fold(0.0f64, f64::max);

    // Integrate trapezoidal energy (W * ms = mJ); fall back to avg_power * wall_ms for 1-sample runs.
    let mut total_energy_mj = 0.0f64;
    if power_pts.len() >= 2 {
        for win in power_pts.windows(2) {
            let dt_ms = ((win[1].0 - win[0].0).max(0.0)) / 1000.0;
            let avg_w = 0.5 * (win[0].1 + win[1].1);
            total_energy_mj += avg_w * dt_ms;
        }
    }
    if total_energy_mj == 0.0 && avg_power_total_w > 0.0 && total_wall_us > 0.0 {
        total_energy_mj = avg_power_total_w * (total_wall_us / 1000.0);
    }

    let mj_per_token = if tokens_generated > 0 && total_energy_mj > 0.0 {
        Some(total_energy_mj / (tokens_generated as f64))
    } else {
        None
    };

    let wall_s = total_wall_us / 1_000_000.0;
    let mw_per_fps = if frames_completed > 0 && wall_s > 0.0 && avg_power_total_w > 0.0 {
        let fps = (frames_completed as f64) / wall_s;
        if fps > 0.0 {
            Some((avg_power_total_w * 1000.0) / fps)
        } else {
            None
        }
    } else {
        None
    };

    Some(TelemetrySummary {
        samples,
        avg_power_total_w,
        avg_power_npu_w,
        peak_power_total_w,
        avg_clock_npu_mhz,
        avg_clock_noc_mhz,
        max_temp_npu_c,
        total_energy_mj,
        mj_per_token,
        mw_per_fps,
    })
}
