// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Zero-cost-when-disabled `Profiler` and RAII `TraceGuard`.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use aries_ioctl::AriesDevice;
use aries_mxq::{CoreMode, MxqSummary};
use serde_json::{Map, Value};

use crate::error::Result;
use crate::roofline::ProfileSummary;
use crate::telemetry::{TelemetryPoller, TelemetrySample};
use crate::trace::{
    ChromeTrace, DmaTransferKind, PID_HOST, PID_NPU, PID_TELEMETRY, PhaseKind, RooflineSpec,
    SubgraphWorkload, TID_HOST_DMA_D2H, TID_HOST_DMA_H2D, TID_HOST_OPS, TID_HOST_SCHED,
    TID_TELEM_CLOCK, TID_TELEM_EFFICIENCY, TID_TELEM_POWER, TID_TELEM_THERMAL, TraceEvent,
    TraceMetadata, lane_name, npu_lane_tid,
};

/// Configuration for `Profiler`.
#[derive(Debug, Clone)]
pub struct ProfilerConfig {
    /// Background telemetry polling interval in milliseconds (default 500 ms / 2 Hz matching
    /// MLA100 board telemetry cadence; `0` disables polling).
    pub telemetry_interval_ms: u64,
    /// Initial pre-allocated event capacity to avoid reallocation during capture.
    pub initial_capacity: usize,
    /// Hardware roofline ceiling specification used in reports.
    pub roofline_spec: RooflineSpec,
}

impl Default for ProfilerConfig {
    fn default() -> Self {
        Self {
            telemetry_interval_ms: 500,
            initial_capacity: 4096,
            roofline_spec: RooflineSpec::mla100_default(),
        }
    }
}

/// Compact internal span record stored with minimal allocation during capture.
#[derive(Debug, Clone)]
pub struct SpanRecord {
    pub name: Cow<'static, str>,
    pub subgraph: String,
    pub phase: PhaseKind,
    pub pid: u32,
    pub tid: u32,
    pub ts_us: f64,
    pub dur_us: f64,
    pub bytes: Option<u64>,
    pub elements: Option<u64>,
    pub transfer_kind: Option<DmaTransferKind>,
    pub core_mode: Option<CoreMode>,
    pub core_seq: Option<usize>,
    pub variant: Option<String>,
}

/// Thread-safe profiler collecting NPU, DMA, host CPU, and synchronized telemetry tracks.
///
/// When `enabled` is `false` (or callers hold `Option<&Profiler>::None`), every instrumentation
/// helper returns immediately with zero heap allocations and zero syscalls.
pub struct Profiler {
    enabled: AtomicBool,
    epoch: Instant,
    config: ProfilerConfig,
    backend: Mutex<String>,
    spans: Mutex<Vec<SpanRecord>>,
    telemetry: Mutex<Vec<TelemetrySample>>,
    workloads: Mutex<BTreeMap<String, SubgraphWorkload>>,
    tokens_completed: AtomicU64,
    frames_completed: AtomicU64,
    poller: Mutex<Option<TelemetryPoller>>,
}

impl Profiler {
    pub fn new(config: ProfilerConfig) -> Arc<Self> {
        let cap = config.initial_capacity;
        Arc::new(Self {
            enabled: AtomicBool::new(true),
            epoch: Instant::now(),
            config,
            backend: Mutex::new("aries".to_owned()),
            spans: Mutex::new(Vec::with_capacity(cap)),
            telemetry: Mutex::new(Vec::with_capacity(256)),
            workloads: Mutex::new(BTreeMap::new()),
            tokens_completed: AtomicU64::new(0),
            frames_completed: AtomicU64::new(0),
            poller: Mutex::new(None),
        })
    }

    pub fn with_defaults() -> Arc<Self> {
        Self::new(ProfilerConfig::default())
    }

    pub fn disabled() -> Arc<Self> {
        let p = Self::new(ProfilerConfig {
            initial_capacity: 0,
            ..ProfilerConfig::default()
        });
        p.enabled.store(false, Ordering::Release);
        p
    }

    #[inline(always)]
    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed)
    }

    pub fn set_enabled(&self, enabled: bool) {
        self.enabled.store(enabled, Ordering::Release);
    }

    pub fn set_backend(&self, backend: impl Into<String>) {
        if let Ok(mut b) = self.backend.lock() {
            *b = backend.into();
        }
    }

    pub fn config(&self) -> &ProfilerConfig {
        &self.config
    }

    #[inline]
    pub fn now_us(&self) -> f64 {
        self.epoch.elapsed().as_secs_f64() * 1_000_000.0
    }

    pub fn record_tokens(&self, count: u64) {
        if self.is_enabled() {
            self.tokens_completed.fetch_add(count, Ordering::Relaxed);
        }
    }

    pub fn record_frames(&self, count: u64) {
        if self.is_enabled() {
            self.frames_completed.fetch_add(count, Ordering::Relaxed);
        }
    }

    pub fn tokens_completed(&self) -> u64 {
        self.tokens_completed.load(Ordering::Relaxed)
    }

    pub fn frames_completed(&self) -> u64 {
        self.frames_completed.load(Ordering::Relaxed)
    }

    /// Register static weight/IO/MAC workload metadata for a subgraph or layer.
    pub fn register_workload(&self, workload: SubgraphWorkload) {
        if let Ok(mut w) = self.workloads.lock() {
            w.insert(workload.name.clone(), workload);
        }
    }

    /// Derive and register baseline roofline workload metadata from an `.mxq` `MxqSummary`.
    pub fn register_mxq_workload(&self, name: impl Into<String>, summary: &MxqSummary) {
        self.register_workload(SubgraphWorkload::from_mxq_summary(name, summary));
    }

    /// Start non-blocking background telemetry polling against `device`.
    /// Stops any existing poller first; when `telemetry_interval_ms == 0`, polling is skipped.
    pub fn start_telemetry(self: &Arc<Self>, device: Arc<dyn AriesDevice>) {
        self.set_backend(device.backend_name());
        self.stop_telemetry();
        if self.config.telemetry_interval_ms == 0 {
            return;
        }
        let interval = Duration::from_millis(self.config.telemetry_interval_ms);
        let poller = TelemetryPoller::spawn(device, Arc::downgrade(self), interval);
        let prev = self
            .poller
            .lock()
            .ok()
            .and_then(|mut slot| slot.replace(poller));
        if let Some(mut old) = prev {
            old.stop();
        }
    }

    /// Stop background telemetry polling if active (idempotent).
    pub fn stop_telemetry(&self) {
        let taken = self.poller.lock().ok().and_then(|mut slot| slot.take());
        if let Some(mut poller) = taken {
            poller.stop();
        }
    }

    /// Clear all recorded spans, telemetry samples, and counters.
    pub fn reset(&self) {
        if let Ok(mut s) = self.spans.lock() {
            s.clear();
        }
        if let Ok(mut t) = self.telemetry.lock() {
            t.clear();
        }
        self.tokens_completed.store(0, Ordering::Relaxed);
        self.frames_completed.store(0, Ordering::Relaxed);
    }

    pub fn span_count(&self) -> usize {
        self.spans.lock().map(|s| s.len()).unwrap_or(0)
    }

    pub fn telemetry_sample_count(&self) -> usize {
        self.telemetry.lock().map(|t| t.len()).unwrap_or(0)
    }

    pub fn push_span(&self, rec: SpanRecord) {
        if let Ok(mut s) = self.spans.lock() {
            s.push(rec);
        }
    }

    pub fn push_telemetry_sample(&self, sample: TelemetrySample) {
        if let Ok(mut t) = self.telemetry.lock() {
            t.push(sample);
        }
    }

    /// Record an explicit completed NPU execution span (useful for async dispatchers or tests).
    #[allow(clippy::too_many_arguments)]
    pub fn record_npu_span(
        &self,
        subgraph: impl Into<String>,
        mode: CoreMode,
        core_seq: usize,
        variant: Option<String>,
        ts_us: f64,
        dur_us: f64,
    ) {
        if !self.is_enabled() {
            return;
        }
        let sg = subgraph.into();
        let tid = npu_lane_tid(mode, core_seq);
        self.push_span(SpanRecord {
            name: Cow::Owned(sg.clone()),
            subgraph: sg,
            phase: PhaseKind::NpuExec,
            pid: PID_NPU,
            tid,
            ts_us,
            dur_us,
            bytes: None,
            elements: None,
            transfer_kind: None,
            core_mode: Some(mode),
            core_seq: Some(core_seq),
            variant,
        });
    }

    /// Build a Perfetto / Chrome Trace Event Format (`ChromeTrace`) snapshot.
    pub fn export_chrome_trace(&self) -> ChromeTrace {
        let spans = self.spans.lock().map(|s| s.clone()).unwrap_or_default();
        let telem = self.telemetry.lock().map(|t| t.clone()).unwrap_or_default();
        let workloads = self.workloads.lock().map(|w| w.clone()).unwrap_or_default();
        let backend = self.backend.lock().map(|b| b.clone()).unwrap_or_default();

        // Collect active (pid, tid) lanes for deterministic Perfetto metadata events.
        let mut active_lanes: BTreeSet<(u32, u32)> = BTreeSet::new();
        for s in &spans {
            active_lanes.insert((s.pid, s.tid));
        }
        if !telem.is_empty() {
            active_lanes.insert((PID_TELEMETRY, TID_TELEM_POWER));
            active_lanes.insert((PID_TELEMETRY, TID_TELEM_CLOCK));
            active_lanes.insert((PID_TELEMETRY, TID_TELEM_THERMAL));
            if telem
                .iter()
                .any(|t| t.mj_per_token.is_some() || t.mw_per_fps.is_some())
            {
                active_lanes.insert((PID_TELEMETRY, TID_TELEM_EFFICIENCY));
            }
        }

        let mut events = Vec::with_capacity(active_lanes.len() + spans.len() + telem.len() * 4 + 4);

        // Emit M process_name metadata events.
        events.push(TraceEvent::process_name(PID_NPU, "NPU"));
        events.push(TraceEvent::process_name(PID_HOST, "Host"));
        if !telem.is_empty() {
            events.push(TraceEvent::process_name(PID_TELEMETRY, "Telemetry"));
        }

        // Emit M thread_name metadata events.
        for &(pid, tid) in &active_lanes {
            events.push(TraceEvent::thread_name(pid, tid, lane_name(pid, tid)));
        }

        // Emit X duration events sorted by timestamp.
        let mut sorted_spans = spans;
        sorted_spans.sort_by(|a, b| a.ts_us.total_cmp(&b.ts_us));

        let mut min_ts = f64::INFINITY;
        let mut max_end = 0.0f64;

        for s in &sorted_spans {
            min_ts = min_ts.min(s.ts_us);
            max_end = max_end.max(s.ts_us + s.dur_us);

            let mut args = Map::new();
            args.insert("subgraph".to_owned(), Value::String(s.subgraph.clone()));
            if let Some(b) = s.bytes {
                args.insert("bytes".to_owned(), Value::from(b));
            }
            if let Some(el) = s.elements {
                args.insert("elements".to_owned(), Value::from(el));
            }
            if let Some(tk) = s.transfer_kind {
                args.insert(
                    "transfer_mode".to_owned(),
                    Value::String(tk.as_str().to_owned()),
                );
            }
            if let Some(mode) = s.core_mode {
                args.insert("mode".to_owned(), Value::String(mode.to_string()));
            }
            if let Some(cs) = s.core_seq {
                args.insert("core_seq".to_owned(), Value::from(cs as u64));
            }
            if let Some(ref var) = s.variant {
                args.insert("variant".to_owned(), Value::String(var.clone()));
            }
            if s.phase == PhaseKind::NpuExec
                && let Some(wl) = workloads.get(&s.subgraph)
            {
                args.insert("weight_bytes".to_owned(), Value::from(wl.weight_bytes));
                args.insert("io_bytes".to_owned(), Value::from(wl.io_bytes));
                args.insert("macs".to_owned(), Value::from(wl.macs));
            }
            events.push(TraceEvent::complete(
                s.name.as_ref(),
                s.phase.category(),
                s.ts_us,
                s.dur_us,
                s.pid,
                s.tid,
                args,
            ));
        }

        // Emit C counter events synced to the exact same monotonic clock.
        for t in &telem {
            min_ts = min_ts.min(t.ts_us);
            max_end = max_end.max(t.ts_us);

            let mut p_args = Map::new();
            p_args.insert("power_total_w".to_owned(), Value::from(t.power_total_w));
            p_args.insert("power_npu_w".to_owned(), Value::from(t.power_npu_w));
            events.push(TraceEvent::counter(
                "power_w",
                t.ts_us,
                PID_TELEMETRY,
                TID_TELEM_POWER,
                p_args,
            ));

            let mut c_args = Map::new();
            c_args.insert("clock_npu_mhz".to_owned(), Value::from(t.clock_npu_mhz));
            c_args.insert("clock_noc_mhz".to_owned(), Value::from(t.clock_noc_mhz));
            events.push(TraceEvent::counter(
                "clocks_mhz",
                t.ts_us,
                PID_TELEMETRY,
                TID_TELEM_CLOCK,
                c_args,
            ));

            let mut th_args = Map::new();
            th_args.insert("temp_npu_c".to_owned(), Value::from(t.temp_npu_c));
            th_args.insert("temp_misc_c".to_owned(), Value::from(t.temp_misc_c));
            events.push(TraceEvent::counter(
                "thermal_c",
                t.ts_us,
                PID_TELEMETRY,
                TID_TELEM_THERMAL,
                th_args,
            ));

            if t.mj_per_token.is_some() || t.mw_per_fps.is_some() {
                let mut ef_args = Map::new();
                if let Some(mj) = t.mj_per_token {
                    ef_args.insert("mj_per_token".to_owned(), Value::from(mj));
                }
                if let Some(mw) = t.mw_per_fps {
                    ef_args.insert("mw_per_fps".to_owned(), Value::from(mw));
                }
                events.push(TraceEvent::counter(
                    "efficiency",
                    t.ts_us,
                    PID_TELEMETRY,
                    TID_TELEM_EFFICIENCY,
                    ef_args,
                ));
            }
        }

        let wall_duration_us = if min_ts.is_finite() && max_end >= min_ts {
            max_end - min_ts
        } else {
            self.now_us()
        };

        ChromeTrace {
            trace_events: events,
            display_time_unit: "ms".to_owned(),
            other_data: TraceMetadata {
                profiler: "aries-prof-v1".to_owned(),
                backend,
                roofline_spec: self.config.roofline_spec,
                workloads,
                tokens_generated: self.tokens_completed(),
                frames_completed: self.frames_completed(),
                wall_duration_us,
            },
        }
    }

    /// Write a Perfetto / Chrome Trace JSON file to `path`.
    pub fn write_chrome_trace<P: AsRef<Path>>(&self, path: P) -> Result<ChromeTrace> {
        let trace = self.export_chrome_trace();
        let path_ref = path.as_ref();
        if let Some(parent) = path_ref.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_vec(&trace)?;
        std::fs::write(path_ref, json)?;
        Ok(trace)
    }

    /// Compute a roofline, bottleneck, percentile, and Top-N slowest summary from captured data.
    pub fn summarize(&self, top_n: usize) -> ProfileSummary {
        let trace = self.export_chrome_trace();
        ProfileSummary::from_chrome_trace(&trace, top_n)
    }
}

impl Drop for Profiler {
    fn drop(&mut self) {
        self.stop_telemetry();
    }
}

struct ActiveSpan<'a> {
    profiler: &'a Profiler,
    start: Instant,
    ts_us: f64,
    name: Cow<'static, str>,
    subgraph: String,
    phase: PhaseKind,
    pid: u32,
    tid: u32,
    bytes: Option<u64>,
    elements: Option<u64>,
    transfer_kind: Option<DmaTransferKind>,
    core_mode: Option<CoreMode>,
    core_seq: Option<usize>,
    variant: Option<String>,
}

/// Zero-overhead RAII scope guard that records a complete (`X`) span on drop when profiling is on.
pub struct TraceGuard<'a> {
    active: Option<ActiveSpan<'a>>,
}

impl<'a> TraceGuard<'a> {
    #[inline(always)]
    pub const fn disabled() -> Self {
        Self { active: None }
    }

    /// Enter a `dma_h2d` span (zero allocations and zero syscalls when `profiler` is `None` or off).
    #[inline(always)]
    pub fn dma_h2d(
        profiler: Option<&'a Profiler>,
        subgraph: &str,
        bytes: usize,
        kind: DmaTransferKind,
    ) -> Self {
        let Some(p) = profiler else {
            return Self::disabled();
        };
        if !p.is_enabled() {
            return Self::disabled();
        }
        Self::start_inner(
            p,
            Cow::Borrowed("dma_h2d"),
            subgraph.to_owned(),
            PhaseKind::DmaH2d,
            PID_HOST,
            TID_HOST_DMA_H2D,
            Some(bytes as u64),
            None,
            Some(kind),
            None,
            None,
            None,
        )
    }

    /// Enter a `dma_d2h` span (zero allocations and zero syscalls when `profiler` is `None` or off).
    #[inline(always)]
    pub fn dma_d2h(
        profiler: Option<&'a Profiler>,
        subgraph: &str,
        bytes: usize,
        kind: DmaTransferKind,
    ) -> Self {
        let Some(p) = profiler else {
            return Self::disabled();
        };
        if !p.is_enabled() {
            return Self::disabled();
        }
        Self::start_inner(
            p,
            Cow::Borrowed("dma_d2h"),
            subgraph.to_owned(),
            PhaseKind::DmaD2h,
            PID_HOST,
            TID_HOST_DMA_D2H,
            Some(bytes as u64),
            None,
            Some(kind),
            None,
            None,
            None,
        )
    }

    /// Enter an `npu_exec` span mapped to the exact cluster/core/mode Perfetto lane.
    #[inline(always)]
    pub fn npu_exec(
        profiler: Option<&'a Profiler>,
        subgraph: &str,
        mode: CoreMode,
        core_seq: usize,
        variant: Option<&str>,
    ) -> Self {
        let Some(p) = profiler else {
            return Self::disabled();
        };
        if !p.is_enabled() {
            return Self::disabled();
        }
        let sg = subgraph.to_owned();
        let name = if let Some(v) = variant {
            Cow::Owned(format!("{sg}:{v}"))
        } else {
            Cow::Owned(sg.clone())
        };
        Self::start_inner(
            p,
            name,
            sg,
            PhaseKind::NpuExec,
            PID_NPU,
            npu_lane_tid(mode, core_seq),
            None,
            None,
            None,
            Some(mode),
            Some(core_seq),
            variant.map(ToOwned::to_owned),
        )
    }

    /// Enter a host CPU operator span (`rmsnorm`, `rope`, `quantize_pack`, `sampling`, etc.).
    #[inline(always)]
    pub fn host_op(
        profiler: Option<&'a Profiler>,
        subgraph: &str,
        op_name: &'static str,
        elements: usize,
    ) -> Self {
        let Some(p) = profiler else {
            return Self::disabled();
        };
        if !p.is_enabled() {
            return Self::disabled();
        }
        Self::start_inner(
            p,
            Cow::Borrowed(op_name),
            subgraph.to_owned(),
            PhaseKind::HostOp,
            PID_HOST,
            TID_HOST_OPS,
            None,
            Some(elements as u64),
            None,
            None,
            None,
            None,
        )
    }

    /// Enter a scheduler / IMEM switch / BAR4 register control span.
    #[inline(always)]
    pub fn scheduler(
        profiler: Option<&'a Profiler>,
        subgraph: &str,
        op_name: &'static str,
    ) -> Self {
        let Some(p) = profiler else {
            return Self::disabled();
        };
        if !p.is_enabled() {
            return Self::disabled();
        }
        Self::start_inner(
            p,
            Cow::Borrowed(op_name),
            subgraph.to_owned(),
            PhaseKind::Scheduler,
            PID_HOST,
            TID_HOST_SCHED,
            None,
            None,
            None,
            None,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[cold]
    fn start_inner(
        profiler: &'a Profiler,
        name: Cow<'static, str>,
        subgraph: String,
        phase: PhaseKind,
        pid: u32,
        tid: u32,
        bytes: Option<u64>,
        elements: Option<u64>,
        transfer_kind: Option<DmaTransferKind>,
        core_mode: Option<CoreMode>,
        core_seq: Option<usize>,
        variant: Option<String>,
    ) -> Self {
        let start = Instant::now();
        let ts_us = start.duration_since(profiler.epoch).as_secs_f64() * 1_000_000.0;
        Self {
            active: Some(ActiveSpan {
                profiler,
                start,
                ts_us,
                name,
                subgraph,
                phase,
                pid,
                tid,
                bytes,
                elements,
                transfer_kind,
                core_mode,
                core_seq,
                variant,
            }),
        }
    }
}

impl Drop for TraceGuard<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        if let Some(span) = self.active.take() {
            let dur_us = span.start.elapsed().as_secs_f64() * 1_000_000.0;
            span.profiler.push_span(SpanRecord {
                name: span.name,
                subgraph: span.subgraph,
                phase: span.phase,
                pid: span.pid,
                tid: span.tid,
                ts_us: span.ts_us,
                dur_us,
                bytes: span.bytes,
                elements: span.elements,
                transfer_kind: span.transfer_kind,
                core_mode: span.core_mode,
                core_seq: span.core_seq,
                variant: span.variant,
            });
        }
    }
}
