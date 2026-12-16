// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! ARIES Open Profiler v1:
//! - Zero-overhead-when-disabled RAII tracing (`Profiler`, `TraceGuard`)
//! - Perfetto / Chrome Trace Event Format (`X` duration, `M` metadata, `C` counter tracks)
//! - Non-blocking background power, clock, and thermal telemetry poller (`TelemetryPoller`)
//! - Per-subgraph roofline correlation, bottleneck classifier, latency percentiles, and Top-N CLI report

#![forbid(unsafe_code)]

pub mod error;
pub mod profiler;
pub mod roofline;
pub mod telemetry;
pub mod trace;

pub use error::{ProfError, Result};
pub use profiler::{Profiler, ProfilerConfig, SpanRecord, TraceGuard};
pub use roofline::{
    BottleneckKind, HostOpBreakdown, LatencyPercentiles, ProfileSummary, SubgraphSummary,
    TelemetrySummary,
};
pub use telemetry::{TelemetryPoller, TelemetrySample, sample_from_hw};
pub use trace::{
    ChromeTrace, DmaTransferKind, PID_HOST, PID_NPU, PID_TELEMETRY, PhaseKind, RooflineSpec,
    SubgraphWorkload, TID_HOST_DMA_D2H, TID_HOST_DMA_H2D, TID_HOST_OPS, TID_HOST_SCHED,
    TID_NPU_C0_CORE0, TID_NPU_C0_CORE1, TID_NPU_C0_CORE2, TID_NPU_C0_CORE3, TID_NPU_C0_GLOBAL,
    TID_NPU_C1_CORE0, TID_NPU_C1_CORE1, TID_NPU_C1_CORE2, TID_NPU_C1_CORE3, TID_NPU_C1_GLOBAL,
    TID_NPU_GLOBAL4, TID_NPU_GLOBAL8, TID_TELEM_CLOCK, TID_TELEM_EFFICIENCY, TID_TELEM_POWER,
    TID_TELEM_THERMAL, TraceEvent, TraceMetadata, lane_name, npu_lane_tid,
};

#[cfg(test)]
mod tests {
    use super::*;
    use aries_ioctl::MockDevice;
    use aries_mxq::CoreMode;
    use std::borrow::Cow;
    use std::sync::Arc;
    use std::time::Duration;

    #[test]
    fn disabled_profiler_records_nothing_and_is_noop() {
        let p = Profiler::disabled();
        assert!(!p.is_enabled());
        {
            let _g1 = TraceGuard::dma_h2d(Some(&p), "layer0", 4096, DmaTransferKind::Polled);
            let _g2 =
                TraceGuard::npu_exec(Some(&p), "layer0", CoreMode::Global8, 0, Some("decode"));
            let _g3 = TraceGuard::host_op(Some(&p), "layer0", "rmsnorm", 2048);
            let _g4 = TraceGuard::dma_h2d(None, "layer0", 4096, DmaTransferKind::PldaSg);
        }
        p.record_tokens(4);
        p.record_frames(2);
        assert_eq!(p.span_count(), 0);
        assert_eq!(p.tokens_completed(), 0);
        assert_eq!(p.frames_completed(), 0);
    }

    #[test]
    fn exact_roofline_bottleneck_and_percentile_math() {
        let spec = RooflineSpec {
            peak_tops_int8: 80.0,
            peak_ddr_bw_gbs: 100.0,
            peak_pcie_dma_gbs: 16.0,
            total_cores: 8,
        };
        // Ridge point at global8 = 80 * 1000 / 100 = 800 OPs/byte.
        assert!((spec.ridge_point_ops_per_byte(Some("global8")) - 800.0).abs() < 1e-9);
        assert!((spec.ridge_point_ops_per_byte(Some("global4")) - 400.0).abs() < 1e-9);
        assert!((spec.ridge_point_ops_per_byte(Some("single")) - 100.0).abs() < 1e-9);

        let prof = Profiler::new(ProfilerConfig {
            roofline_spec: spec,
            ..ProfilerConfig::default()
        });
        prof.set_backend("mock-aries-mla100");

        // 1. DDR-bound subgraph: 100 MB weights, 1e9 MACs (2e9 OPs -> OI = 20 OPs/byte < 800)
        // Executed 1 call taking 2000 us (0.002 s) -> achieved DDR = 50.0 gigabytes/s, effective TOPS = 1.0
        prof.register_workload(SubgraphWorkload {
            name: "decode_ddr_bound".into(),
            weight_bytes: 100_000_000,
            io_bytes: 0,
            kv_bytes: 0,
            macs: 1_000_000_000,
            layer_count: 1,
            core_mode: Some("global8".into()),
        });
        prof.record_npu_span(
            "decode_ddr_bound",
            CoreMode::Global8,
            0,
            None,
            100.0,
            2000.0,
        );

        // 2. Compute-bound subgraph: 1 MB weights, 1e9 MACs (2e9 OPs -> OI = 2000 OPs/byte >= 800)
        // Executed 4 calls: 100, 200, 300, 400 us -> p50=250, p95=385, p99=397, total=1000 us = 0.001 s
        // Total OPs = 4 * 2e9 = 8e9 -> 8e9 / (0.001 * 1e12) = 8.0 TOPS
        prof.register_workload(SubgraphWorkload {
            name: "prefill_compute_bound".into(),
            weight_bytes: 1_000_000,
            io_bytes: 0,
            kv_bytes: 0,
            macs: 1_000_000_000,
            layer_count: 1,
            core_mode: Some("global8".into()),
        });
        for (idx, dur) in [100.0, 200.0, 300.0, 400.0].into_iter().enumerate() {
            prof.record_npu_span(
                "prefill_compute_bound",
                CoreMode::Global8,
                0,
                Some("prefill".into()),
                3000.0 + (idx as f64) * 500.0,
                dur,
            );
        }

        // 3. DMA-bound subgraph: NPU 50 us, DMA H2D 400 us + D2H 200 us = 600 us (92.3% DMA)
        prof.push_span(SpanRecord {
            name: Cow::Borrowed("dma_h2d"),
            subgraph: "dma_heavy".into(),
            phase: PhaseKind::DmaH2d,
            pid: PID_HOST,
            tid: TID_HOST_DMA_H2D,
            ts_us: 6000.0,
            dur_us: 400.0,
            bytes: Some(1_000_000),
            elements: None,
            transfer_kind: Some(DmaTransferKind::PldaSg),
            core_mode: None,
            core_seq: None,
            variant: None,
        });
        prof.record_npu_span("dma_heavy", CoreMode::Single, 1, None, 6400.0, 50.0);
        prof.push_span(SpanRecord {
            name: Cow::Borrowed("dma_d2h"),
            subgraph: "dma_heavy".into(),
            phase: PhaseKind::DmaD2h,
            pid: PID_HOST,
            tid: TID_HOST_DMA_D2H,
            ts_us: 6450.0,
            dur_us: 200.0,
            bytes: Some(500_000),
            elements: None,
            transfer_kind: Some(DmaTransferKind::PldaSg),
            core_mode: None,
            core_seq: None,
            variant: None,
        });

        // 4. Host-bound subgraph: NPU 20 us, Host rmsnorm 500 us (96.2% host)
        prof.push_span(SpanRecord {
            name: Cow::Borrowed("rmsnorm"),
            subgraph: "host_heavy".into(),
            phase: PhaseKind::HostOp,
            pid: PID_HOST,
            tid: TID_HOST_OPS,
            ts_us: 7000.0,
            dur_us: 500.0,
            bytes: None,
            elements: Some(4096),
            transfer_kind: None,
            core_mode: None,
            core_seq: None,
            variant: None,
        });
        prof.record_npu_span("host_heavy", CoreMode::Global4, 5, None, 7500.0, 20.0);

        let trace = prof.export_chrome_trace();
        // Round-trip via JSON string to confirm offline report parity.
        let json_str = serde_json::to_string(&trace).expect("serialize chrome trace");
        let parsed: ChromeTrace =
            serde_json::from_str(&json_str).expect("deserialize chrome trace");
        let summary = ProfileSummary::from_chrome_trace(&parsed, 2);

        // Top-2 slowest must be decode_ddr_bound (2000 us) then prefill_compute_bound (1000 us).
        assert_eq!(summary.top_slowest.len(), 2);
        assert_eq!(summary.top_slowest[0].name, "decode_ddr_bound");
        assert_eq!(summary.top_slowest[1].name, "prefill_compute_bound");

        let by_name = |n: &str| {
            summary
                .subgraphs
                .iter()
                .find(|s| s.name == n)
                .unwrap_or_else(|| panic!("missing subgraph {n}"))
        };

        let ddr = by_name("decode_ddr_bound");
        assert_eq!(ddr.bottleneck, BottleneckKind::DdrBound);
        assert!((ddr.achieved_ddr_gbs - 50.0).abs() < 1e-6);
        assert!((ddr.effective_tops - 1.0).abs() < 1e-6);
        assert!((ddr.ddr_utilization_pct - 50.0).abs() < 1e-6);

        let comp = by_name("prefill_compute_bound");
        assert_eq!(comp.bottleneck, BottleneckKind::ComputeBound);
        assert!((comp.effective_tops - 8.0).abs() < 1e-6);
        assert!((comp.latency.p50_us - 250.0).abs() < 1e-6);
        assert!((comp.latency.p95_us - 385.0).abs() < 1e-6);
        assert!((comp.latency.p99_us - 397.0).abs() < 1e-6);

        let dma = by_name("dma_heavy");
        assert_eq!(dma.bottleneck, BottleneckKind::DmaBound);
        assert!(dma.dma_overhead_pct > 90.0);

        let host = by_name("host_heavy");
        assert_eq!(host.bottleneck, BottleneckKind::HostBound);
        assert!(host.host_bubble_pct > 90.0);

        let table = summary.render_table(10);
        assert!(table.contains("DDR-bound"));
        assert!(table.contains("Compute-bound"));
        assert!(table.contains("DMA-bound"));
        assert!(table.contains("Host-bound"));
    }

    #[test]
    fn telemetry_poller_emits_synchronized_counter_tracks() {
        let mock = Arc::new(MockDevice::new());
        let prof = Profiler::new(ProfilerConfig {
            telemetry_interval_ms: 5,
            ..ProfilerConfig::default()
        });
        prof.start_telemetry(mock);
        prof.record_tokens(8);
        prof.record_frames(4);
        {
            let _g = TraceGuard::npu_exec(Some(&prof), "smoke", CoreMode::Global8, 0, None);
            std::thread::sleep(Duration::from_millis(18));
        }
        prof.stop_telemetry();

        assert!(prof.telemetry_sample_count() >= 2);
        let trace = prof.export_chrome_trace();
        let has_m = trace.trace_events.iter().any(|e| e.ph == "M");
        let has_x = trace.trace_events.iter().any(|e| e.ph == "X");
        let has_c_power = trace
            .trace_events
            .iter()
            .any(|e| e.ph == "C" && e.name == "power_w");
        let has_c_clocks = trace
            .trace_events
            .iter()
            .any(|e| e.ph == "C" && e.name == "clocks_mhz");
        let has_c_thermal = trace
            .trace_events
            .iter()
            .any(|e| e.ph == "C" && e.name == "thermal_c");
        assert!(has_m && has_x && has_c_power && has_c_clocks && has_c_thermal);

        let summary = prof.summarize(10);
        let tel = summary.telemetry.expect("telemetry summary present");
        assert!(tel.avg_power_total_w > 10.0);
        assert!(tel.avg_clock_npu_mhz > 0.0);
        assert!(tel.max_temp_npu_c > 0.0);
        assert!(tel.mj_per_token.is_some());
        assert!(tel.mw_per_fps.is_some());
    }

    #[test]
    fn telemetry_poller_breaks_arc_cycle_and_exits_promptly_on_drop() {
        let mock: Arc<dyn aries_ioctl::AriesDevice> = Arc::new(MockDevice::new());
        let dev_weak = Arc::downgrade(&mock);
        let prof = Profiler::new(ProfilerConfig {
            telemetry_interval_ms: 5,
            ..ProfilerConfig::default()
        });
        let prof_weak = Arc::downgrade(&prof);

        prof.start_telemetry(Arc::clone(&mock));
        // Let the poller tick at least twice.
        std::thread::sleep(Duration::from_millis(18));
        assert!(prof.telemetry_sample_count() >= 2);

        // Drop both our device handle and profiler WITHOUT calling `stop_telemetry()`.
        // Because `TelemetryPoller` holds only `Weak<Profiler>`, the background thread exits
        // promptly and releases both strong counts within 250 ms (allowing a brief transient
        // `Weak::upgrade()` if the poller was mid-sample when `drop(prof)` ran).
        let t0 = std::time::Instant::now();
        drop(mock);
        drop(prof);
        let deadline = t0 + Duration::from_millis(250);
        while (prof_weak.upgrade().is_some() || dev_weak.upgrade().is_some())
            && std::time::Instant::now() < deadline
        {
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(
            t0.elapsed() <= Duration::from_millis(250),
            "profiler drop / poller teardown took too long: {:?}",
            t0.elapsed()
        );
        assert!(
            prof_weak.upgrade().is_none(),
            "Profiler Arc cycle leaked after drop"
        );
        assert!(
            dev_weak.upgrade().is_none(),
            "AriesDevice Arc leaked in background telemetry thread"
        );
    }

    #[test]
    fn restarting_telemetry_stops_previous_poller_without_leaking_device() {
        let dev1: Arc<dyn aries_ioctl::AriesDevice> = Arc::new(MockDevice::new());
        let dev1_weak = Arc::downgrade(&dev1);
        let dev2: Arc<dyn aries_ioctl::AriesDevice> = Arc::new(MockDevice::new());
        let dev2_weak = Arc::downgrade(&dev2);
        let prof = Profiler::new(ProfilerConfig {
            telemetry_interval_ms: 5,
            ..ProfilerConfig::default()
        });

        prof.start_telemetry(dev1);
        std::thread::sleep(Duration::from_millis(12));
        // Starting telemetry a second time must stop and drop the first poller & device handle.
        prof.start_telemetry(dev2);
        assert!(
            dev1_weak.upgrade().is_none(),
            "previous device Arc leaked when start_telemetry was called twice"
        );
        std::thread::sleep(Duration::from_millis(12));
        drop(prof);
        let deadline = std::time::Instant::now() + Duration::from_millis(250);
        while dev2_weak.upgrade().is_some() && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(
            dev2_weak.upgrade().is_none(),
            "second device Arc leaked on profiler drop"
        );
    }
}
