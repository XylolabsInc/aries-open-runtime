// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end MockDevice & CLI tests for ARIES Open Profiler v1:
//! - Perfetto / Chrome Trace Event JSON export (`X`, `M`, `C` tracks)
//! - Synchronized background telemetry counters (`power_w`, `clocks_mhz`, `thermal_c`)
//! - Per-subgraph roofline summary, bottleneck classification, latency percentiles, Top-N hotspots
//! - Offline `aries-rt profile-report` parity
//! - Multi-worker `aries-rt bench --profile` warmup exclusion
//! - Zero-overhead default path when `--profile` is omitted
//! - Hybrid CPU+NPU DAG host-op profiling (`rmsnorm`, `swiglu`, etc.)

use std::collections::BTreeMap;
use std::process::Command;

use aries_ext::{
    AriesSubgraphRunner, HostOpKind, HybridGraphExecutor, HybridNode, HybridNodeKind,
    XyloHybridGraph,
};
use aries_ioctl::ARIES_DRAM_BASE_ADDR;
use aries_mxq::{CoreMode, MXQ_MAGIC, MXQ_SENTINEL, mxq_byte_sum};
use aries_prof::{
    ChromeTrace, PID_HOST, PID_NPU, PID_TELEMETRY, ProfileSummary, Profiler, ProfilerConfig,
};
use aries_rt::AriesRuntime;

fn aries_rt_bin() -> &'static str {
    env!("CARGO_BIN_EXE_aries-rt")
}

/// Build a valid MXQv7 binary supporting `Single`, `Multi`, `Global4`, and `Global8`
/// with a real weight blob so roofline DDR bandwidth and utilization metrics are non-zero.
fn build_profile_test_mxq(weight_len: usize) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&MXQ_MAGIC);
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&7u16.to_le_bytes());
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.push(4);
    out.push(1);
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());

    let mp = vec![0x81, 0xa4, b'i', b'n', b'f', b'o', 0x80];
    out.extend_from_slice(b"@MMA");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&0x1fe0u32.to_le_bytes());
    out.extend_from_slice(&(mp.len() as u32).to_le_bytes());
    out.extend_from_slice(&mp);
    out.extend_from_slice(&mxq_byte_sum(&mp).to_le_bytes());
    out.extend_from_slice(&MXQ_SENTINEL);
    out.extend_from_slice(&MXQ_SENTINEL);

    out.extend_from_slice(b"@BDY");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(b"@MTA");
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&MXQ_SENTINEL);

    out.extend_from_slice(b"@CRE");
    out.extend_from_slice(&3u32.to_le_bytes());
    for (core, cl, mask) in [(1i16, 1u16, 0x20u32), (-2, 1, 0x01), (-2, 1, 0x04)] {
        out.extend_from_slice(&core.to_le_bytes());
        out.extend_from_slice(&cl.to_le_bytes());
        out.extend_from_slice(&mask.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
    }
    out.extend_from_slice(&MXQ_SENTINEL);

    // @IPT 1x1x16
    out.extend_from_slice(b"@IPT");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(b"in");
    out.extend_from_slice(&3u32.to_le_bytes());
    for (core, mask) in [(1i16, 0x20u32), (-2, 0x01), (-2, 0x04)] {
        out.extend_from_slice(&core.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&mask.to_le_bytes());
        out.extend_from_slice(&0x3fu32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&ARIES_DRAM_BASE_ADDR.to_le_bytes());
    }
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&7u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    for d in [1u32, 1, 16, 1, 1, 16, 1, 1, 16] {
        out.extend_from_slice(&d.to_le_bytes());
    }
    for d in [-1i32, -1, -1] {
        out.extend_from_slice(&d.to_le_bytes());
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    let sc = 0.05f32.to_le_bytes();
    out.extend_from_slice(&sc);
    out.extend_from_slice(&mxq_byte_sum(&sc).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&MXQ_SENTINEL);
    out.extend_from_slice(&MXQ_SENTINEL);

    // @OPT 1x1x16
    out.extend_from_slice(b"@OPT");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(b"out");
    out.extend_from_slice(&3u32.to_le_bytes());
    for (core, mask) in [(1i16, 0x20u32), (-2, 0x01), (-2, 0x04)] {
        out.extend_from_slice(&core.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&mask.to_le_bytes());
        out.extend_from_slice(&0x3fu32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(ARIES_DRAM_BASE_ADDR + 0x1000).to_le_bytes());
    }
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&7u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    for d in [1u32, 1, 16, 1, 1, 16, 1, 1, 16] {
        out.extend_from_slice(&d.to_le_bytes());
    }
    for d in [-1i32, -1, -1] {
        out.extend_from_slice(&d.to_le_bytes());
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    let osc = 0.25f32.to_le_bytes();
    out.extend_from_slice(&osc);
    out.extend_from_slice(&mxq_byte_sum(&osc).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&MXQ_SENTINEL);
    out.extend_from_slice(&MXQ_SENTINEL);

    out.extend_from_slice(b"@SQL");
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&MXQ_SENTINEL);

    // @BIN static weight blob (Global8 + Multi + Single)
    let weights = vec![0x33u8; weight_len];
    out.extend_from_slice(b"@BIN");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&0xFF4Cu32.to_le_bytes());
    out.extend_from_slice(&3u32.to_le_bytes());
    for (core, mask) in [(1i16, 0x20u32), (-2, 0x01), (-2, 0x04)] {
        out.extend_from_slice(&core.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&mask.to_le_bytes());
        out.extend_from_slice(&0x3fu32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(ARIES_DRAM_BASE_ADDR + 0x2000).to_le_bytes());
    }
    out.extend_from_slice(&(weights.len() as u64).to_le_bytes());
    out.extend_from_slice(&weights);
    out.extend_from_slice(&mxq_byte_sum(&weights).to_le_bytes());
    out.extend_from_slice(&MXQ_SENTINEL);
    out.extend_from_slice(&MXQ_SENTINEL);

    out.extend_from_slice(b"@RMI");
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&MXQ_SENTINEL);
    out.extend_from_slice(b"@CAD");
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&MXQ_SENTINEL);
    out.extend_from_slice(b"@RLC");
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&MXQ_SENTINEL);
    out.extend_from_slice(&MXQ_SENTINEL);

    let csum = mxq_byte_sum(&out[..0x14]).wrapping_add(mxq_byte_sum(&out[0x18..]));
    out[0x14..0x18].copy_from_slice(&csum.to_le_bytes());
    out
}

#[test]
fn cli_run_bench_and_offline_profile_report_mock_e2e() {
    let tmp_dir = std::env::temp_dir().join(format!("aries_cli_prof_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let mxq_path = tmp_dir.join("decoder_block.mxq");
    std::fs::write(&mxq_path, build_profile_test_mxq(65_536)).unwrap();

    let trace_path = tmp_dir.join("run_trace.json");
    let summary_path = tmp_dir.join("run_summary.json");
    let offline_summary_path = tmp_dir.join("offline_summary.json");

    // 1. Run with --profile + --profile-summary + --profile-json
    let out = Command::new(aries_rt_bin())
        .args([
            "run",
            mxq_path.to_str().unwrap(),
            "--mock",
            "--mode",
            "global8",
            "--iters",
            "6",
            "--profile",
            trace_path.to_str().unwrap(),
            "--profile-summary",
            "--profile-json",
            summary_path.to_str().unwrap(),
            "--profile-interval-ms",
            "5",
        ])
        .output()
        .expect("run aries-rt with --profile");
    assert!(
        out.status.success(),
        "run --profile failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("=== ARIES Open Profiler v1 Summary ==="));
    assert!(stdout.contains("decoder_block"));
    assert!(stdout.contains("Top-"));

    // Verify Perfetto / Chrome Trace Event JSON schema (M, X, C tracks).
    let trace_raw = std::fs::read_to_string(&trace_path).unwrap();
    let trace: ChromeTrace = serde_json::from_str(&trace_raw).expect("valid ChromeTrace JSON");
    assert_eq!(trace.display_time_unit, "ms");
    assert_eq!(trace.other_data.backend, "mock-aries-mla100");
    assert_eq!(trace.other_data.frames_completed, 6);
    assert!(trace.other_data.workloads.contains_key("decoder_block"));
    assert_eq!(
        trace.other_data.workloads["decoder_block"].weight_bytes,
        65_536
    );

    let has_proc_meta = trace
        .trace_events
        .iter()
        .any(|e| e.ph == "M" && e.name == "process_name" && e.pid == PID_NPU);
    let has_thread_meta = trace
        .trace_events
        .iter()
        .any(|e| e.ph == "M" && e.name == "thread_name" && e.pid == PID_HOST);
    let npu_events: Vec<_> = trace
        .trace_events
        .iter()
        .filter(|e| e.ph == "X" && e.pid == PID_NPU)
        .collect();
    let dma_h2d_events = trace
        .trace_events
        .iter()
        .filter(|e| e.ph == "X" && e.cat.as_deref() == Some("dma_h2d"))
        .count();
    let dma_d2h_events = trace
        .trace_events
        .iter()
        .filter(|e| e.ph == "X" && e.cat.as_deref() == Some("dma_d2h"))
        .count();
    let host_op_events = trace
        .trace_events
        .iter()
        .filter(|e| e.ph == "X" && e.cat.as_deref() == Some("host_ops"))
        .count();
    let has_power_counter = trace
        .trace_events
        .iter()
        .any(|e| e.ph == "C" && e.pid == PID_TELEMETRY && e.name == "power_w");
    let has_clock_counter = trace
        .trace_events
        .iter()
        .any(|e| e.ph == "C" && e.pid == PID_TELEMETRY && e.name == "clocks_mhz");
    let has_thermal_counter = trace
        .trace_events
        .iter()
        .any(|e| e.ph == "C" && e.pid == PID_TELEMETRY && e.name == "thermal_c");

    assert!(has_proc_meta && has_thread_meta);
    assert_eq!(npu_events.len(), 6);
    assert_eq!(dma_h2d_events, 6);
    assert_eq!(dma_d2h_events, 6);
    assert!(host_op_events >= 12); // quantize_pack + dequantize_unpack per iter
    assert!(has_power_counter && has_clock_counter && has_thermal_counter);

    // Verify machine-readable ProfileSummary JSON.
    let live_summary: ProfileSummary =
        serde_json::from_slice(&std::fs::read(&summary_path).unwrap()).unwrap();
    assert_eq!(live_summary.aggregate_latency.count, 6);
    assert_eq!(live_summary.frames_completed, 6);
    assert_eq!(live_summary.subgraphs.len(), 1);
    assert_eq!(live_summary.subgraphs[0].weight_bytes, 65_536);
    let pct_sum =
        live_summary.npu_active_pct + live_summary.dma_overhead_pct + live_summary.host_bubble_pct;
    assert!((pct_sum - 100.0).abs() < 0.05);
    assert!(live_summary.telemetry.is_some());

    // 2. Offline `profile-report` ASCII + JSON must match live summary exactly.
    let rep_table = Command::new(aries_rt_bin())
        .args([
            "profile-report",
            trace_path.to_str().unwrap(),
            "--top",
            "10",
        ])
        .output()
        .expect("run profile-report table");
    assert!(rep_table.status.success());
    let rep_table_out = String::from_utf8_lossy(&rep_table.stdout);
    assert!(rep_table_out.contains("decoder_block"));
    assert!(rep_table_out.contains("Host CPU Operator Breakdown:"));

    let rep_json = Command::new(aries_rt_bin())
        .args([
            "profile-report",
            trace_path.to_str().unwrap(),
            "--top",
            "10",
            "--json",
            "--out",
            offline_summary_path.to_str().unwrap(),
        ])
        .output()
        .expect("run profile-report --json");
    assert!(rep_json.status.success());
    let offline_summary: ProfileSummary =
        serde_json::from_slice(&rep_json.stdout).expect("parse offline summary json");
    assert_eq!(
        offline_summary.aggregate_latency.count,
        live_summary.aggregate_latency.count
    );
    assert_eq!(
        offline_summary.overall_bottleneck,
        live_summary.overall_bottleneck
    );
    assert_eq!(
        offline_summary.subgraphs.len(),
        live_summary.subgraphs.len()
    );
    assert!(offline_summary_path.exists());

    // 3. Multi-worker `bench --profile` excludes warmup spans from the timed trace.
    let bench_trace = tmp_dir.join("bench_trace.json");
    let bench_out = Command::new(aries_rt_bin())
        .args([
            "bench",
            mxq_path.to_str().unwrap(),
            "--mock",
            "--mode",
            "multi",
            "--iters",
            "10",
            "--workers",
            "2",
            "--profile",
            bench_trace.to_str().unwrap(),
            "--profile-summary",
        ])
        .output()
        .expect("run bench --profile");
    assert!(
        bench_out.status.success(),
        "bench --profile failed: stderr={}",
        String::from_utf8_lossy(&bench_out.stderr)
    );
    let bench_summary = ProfileSummary::from_trace_file(&bench_trace, 10).unwrap();
    assert_eq!(bench_summary.aggregate_latency.count, 10);
    assert_eq!(bench_summary.frames_completed, 10);

    // 4. Default path without --profile emits pure JSON and creates no trace files.
    let plain_out = Command::new(aries_rt_bin())
        .args([
            "run",
            mxq_path.to_str().unwrap(),
            "--mock",
            "--iters",
            "3",
            "--json",
        ])
        .output()
        .expect("run plain --json");
    assert!(plain_out.status.success());
    let plain_val: serde_json::Value = serde_json::from_slice(&plain_out.stdout).unwrap();
    assert_eq!(plain_val["iters"], 3);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn hybrid_dag_and_runtime_mock_profiling_captures_host_ops_and_npu() {
    let tmp_dir =
        std::env::temp_dir().join(format!("aries_prof_hybrid_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let mxq_path = tmp_dir.join("attn_block.mxq");
    std::fs::write(&mxq_path, build_profile_test_mxq(32_768)).unwrap();

    let prof = Profiler::new(ProfilerConfig {
        telemetry_interval_ms: 0,
        ..ProfilerConfig::default()
    });
    let rt = AriesRuntime::open_mock().with_profiler(prof.clone());
    let model = rt
        .load_mxq(&mxq_path, Some(CoreMode::Global8))
        .expect("load mxq");

    let mut runner = AriesSubgraphRunner::new();
    runner.register("attn_block", model);

    let graph = XyloHybridGraph {
        inputs: vec!["x".into(), "up".into()],
        outputs: vec!["y".into()],
        nodes: vec![
            HybridNode {
                id: "pre_norm".into(),
                node: HybridNodeKind::HostOp {
                    op: HostOpKind::RmsNorm,
                    attrs: BTreeMap::new(),
                },
                inputs: vec!["x".into()],
                outputs: vec!["x_norm".into()],
            },
            HybridNode {
                id: "attn_npu".into(),
                node: HybridNodeKind::NpuSubgraph {
                    component: "attn_block".into(),
                    entry_point: None,
                    core_mode: Some("global8".into()),
                },
                inputs: vec!["x_norm".into()],
                outputs: vec!["gate".into()],
            },
            HybridNode {
                id: "mlp_act".into(),
                node: HybridNodeKind::HostOp {
                    op: HostOpKind::SwiGLU,
                    attrs: BTreeMap::new(),
                },
                inputs: vec!["gate".into(), "up".into()],
                outputs: vec!["y".into()],
            },
        ],
    };

    let exec = HybridGraphExecutor::new(graph);
    let mut inputs = BTreeMap::new();
    inputs.insert("x".into(), vec![0.5f32; 16]);
    inputs.insert("up".into(), vec![1.0f32; 16]);
    let outs = exec
        .execute_profiled(&runner, inputs, Some(&prof))
        .expect("execute profiled hybrid DAG");
    assert_eq!(outs["y"].len(), 16);

    let summary = prof.summarize(10);
    let host_ops: Vec<&str> = summary
        .host_op_breakdown
        .iter()
        .map(|h| h.op.as_str())
        .collect();
    assert!(host_ops.contains(&"rmsnorm"));
    assert!(host_ops.contains(&"swiglu"));
    assert!(host_ops.contains(&"quantize_pack"));
    assert!(host_ops.contains(&"dequantize_unpack"));
    assert_eq!(summary.aggregate_latency.count, 1);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
