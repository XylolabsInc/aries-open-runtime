<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# ARIES Open Profiler (`aries-prof`)

`crates/aries-prof` adds zero-overhead-when-disabled timeline tracing, background hardware telemetry polling, and roofline bottleneck analysis to `aries-rt`, `aries-ext`, `aries-cli`, and `aries-ffi`.

## Timeline and counter tracks

Passing `--profile <trace.json>` emits standard Perfetto / Chrome Trace Event JSON (`traceEvents` with `M` lane metadata, `X` complete duration events, and `C` counter tracks on one monotonic microsecond clock):

| Process (`pid`) | Lanes (`tid`) | Captured work |
| --- | --- | --- |
| `NPU` (`1`) | `cluster{0,1}_core{0..3}`, `cluster{0,1}_global`, `global4`, `global8` | NPU submit + `WAIT_DONE` per subgraph and `@IVG` variant. |
| `Host` (`2`) | `dma_h2d`, `dma_d2h`, `host_ops`, `scheduler` | DMA transfers tagged by transfer path (`pinned`, `polled`, `plda_sg`), host CPU ops (`quantize_pack`, `dequantize_unpack`, `greedy_argmax_i8`, `embed_lookup`, `sampling`, `vision_preprocess`, `softmax_topk`, `rmsnorm`, `layernorm`, `rope`, `swiglu`, `geglu`, `router_topk`), and IMEM/BAR4 control. |
| `Telemetry` (`3`) | `power_w`, `clocks_mhz`, `thermal_c`, `efficiency` | Background poller sampling `AriesDevice::telemetry()` (with Linux `/sys/class/hwmon` fallback) for `power_total_w`, `power_npu_w`, `clock_npu_mhz`, `clock_noc_mhz`, `temp_npu_c`, and derived `mj_per_token` / `mw_per_fps`. |

Open `<trace.json>` directly in [ui.perfetto.dev](https://ui.perfetto.dev) or `chrome://tracing`.

## Roofline and bottleneck summary

`--profile-summary` and offline `aries-rt profile-report <trace.json>` join measured span durations against `.mxq` workload metadata (`weight_bytes`, `io_bytes`, `kv_bytes`, optional `macs`) recorded in `otherData.workloads`:

- Phase split: `NPU active %`, `DMA overhead %` (H2D + D2H), and `Host bubble %`.
- Roofline metrics: achieved DDR bandwidth, effective INT8 TOPS, utilization vs MLA100 ceilings (`80 TOPS` INT8 per `mobilint.com/aries/mla100` and `docs.mobilint.com`; `66.7` GBps LPDDR4X per Mobilint's public exhibitor listing; `15.75` GBps PCIe 4.0 x8 theoretical arithmetic `8 * 16 GT/s * 128/130 / 8`), and p50 / p95 / p99 NPU latency.
- Bottleneck tags: `DDR-bound`, `Compute-bound`, `DMA-bound`, `Host-bound`, or `Balanced`.
- Top-N slowest subgraphs/layers and host CPU operator breakdown.
- Machine-readable JSON output via `--profile-json <summary.json>` or `aries-rt profile-report <trace.json> --json`.

## CLI usage

```sh
# Profile a model run, save Perfetto trace + JSON summary, and print Top-10 summary
aries-rt run model.mxq --mock --mode global8 --iters 10 \
  --profile trace.json --profile-summary --profile-json summary.json

# Profile multi-worker benchmark (warmup iterations excluded automatically)
aries-rt bench model.mxq --mock --mode multi --iters 50 --workers 4 \
  --profile bench.json --profile-summary

# Profile an LLM bundle (tracks tokens and mJ/token)
aries-rt llm Qwen2.5-0.5B-Instruct-aries-rb/ --mock --max-new 16 \
  --profile llm.json --profile-summary

# Re-analyze any saved trace offline
aries-rt profile-report trace.json --top 10
aries-rt profile-report trace.json --json --out report.json
```

`--profile-interval-ms <ms>` sets the profiler's background telemetry polling interval (default `500` ms, i.e. `2 Hz` sampling rate; pass e.g. `10` for higher-rate sampling or `0` to disable polling).

## Zero-cost hot path, Rust API, and C FFI

When profiling is not enabled (`Option<&Profiler>` is `None` or the atomic enabled flag is false), `TraceGuard::*` returns immediately with zero heap allocations and zero clock syscalls.

Rust callers attach a profiler via `AriesRuntime::with_profiler` or `set_profiler`:

```rust
let prof = aries_prof::Profiler::new(aries_prof::ProfilerConfig::default());
let rt = aries_rt::AriesRuntime::open_mock().with_profiler(prof.clone());
prof.start_telemetry(rt.device().clone());
// load models and run inference...
prof.stop_telemetry();
prof.write_chrome_trace("trace.json")?;
let summary = prof.summarize(10);
```

C callers using `libaries_open_rt` (`include/aries_open_rt.h`) can use `aries_open_rt_profile_start`, `aries_open_rt_profile_stop`, `aries_open_rt_profile_export_trace`, `aries_open_rt_profile_summary_json`, and `aries_open_rt_free_string`.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
