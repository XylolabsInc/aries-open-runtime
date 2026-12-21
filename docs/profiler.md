<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Profiler

`run`, `bench`, `bundle-run`, `llm`, `vlm` and `asr` can record a timeline of
NPU dispatches, DMA transfers, host work and card telemetry, and summarize where
the time went. The code is in `crates/aries-prof`. Profiling is off unless you
pass `--profile`, `--profile-summary` or `--profile-json`.

## Record a trace

```sh
# Trace a model run, print the summary and save it as JSON
aries-rt run model.mxq --mode global8 --iters 10 \
  --profile trace.json --profile-summary --profile-json summary.json

# Trace a multi-worker benchmark
aries-rt bench model.mxq --mode multi --iters 50 --workers 4 \
  --profile bench.json --profile-summary

# Trace an LLM bundle
aries-rt llm --model Qwen2.5-0.5B-Instruct-aries-rb --max-new 16 \
  --profile llm.json --profile-summary
```

Add `--mock` to try these without a card. Open the trace in
[ui.perfetto.dev](https://ui.perfetto.dev) or `chrome://tracing`.

| Option | Effect |
| --- | --- |
| `--profile FILE` | Write a Perfetto / Chrome Trace JSON file |
| `--profile-summary` | Print the summary after the run |
| `--profile-json FILE` | Write the summary as JSON |
| `--profile-top N` | Slowest subgraphs to list (default 10) |
| `--profile-interval-ms MS` | Telemetry polling interval (default 500; `0` turns polling off) |

## What the trace holds

All events share one microsecond clock.

| Process | Tracks | Events |
| --- | --- | --- |
| `NPU` | `cluster{0,1}_core{0..3}`, `cluster{0,1}_global`, `global4`, `global8` | Submit and wait for each subgraph and `@IVG` variant |
| `Host` | `dma_h2d`, `dma_d2h`, `host_ops`, `scheduler` | DMA transfers tagged `pinned`, `polled` or `plda_sg`; host operators such as quantize, dequantize, argmax, embedding lookup, sampling, RMSNorm, RoPE and top-k routing; IMEM and BAR4 writes |
| `Telemetry` | `power_w`, `clocks_mhz`, `thermal_c`, `efficiency` | Card power, NPU and NoC clocks and temperature, read from the device or Linux `hwmon`, plus mJ per token or mW per FPS |

## Summary

The summary joins span times with the workload sizes stored in the trace
(`weight_bytes`, `io_bytes`, `kv_bytes`, and `macs` when known). It reports:

- the share of time the NPU was busy, spent in DMA, and spent waiting on the
  host;
- achieved DDR bandwidth and effective INT8 TOPS against MLA100 ceilings of
  80 TOPS (Mobilint's INT8 figure), 66.7 GB per second of LPDDR4X bandwidth
  (Mobilint's published figure) and 15.75 GB per second over PCIe 4.0 x8;
- p50, p95 and p99 NPU latency;
- a bottleneck tag per subgraph: `DDR-bound`, `Compute-bound`, `DMA-bound`,
  `Host-bound` or `Balanced`;
- the slowest subgraphs and a host operator breakdown.

To summarize a saved trace again:

```sh
aries-rt profile-report trace.json --top 10
aries-rt profile-report trace.json --json --out report.json
```

## Rust and C APIs

```rust
let prof = aries_prof::Profiler::new(aries_prof::ProfilerConfig::default());
let rt = aries_rt::AriesRuntime::open_mock().with_profiler(prof.clone());
prof.start_telemetry(rt.device().clone());
// load models and run inference
prof.stop_telemetry();
prof.write_chrome_trace("trace.json")?;
let summary = prof.summarize(10);
```

From C (`include/aries_open_rt.h`), call `aries_open_rt_profile_start`,
`aries_open_rt_profile_stop`, `aries_open_rt_profile_export_trace` and
`aries_open_rt_profile_summary_json`, and free the returned summary string with
`aries_open_rt_free_string`. With profiling off, the trace hooks return without
allocating or reading the clock.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
