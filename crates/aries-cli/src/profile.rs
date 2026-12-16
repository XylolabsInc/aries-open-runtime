// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! CLI profiling flags, lifecycle session, and offline `profile-report` subcommand.

use aries_prof::{ProfileSummary, Profiler, ProfilerConfig};
use aries_rt::AriesRuntime;
use clap::Args;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Args, Clone, Debug, Default)]
pub(super) struct ProfileArgs {
    /// Export Perfetto / Chrome Trace Event Format JSON (X duration, M metadata, C telemetry counters)
    #[arg(long = "profile", value_name = "TRACE_JSON")]
    pub trace_out: Option<PathBuf>,
    /// Print per-subgraph roofline, bottleneck, latency percentile, and Top-N hotspot summary
    #[arg(long = "profile-summary")]
    pub summary: bool,
    /// Write machine-readable JSON profile summary for automated CI / regression tracking
    #[arg(long = "profile-json", value_name = "SUMMARY_JSON")]
    pub summary_json: Option<PathBuf>,
    /// Background telemetry polling interval in milliseconds (default 500 ms / 2 Hz; 0 disables)
    #[arg(long = "profile-interval-ms", default_value_t = 500)]
    pub interval_ms: u64,
    /// Number of slowest subgraphs to highlight in the summary table
    #[arg(long = "profile-top", default_value_t = 10)]
    pub top_n: usize,
}

impl ProfileArgs {
    pub fn is_active(&self) -> bool {
        self.trace_out.is_some() || self.summary || self.summary_json.is_some()
    }
}

pub(super) struct ProfileSession {
    prof: Arc<Profiler>,
    args: ProfileArgs,
}

impl ProfileSession {
    /// Attach an active `Profiler` + background telemetry poller to `rt` when any `--profile*`
    /// flag is set. Returns `None` with zero allocations when profiling is disabled.
    pub fn start(args: &ProfileArgs, rt: &mut AriesRuntime) -> Option<Self> {
        if !args.is_active() {
            return None;
        }
        let prof = Profiler::new(ProfilerConfig {
            telemetry_interval_ms: args.interval_ms,
            ..ProfilerConfig::default()
        });
        rt.set_profiler(Some(Arc::clone(&prof)));
        prof.start_telemetry(Arc::clone(rt.device()));
        Some(Self {
            prof,
            args: args.clone(),
        })
    }

    pub fn profiler(&self) -> &Arc<Profiler> {
        &self.prof
    }

    pub fn reset_after_warmup(&self) {
        self.prof.reset();
    }

    pub fn record_frames(&self, count: u64) {
        self.prof.record_frames(count);
    }

    /// Stop telemetry, write requested trace/summary artifacts, and render CLI summary table.
    /// When `stdout_is_json` is true, ASCII tables print to `stderr` so stdout stays valid JSON.
    pub fn finish(self, stdout_is_json: bool) -> Result<ProfileSummary, String> {
        self.prof.stop_telemetry();
        if let Some(ref trace_path) = self.args.trace_out {
            self.prof.write_chrome_trace(trace_path).map_err(|e| {
                format!(
                    "failed to write profile trace {}: {e}",
                    trace_path.display()
                )
            })?;
        }
        let top_n = self.args.top_n.max(1);
        let summary = self.prof.summarize(top_n);
        if let Some(ref summary_path) = self.args.summary_json {
            summary.write_json(summary_path).map_err(|e| {
                format!(
                    "failed to write profile summary JSON {}: {e}",
                    summary_path.display()
                )
            })?;
        }
        if self.args.summary {
            let table = summary.render_table(top_n);
            if stdout_is_json {
                eprint!("{table}");
            } else {
                print!("{table}");
            }
        }
        Ok(summary)
    }
}

pub(super) fn cmd_profile_report(
    trace_path: &Path,
    top: usize,
    json: bool,
    out: Option<&Path>,
) -> Result<(), String> {
    let top_n = top.max(1);
    let summary = ProfileSummary::from_trace_file(trace_path, top_n)
        .map_err(|e| format!("failed to read profile trace {}: {e}", trace_path.display()))?;
    if let Some(out_path) = out {
        summary.write_json(out_path).map_err(|e| {
            format!(
                "failed to write profile summary JSON {}: {e}",
                out_path.display()
            )
        })?;
    }
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?
        );
    } else {
        print!("{}", summary.render_table(top_n));
    }
    Ok(())
}
