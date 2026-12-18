// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use std::fs::OpenOptions;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use aries_mxq::CoreMode;
use serde::Serialize;

use super::{ResidentSubgraph, runtime_build_info};

#[derive(Clone, Copy, Default, Serialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum DispatchPhase {
    #[default]
    Prefill,
    Decode,
    Eval,
}

#[derive(Clone, Copy, Default)]
pub(super) struct TraceContext {
    pub(super) phase: DispatchPhase,
    pub(super) token: usize,
}

impl TraceContext {
    pub(super) fn at_offset(self, offset: usize) -> Self {
        Self {
            token: self.token + offset,
            ..self
        }
    }
}

/// An exclusively created trace file, ready for the runner to write its header.
pub(crate) struct DispatchTraceFile {
    path: PathBuf,
    writer: Box<dyn Write + Send>,
}

impl DispatchTraceFile {
    /// Exclusive creation rejects an existing FIFO before opening it. The descriptor's metadata
    /// check requires a regular file, so trace writes cannot wait indefinitely for a pipe reader
    /// to connect or drain the pipe.
    pub(super) fn create(path: &Path) -> io::Result<Self> {
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .and_then(|file| {
                if !file.metadata()?.is_file() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "expected a regular file",
                    ));
                }
                Ok(file)
            })
            .map_err(|err| {
                io::Error::new(
                    err.kind(),
                    format!("cannot create new dispatch trace {}: {err}", path.display()),
                )
            })?;
        Ok(Self {
            path: path.to_owned(),
            writer: Box::new(file),
        })
    }

    #[cfg(test)]
    pub(super) fn with_writer(path: PathBuf, writer: impl Write + Send + 'static) -> Self {
        Self {
            path,
            writer: Box::new(writer),
        }
    }
}

type TraceWriter = BufWriter<Box<dyn Write + Send>>;

pub(super) struct DispatchTrace {
    path: PathBuf,
    load_start: Instant,
    modes: AtomicU32,
    next_seq: AtomicU64,
    enabled: AtomicBool,
    // The arena's Arc<DispatchCounters> shares this sink. Taking the writer on error disables it.
    writer: Mutex<Option<TraceWriter>>,
}

impl DispatchTrace {
    pub(super) fn new(file: DispatchTraceFile, load_start: Instant) -> Self {
        Self {
            path: file.path,
            load_start,
            modes: AtomicU32::new(0),
            next_seq: AtomicU64::new(0),
            enabled: AtomicBool::new(false),
            writer: Mutex::new(Some(BufWriter::new(file.writer))),
        }
    }

    pub(super) fn note_mode(&self, mode: CoreMode) {
        self.modes.fetch_or(1 << mode.mode_nibble(), Relaxed);
    }

    pub(super) fn write_header(&self, pack: &Path) {
        let modes = self.modes.load(Relaxed);
        let mode = if modes.is_power_of_two() {
            CoreMode::from_mode_nibble(modes.trailing_zeros()).map(|mode| mode.to_string())
        } else {
            Some("mixed".to_owned())
        };
        self.enabled.store(true, Relaxed);
        self.write_line(&serde_json::json!({
            "kind": "header",
            "runtime_commit": runtime_build_info().1,
            "pack": pack.to_string_lossy(),
            "exec_mode": mode,
            "clock": "monotonic_us_since_load",
        }));
        self.flush();
    }

    pub(super) fn is_enabled(&self) -> bool {
        self.enabled.load(Relaxed)
    }

    fn warn(&self, err: impl std::fmt::Display) {
        let _ = writeln!(
            io::stderr().lock(),
            "warning: dispatch trace {} disabled: {err}",
            self.path.display()
        );
    }

    fn with_writer(&self, write: impl FnOnce(&mut TraceWriter) -> io::Result<()>) {
        let mut sink = self.writer.lock().unwrap();
        if let Some(writer) = sink.as_mut()
            && let Err(err) = write(writer)
        {
            self.enabled.store(false, Relaxed);
            // Discard buffered data so dropping the writer cannot retry the failed write.
            let _ = sink.take().unwrap().into_parts();
            drop(sink);
            self.warn(err);
        }
    }

    fn write_line(&self, record: &impl Serialize) {
        match serde_json::to_vec(record) {
            Ok(mut line) => {
                line.push(b'\n');
                self.with_writer(|writer| writer.write_all(&line));
            }
            Err(err) => self.with_writer(|_| Err(err.into())),
        }
    }

    pub(super) fn flush(&self) {
        if self.is_enabled() {
            self.with_writer(Write::flush);
        }
    }

    fn us(&self, time: Instant) -> f64 {
        time.saturating_duration_since(self.load_start).as_nanos() as f64 / 1000.0
    }
}

impl Drop for DispatchTrace {
    fn drop(&mut self) {
        self.flush();
    }
}

/// The disabled implementation compiles out timing bookkeeping at every I/O hook.
pub(super) trait DispatchRecorder {
    fn dma_in(&mut self, _start: Instant, _end: Instant, _bytes: usize) {}
    fn imem(&mut self, _start: Instant, _end: Instant) {}
    fn dma_out(&mut self, _start: Instant, _end: Instant, _bytes: usize) {}
    fn host_copy(&mut self, _start: Instant, _end: Instant) {}
    fn submitted(&mut self, _core_mask: u32, _start: Instant, _end: Instant, _done: bool) {}
    fn submit_failed(&mut self, _core_mask: u32, _start: Instant) {}
    fn waited(&mut self, _start: Instant, _end: Instant, _done: bool) {}
}

impl DispatchRecorder for () {}

#[derive(Default)]
struct Transfer {
    bytes: usize,
    intervals: Vec<[f64; 2]>,
}

impl Transfer {
    fn record(&mut self, trace: &DispatchTrace, start: Instant, end: Instant, bytes: usize) {
        self.bytes += bytes;
        self.intervals.push([trace.us(start), trace.us(end)]);
    }

    fn start(&self) -> Option<f64> {
        self.intervals.first().map(|span| span[0])
    }

    fn end(&self) -> Option<f64> {
        self.intervals.last().map(|span| span[1])
    }

    fn split_intervals(&self) -> Option<&[[f64; 2]]> {
        (self.intervals.len() > 1).then_some(&self.intervals)
    }
}

#[derive(Serialize)]
struct DispatchLine<'a> {
    kind: &'static str,
    seq: u64,
    phase: DispatchPhase,
    token: usize,
    site: &'static str,
    name: &'a str,
    mode: CoreMode,
    core_mask: u32,
    m_rows: usize,
    variant: Option<&'a str>,
    in_bytes: usize,
    out_bytes: usize,
    t_dma_in_start: Option<f64>,
    t_dma_in_end: Option<f64>,
    t_imem_start: Option<f64>,
    t_imem_end: Option<f64>,
    t_submit: f64,
    t_submit_ret: f64,
    t_wait_start: Option<f64>,
    t_done: Option<f64>,
    t_dma_out_start: Option<f64>,
    t_dma_out_end: Option<f64>,
    // A wave can use separate transfers.
    #[serde(skip_serializing_if = "Option::is_none")]
    dma_in_intervals: Option<&'a [[f64; 2]]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    dma_out_intervals: Option<&'a [[f64; 2]]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    host_copy_us: Option<f64>,
}

/// A single submit_batch op can cover multiple local shards. Name the first shard and record
/// the actual DMA bytes and intervals for the whole wave.
pub(super) struct TracedDispatch<'a> {
    trace: &'a DispatchTrace,
    context: TraceContext,
    site: &'static str,
    shard: &'a ResidentSubgraph,
    m_rows: usize,
    input: Transfer,
    imem: Option<[f64; 2]>,
    output: Transfer,
    host_copy_us: Option<f64>,
    submit: Option<(u32, f64, f64)>,
    wait_start: Option<f64>,
    done: Option<f64>,
}

impl<'a> TracedDispatch<'a> {
    pub(super) fn new(
        trace: &'a DispatchTrace,
        context: TraceContext,
        site: &'static str,
        shard: &'a ResidentSubgraph,
        m_rows: usize,
    ) -> Self {
        Self {
            trace,
            context,
            site,
            shard,
            m_rows,
            input: Transfer::default(),
            imem: None,
            output: Transfer::default(),
            host_copy_us: None,
            submit: None,
            wait_start: None,
            done: None,
        }
    }
}

impl DispatchRecorder for TracedDispatch<'_> {
    fn dma_in(&mut self, start: Instant, end: Instant, bytes: usize) {
        self.input.record(self.trace, start, end, bytes);
    }

    fn imem(&mut self, start: Instant, end: Instant) {
        self.imem = Some([self.trace.us(start), self.trace.us(end)]);
    }

    fn dma_out(&mut self, start: Instant, end: Instant, bytes: usize) {
        self.output.record(self.trace, start, end, bytes);
    }

    fn host_copy(&mut self, start: Instant, end: Instant) {
        self.host_copy_us = Some(end.duration_since(start).as_nanos() as f64 / 1000.0);
    }

    fn submitted(&mut self, core_mask: u32, start: Instant, end: Instant, done: bool) {
        let end = self.trace.us(end);
        self.submit = Some((core_mask, self.trace.us(start), end));
        self.done = done.then_some(end);
    }

    fn submit_failed(&mut self, core_mask: u32, start: Instant) {
        self.submitted(core_mask, start, Instant::now(), false);
    }

    fn waited(&mut self, start: Instant, end: Instant, done: bool) {
        self.wait_start = Some(self.trace.us(start));
        self.done = done.then(|| self.trace.us(end));
    }
}

impl Drop for TracedDispatch<'_> {
    fn drop(&mut self) {
        let Some((core_mask, t_submit, t_submit_ret)) = self.submit else {
            return;
        };
        let variant = if self.m_rows == 1 {
            self.shard.one_row_variant_name.as_deref()
        } else {
            self.shard
                .variant_for_rows(self.m_rows)
                .and_then(|variant| variant.name.as_deref())
        };
        let record = DispatchLine {
            kind: "dispatch",
            seq: self.trace.next_seq.fetch_add(1, Relaxed),
            phase: self.context.phase,
            token: self.context.token,
            site: self.site,
            name: &self.shard.name,
            mode: self.shard.exec_mode,
            core_mask,
            m_rows: self.m_rows,
            variant,
            in_bytes: self.input.bytes,
            out_bytes: self.output.bytes,
            t_dma_in_start: self.input.start(),
            t_dma_in_end: self.input.end(),
            t_imem_start: self.imem.map(|span| span[0]),
            t_imem_end: self.imem.map(|span| span[1]),
            t_submit,
            t_submit_ret,
            t_wait_start: self.wait_start,
            t_done: self.done,
            t_dma_out_start: self.output.start(),
            t_dma_out_end: self.output.end(),
            dma_in_intervals: self.input.split_intervals(),
            dma_out_intervals: self.output.split_intervals(),
            host_copy_us: self.host_copy_us,
        };
        self.trace.write_line(&record);
    }
}
