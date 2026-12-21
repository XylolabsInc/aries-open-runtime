// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use std::fs::OpenOptions;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use aries_mxq::CoreMode;
use serde::Serialize;

use super::{ResidentSubgraph, m1_probe::M1Capture, runtime_build_info};
use crate::pack_probe::ProbeDispatch;

/// The phase recorded for a token step in the dispatch trace.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum DispatchPhase {
    /// Processing prompt tokens for generation.
    #[default]
    Prefill,
    /// Advancing autoregressive generation.
    Decode,
    /// Evaluating prompt logits.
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

const QUEUE_CAPACITY: usize = 1024;
const SHUTDOWN_WAIT: Duration = Duration::from_millis(100);
const WARNING_WAIT: Duration = Duration::from_millis(10);

/// How long dropping a trace file waits for its writer, then for the warning that it did not
/// finish.
#[derive(Clone, Copy)]
struct ShutdownWait {
    writer: Duration,
    warning: Duration,
}

impl ShutdownWait {
    /// [`SHUTDOWN_WAIT`] in all.
    const BOUNDED: Self = Self {
        writer: SHUTDOWN_WAIT.saturating_sub(WARNING_WAIT),
        warning: WARNING_WAIT,
    };

    /// Unit tests read complete files back, so on a loaded host they must not give up on a writer
    /// that is only waiting for a CPU. Tests with a blocked writer set their own bound.
    #[cfg(test)]
    const PATIENT: Self = Self {
        writer: Duration::from_secs(120),
        warning: Duration::from_secs(120),
    };
}

#[derive(Default)]
struct WriterState {
    enabled: AtomicBool,
    dropped: AtomicU64,
}

struct Writer {
    records: SyncSender<Vec<u8>>,
    // Drop takes the receiver by value. The mutex keeps the producer Sync.
    completion: Mutex<Receiver<()>>,
}

/// The producer for an exclusively created trace file, ready for the runner to send its header.
pub(crate) struct DispatchTraceFile {
    path: PathBuf,
    writer: Option<Writer>,
    state: Arc<WriterState>,
    shutdown_wait: ShutdownWait,
}

impl DispatchTraceFile {
    /// Exclusive creation rejects pre-existing entries, including FIFOs and links. A regular file
    /// can still stall under writeback or on a network mount, so hand it to the writer thread.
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
        Self::start(path.to_owned(), file)
    }

    #[cfg(test)]
    pub(super) fn with_writer(path: PathBuf, writer: impl Write + Send + 'static) -> Self {
        Self::start(path, writer).unwrap()
    }

    /// [`Self::with_writer`] for a writer the test blocks: shutdown gives up on it after the
    /// production bound, but waits for its warning however long that takes to be scheduled.
    #[cfg(test)]
    pub(super) fn with_blocked_writer(path: PathBuf, writer: impl Write + Send + 'static) -> Self {
        let mut file = Self::with_writer(path, writer);
        file.shutdown_wait.writer = ShutdownWait::BOUNDED.writer;
        file
    }

    fn start(path: PathBuf, sink: impl Write + Send + 'static) -> io::Result<Self> {
        let (records, pending) = mpsc::sync_channel(QUEUE_CAPACITY);
        let (finished, completion) = mpsc::channel();
        let state = Arc::new(WriterState::default());
        let writer_state = state.clone();
        let writer_path = path.clone();
        let thread = thread::Builder::new()
            .name("aries-dispatch-trace".into())
            .spawn(move || {
                let mut writer = BufWriter::new(sink);
                if let Err(err) = write_records(&mut writer, &pending, &writer_state.dropped) {
                    writer_state.enabled.store(false, Relaxed);
                    drop(pending);
                    // Discard the buffered data so drop cannot retry the failed write.
                    drop(writer.into_parts());
                    warn(&writer_path, format_args!("disabled: {err}"));
                } else {
                    drop(pending);
                    drop(writer);
                }
                let _ = finished.send(());
            })
            .map_err(|err| {
                io::Error::new(
                    err.kind(),
                    format!(
                        "cannot start dispatch trace writer for {}: {err}",
                        path.display()
                    ),
                )
            })?;
        // Writer I/O completion is sufficient. Joining the thread would also wait for its
        // thread-local destructors, which can block after the last flush has returned.
        drop(thread);
        Ok(Self {
            path,
            writer: Some(Writer {
                records,
                completion: Mutex::new(completion),
            }),
            state,
            #[cfg(not(test))]
            shutdown_wait: ShutdownWait::BOUNDED,
            #[cfg(test)]
            shutdown_wait: ShutdownWait::PATIENT,
        })
    }

    fn enqueue(&self, record: &impl Serialize) {
        let Some(writer) = &self.writer else {
            return;
        };
        let dropped = match serde_json::to_vec(record) {
            Ok(mut line) => {
                line.push(b'\n');
                // Keep queued records in order and drop the incoming record if the queue is full.
                matches!(writer.records.try_send(line), Err(TrySendError::Full(_)))
            }
            Err(_) => true,
        };
        if dropped {
            self.state.dropped.fetch_add(1, Relaxed);
        }
    }
}

impl Drop for DispatchTraceFile {
    fn drop(&mut self) {
        let Some(Writer {
            records,
            completion,
        }) = self.writer.take()
        else {
            return;
        };
        drop(records);
        let Ok(completion) = completion.into_inner() else {
            return;
        };
        let ShutdownWait {
            writer: writer_wait,
            warning: warning_wait,
        } = self.shutdown_wait;
        let deadline = Instant::now() + writer_wait + warning_wait;
        if completion.recv_timeout(writer_wait) == Err(mpsc::RecvTimeoutError::Timeout) {
            // Give short-lived callers time to emit the warning even though stderr can block.
            let path = std::mem::take(&mut self.path);
            let (warned, warning) = mpsc::channel();
            let _ = thread::Builder::new()
                .name("aries-dispatch-trace-warning".into())
                .spawn(move || {
                    warn(
                        &path,
                        format_args!(
                            "writer did not finish within {} ms",
                            writer_wait.as_millis()
                        ),
                    );
                    let _ = warned.send(());
                });
            let _ = warning.recv_timeout(deadline.saturating_duration_since(Instant::now()));
        }
    }
}

fn write_records(
    writer: &mut impl Write,
    records: &Receiver<Vec<u8>>,
    dropped: &AtomicU64,
) -> io::Result<()> {
    // A failed load can leave the file empty. Once the header arrives, drain until the producer
    // goes away. Flush the header and each batch of available records for live readers.
    let Ok(header) = records.recv() else {
        return Ok(());
    };
    writer.write_all(&header)?;
    writer.flush()?;
    while let Ok(line) = records.recv() {
        writer.write_all(&line)?;
        for line in records.try_iter() {
            writer.write_all(&line)?;
        }
        writer.flush()?;
    }
    serde_json::to_writer(
        &mut *writer,
        &serde_json::json!({ "kind": "summary", "dropped_records": dropped.load(Relaxed) }),
    )?;
    writer.write_all(b"\n")?;
    writer.flush()
}

fn warn(path: &Path, message: impl std::fmt::Display) {
    let _ = writeln!(
        io::stderr().lock(),
        "warning: dispatch trace {} {message}",
        path.display()
    );
}

enum Sink {
    Jsonl(DispatchTraceFile),
    // A probe must observe every submit, even on an error or a full writer queue.
    Probe(Arc<Mutex<M1Capture>>),
}

pub(super) struct DispatchTrace {
    sink: Sink,
    load_start: Instant,
    modes: AtomicU32,
    next_seq: AtomicU64,
}

impl DispatchTrace {
    pub(super) fn new(file: DispatchTraceFile, load_start: Instant) -> Self {
        Self::with_sink(Sink::Jsonl(file), load_start)
    }

    pub(super) fn probe(capture: Arc<Mutex<M1Capture>>) -> Self {
        Self::with_sink(Sink::Probe(capture), Instant::now())
    }

    fn with_sink(sink: Sink, load_start: Instant) -> Self {
        Self {
            sink,
            load_start,
            modes: AtomicU32::new(0),
            next_seq: AtomicU64::new(0),
        }
    }

    pub(super) fn m1_probe(&self) -> Option<&Mutex<M1Capture>> {
        match &self.sink {
            Sink::Probe(capture) => Some(capture),
            Sink::Jsonl(_) => None,
        }
    }

    pub(super) fn note_mode(&self, mode: CoreMode) {
        self.modes.fetch_or(1 << mode.mode_nibble(), Relaxed);
    }

    pub(super) fn write_header(&self, pack: &Path) {
        let Sink::Jsonl(file) = &self.sink else {
            return;
        };
        let modes = self.modes.load(Relaxed);
        let mode = if modes.is_power_of_two() {
            CoreMode::from_mode_nibble(modes.trailing_zeros()).map(|mode| mode.to_string())
        } else {
            Some("mixed".to_owned())
        };
        file.state.enabled.store(true, Relaxed);
        file.enqueue(&serde_json::json!({
            "kind": "header",
            "runtime_commit": runtime_build_info().1,
            "pack": pack.to_string_lossy(),
            "exec_mode": mode,
            "clock": "monotonic_us_since_load",
        }));
    }

    pub(super) fn is_enabled(&self) -> bool {
        match &self.sink {
            Sink::Jsonl(file) => file.state.enabled.load(Relaxed),
            Sink::Probe(_) => true,
        }
    }

    fn enqueue(&self, line: &impl Serialize) {
        if let Sink::Jsonl(file) = &self.sink {
            file.enqueue(line);
        }
    }

    fn us(&self, time: Instant) -> f64 {
        time.saturating_duration_since(self.load_start).as_nanos() as f64 / 1000.0
    }

    /// Record a transfer that a second prefill slot made outside any dispatch record.
    pub(super) fn slot_transfer(&self, context: TraceContext, transfer: SlotTransfer<'_>) {
        let [start, end] = transfer.span;
        self.enqueue(&SlotDmaLine {
            kind: "slot_dma",
            phase: context.phase,
            token: context.token,
            slot: transfer.slot,
            dir: transfer.dir,
            name: transfer.name,
            m_rows: transfer.m_rows,
            bytes: transfer.bytes,
            t_start: self.us(start),
            t_end: self.us(end),
        });
    }
}

/// Direction of a [`SlotTransfer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum SlotDir {
    /// A staged input uploaded before its dispatch is launched.
    In,
    /// A dispatch output left in its slot and read before the next host phase.
    Out,
}

/// A transfer of one prompt chunk's arena slot made outside the dispatch it belongs to.
pub(super) struct SlotTransfer<'a> {
    pub(super) dir: SlotDir,
    pub(super) slot: usize,
    /// First shard of the projection whose dispatch reads or wrote the bytes.
    pub(super) name: &'a str,
    pub(super) m_rows: usize,
    pub(super) bytes: usize,
    pub(super) span: [Instant; 2],
}

#[derive(Serialize)]
struct SlotDmaLine<'a> {
    kind: &'static str,
    phase: DispatchPhase,
    token: usize,
    slot: usize,
    dir: SlotDir,
    name: &'a str,
    m_rows: usize,
    bytes: usize,
    t_start: f64,
    t_end: f64,
}

/// The disabled implementation compiles out timing bookkeeping at every I/O hook.
pub(super) trait DispatchRecorder {
    #[inline(always)]
    fn m1_probe(&self) -> Option<&Mutex<M1Capture>> {
        None
    }
    #[inline(always)]
    fn dma_in(&mut self, _start: Instant, _end: Instant, _bytes: usize) {}
    #[inline(always)]
    fn imem(&mut self, _start: Instant, _end: Instant) {}
    #[inline(always)]
    fn dma_out(&mut self, _start: Instant, _end: Instant, _bytes: usize) {}
    #[inline(always)]
    fn host_copy(&mut self, _start: Instant, _end: Instant) {}
    #[inline(always)]
    fn submitted(&mut self, _core_mask: u32, _start: Instant, _end: Instant, _done: bool) {}
    #[inline(always)]
    fn submit_failed(&mut self, _core_mask: u32, _start: Instant) {}
    #[inline(always)]
    fn waited(&mut self, _start: Instant, _end: Instant, _done: bool) {}
    #[inline(always)]
    fn done_seen(&mut self, _at: Instant) {}
    #[inline(always)]
    fn slot(&mut self, _slot: usize) {}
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
    slot: usize,
    site: &'static str,
    name: &'a str,
    mode: CoreMode,
    core_mask: u32,
    m_rows: usize,
    variant: Option<&'a str>,
    variant_id: Option<u32>,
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
    /// `ARIES_DONE_POLL=1`: when the host saw every started core's done bit flip. `t_done` is
    /// then the end of the confirming wait, after the output read.
    #[serde(skip_serializing_if = "Option::is_none")]
    t_done_seen: Option<f64>,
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
    probe_start: Option<Instant>,
    context: TraceContext,
    site: &'static str,
    shard: &'a ResidentSubgraph,
    m_rows: usize,
    slot: usize,
    input: Transfer,
    imem: Option<[f64; 2]>,
    output: Transfer,
    host_copy_us: Option<f64>,
    submit: Option<(u32, f64, f64)>,
    wait_start: Option<f64>,
    done: Option<f64>,
    done_seen: Option<f64>,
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
            probe_start: matches!(trace.sink, Sink::Probe(_)).then(Instant::now),
            context,
            site,
            shard,
            m_rows,
            slot: 0,
            input: Transfer::default(),
            imem: None,
            output: Transfer::default(),
            host_copy_us: None,
            submit: None,
            wait_start: None,
            done: None,
            done_seen: None,
        }
    }
}

impl DispatchRecorder for TracedDispatch<'_> {
    fn m1_probe(&self) -> Option<&Mutex<M1Capture>> {
        self.trace.m1_probe()
    }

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

    fn done_seen(&mut self, at: Instant) {
        self.done_seen = Some(self.trace.us(at));
    }

    fn slot(&mut self, slot: usize) {
        self.slot = slot;
    }
}

impl Drop for TracedDispatch<'_> {
    fn drop(&mut self) {
        let Some((core_mask, t_submit, t_submit_ret)) = self.submit else {
            return;
        };
        let variant = if self.m_rows == 1 {
            self.shard.one_row_variant.as_ref()
        } else {
            self.shard
                .variant_for_rows(self.m_rows)
                .and_then(|variant| variant.trace_variant.as_ref())
        };
        let record = DispatchLine {
            kind: "dispatch",
            seq: self.trace.next_seq.fetch_add(1, Relaxed),
            phase: self.context.phase,
            token: self.context.token,
            slot: self.slot,
            site: self.site,
            name: &self.shard.name,
            mode: self.shard.exec_mode,
            core_mask,
            m_rows: self.m_rows,
            variant: variant.map(|variant| variant.name.as_str()),
            variant_id: variant.map(|variant| variant.id),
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
            t_done_seen: self.done_seen,
            t_dma_out_start: self.output.start(),
            t_dma_out_end: self.output.end(),
            dma_in_intervals: self.input.split_intervals(),
            dma_out_intervals: self.output.split_intervals(),
            host_copy_us: self.host_copy_us,
        };
        if let (Some(capture), Some(start)) = (self.m1_probe(), self.probe_start) {
            let dispatch = ProbeDispatch {
                name: record.name.to_owned(),
                // Legacy MXQv7 has only the one-row program and no @IVG variant name.
                variant: record.variant.unwrap_or("decode_m1").to_owned(),
                variant_id: record.variant_id,
                site: record.site,
                mode: record.mode,
                core_mask: record.core_mask,
                m_rows: record.m_rows,
                in_bytes: record.in_bytes,
                out_bytes: record.out_bytes,
                npu_us: ((record.t_submit_ret - record.t_submit) * 1e3).round() / 1e3,
                wall_us: start.elapsed().as_nanos() as f64 / 1e3,
            };
            capture.lock().unwrap().dispatches.push(dispatch);
        } else {
            self.trace.enqueue(&record);
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use std::sync::Mutex;

    pub(crate) struct MemoryWriter {
        pub(crate) block: Option<(mpsc::Sender<()>, Receiver<()>)>,
        pub(crate) bytes: Arc<Mutex<Vec<u8>>>,
    }

    impl Write for MemoryWriter {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if let Some((blocked, release)) = self.block.take() {
                let _ = blocked.send(());
                let _ = release.recv();
            }
            self.bytes.lock().unwrap().write(bytes)
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn lines(bytes: &[u8]) -> Vec<serde_json::Value> {
        std::str::from_utf8(bytes)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    #[test]
    fn full_dispatch_trace_queue_drops_and_counts_incoming_records() {
        let (blocked, writing) = mpsc::channel();
        let (release, resume) = mpsc::channel();
        let bytes = Arc::new(Mutex::new(Vec::new()));
        let trace = DispatchTrace::new(
            DispatchTraceFile::with_writer(
                "blocked.jsonl".into(),
                MemoryWriter {
                    block: Some((blocked, resume)),
                    bytes: bytes.clone(),
                },
            ),
            Instant::now(),
        );
        trace.write_header(Path::new("test.mxqpack"));
        writing.recv_timeout(Duration::from_secs(120)).unwrap();
        let (filled, done) = mpsc::channel();
        let producer = thread::spawn(move || {
            for seq in 0..QUEUE_CAPACITY + 3 {
                trace.enqueue(&serde_json::json!({ "seq": seq }));
            }
            filled.send(()).unwrap();
            trace
        });
        done.recv_timeout(Duration::from_secs(120))
            .expect("a full queue must return while the writer is blocked");
        release.send(()).unwrap();
        drop(producer.join().unwrap());

        let lines = lines(&bytes.lock().unwrap());
        assert_eq!(lines.len(), QUEUE_CAPACITY + 2);
        assert_eq!(lines[0]["kind"], "header");
        for (seq, line) in lines[1..=QUEUE_CAPACITY].iter().enumerate() {
            assert_eq!(line["seq"], seq);
        }
        assert_eq!(
            lines.last().unwrap(),
            &serde_json::json!({ "kind": "summary", "dropped_records": 3 })
        );
    }

    #[test]
    fn trace_shutdown_returns_while_writer_thread_local_cleanup_is_blocked() {
        struct BlockedCleanup {
            started: mpsc::Sender<()>,
            release: Receiver<()>,
        }

        impl Drop for BlockedCleanup {
            fn drop(&mut self) {
                let _ = self.started.send(());
                let _ = self.release.recv();
            }
        }

        thread_local! {
            static CLEANUP: std::cell::RefCell<Option<BlockedCleanup>> = const {
                std::cell::RefCell::new(None)
            };
        }

        struct WriterWithCleanup {
            inner: MemoryWriter,
            cleanup: Option<BlockedCleanup>,
        }

        impl Write for WriterWithCleanup {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                if let Some(cleanup) = self.cleanup.take() {
                    CLEANUP.with(|slot| slot.replace(Some(cleanup)));
                }
                self.inner.write(bytes)
            }

            fn flush(&mut self) -> io::Result<()> {
                self.inner.flush()
            }
        }

        let (started, cleanup) = mpsc::channel();
        let (release, resume) = mpsc::channel();
        let (returned, shutdown) = mpsc::channel();
        let bytes = Arc::new(Mutex::new(Vec::new()));
        let trace = DispatchTrace::new(
            DispatchTraceFile::with_writer(
                "blocked-cleanup.jsonl".into(),
                WriterWithCleanup {
                    inner: MemoryWriter {
                        block: None,
                        bytes: bytes.clone(),
                    },
                    cleanup: Some(BlockedCleanup {
                        started,
                        release: resume,
                    }),
                },
            ),
            Instant::now(),
        );
        trace.write_header(Path::new("test.mxqpack"));
        let closer = thread::spawn(move || {
            drop(trace);
            returned.send(()).unwrap();
        });

        let timeout = Duration::from_secs(120);
        cleanup
            .recv_timeout(timeout)
            .expect("writer entered thread-local cleanup");
        let finished = shutdown.recv_timeout(timeout);
        release.send(()).unwrap();
        closer.join().unwrap();
        finished.expect("trace shutdown returned while thread-local cleanup was blocked");
        let lines = lines(&bytes.lock().unwrap());
        assert_eq!(lines.len(), 2);
        assert_eq!(
            lines[1],
            serde_json::json!({ "kind": "summary", "dropped_records": 0 })
        );
    }

    #[test]
    fn trace_writer_closes_sink_before_signalling_completion() {
        struct BlockingClose {
            closing: mpsc::Sender<()>,
            release: Receiver<()>,
        }

        impl Write for BlockingClose {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                Ok(bytes.len())
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        impl Drop for BlockingClose {
            fn drop(&mut self) {
                let _ = self.closing.send(());
                let _ = self.release.recv();
            }
        }

        let (closing, started) = mpsc::channel();
        let (release, resume) = mpsc::channel();
        let mut file = DispatchTraceFile::with_writer(
            "blocked-close.jsonl".into(),
            BlockingClose {
                closing,
                release: resume,
            },
        );
        file.enqueue(&serde_json::json!({ "kind": "header" }));
        let Writer {
            records,
            completion,
        } = file.writer.take().unwrap();
        let completion = completion.into_inner().unwrap();
        drop(records);

        let timeout = Duration::from_secs(120);
        started.recv_timeout(timeout).unwrap();
        assert_eq!(completion.try_recv(), Err(mpsc::TryRecvError::Empty));
        release.send(()).unwrap();
        completion.recv_timeout(timeout).unwrap();
    }

    #[test]
    fn trace_shutdown_warns_before_process_exit() {
        const CHILD: &str = "ARIES_TEST_TRACE_TIMEOUT_CHILD";
        if std::env::var_os(CHILD).is_some() {
            let (blocked, writing) = mpsc::channel();
            let (_release, resume) = mpsc::channel();
            let file = DispatchTraceFile::with_blocked_writer(
                "blocked-exit.jsonl".into(),
                MemoryWriter {
                    block: Some((blocked, resume)),
                    bytes: Arc::default(),
                },
            );
            file.enqueue(&serde_json::json!({ "kind": "header" }));
            writing.recv_timeout(Duration::from_secs(120)).unwrap();
            drop(file);
            std::process::exit(0);
        }

        let module = module_path!().split_once("::").unwrap().1;
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .env(CHILD, "1")
            .args(["--exact", "--nocapture"])
            .arg(format!(
                "{module}::trace_shutdown_warns_before_process_exit"
            ))
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{stderr}");
        assert!(
            stderr.contains("warning: dispatch trace blocked-exit.jsonl writer did not finish"),
            "{stderr}"
        );
    }

    #[test]
    fn dispatch_trace_shutdown_drains_and_flushes() {
        let bytes = Arc::new(Mutex::new(Vec::new()));
        let trace = DispatchTrace::new(
            DispatchTraceFile::with_writer(
                "trace.jsonl".into(),
                MemoryWriter {
                    block: None,
                    bytes: bytes.clone(),
                },
            ),
            Instant::now(),
        );
        trace.write_header(Path::new("test.mxqpack"));
        let record = serde_json::json!({ "kind": "dispatch", "seq": 0 });
        trace.enqueue(&record);
        drop(trace);

        let lines = lines(&bytes.lock().unwrap());
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0]["kind"], "header");
        assert_eq!(lines[1], record);
        assert_eq!(
            lines[2],
            serde_json::json!({ "kind": "summary", "dropped_records": 0 })
        );
    }
}
