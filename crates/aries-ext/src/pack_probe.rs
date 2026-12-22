// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Per-projection silicon probe for `.mxqpack` LLM bundles.
//!
//! [`probe_pack_projections`] loads named projections with the same loader, shared I/O arena and
//! batched dispatch path as `pack-llm`, runs each on fixed pseudo-random input rows, and compares
//! the dequantized output with the CPU simulator bit for bit, and the raw output bytes with the
//! codes that give it. Before every dispatch the output region holds the bytewise complement of
//! those codes, so a byte the dispatch does not store fails the check. It stops at the first
//! mismatch or device error. Every dispatch is sequential (input DMA, submit, wait, output DMA)
//! unless [`ProbeOptions::dma_noise_bytes`] asks for host DMA into a separate scratch region
//! while the dispatch runs. For batched probes under [`PackBackend::Mock`] the first dispatch
//! is the reference, so a mock run checks the plumbing only.
//!
//! [`ProbeOptions::m1_stages`] runs the production one-row projection instead. It checks each
//! wave's readback before reuse. Its sole extra transfer per shard writes the complement
//! before input staging. MockDevice runs CpuSim on the staged bytes even on the first repeat.
//! Only Global8 decode is covered. Hybrid decode and `batched_gemm_v1` vision sidecars
//! are rejected before device work.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use aries_ioctl::{AriesDevice, CoreSelection, DmaDirection, LockCoreMode, MockDevice};
use aries_rt::{AriesRuntime, DdrAllocation, DdrKeepSwitch, PinnedHostBuffer};
use serde::Serialize;

use crate::archive::MxqPackArchive;
use crate::error::{ExtRuntimeError, Result};
use crate::pack_llm::m1_probe::M1Capture;
use crate::pack_llm::{
    BankAllocator, PackBackend, PlacementTrace, ShardedProj, SharedIoArena, fwht_blocks_inplace,
    load_sharded_proj, pack_batched_arena_requirements, parse_hadamard_max_block, record_placement,
    run_sharded_argmax, run_sharded_proj, run_sharded_proj_batched,
    run_sharded_proj_batched_overlap, text_arena_requirements, with_cpu_sim_device_order,
};

/// Options of [`probe_pack_projections`].
#[derive(Debug, Clone)]
pub struct ProbeOptions {
    /// `Device(path)` or `Mock`; `CpuSim` is the reference and cannot be probed.
    pub backend: PackBackend,
    /// Input rows per projection. The default path selects the smallest covering batched variant.
    pub rows: usize,
    /// Run the complete one-row decode projection, including all its shards (`seq` only).
    pub m1_stages: bool,
    /// Dispatch timeout in milliseconds (`0` = driver default).
    pub timeout_ms: u32,
    /// DDR banks for weight placement (as `pack-llm --banks`).
    pub num_banks: usize,
    /// Seed of the input rows.
    pub seed: u64,
    /// Sequential runs per projection, each compared with the reference.
    pub repeats: usize,
    /// Bytes of each scratch-region DMA transfer issued while a dispatch runs (`0` = none):
    /// host-to-device in `split_dma`, device-to-host in `split_dma_read`. Each such dispatch is
    /// also compared with the reference.
    pub dma_noise_bytes: usize,
    /// Scratch-region DMA transfers issued while each such dispatch runs (written in
    /// `split_dma`, read in `split_dma_read`).
    pub dma_noise_reps: usize,
    /// DDR bank of the scratch region (`None`: wherever the driver places it).
    pub scratch_bank: Option<usize>,
    /// Modes to run, in order, per projection and repeat: `seq` (input DMA, submit with wait,
    /// output DMA), `split` (submit, then wait), `split_dma` (submit, host DMA into the scratch
    /// region, then wait) and `split_dma_read` (submit, DMA reads of the scratch region checked
    /// against what was written there before the dispatch, then wait). The last two need
    /// `dma_noise_bytes` and `dma_noise_reps`.
    pub modes: Vec<String>,
    /// Directory of CPU reference outputs (`<name>.rows<R>.seed<S>.v3.ref`: a 72-byte header,
    /// then little-endian f32). When set, references are read from it instead of
    /// being computed, so a card window skips the CPU simulation. Files of an older format,
    /// including the unversioned `<name>.rows<R>.seed<S>.f32`, are refused.
    pub reference_dir: Option<PathBuf>,
    /// Only compute the CPU references and write them into `reference_dir`; no device is opened.
    pub write_reference: bool,
    /// When set, the first record that is not exact also writes its raw device output region,
    /// the expected raw codes and both dequantized rows into this directory, so a failure can be
    /// told apart (accumulator reset, pass-width decode, anything else) after the window.
    pub dump_failed_dir: Option<PathBuf>,
    /// `pack-llm` placement of the pack ([`crate::trace_pack_placement`]). When set, the arena is
    /// built with the runner's arguments, each projection is loaded at the allocator state the
    /// runner had (names must follow load order), and a projection whose uploads, addresses and
    /// IMEM boots do not hash to the runner's digest is not dispatched.
    pub placement: Option<PlacementTrace>,
}

/// One actual decode submit, in the same order and with the same names as the dispatch trace.
#[derive(Debug, Clone, Serialize)]
pub struct ProbeDispatch {
    /// First shard for a multi-core local wave.
    pub name: String,
    pub variant: String,
    pub variant_id: Option<u32>,
    pub site: &'static str,
    pub mode: aries_mxq::CoreMode,
    pub core_mask: u32,
    pub m_rows: usize,
    pub in_bytes: usize,
    pub out_bytes: usize,
    pub npu_us: f64,
    pub wall_us: f64,
}

/// A physical DDR region after relocation. Bank numbers are zero-based.
#[derive(Debug, Clone, Serialize)]
pub struct ProbeDdrRegion {
    pub addr: u64,
    pub bank: u64,
    pub bytes: usize,
}

/// One relocated bootstrap in dispatch order.
#[derive(Debug, Clone, Serialize)]
pub struct ProbeImem {
    pub core_seq: usize,
    pub addr: u64,
    pub bytes: usize,
    pub sha256: String,
}

/// The one-row I/O, weight and parameter destinations and IMEM boots of a loaded shard.
#[derive(Debug, Clone, Serialize)]
pub struct ProbeShardPlacement {
    pub name: String,
    pub input: ProbeDdrRegion,
    pub output: ProbeDdrRegion,
    pub weights: Vec<ProbeDdrRegion>,
    pub params: Vec<ProbeDdrRegion>,
    pub imem: Vec<ProbeImem>,
}

/// Result of one projection in one repeat and mode.
#[derive(Debug, Clone, Serialize)]
pub struct ProbeRecord {
    pub name: String,
    /// `seq`, `split`, `split_dma` or `split_dma_read` (see [`ProbeOptions::modes`]).
    pub mode: String,
    pub repeat: usize,
    pub rows: usize,
    pub k: usize,
    pub n: usize,
    /// Dispatch submit plus completion wait, as the runtime counts NPU time, in microseconds. In
    /// `split` modes the wait starts after the host work, so the dispatch's submit-to-completion
    /// time is `npu_us + host_work_us` whenever the wait was not zero.
    pub npu_us: f64,
    /// Host work run between submit and wait (`split` modes), in microseconds.
    pub host_work_us: f64,
    /// Whole projection call (input staging, DMA, dispatch, output DMA, dequant), in microseconds.
    pub wall_us: f64,
    /// Scratch-region bytes transferred during the dispatch (written in `split_dma`, read back
    /// in `split_dma_read`).
    pub dma_noise_bytes: usize,
    /// Both checks passed: no float and no raw byte differs.
    pub exact: bool,
    /// Dequantized outputs whose bits differ from the reference.
    pub mismatches: usize,
    pub max_abs: f32,
    /// Raw output bytes, at the offsets the readback reads, that differ from the codes giving
    /// the reference.
    pub raw_mismatches: usize,
    /// Decode waves only. Batched reports retain their original JSON shape.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub dispatches: Vec<ProbeDispatch>,
    /// Actual placement in shard order, including when no placement trace was supplied.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub placement: Vec<ProbeShardPlacement>,
    /// Bytes of output poison written during this repeat, including tile padding.
    /// Each attempted wave gets one complement write before input staging and submit.
    /// A production decode does not make these transfers.
    #[serde(skip_serializing_if = "is_zero")]
    pub poison_bytes: usize,
}

fn is_zero(v: &usize) -> bool {
    *v == 0
}

/// Report of [`probe_pack_projections`].
#[derive(Debug, Clone, Serialize)]
pub struct ProbeReport {
    pub pack: String,
    pub records: Vec<ProbeRecord>,
    /// The first mismatch or error, after which no further dispatch was issued.
    pub stopped: Option<String>,
    /// Physical address and length of the scratch DDR region `split_dma` writes into.
    pub scratch: Option<(u64, usize)>,
}

/// Tag at the start of every reference file.
const REF_MAGIC: [u8; 8] = *b"XPRBREF\0";
/// Reference format version. Version 1 files were bare f32 named `<name>.rows<R>.seed<S>.f32`;
/// version 2 added a header without the pack digest; version 3 adds it.
const REF_VERSION: u32 = 3;
/// File names of the earlier versions' references, `<name>.rows<R>.seed<S>` plus these.
const REF_OLD_SUFFIXES: [&str; 2] = [".f32", ".v2.ref"];
/// Header flag: the A8/O8 values round like the device path, `q * (out_scale * inv_ratio)`.
const REF_DEVICE_ORDER: u32 = 1;
/// Header length: tag, version, flags, rows, output width, seed and the pack digest.
const REF_HEADER_LEN: usize = 72;

/// The header a reference of `rows x n` values for input seed `seed` of the pack with digest
/// `pack` ([`pack_digest`]) must start with.
fn reference_header(rows: usize, n: usize, seed: u64, pack: &[u8; 32]) -> [u8; REF_HEADER_LEN] {
    let mut h = [0u8; REF_HEADER_LEN];
    h[..8].copy_from_slice(&REF_MAGIC);
    h[8..12].copy_from_slice(&REF_VERSION.to_le_bytes());
    h[12..16].copy_from_slice(&REF_DEVICE_ORDER.to_le_bytes());
    h[16..24].copy_from_slice(&(rows as u64).to_le_bytes());
    h[24..32].copy_from_slice(&(n as u64).to_le_bytes());
    h[32..40].copy_from_slice(&seed.to_le_bytes());
    h[40..72].copy_from_slice(pack);
    h
}

/// SHA-256 over the name, content SHA-256 and length of every pack entry in manifest order: it
/// changes with any entry's bytes, and costs no read of the payload.
fn pack_digest(reader: &MxqPackArchive) -> [u8; 32] {
    let mut buf = Vec::new();
    for e in &reader.manifest().entries {
        for part in [e.name.as_bytes(), e.sha256.as_bytes()] {
            buf.extend_from_slice(&(part.len() as u64).to_le_bytes());
            buf.extend_from_slice(part);
        }
        buf.extend_from_slice(&e.raw_len.to_le_bytes());
    }
    crate::archive::sha256_bytes(&buf)
}

/// A zeroed `Vec<f32>` of `len`, or an error instead of an abort when it cannot be allocated.
fn try_zeroed(len: usize, what: &str) -> Result<Vec<f32>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|e| ExtRuntimeError::Validation(format!("{what}: {len} values: {e}")))?;
    v.resize(len, 0.0);
    Ok(v)
}

/// The probe's default one-row input, shared with `pack-cores`.
pub(crate) fn probe_input(k: usize) -> Result<Vec<f32>> {
    input_rows(1, k, 20_261_219)
}

fn input_rows(rows: usize, k: usize, seed: u64) -> Result<Vec<f32>> {
    let len = rows
        .checked_mul(k)
        .ok_or_else(|| ExtRuntimeError::Validation(format!("{rows} x {k} input overflows")))?;
    let mut v = try_zeroed(len, "probe input")?;
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    for x in &mut v {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *x = ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 4.0;
    }
    Ok(v)
}

/// Reference file name for projection `name`. Used only with a reference directory: projection
/// names come from the command line, so only plain names are accepted there (no separators, no
/// leading dot).
fn reference_file_name(name: &str, rows: usize, seed: u64) -> Result<String> {
    Ok(format!(
        "{}.v{REF_VERSION}.ref",
        legacy_reference_stem(name, rows, seed)?
    ))
}

/// `<name>.rows<R>.seed<S>`, after checking the name; version 1 files added `.f32`.
fn legacy_reference_stem(name: &str, rows: usize, seed: u64) -> Result<String> {
    let plain = !name.is_empty()
        && !name.starts_with('.')
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'));
    if !plain {
        return Err(ExtRuntimeError::Validation(format!(
            "projection name {name:?} is not a plain file name"
        )));
    }
    Ok(format!("{name}.rows{rows}.seed{seed}"))
}

/// The reference directory, opened once. Every reference is opened relative to it, without
/// following a link at its name and without blocking on a FIFO, so a name can neither leave the
/// directory nor stall the probe.
struct RefDir {
    fd: std::os::fd::OwnedFd,
    path: PathBuf,
}

fn c_name(name: &str) -> Result<std::ffi::CString> {
    std::ffi::CString::new(name)
        .map_err(|_| ExtRuntimeError::Validation(format!("{name:?}: NUL in file name")))
}

// The descriptor-relative calls std does not offer; every unsafe block states its contract.
#[allow(unsafe_code)]
impl RefDir {
    fn open(path: &Path) -> Result<Self> {
        use std::os::fd::FromRawFd;
        use std::os::unix::ffi::OsStrExt;
        let c = std::ffi::CString::new(path.as_os_str().as_bytes())
            .map_err(|_| ExtRuntimeError::Validation(format!("{}: NUL in path", path.display())))?;
        // SAFETY: `c` is a valid NUL-terminated path; the returned descriptor is owned below.
        let fd = unsafe {
            libc::open(
                c.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        // SAFETY: `fd` is a fresh descriptor this function owns.
        let fd = unsafe { std::os::fd::OwnedFd::from_raw_fd(fd) };
        Ok(Self {
            fd,
            path: path.to_path_buf(),
        })
    }

    fn openat(&self, name: &str, flags: libc::c_int, mode: libc::c_uint) -> Result<std::fs::File> {
        use std::os::fd::{AsRawFd, FromRawFd};
        let c = c_name(name)?;
        // SAFETY: the directory descriptor is open for `self`'s lifetime and `c` is a valid
        // NUL-terminated name; the returned descriptor is owned by the `File` below.
        let fd = unsafe {
            libc::openat(
                self.fd.as_raw_fd(),
                c.as_ptr(),
                flags | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                mode,
            )
        };
        if fd < 0 {
            let e = std::io::Error::last_os_error();
            return Err(ExtRuntimeError::Validation(format!(
                "{}/{name}: {e}",
                self.path.display()
            )));
        }
        // SAFETY: `fd` is a fresh descriptor this function owns.
        Ok(unsafe { std::fs::File::from_raw_fd(fd) })
    }

    /// Whether `name` exists in the directory (without following a link at it).
    fn exists(&self, name: &str) -> bool {
        use std::os::fd::AsRawFd;
        let Ok(c) = c_name(name) else {
            return false;
        };
        // SAFETY: valid directory descriptor, NUL-terminated name and a zeroed stat buffer.
        unsafe {
            let mut st: libc::stat = std::mem::zeroed();
            libc::fstatat(
                self.fd.as_raw_fd(),
                c.as_ptr(),
                &mut st,
                libc::AT_SYMLINK_NOFOLLOW,
            ) == 0
        }
    }

    fn unlink(&self, name: &str) {
        use std::os::fd::AsRawFd;
        if let Ok(c) = c_name(name) {
            // SAFETY: valid descriptor and NUL-terminated name; failure only leaves a file.
            unsafe { libc::unlinkat(self.fd.as_raw_fd(), c.as_ptr(), 0) };
        }
    }

    /// Read `name` as `header` followed by exactly `len` little-endian f32 values. A file with
    /// another header (an older format or version, or other rows, width or seed) is refused.
    fn read_f32(&self, name: &str, header: &[u8], len: usize) -> Result<Vec<f32>> {
        use std::io::Read;
        let want = len
            .checked_mul(4)
            .and_then(|b| b.checked_add(header.len()))
            .ok_or_else(|| {
                ExtRuntimeError::Validation(format!("{name}: reference size overflows"))
            })?;
        let mut f = self.openat(name, libc::O_RDONLY | libc::O_NONBLOCK, 0)?;
        let meta = f.metadata()?;
        if !meta.is_file() || meta.len() != want as u64 {
            return Err(ExtRuntimeError::Validation(format!(
                "{}/{name}: {} bytes, expected a regular file of {want}; delete it, then \
                 regenerate it with --write-reference",
                self.path.display(),
                meta.len()
            )));
        }
        let mut got = vec![0u8; header.len()];
        f.read_exact(&mut got)?;
        if got != header {
            return Err(ExtRuntimeError::Validation(format!(
                "{}/{name}: header {} is not {} (format, version {REF_VERSION}, device multiply \
                 order, rows, width, seed, pack digest); delete it, then regenerate it with \
                 --write-reference",
                self.path.display(),
                hex(&got),
                hex(header)
            )));
        }
        let mut out = try_zeroed(len, name)?;
        let mut chunk = vec![0u8; 1 << 16];
        let mut done = 0usize;
        while done < len {
            let n = (len - done).min(chunk.len() / 4);
            f.read_exact(&mut chunk[..n * 4])?;
            for (dst, src) in out[done..done + n]
                .iter_mut()
                .zip(chunk[..n * 4].as_chunks::<4>().0)
            {
                *dst = f32::from_le_bytes(*src);
            }
            done += n;
        }
        Ok(out)
    }

    /// Write `header` and then `values` to `name`: into a fresh temporary file first, synced,
    /// then published under `name` with a hard link that fails if `name` exists. Nothing is ever
    /// overwritten, and a failed write leaves neither a partial reference nor the temporary file.
    fn write_f32(&self, name: &str, header: &[u8], values: &[f32]) -> Result<()> {
        use std::io::Write;
        use std::os::fd::AsRawFd;
        // A temporary name of its own for every write (process id and a process-wide counter),
        // created exclusively; only this write ever unlinks it.
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let mut tries = 0u32;
        let (tmp, mut f) = loop {
            let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            tries += 1;
            let tmp = format!(".{name}.tmp{}.{n}", std::process::id());
            match self.openat(
                name_ok(&tmp)?,
                libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL,
                0o644,
            ) {
                Ok(f) => break (tmp, f),
                // A name left by an earlier crash: take the next one.
                Err(_) if tries < 64 && self.exists(&tmp) => continue,
                Err(e) => return Err(e),
            }
        };
        let res = (|| -> Result<()> {
            f.write_all(header)?;
            let mut chunk = Vec::with_capacity(1 << 16);
            for part in values.chunks((1 << 16) / 4) {
                chunk.clear();
                chunk.extend(part.iter().flat_map(|v| v.to_le_bytes()));
                f.write_all(&chunk)?;
            }
            f.sync_all()?;
            let (t, n) = (c_name(&tmp)?, c_name(name)?);
            let d = self.fd.as_raw_fd();
            // SAFETY: valid directory descriptor and NUL-terminated names.
            if unsafe { libc::linkat(d, t.as_ptr(), d, n.as_ptr(), 0) } != 0 {
                let e = std::io::Error::last_os_error();
                return Err(ExtRuntimeError::Validation(format!(
                    "{}/{name}: {e}",
                    self.path.display()
                )));
            }
            // Make the published name durable.
            // SAFETY: valid directory descriptor.
            if unsafe { libc::fsync(d) } != 0 {
                return Err(std::io::Error::last_os_error().into());
            }
            Ok(())
        })();
        self.unlink(&tmp);
        res
    }
}

/// `name` itself, after checking it has no separator (the temporary name embeds a reference
/// name that was checked already).
fn name_ok(name: &str) -> Result<&str> {
    if name.contains('/') || name.contains('\0') {
        return Err(ExtRuntimeError::Validation(format!(
            "{name:?}: not a file name"
        )));
    }
    Ok(name)
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn compare(reference: &[f32], got: &[f32]) -> (usize, f32) {
    let mut mismatches = 0usize;
    let mut max_abs = 0.0f32;
    for (a, b) in reference.iter().zip(got) {
        if a.to_bits() != b.to_bits() {
            mismatches += 1;
            let d = (a - b).abs();
            if d.is_nan() || d > max_abs {
                max_abs = if d.is_nan() { f32::INFINITY } else { d };
            }
        }
    }
    (mismatches, max_abs)
}

struct ProbeInput {
    k: usize,
    n: usize,
    x: Vec<f32>,
    cpu_ref: Vec<f32>,
    // Retain the simulator weights only for MockDevice's compute hook.
    mock_proj: Option<ShardedProj>,
    placement: Vec<ProbeShardPlacement>,
}

/// One complete production projection per repeat. The trace checks raw bytes in the
/// readback loop. Compare the assembled row here, or just the checked prefix on failure.
#[allow(clippy::too_many_arguments)]
fn probe_m1_repeats(
    name: &str,
    proj: &ShardedProj,
    input: &ProbeInput,
    opts: &ProbeOptions,
    dev: &Arc<dyn AriesDevice>,
    io: &mut SharedIoArena,
    capture: &Mutex<M1Capture>,
    report: &mut ProbeReport,
) -> Result<()> {
    let x = &input.x;
    let n = proj.output_n();
    for repeat in 0..opts.repeats {
        let mut got = try_zeroed(n, name)?;
        let mut npu_ns = 0;
        let t_call = Instant::now();
        let result = if name == "lm_head" {
            run_sharded_argmax::<true>(
                proj,
                x,
                &opts.backend,
                Some(dev),
                Some(io),
                opts.timeout_ms,
                &mut got,
                &mut npu_ns,
            )
            .map(|_| ())
        } else {
            run_sharded_proj::<true>(
                proj,
                x,
                &opts.backend,
                Some(dev),
                Some(io),
                opts.timeout_ms,
                &mut got,
                &mut npu_ns,
            )
        };
        let wall_us = t_call.elapsed().as_nanos() as f64 / 1e3;
        let mut trace = capture.lock().unwrap();
        let checked = std::mem::take(&mut trace.checked);
        let (mismatches, max_abs) = compare(&trace.reference[..checked], &got[..checked]);
        let raw_mismatches = std::mem::take(&mut trace.raw_mismatches);
        let exact = result.is_ok() && checked == n && mismatches == 0 && raw_mismatches == 0;
        report.records.push(ProbeRecord {
            name: name.to_owned(),
            mode: "seq".into(),
            repeat,
            rows: 1,
            k: x.len(),
            n,
            npu_us: npu_ns as f64 / 1e3,
            host_work_us: 0.0,
            wall_us,
            dma_noise_bytes: 0,
            exact,
            mismatches,
            max_abs,
            raw_mismatches,
            dispatches: std::mem::take(&mut trace.dispatches),
            placement: input.placement.clone(),
            poison_bytes: std::mem::take(&mut trace.poison_bytes),
        });
        let failed = trace.failed.take();
        if !exact {
            if let (Some(dir), Some(f)) = (&opts.dump_failed_dir, failed) {
                let stem = format!("{name}.m1.r{repeat}.{}", f.shard);
                if let Err(e) =
                    dump_failed_record(dir, &stem, &f.raw, &f.expected_raw, &f.got, &f.want)
                {
                    eprintln!("pack-probe: could not dump {stem}: {e}");
                }
            }
            let why = result.err().map_or_else(
                || format!("checked {checked}/{n} outputs, {mismatches} differ from CpuSim"),
                |e| e.to_string(),
            );
            report.stopped = Some(format!("{name} seq r{repeat}: {why}"));
            break;
        }
    }
    Ok(())
}

/// Probe `names` (projection base names, e.g. `layer_00_qkv_proj`) of `pack`. See the module
/// docs.
pub fn probe_pack_projections(
    pack: &Path,
    names: &[String],
    opts: &ProbeOptions,
) -> Result<ProbeReport> {
    probe_with_mock(pack, names, opts, || {
        let mock = Arc::new(MockDevice::new());
        (mock.clone(), mock)
    })
}

// Keep the mock's compute hook on its actual memory, even when a test wraps the device
// to log transfers or fail a submit.
pub(crate) fn probe_with_mock(
    pack: &Path,
    names: &[String],
    opts: &ProbeOptions,
    open_mock: impl FnOnce() -> (Arc<MockDevice>, Arc<dyn AriesDevice>),
) -> Result<ProbeReport> {
    probe_with_inputs(pack, names, opts, open_mock, |_, k| {
        input_rows(opts.rows, k, opts.seed)
    })
}

// Equivalence tests replay actual runner activations at the same boundary as input_rows.
pub(crate) fn probe_with_inputs(
    pack: &Path,
    names: &[String],
    opts: &ProbeOptions,
    open_mock: impl FnOnce() -> (Arc<MockDevice>, Arc<dyn AriesDevice>),
    mut make_input: impl FnMut(&str, usize) -> Result<Vec<f32>>,
) -> Result<ProbeReport> {
    if matches!(opts.backend, PackBackend::CpuSim) {
        return Err(ExtRuntimeError::Validation(
            "probe needs a device or mock backend; CpuSim is the reference".into(),
        ));
    }
    if opts.rows == 0 || opts.repeats == 0 || opts.modes.is_empty() {
        return Err(ExtRuntimeError::Validation(
            "rows, repeats and modes must be non-empty".into(),
        ));
    }
    if opts.m1_stages && (opts.rows != 1 || opts.modes != ["seq"]) {
        return Err(ExtRuntimeError::Validation(
            "--m1-stages requires --rows 1 and --modes seq".into(),
        ));
    }
    if opts.m1_stages
        && (opts.dma_noise_bytes != 0 || opts.dma_noise_reps != 0 || opts.scratch_bank.is_some())
    {
        return Err(ExtRuntimeError::Validation(
            "--m1-stages does not support --dma-noise-bytes, --dma-noise-reps or --scratch-bank"
                .into(),
        ));
    }
    for m in &opts.modes {
        match m.as_str() {
            "seq" | "split" => {}
            "split_dma" | "split_dma_read"
                if opts.dma_noise_bytes > 0 && opts.dma_noise_reps > 0 => {}
            "split_dma" | "split_dma_read" => {
                return Err(ExtRuntimeError::Validation(format!(
                    "{m} needs dma_noise_bytes > 0 and dma_noise_reps > 0"
                )));
            }
            other => {
                return Err(ExtRuntimeError::Validation(format!(
                    "unknown probe mode {other:?}"
                )));
            }
        }
    }
    // The allocator clamps the bank count to 1..=8; check against what it will use.
    let banks = opts.num_banks.clamp(1, 8);
    if let Some(b) = opts.scratch_bank
        && b >= banks
    {
        return Err(ExtRuntimeError::Validation(format!(
            "scratch bank {b} is not one of the {banks} banks the allocator uses"
        )));
    }
    if opts.write_reference && opts.reference_dir.is_none() {
        return Err(ExtRuntimeError::Validation(
            "write_reference needs reference_dir".into(),
        ));
    }
    const MAX_SCRATCH_TRANSFER: usize = 1 << 30;
    if opts
        .dma_noise_bytes
        .checked_mul(opts.dma_noise_reps)
        .is_none_or(|t| t > MAX_SCRATCH_TRANSFER)
    {
        return Err(ExtRuntimeError::Validation(format!(
            "scratch transfers per dispatch exceed {MAX_SCRATCH_TRANSFER} bytes"
        )));
    }
    let ref_dir = opts
        .reference_dir
        .as_deref()
        .map(RefDir::open)
        .transpose()?;
    // Names are restricted only where they become file names.
    let file_names = names
        .iter()
        .map(|n| {
            if ref_dir.is_some() {
                let stem = legacy_reference_stem(n, opts.rows, opts.seed)?;
                Ok(Some((
                    reference_file_name(n, opts.rows, opts.seed)?,
                    REF_OLD_SUFFIXES.map(|s| format!("{stem}{s}")),
                )))
            } else {
                Ok(None)
            }
        })
        .collect::<Result<Vec<_>>>()?;
    let reader = MxqPackArchive::open(pack)?;
    crate::pack_llm::check_pack_relocs(&reader, &opts.backend)?;
    let digest = pack_digest(&reader);
    // MmExec::run_batch applies the optional block rotation to each incoming row.
    let (mm_block, mm_arena) = if opts.m1_stages
        && reader
            .manifest()
            .find_entry("gemma4_mm_config.json")
            .is_some()
    {
        let cfg: serde_json::Value =
            serde_json::from_slice(&reader.read_entry("gemma4_mm_config.json")?)
                .map_err(|e| ExtRuntimeError::Validation(format!("gemma4_mm_config.json: {e}")))?;
        if cfg["mm_kind"] != "gemma4_vision" {
            return Err(ExtRuntimeError::Validation(format!(
                "--m1-stages: untested Gemma 4 sidecar {}, expected gemma4_vision",
                cfg["mm_kind"]
            )));
        }
        // Multi-row images can select a common prefill variant instead of M=1.
        // The probe has no image context to reproduce that selection.
        if reader.has_required_feature(crate::archive::FEATURE_BATCHED_GEMM_V1) {
            return Err(ExtRuntimeError::Validation(
                "--m1-stages: batched_gemm_v1 vision packs can dispatch multiple rows together. Only decode-only vision packs are supported".into(),
            ));
        }
        (
            parse_hadamard_max_block(&reader)?,
            Some(crate::pack_mm::mm_arena_requirements(&reader)?),
        )
    } else {
        (0, None)
    };
    // References use the same input-sharing policy as the device run, which sets the A16 guard
    // of shards that share an input.
    let shared_io = opts
        .placement
        .as_ref()
        .and_then(|t| t.arena)
        .is_none_or(|a| a.shared_io);

    let keep_mock_proj =
        opts.m1_stages && !opts.write_reference && matches!(opts.backend, PackBackend::Mock);
    // CPU reference for every projection first, so no device work starts on a bad name. Its
    // A8/O8 outputs round like the device path, which the comparison is made against.
    let mut prepare = || -> Result<Vec<_>> {
        let mut reference = Vec::with_capacity(names.len());
        let mut alloc = BankAllocator::new(opts.num_banks);
        for (name, files) in names.iter().zip(&file_names) {
            let proj = load_sharded_proj(
                &reader,
                name,
                &PackBackend::CpuSim,
                None,
                &mut alloc,
                None,
                shared_io,
            )?;
            if opts.m1_stages {
                proj.validate_m1_probe(mm_arena.is_some())?;
            }
            // The default probe requires one batched dispatch of one shard.
            if !opts.m1_stages && !proj.stages_rows(opts.rows) {
                return Err(ExtRuntimeError::Validation(format!(
                    "{name}: {} rows do not run as one dispatch of one shard; pack-probe checks single dispatches",
                    opts.rows
                )));
            }
            let k = proj.input_k()?;
            let n = proj.output_n();
            let (_, rows_n) = opts
                .rows
                .checked_mul(k)
                .zip(opts.rows.checked_mul(n))
                .filter(|&(a, b)| a.max(b) <= isize::MAX as usize / 4)
                .ok_or_else(|| {
                    ExtRuntimeError::Validation(format!("{name}: rows x width overflows"))
                })?;
            let mut x = make_input(name, k)?;
            if mm_block > 1 {
                fwht_blocks_inplace(&mut x, mm_block);
            }
            let header = reference_header(opts.rows, n, opts.seed, &digest);
            let file = ref_dir.as_ref().zip(files.as_ref());
            let dst = match file {
                Some((d, (f, old))) if !opts.write_reference => {
                    if !d.exists(f)
                        && let Some(old) = old.iter().find(|o| d.exists(o))
                    {
                        return Err(ExtRuntimeError::Validation(format!(
                            "{}/{old}: a reference of an earlier format (no header, or no pack \
                             digest); regenerate the directory with --write-reference",
                            d.path.display()
                        )));
                    }
                    d.read_f32(f, &header, rows_n)?
                }
                _ => {
                    let mut dst = try_zeroed(rows_n, name)?;
                    let mut ns = 0u64;
                    if opts.m1_stages {
                        run_sharded_proj::<false>(
                            &proj,
                            &x,
                            &PackBackend::CpuSim,
                            None,
                            None,
                            opts.timeout_ms,
                            &mut dst,
                            &mut ns,
                        )?;
                    } else {
                        run_sharded_proj_batched::<false>(
                            &proj,
                            opts.rows,
                            &x,
                            &PackBackend::CpuSim,
                            None,
                            None,
                            opts.timeout_ms,
                            &mut dst,
                            &mut ns,
                        )?;
                    }
                    if let Some((d, (f, _))) = file.filter(|_| opts.write_reference) {
                        d.write_f32(f, &header, &dst)?;
                    }
                    dst
                }
            };
            reference.push(ProbeInput {
                k,
                n,
                x,
                cpu_ref: dst,
                mock_proj: keep_mock_proj.then_some(proj),
                placement: Vec::new(),
            });
        }
        Ok(reference)
    };

    // Reject untested one-row modes before opening a device, even on a host with
    // no driver. Preserve the batched path's early device and scratch-bank checks.
    let m1_inputs = if opts.m1_stages {
        Some(with_cpu_sim_device_order(&mut prepare)?)
    } else {
        None
    };
    // Read the model dimensions before opening a device. A trace already has the
    // production arena arguments. The batched probe keeps its original bases.
    let m1_arena = if opts.m1_stages && !opts.write_reference && opts.placement.is_none() {
        Some(match mm_arena {
            Some(sizes) => sizes,
            None => text_arena_requirements(&reader)?,
        })
    } else {
        None
    };
    let mut m1_mock = None;
    let dev: Option<Arc<dyn AriesDevice>> = match &opts.backend {
        _ if opts.write_reference => None,
        PackBackend::Device(path) => Some(AriesRuntime::open_device(path)?.device().clone()),
        PackBackend::Mock => {
            let (mock, dev) = open_mock();
            if opts.m1_stages {
                m1_mock = Some(mock);
            }
            Some(dev)
        }
        PackBackend::CpuSim => unreachable!("rejected above"),
    };
    if let (Some(dev), Some(b)) = (dev.as_ref(), opts.scratch_bank) {
        let banks = match dev.fast_info() {
            Ok(Some(info)) if info.ddr_banks > 0 => info.ddr_banks as usize,
            _ => {
                return Err(ExtRuntimeError::Validation(format!(
                    "scratch bank {b}: the driver does not report its DDR banks; run without a \
                     scratch bank"
                )));
            }
        };
        if b >= banks {
            return Err(ExtRuntimeError::Validation(format!(
                "scratch bank {b} is not one of the device's {banks} banks"
            )));
        }
    }

    let mut reference = match m1_inputs {
        Some(inputs) => inputs,
        None => with_cpu_sim_device_order(prepare)?,
    };
    let Some(dev) = dev else {
        return Ok(ProbeReport {
            pack: pack.display().to_string(),
            records: Vec::new(),
            stopped: None,
            scratch: None,
        });
    };
    dev.lock_cores(CoreSelection::all(), LockCoreMode::All)?;
    let mut alloc = BankAllocator::new(opts.num_banks);
    // Set at teardown if a dispatch stays unconfirmed: every DDR allocation is then kept (not
    // freed on drop) until the device closes, as `pack-llm` does.
    let keep = alloc.keep_switch();
    let mut io = match opts.placement.as_ref() {
        Some(trace) => {
            let a = trace.arena.ok_or_else(|| {
                ExtRuntimeError::Validation("placement trace has no arena".into())
            })?;
            SharedIoArena::new(
                &dev,
                &mut alloc,
                a.max_in,
                a.max_out,
                a.use_mmap_imem,
                a.shared_io,
            )?
        }
        None => {
            let (max_in, max_out) = match m1_arena {
                Some(sizes) => sizes,
                None => pack_batched_arena_requirements(&reader, 65_536, 524_288)?,
            };
            SharedIoArena::new(&dev, &mut alloc, max_in, max_out, true, true)?
        }
    };
    let m1 = opts.m1_stages.then(|| io.trace_m1_probes());
    let mut td = ProbeTeardown {
        dev: dev.clone(),
        io,
        keep,
        loaded: Vec::with_capacity(names.len()),
        noise: None,
        timeout_ms: opts.timeout_ms,
        finished: None,
    };

    let backend = opts.backend.clone();
    let mut report = ProbeReport {
        pack: pack.display().to_string(),
        records: Vec::new(),
        stopped: None,
        scratch: None,
    };
    let mock = matches!(opts.backend, PackBackend::Mock);
    // Load every projection first (at the runner's allocator state when a placement trace is
    // given), then the scratch region, so neither shifts the other. `td` owns them and frees
    // them only after teardown has confirmed the cores idle, on every exit path.
    for (name, input) in names.iter().zip(&mut reference) {
        let point = match opts.placement.as_ref() {
            Some(trace) => match trace.loads.iter().find(|p| &p.base_name == name) {
                Some(p) => Some(p),
                None => {
                    report.stopped = Some(format!("{name}: not in the placement trace"));
                    break;
                }
            },
            None => None,
        };
        if let Some(p) = point
            && let Err(e) = alloc.restore(p)
        {
            report.stopped = Some(e.to_string());
            break;
        }
        let shared_io = td.io.shared_io_on();
        let (res, rec) = record_placement(|| {
            load_sharded_proj(
                &reader,
                name,
                &backend,
                Some(&dev),
                &mut alloc,
                Some(&td.io),
                shared_io,
            )
        });
        let proj = match res {
            Ok(p) => p,
            Err(e) => {
                report.stopped = Some(format!("{name}: load failed: {e}"));
                break;
            }
        };
        let digest = rec
            .loads
            .last()
            .map(|l| l.digest.clone())
            .unwrap_or_default();
        let batched = proj.has_batched_variant_for(opts.rows);
        td.loaded.push(proj);
        if let Some(capture) = &m1 {
            input.placement = std::mem::take(&mut capture.lock().unwrap().placement);
        }
        if let Some(p) = point
            && p.digest != digest
        {
            report.stopped = Some(format!(
                "{name}: placement digest {digest} differs from the runner's {}; nothing dispatched",
                p.digest
            ));
            break;
        }
        if !opts.m1_stages && !batched {
            report.stopped = Some(format!(
                "{name}: no batched variant covers {} rows; nothing dispatched",
                opts.rows
            ));
            break;
        }
    }
    if report.stopped.is_none() && opts.modes.iter().any(|m| m.starts_with("split_dma")) {
        let mut ddr = match opts.scratch_bank {
            None => DdrAllocation::alloc(dev.clone(), opts.dma_noise_bytes as u64, 12, None)?,
            Some(b) => alloc.alloc_in_bank(&dev, b, opts.dma_noise_bytes as u64)?,
        };
        let bank = ddr.phy_addr().saturating_sub(aries_mxq::ARIES_DRAM_BASE)
            / crate::pack_llm::BANK_STRIDE;
        if opts.scratch_bank.is_some_and(|b| b as u64 != bank) {
            return Err(ExtRuntimeError::Validation(format!(
                "scratch region landed in bank {bank}, not bank {}",
                opts.scratch_bank.unwrap_or_default()
            )));
        }
        ddr.attach_keep_switch(td.keep.clone());
        let mut buf =
            PinnedHostBuffer::new(dev.clone(), opts.dma_noise_bytes, DmaDirection::ToDevice)?
                .with_keep_switch(td.keep.clone());
        buf.as_mut_slice().fill(0x5A);
        // Known contents before any dispatch, for split_dma_read to check against.
        buf.write_to_npu(ddr.phy_addr(), buf.len())?;
        let rx =
            PinnedHostBuffer::new(dev.clone(), opts.dma_noise_bytes, DmaDirection::FromDevice)?
                .with_keep_switch(td.keep.clone());
        report.scratch = Some((ddr.phy_addr(), opts.dma_noise_bytes));
        td.noise = Some((ddr, buf, rx));
    }
    let to_run = if report.stopped.is_none() {
        td.loaded.len()
    } else {
        0
    };
    'outer: for ((name, mut input), proj) in
        names.iter().zip(reference).zip(&td.loaded).take(to_run)
    {
        if let Some(capture) = &m1 {
            if let (Some(mock), Some(cpu)) = (&m1_mock, input.mock_proj.take()) {
                mock.set_compute_hook(proj.m1_mock_hook(cpu));
            }
            capture.lock().unwrap().reference = std::mem::take(&mut input.cpu_ref);
            probe_m1_repeats(
                name,
                proj,
                &input,
                opts,
                &dev,
                &mut td.io,
                capture,
                &mut report,
            )?;
            if report.stopped.is_some() {
                break;
            }
            continue;
        }
        let ProbeInput {
            k, n, x, cpu_ref, ..
        } = &input;
        // The codes that give the reference, at the offsets the readback reads. Before every
        // record the output region holds their bytewise complement, so each read byte differs
        // from its expected value until the dispatch stores it.
        let (expect_raw, read_offsets) = match proj.expected_output_region(opts.rows, x, cpu_ref) {
            Ok(e) => e,
            Err(e) => {
                report.stopped = Some(format!("{name}: expected output: {e}"));
                break 'outer;
            }
        };
        let fill: Vec<u8> = expect_raw.iter().map(|b| !b).collect();
        // MockDevice does not compute GEMMs: under Mock the first dispatch's output is the
        // reference, so the run checks that every mode moves the same bytes (plumbing only).
        let mut mock_ref: Option<(Vec<f32>, Vec<u8>)> = None;
        for repeat in 0..opts.repeats {
            for mode in opts.modes.iter().map(String::as_str) {
                let mut got = match try_zeroed(opts.rows * n, name) {
                    Ok(v) => v,
                    Err(e) => {
                        report.stopped = Some(e.to_string());
                        break 'outer;
                    }
                };
                // Every record starts from the complement fill, so a dispatch that reports
                // completion but misses a store cannot pass on an earlier record's bytes.
                if let Err(e) = probe_output_dma(&td.keep, || {
                    proj.write_output_region(&dev, opts.rows, &fill)
                }) {
                    report.stopped = Some(format!("{name} {mode} r{repeat}: output fill: {e}"));
                    break 'outer;
                }
                let mut npu_ns = 0u64;
                let mut noise_written = 0usize;
                let mut host_work_ns = 0u64;
                let t_call = Instant::now();
                let res = match mode {
                    "seq" => run_sharded_proj_batched::<false>(
                        proj,
                        opts.rows,
                        x,
                        &backend,
                        Some(&dev),
                        Some(&mut td.io),
                        opts.timeout_ms,
                        &mut got,
                        &mut npu_ns,
                    ),
                    _ => {
                        let mut work = || -> Result<()> {
                            let t_work = Instant::now();
                            if let Some((ddr, buf, rx)) = td.noise.as_mut() {
                                for _ in 0..opts.dma_noise_reps {
                                    match mode {
                                        "split_dma" => {
                                            buf.write_to_npu(ddr.phy_addr(), buf.len())?;
                                        }
                                        "split_dma_read" => {
                                            rx.as_mut_slice().fill(0);
                                            rx.read_from_npu(ddr.phy_addr(), rx.len())?;
                                            if rx.as_slice() != buf.as_slice() {
                                                return Err(ExtRuntimeError::Validation(
                                                    "scratch read during the dispatch differs \
                                                     from what was written before it"
                                                        .into(),
                                                ));
                                            }
                                        }
                                        _ => break,
                                    }
                                    noise_written += buf.len();
                                }
                            }
                            host_work_ns =
                                u64::try_from(t_work.elapsed().as_nanos()).unwrap_or(u64::MAX);
                            Ok(())
                        };
                        run_sharded_proj_batched_overlap::<false>(
                            proj,
                            opts.rows,
                            x,
                            &backend,
                            Some(&dev),
                            Some(&mut td.io),
                            opts.timeout_ms,
                            &mut got,
                            &mut npu_ns,
                            &mut work,
                        )
                    }
                };
                let wall_ns = u64::try_from(t_call.elapsed().as_nanos()).unwrap_or(u64::MAX);
                if let Err(e) = res {
                    report.stopped = Some(format!("{name} {mode} r{repeat}: {e}"));
                    break 'outer;
                }
                let raw = match probe_output_dma(&td.keep, || {
                    proj.read_output_region(&dev, opts.rows)
                }) {
                    Ok(r) => r,
                    Err(e) => {
                        report.stopped = Some(format!("{name} {mode} r{repeat}: output read: {e}"));
                        break 'outer;
                    }
                };
                let (want, want_raw): (&[f32], &[u8]) = if mock {
                    let (f, r) = mock_ref.get_or_insert_with(|| (got.clone(), raw.clone()));
                    (f, r)
                } else {
                    (cpu_ref, &expect_raw)
                };
                let (mismatches, max_abs) = compare(want, &got);
                let raw_mismatches = read_offsets
                    .iter()
                    .filter(|&&o| raw[o] != want_raw[o])
                    .count();
                report.records.push(ProbeRecord {
                    name: name.clone(),
                    mode: mode.to_string(),
                    repeat,
                    rows: opts.rows,
                    k: *k,
                    n: *n,
                    npu_us: npu_ns as f64 / 1e3,
                    host_work_us: host_work_ns as f64 / 1e3,
                    wall_us: wall_ns as f64 / 1e3,
                    dma_noise_bytes: noise_written,
                    exact: mismatches == 0 && raw_mismatches == 0,
                    mismatches,
                    max_abs,
                    raw_mismatches,
                    dispatches: Vec::new(),
                    placement: Vec::new(),
                    poison_bytes: 0,
                });
                if mismatches != 0 || raw_mismatches != 0 {
                    if let Some(dir) = &opts.dump_failed_dir {
                        let stem = format!("{name}.{mode}.r{repeat}.rows{}", opts.rows);
                        if let Err(e) = dump_failed_record(dir, &stem, &raw, want_raw, &got, want) {
                            eprintln!("pack-probe: could not dump {stem}: {e}");
                        }
                    }
                    report.stopped = Some(format!(
                        "{name} {mode} r{repeat}: {mismatches} outputs differ from CpuSim (max abs \
                         {max_abs}), {raw_mismatches} raw output bytes differ from its codes"
                    ));
                    break 'outer;
                }
            }
        }
    }

    match td.finish() {
        Ok(true) => {}
        Ok(false) => {
            report
                .stopped
                .get_or_insert_with(|| "a dispatch did not confirm completion at teardown".into());
        }
        Err(e) => {
            report
                .stopped
                .get_or_insert_with(|| format!("teardown failed after idle was confirmed: {e}"));
        }
    }
    Ok(report)
}

/// Write the first failed record: raw device output region, expected raw codes, and both
/// dequantized rows (little-endian f32). Never overwrites an existing file.
fn dump_failed_record(
    dir: &Path,
    stem: &str,
    raw: &[u8],
    want_raw: &[u8],
    got: &[f32],
    want: &[f32],
) -> std::io::Result<()> {
    use std::io::Write;
    std::fs::create_dir_all(dir)?;
    let f32_bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    for (suffix, bytes) in [
        ("device.raw.bin", raw.to_vec()),
        ("expected.raw.bin", want_raw.to_vec()),
        ("device.f32", f32_bytes(got)),
        ("expected.f32", f32_bytes(want)),
    ] {
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(dir.join(format!("{stem}.{suffix}")))?;
        f.write_all(&bytes)?;
    }
    Ok(())
}

/// Output regions use staged DMA directly. Region validation and host allocation
/// can fail before the device call, while a panic leaves completion unknown.
pub(crate) fn probe_output_dma<T>(
    keep: &DdrKeepSwitch,
    f: impl FnOnce() -> Result<T>,
) -> Result<T> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(result) => {
            if let Err(ExtRuntimeError::Ioctl(e)) = &result
                && e.dma_uncertain()
            {
                keep.keep_dma_buffers();
            }
            result
        }
        Err(panic) => {
            keep.keep_dma_buffers();
            std::panic::resume_unwind(panic)
        }
    }
}

/// Everything a probe put on the device. Teardown first confirms the cores idle; only then does
/// it shut the arena down and unlock the cores, and the projections and scratch region are freed
/// after it. When idle is not confirmed, every DDR allocation is kept and the cores stay locked
/// until the device closes. Dropping it runs the same teardown, so an early return or a panic
/// cannot free DDR under a dispatch that may still be running.
struct ProbeTeardown {
    dev: Arc<dyn AriesDevice>,
    io: SharedIoArena,
    keep: DdrKeepSwitch,
    loaded: Vec<ShardedProj>,
    noise: Option<(DdrAllocation, PinnedHostBuffer, PinnedHostBuffer)>,
    timeout_ms: u32,
    finished: Option<bool>,
}

impl ProbeTeardown {
    /// Run teardown once and return whether the cores and DMA were confirmed idle. After idle is
    /// confirmed the scratch buffers are unpinned, every DDR region (scratch, projections,
    /// arena) freed, the arena shut down and the cores unlocked, each attempted; the first of
    /// their errors is returned.
    fn finish(&mut self) -> Result<bool> {
        if let Some(idle) = self.finished {
            return Ok(idle);
        }
        let idle = self
            .io
            .confirm_idle(self.dev.as_ref(), self.timeout_ms.max(5_000));
        self.finished = Some(idle);
        if idle {
            let mut scratch: Result<()> = Ok(());
            if let Some((ddr, buf, rx)) = self.noise.as_mut() {
                for r in [
                    buf.try_unpin().map_err(ExtRuntimeError::from),
                    rx.try_unpin().map_err(ExtRuntimeError::from),
                    ddr.try_free().map_err(ExtRuntimeError::from),
                ] {
                    scratch = scratch.and(r);
                }
            }
            let arena = self.io.shutdown();
            let mut freed: Result<()> = Ok(());
            for p in &mut self.loaded {
                freed = freed.and(p.try_free_ddr());
            }
            let arena_ddr = self.io.try_free_ddr();
            let unlock = self
                .dev
                .unlock_cores(CoreSelection::all())
                .map_err(ExtRuntimeError::from);
            scratch.and(arena).and(freed).and(arena_ddr).and(unlock)?;
        }
        Ok(idle)
    }
}

impl Drop for ProbeTeardown {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_output_holds_the_arena_on_device_loss_or_panic() {
        let keep = DdrKeepSwitch::new();
        let result =
            probe_output_dma::<()>(&keep, || Err(aries_ioctl::IoctlError::DeviceRemoved.into()));
        assert!(result.is_err());
        assert!(keep.dma_uncertain());

        let keep = DdrKeepSwitch::new();
        let panic = std::panic::catch_unwind(|| {
            probe_output_dma::<()>(&keep, || panic!("output DMA panicked"))
        });
        assert!(panic.is_err());
        assert!(keep.dma_uncertain());
    }

    #[test]
    fn output_validation_still_unlocks_cores_and_frees_probe_ddr() {
        let pack = crate::pack_llm::tests::synthetic_mxqv8_qwen3_pack(&[8]);
        let reader = MxqPackArchive::open(&pack.0).unwrap();
        let mock = Arc::new(aries_ioctl::MockDevice::with_strict_dma());
        let dev: Arc<dyn AriesDevice> = mock.clone();
        dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
            .unwrap();
        let mut alloc = BankAllocator::new(4);
        let (input, output) = pack_batched_arena_requirements(&reader, 4096, 4096).unwrap();
        let io = SharedIoArena::new(&dev, &mut alloc, input, output, false, true).unwrap();
        let proj = load_sharded_proj(
            &reader,
            "layer_00_o_proj",
            &PackBackend::Mock,
            Some(&dev),
            &mut alloc,
            Some(&io),
            true,
        )
        .unwrap();
        let mut td = ProbeTeardown {
            dev: dev.clone(),
            io,
            keep: alloc.keep_switch(),
            loaded: vec![proj],
            noise: None,
            timeout_ms: 100,
            finished: None,
        };
        let before = mock.stats();
        let proj = &td.loaded[0];
        assert!(matches!(
            probe_output_dma(&td.keep, || proj.write_output_region(&dev, 8, &[])),
            Err(ExtRuntimeError::Validation(_))
        ));
        assert!(matches!(
            probe_output_dma(&td.keep, || proj.read_output_region(&dev, 1)),
            Err(ExtRuntimeError::Validation(_))
        ));
        assert_eq!(mock.stats().dma_pin_attempts, before.dma_pin_attempts);
        mock.set_dma_limits(65_536, 65_536, Some(0), 0).unwrap();
        assert!(matches!(
            probe_output_dma(&td.keep, || proj.read_output_region(&dev, 8)),
            Err(ExtRuntimeError::Ioctl(
                aries_ioctl::IoctlError::DmaResource { .. }
            ))
        ));
        assert_eq!(mock.stats().dma_reads, before.dma_reads);
        assert!(td.finish().unwrap());
        assert_eq!(mock.active_ddr_allocations(), 0);
        assert_eq!(mock.stats().dma_unpin_count, before.dma_pin_count);
        dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
            .unwrap();
        dev.unlock_cores(CoreSelection::all()).unwrap();
    }

    #[test]
    fn reference_names_must_be_plain_files() {
        assert_eq!(
            reference_file_name("layer_00_qkv_proj", 64, 1).unwrap(),
            "layer_00_qkv_proj.rows64.seed1.v3.ref"
        );
        for bad in ["", "../x", "/etc/passwd", ".hidden", "a/b", "a\\b", "a b"] {
            assert!(reference_file_name(bad, 64, 1).is_err(), "{bad:?}");
        }
    }

    #[test]
    #[allow(unsafe_code)]
    fn references_are_written_once_and_read_without_following_links() {
        let dir = std::env::temp_dir().join(format!("pack-probe-ref-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let d = RefDir::open(&dir).unwrap();
        let f = "p.rows2.seed1.v3.ref";
        let h = reference_header(2, 1, 1, &[7; 32]);
        d.write_f32(f, &h, &[1.0, -2.0]).unwrap();
        assert_eq!(d.read_f32(f, &h, 2).unwrap(), vec![1.0, -2.0]);
        // No overwrite, no temporary file left behind, and a wrong size or header is refused.
        assert!(d.write_f32(f, &h, &[3.0, 4.0]).is_err());
        assert_eq!(d.read_f32(f, &h, 2).unwrap(), vec![1.0, -2.0]);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        assert!(d.read_f32(f, &h, 3).is_err());
        assert!(d.read_f32(f, &h, 1).is_err());
        for other in [
            reference_header(2, 1, 2, &[7; 32]),
            reference_header(1, 2, 1, &[7; 32]),
            reference_header(2, 1, 1, &[8; 32]),
        ] {
            let err = d.read_f32(f, &other, 2).unwrap_err().to_string();
            assert!(err.contains("regenerate"), "{err}");
        }
        // A link at the name is refused for reading, and is not followed for writing.
        let target = dir.join("target.f32");
        std::fs::write(&target, [0u8; REF_HEADER_LEN + 8]).unwrap();
        let link = "link.rows2.seed1.v3.ref";
        std::os::unix::fs::symlink(&target, dir.join(link)).unwrap();
        assert!(d.read_f32(link, &h, 2).is_err());
        assert!(d.write_f32(link, &h, &[5.0, 6.0]).is_err());
        assert_eq!(
            std::fs::read(&target).unwrap(),
            vec![0u8; REF_HEADER_LEN + 8]
        );
        // A FIFO at the name is refused without blocking.
        let fifo = "fifo.rows2.seed1.v3.ref";
        let c = std::ffi::CString::new(dir.join(fifo).to_str().unwrap()).unwrap();
        // SAFETY: valid NUL-terminated path.
        assert_eq!(unsafe { libc::mkfifo(c.as_ptr(), 0o644) }, 0);
        assert!(d.read_f32(fifo, &h, 2).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn mock_options(reference_dir: Option<PathBuf>, write_reference: bool) -> ProbeOptions {
        ProbeOptions {
            dump_failed_dir: None,
            backend: PackBackend::Mock,
            rows: 8,
            m1_stages: false,
            timeout_ms: 1000,
            num_banks: 4,
            seed: 1,
            repeats: 2,
            dma_noise_bytes: 0,
            dma_noise_reps: 0,
            scratch_bank: None,
            modes: vec!["seq".into(), "split".into()],
            reference_dir,
            write_reference,
            placement: None,
        }
    }

    /// References of earlier formats (bare f32, version 2 without the pack digest) and a current
    /// file with a changed header, or made from another pack, are refused with a regenerate
    /// error; a regenerated directory runs, and every record checks its raw bytes.
    #[test]
    fn probe_refuses_old_references_and_runs_regenerated_ones() {
        let pack = crate::pack_llm::tests::synthetic_mxqv8_qwen3_pack(&[4, 8]);
        let dir = std::env::temp_dir().join(format!("pack-probe-ver-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let names = vec!["layer_00_o_proj".to_string()];
        let opts = mock_options(Some(dir.clone()), false);
        // 8 rows x 512 outputs of f32, as version 1 wrote them; then a version-2 file.
        for (old, len) in [(".f32", 8 * 512 * 4), (".v2.ref", 40 + 8 * 512 * 4)] {
            let path = dir.join(format!("layer_00_o_proj.rows8.seed1{old}"));
            std::fs::write(&path, vec![0u8; len]).unwrap();
            let err = probe_pack_projections(&pack.0, &names, &opts)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("earlier format") && err.contains(old) && err.contains("regenerate"),
                "{err}"
            );
            std::fs::remove_file(&path).unwrap();
        }

        let written =
            probe_pack_projections(&pack.0, &names, &mock_options(Some(dir.clone()), true))
                .unwrap();
        assert!(written.records.is_empty() && written.stopped.is_none());
        let report = probe_pack_projections(&pack.0, &names, &opts).unwrap();
        assert_eq!(report.stopped, None);
        assert_eq!(report.records.len(), 4);
        assert!(
            report
                .records
                .iter()
                .all(|r| r.exact && r.raw_mismatches == 0)
        );

        // References made from another pack (other batched variants) are refused.
        let other = crate::pack_llm::tests::synthetic_mxqv8_qwen3_pack(&[8]);
        let digest = |p: &Path| pack_digest(&MxqPackArchive::open(p).unwrap());
        assert_eq!(digest(&pack.0), digest(&pack.0));
        assert_ne!(digest(&pack.0), digest(&other.0));
        let err = probe_pack_projections(&other.0, &names, &opts)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("pack digest") && err.contains("delete it"),
            "{err}"
        );

        let file = dir.join("layer_00_o_proj.rows8.seed1.v3.ref");
        let mut bytes = std::fs::read(&file).unwrap();
        bytes[12] ^= REF_DEVICE_ORDER as u8;
        std::fs::remove_file(&file).unwrap();
        std::fs::write(&file, &bytes).unwrap();
        let err = probe_pack_projections(&pack.0, &names, &opts)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("header") && err.contains("regenerate"),
            "{err}"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A scratch bank is refused before any work when the device does not have it.
    #[test]
    fn scratch_bank_is_checked_against_the_device_first() {
        let pack = crate::pack_llm::tests::synthetic_mxqv8_qwen3_pack(&[4, 8]);
        let opts = ProbeOptions {
            num_banks: 8,
            scratch_bank: Some(6),
            dma_noise_bytes: 4096,
            dma_noise_reps: 1,
            modes: vec!["split_dma".into()],
            ..mock_options(None, false)
        };
        let err = probe_pack_projections(&pack.0, &["no_such_proj".to_string()], &opts)
            .unwrap_err()
            .to_string();
        assert!(err.contains("not one of the device's 4 banks"), "{err}");
    }

    #[test]
    fn input_rows_are_deterministic_and_bounded() {
        let a = input_rows(4, 64, 7).unwrap();
        let b = input_rows(4, 64, 7).unwrap();
        let c = input_rows(4, 64, 8).unwrap();
        assert!(input_rows(usize::MAX, 2, 7).is_err());
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert!(a.iter().all(|v| v.is_finite() && v.abs() <= 2.0));
    }

    #[test]
    fn compare_counts_bit_differences() {
        let want = [1.0f32, -0.0, 2.5, f32::NAN];
        let got = [1.0f32, 0.0, 2.25, f32::NAN];
        let (mismatches, max_abs) = compare(&want, &got);
        // -0.0 vs 0.0 differ in bits; NaN bit patterns are equal here.
        assert_eq!(mismatches, 2);
        assert_eq!(max_abs, 0.25);
    }

    /// The failed-record dump writes the four files once and refuses to overwrite them.
    #[test]
    fn failed_record_dump_writes_raw_and_f32_once() {
        let dir = std::env::temp_dir().join(format!("pack-probe-dump-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let raw = [1u8, 2, 3, 4];
        let want_raw = [1u8, 2, 9, 4];
        dump_failed_record(
            &dir,
            "p.seq.r0.rows1",
            &raw,
            &want_raw,
            &[1.5, -2.0],
            &[1.5, 2.0],
        )
        .unwrap();
        let read = |s: &str| std::fs::read(dir.join(format!("p.seq.r0.rows1.{s}"))).unwrap();
        assert_eq!(read("device.raw.bin"), raw);
        assert_eq!(read("expected.raw.bin"), want_raw);
        let f = read("device.f32");
        assert_eq!(f.len(), 8);
        assert_eq!(f32::from_le_bytes(f[4..8].try_into().unwrap()), -2.0);
        assert_eq!(read("expected.f32")[4..8], 2.0f32.to_le_bytes());
        assert!(dump_failed_record(&dir, "p.seq.r0.rows1", &raw, &want_raw, &[], &[]).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn m1_is_opt_in_and_requires_one_row_and_blocking_submit() {
        let pack = crate::pack_llm::tests::synthetic_mxqv8_qwen3_pack(&[8]);
        let names = ["layer_00_o_proj".to_string()];
        let mut opts = mock_options(None, false);
        opts.rows = 1;
        opts.modes = vec!["seq".into()];
        let err = probe_pack_projections(&pack.0, &names, &opts).unwrap_err();
        assert_eq!(
            err.to_string(),
            "validation error: layer_00_o_proj: 1 rows do not run as one dispatch of one shard; pack-probe checks single dispatches"
        );
        opts.rows = 8;
        let report = probe_pack_projections(&pack.0, &names, &opts).unwrap();
        assert!(report.records.iter().all(|r| {
            let json = serde_json::to_value(r).unwrap();
            ["dispatches", "placement", "poison_bytes"]
                .iter()
                .all(|key| json.get(*key).is_none())
        }));
        opts.m1_stages = true;
        for (rows, mode) in [
            (8, "seq"),
            (1, "split"),
            (1, "split_dma"),
            (1, "split_dma_read"),
        ] {
            opts.rows = rows;
            opts.modes = vec![mode.into()];
            let err = probe_pack_projections(Path::new("/nonexistent.mxqpack"), &names, &opts)
                .unwrap_err();
            assert!(err.to_string().contains("--m1-stages requires"));
        }
    }

    #[test]
    fn m1_vision_reference_matches_encoder_cpu_sim_device_order() {
        use crate::pack_llm::tests::{capture_m1_rows, m1_vision_pack};
        use crate::pack_qwen::tests::TempPack;

        let pack = m1_vision_pack(8, false);
        let image = TempPack(pack.0.with_extension("ppm"));
        std::fs::write(&image.0, b"P3\n2 1\n255\n255 32 64 0 128 48\n").unwrap();
        let mut encoder = crate::Gemma4MmEncoder::load(
            &pack.0,
            crate::PackLlmOptions {
                backend: PackBackend::CpuSim,
                ..crate::PackLlmOptions::default()
            },
        )
        .unwrap();
        let mut embeddings = Vec::new();
        let rows = capture_m1_rows(|| {
            (embeddings, _) = encoder.encode_image_file(&image.0, None).unwrap();
        });
        assert_eq!(embeddings.len(), 2);
        assert_eq!(rows.len(), 18);
        // The encoder returns embed_proj's output directly. Replay its pre-FWHT
        // inputs through the probe's actual reference writer, including O8 rounding.
        let name = "vision_embed_proj";
        let digest = pack_digest(&MxqPackArchive::open(&pack.0).unwrap());
        let dir = pack.0.with_extension("vision-refs");
        std::fs::create_dir(&dir).unwrap();
        for (i, embedding) in embeddings.iter().enumerate() {
            let opts = ProbeOptions {
                rows: 1,
                m1_stages: true,
                modes: vec!["seq".into()],
                seed: i as u64,
                ..mock_options(Some(dir.clone()), true)
            };
            probe_with_inputs(
                &pack.0,
                &[name.into()],
                &opts,
                || panic!("reference writer opened a device"),
                |_, _| Ok(rows[16 + i].clone()),
            )
            .unwrap();
            let file = reference_file_name(name, 1, opts.seed).unwrap();
            let header = reference_header(1, embedding.len(), opts.seed, &digest);
            let saved = RefDir::open(&dir)
                .unwrap()
                .read_f32(&file, &header, embedding.len())
                .unwrap();
            assert!(embedding.iter().any(|&x| x != 0.0));
            assert_eq!(compare(embedding, &saved), (0, 0.0));
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn m1_reads_cached_cpu_codes_on_both_shards_and_repeats() {
        let pack = crate::pack_llm::tests::synthetic_mxqv8_qwen3_pack(&[2]);
        let dir = pack.0.with_extension("m1-refs");
        std::fs::create_dir(&dir).unwrap();
        let names = ["layer_00_gate_up_proj".to_owned()];
        let mut opts = ProbeOptions {
            rows: 1,
            m1_stages: true,
            modes: vec!["seq".into()],
            ..mock_options(Some(dir.clone()), true)
        };
        let written = probe_with_mock(&pack.0, &names, &opts, || {
            panic!("reference writer opened a device")
        })
        .unwrap();
        assert!(written.records.is_empty() && written.stopped.is_none());
        opts.write_reference = false;
        let read = probe_pack_projections(&pack.0, &names, &opts).unwrap();
        assert_eq!(read.stopped, None);
        assert_eq!(read.records.len(), 2);
        for record in read.records {
            assert!(record.exact && record.raw_mismatches == 0);
            assert_eq!(record.dispatches.len(), 2);
            assert_eq!(record.poison_bytes, 2 * record.n);
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn m1_rejects_dma_noise_and_scratch_before_opening_pack() {
        for (dma_noise_bytes, dma_noise_reps, scratch_bank) in
            [(1, 0, None), (0, 1, None), (0, 0, Some(0))]
        {
            let opts = ProbeOptions {
                m1_stages: true,
                rows: 1,
                modes: vec!["seq".into()],
                dma_noise_bytes,
                dma_noise_reps,
                scratch_bank,
                ..mock_options(None, false)
            };
            let err =
                probe_pack_projections(Path::new("/nonexistent.mxqpack"), &[], &opts).unwrap_err();
            assert!(err.to_string().contains("--m1-stages does not support"));
        }
    }

    #[test]
    fn options_are_validated_before_any_work() {
        let opts = ProbeOptions {
            backend: PackBackend::Mock,
            rows: 128,
            m1_stages: false,
            timeout_ms: 1000,
            num_banks: 4,
            seed: 1,
            repeats: 1,
            dma_noise_bytes: 0,
            dma_noise_reps: 0,
            scratch_bank: None,
            modes: vec!["split_dma".into()],
            reference_dir: None,
            write_reference: false,
            dump_failed_dir: None,
            placement: None,
        };
        let err = probe_pack_projections(Path::new("/nonexistent.mxqpack"), &[], &opts)
            .unwrap_err()
            .to_string();
        assert!(err.contains("split_dma needs"), "{err}");
        let cpu = ProbeOptions {
            backend: PackBackend::CpuSim,
            modes: vec!["seq".into()],
            ..opts
        };
        let err = probe_pack_projections(Path::new("/nonexistent.mxqpack"), &[], &cpu)
            .unwrap_err()
            .to_string();
        assert!(err.contains("CpuSim is the reference"), "{err}");
    }
}
