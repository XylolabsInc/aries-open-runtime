// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Per-projection silicon probe for `.mxqpack` LLM bundles.
//!
//! [`probe_pack_projections`] loads named projections with the same loader, shared I/O arena and
//! batched dispatch path as `pack-llm`, runs each on fixed pseudo-random input rows, and compares
//! the dequantized output with the CPU simulator bit for bit. It stops at the first mismatch or
//! device error. Every dispatch is sequential (input DMA, submit, wait, output DMA) unless
//! [`ProbeOptions::dma_noise_bytes`] asks for host DMA into a separate scratch region while the
//! dispatch runs. Under [`PackBackend::Mock`], which does not compute, the first dispatch of each
//! projection is the reference instead, so a mock run checks the plumbing only.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use aries_ioctl::{AriesDevice, CoreSelection, DmaDirection, LockCoreMode};
use aries_rt::{AriesRuntime, DdrAllocation, DdrKeepSwitch, PinnedHostBuffer};
use serde::Serialize;

use crate::archive::MxqPackArchive;
use crate::error::{ExtRuntimeError, Result};
use crate::pack_llm::{
    BankAllocator, PackBackend, PlacementTrace, ShardedProj, SharedIoArena, load_sharded_proj,
    pack_batched_arena_requirements, record_placement, run_sharded_proj_batched,
    run_sharded_proj_batched_overlap,
};

/// Options of [`probe_pack_projections`].
#[derive(Debug, Clone)]
pub struct ProbeOptions {
    /// `Device(path)` or `Mock`; `CpuSim` is the reference and cannot be probed.
    pub backend: PackBackend,
    /// Input rows per dispatch; selects the smallest batched variant with at least this many rows.
    pub rows: usize,
    /// Dispatch timeout in milliseconds (`0` = driver default).
    pub timeout_ms: u32,
    /// DDR banks for weight placement (as `pack-llm --banks`).
    pub num_banks: usize,
    /// Seed of the input rows.
    pub seed: u64,
    /// Sequential dispatches per projection, each compared with the reference.
    pub repeats: usize,
    /// Bytes of each host-to-device DMA issued into a scratch DDR region while a dispatch runs
    /// (`0` = none). Each such dispatch is also compared with the reference.
    pub dma_noise_bytes: usize,
    /// DMA writes issued while each such dispatch runs.
    pub dma_noise_reps: usize,
    /// Modes to run, in order, per projection and repeat: `seq` (input DMA, submit with wait,
    /// output DMA), `split` (submit, then wait), `split_dma` (submit, host DMA into the scratch
    /// region, then wait) and `split_dma_read` (submit, DMA reads of the scratch region checked
    /// against what was written there before the dispatch, then wait). The last two need
    /// `dma_noise_bytes` and `dma_noise_reps`.
    pub modes: Vec<String>,
    /// Directory of CPU reference outputs (`<name>.rows<R>.seed<S>.f32`, little-endian f32). When
    /// set, references are read from it instead of being computed, so a card window skips the
    /// CPU simulation.
    pub reference_dir: Option<PathBuf>,
    /// Only compute the CPU references and write them into `reference_dir`; no device is opened.
    pub write_reference: bool,
    /// `pack-llm` placement of the pack ([`crate::trace_pack_placement`]). When set, the arena is
    /// built with the runner's arguments, each projection is loaded at the allocator state the
    /// runner had (names must follow load order), and a projection whose uploads, addresses and
    /// IMEM boots do not hash to the runner's digest is not dispatched.
    pub placement: Option<PlacementTrace>,
}

/// Result of one probed dispatch.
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
    /// Host DMA bytes written into the scratch region during the dispatch.
    pub dma_noise_bytes: usize,
    pub exact: bool,
    pub mismatches: usize,
    pub max_abs: f32,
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

fn input_rows(rows: usize, k: usize, seed: u64) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..rows * k)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 4.0
        })
        .collect()
}

fn read_f32(path: &Path, len: usize) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path)?;
    if bytes.len() != len * 4 {
        return Err(ExtRuntimeError::Validation(format!(
            "{}: {} bytes, expected {}",
            path.display(),
            bytes.len(),
            len * 4
        )));
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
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

/// Probe `names` (projection base names, e.g. `layer_00_qkv_proj`) of `pack`. See the module
/// docs.
pub fn probe_pack_projections(
    pack: &Path,
    names: &[String],
    opts: &ProbeOptions,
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
    if opts.write_reference && opts.reference_dir.is_none() {
        return Err(ExtRuntimeError::Validation(
            "write_reference needs reference_dir".into(),
        ));
    }
    let reader = MxqPackArchive::open(pack)?;

    // CPU reference for every projection first, so no device work starts on a bad name.
    let mut reference = Vec::with_capacity(names.len());
    {
        let mut alloc = BankAllocator::new(opts.num_banks);
        for name in names {
            let proj = load_sharded_proj(
                &reader,
                name,
                &PackBackend::CpuSim,
                None,
                &mut alloc,
                None,
                false,
            )?;
            let k = proj.input_k()?;
            let n = proj.output_n();
            let x = input_rows(opts.rows, k, opts.seed);
            let file = opts
                .reference_dir
                .as_ref()
                .map(|d| d.join(format!("{name}.rows{}.seed{}.f32", opts.rows, opts.seed)));
            let dst = match file.as_ref() {
                Some(f) if !opts.write_reference => read_f32(f, opts.rows * n)?,
                _ => {
                    let mut dst = vec![0.0f32; opts.rows * n];
                    let mut ns = 0u64;
                    run_sharded_proj_batched(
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
                    if let Some(f) = file.as_ref().filter(|_| opts.write_reference) {
                        let bytes: Vec<u8> = dst.iter().flat_map(|v| v.to_le_bytes()).collect();
                        std::fs::write(f, bytes)?;
                    }
                    dst
                }
            };
            reference.push((k, n, x, dst));
        }
    }
    if opts.write_reference {
        return Ok(ProbeReport {
            pack: pack.display().to_string(),
            records: Vec::new(),
            stopped: None,
            scratch: None,
        });
    }

    let dev: Arc<dyn AriesDevice> = match &opts.backend {
        PackBackend::Device(path) => AriesRuntime::open_device(path)?.device().clone(),
        PackBackend::Mock => Arc::new(aries_ioctl::MockDevice::new()),
        PackBackend::CpuSim => unreachable!("rejected above"),
    };
    dev.lock_cores(CoreSelection::all(), LockCoreMode::All)?;
    let mut alloc = BankAllocator::new(opts.num_banks);
    // Set at teardown if a dispatch stays unconfirmed: every DDR allocation is then kept (not
    // freed on drop) until the device closes, as `pack-llm` does.
    let keep = alloc.keep_switch();
    let io = match opts.placement.as_ref() {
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
            let (max_in, max_out) = pack_batched_arena_requirements(&reader, 65_536, 524_288)?;
            SharedIoArena::new(&dev, &mut alloc, max_in, max_out, true, true)?
        }
    };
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
    for name in names {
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
        if let Some(p) = point
            && p.digest != digest
        {
            report.stopped = Some(format!(
                "{name}: placement digest {digest} differs from the runner's {}; nothing dispatched",
                p.digest
            ));
            break;
        }
        if !batched {
            report.stopped = Some(format!(
                "{name}: no batched variant covers {} rows; nothing dispatched",
                opts.rows
            ));
            break;
        }
    }
    if report.stopped.is_none() && opts.modes.iter().any(|m| m.starts_with("split_dma")) {
        let mut ddr = DdrAllocation::alloc(dev.clone(), opts.dma_noise_bytes as u64, 12, None)?;
        ddr.attach_keep_switch(td.keep.clone());
        let mut buf =
            PinnedHostBuffer::new(dev.clone(), opts.dma_noise_bytes, DmaDirection::ToDevice)?;
        buf.as_mut_slice().fill(0x5A);
        // Known contents before any dispatch, for split_dma_read to check against.
        buf.write_to_npu(ddr.phy_addr(), buf.len())?;
        let rx =
            PinnedHostBuffer::new(dev.clone(), opts.dma_noise_bytes, DmaDirection::FromDevice)?;
        report.scratch = Some((ddr.phy_addr(), opts.dma_noise_bytes));
        td.noise = Some((ddr, buf, rx));
    }
    let to_run = if report.stopped.is_none() {
        td.loaded.len()
    } else {
        0
    };
    'outer: for ((name, (k, n, x, cpu_ref)), proj) in names
        .iter()
        .zip(&reference)
        .zip(td.loaded.iter())
        .take(to_run)
    {
        // MockDevice does not compute GEMMs: under Mock the first dispatch's output is the
        // reference, so the run checks that every mode moves the same bytes (plumbing only).
        let mut mock_ref: Option<Vec<f32>> = None;
        for repeat in 0..opts.repeats {
            for mode in opts.modes.iter().map(String::as_str) {
                let mut got = vec![0.0f32; opts.rows * n];
                let mut npu_ns = 0u64;
                let mut noise_written = 0usize;
                let mut host_work_ns = 0u64;
                let t_call = Instant::now();
                let res = match mode {
                    "seq" => run_sharded_proj_batched(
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
                        run_sharded_proj_batched_overlap(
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
                let want: &[f32] = if mock {
                    mock_ref.get_or_insert_with(|| got.clone())
                } else {
                    cpu_ref
                };
                let (mismatches, max_abs) = compare(want, &got);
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
                    exact: mismatches == 0,
                    mismatches,
                    max_abs,
                });
                if mismatches != 0 {
                    report.stopped = Some(format!(
                        "{name} {mode} r{repeat}: {mismatches} outputs differ from CpuSim (max abs {max_abs})"
                    ));
                    break 'outer;
                }
            }
        }
    }

    if !td.finish() && report.stopped.is_none() {
        report.stopped = Some("a dispatch did not confirm completion at teardown".into());
    }
    Ok(report)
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
    /// Run teardown once and return whether the cores were confirmed idle.
    fn finish(&mut self) -> bool {
        if let Some(idle) = self.finished {
            return idle;
        }
        let idle = self
            .io
            .confirm_idle(self.dev.as_ref(), self.timeout_ms.max(5_000));
        if idle {
            let _ = self.io.shutdown();
            let _ = self.dev.unlock_cores(CoreSelection::all());
        } else {
            // A dispatch may still run: keep its DDR and the cores locked until the device closes.
            self.keep.keep_allocated();
        }
        self.finished = Some(idle);
        idle
    }
}

impl Drop for ProbeTeardown {
    fn drop(&mut self) {
        // A panic inside confirm_idle while already unwinding aborts the process, which leaves
        // DDR and the cores held until the device closes, the same as a failed confirmation.
        self.finish();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_rows_are_deterministic_and_bounded() {
        let a = input_rows(4, 64, 7);
        let b = input_rows(4, 64, 7);
        let c = input_rows(4, 64, 8);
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

    #[test]
    fn options_are_validated_before_any_work() {
        let opts = ProbeOptions {
            backend: PackBackend::Mock,
            rows: 128,
            timeout_ms: 1000,
            num_banks: 4,
            seed: 1,
            repeats: 1,
            dma_noise_bytes: 0,
            dma_noise_reps: 0,
            modes: vec!["split_dma".into()],
            reference_dir: None,
            write_reference: false,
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
