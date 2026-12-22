// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Bundles of independent linear projections (`mxcc compile-linears`, `linears_manifest.json`).
//!
//! The host loop of the model (for example a vision-language-action policy) lives outside the
//! runtime and sends rows to named projections. Each projection runs on the card, the mock
//! device or the CPU simulator exactly like an LLM projection: dynamic per-row input scaling,
//! the subgraph's GEMM and the post-MAC requantization. A projection with a `<name>.bias` host
//! tensor gets the bias added on the host afterwards.
//!
//! [`serve`] answers framed requests on a byte stream, so a host loop in another language can
//! drive the simulator without reimplementing it. Request: `b"LNRQ"`, `u32` name length, the
//! name, `u32` rows, `u32` K, then `rows * K` `f32`. Reply: `b"LNRS"`, `u32` rows, `u32` N, then
//! `rows * N` `f32`; on error `b"LNER"`, `u32` length and the UTF-8 message. A zero-length name
//! asks for the list of projections as JSON (`b"LNLS"`, `u32` length, the JSON). All integers
//! and floats are little-endian.
//!
//! A checked request ([`LinearsPack::run_checked`], only with [`ServeOptions::verify_outputs`]) is
//! `b"LNRV"`, name, rows, K and inputs as above, then `u32` N and `rows * N` expected `f32`
//! without the bias. Its reply also leaves the bias out. On the simulator N = 0 asks for that
//! reference.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::Path;
use std::sync::Arc;

use aries_ioctl::{AriesDevice, CoreSelection, LockCoreMode};
use aries_rt::AriesRuntime;
use serde::Deserialize;

use crate::pack_llm::{
    BankAllocator, CpuSimShardTables, PackBackend, PackLlmOptions, ShardedProj, SharedIoArena,
    checked_arena_bytes, load_sharded_proj, open_mock_device, pack_batched_arena_requirements,
    read_host_f32_opt, run_sharded_proj, run_sharded_proj_batched, with_cpu_sim_device_order,
    with_cpu_sim_serial_rows,
};
use crate::pack_probe::probe_output_dma;
use crate::{ExtRuntimeError, MxqPackArchive, Result};

/// Name of the manifest entry `mxcc compile-linears` writes.
pub const LINEARS_MANIFEST: &str = "linears_manifest.json";

#[derive(Debug, Clone, Deserialize)]
struct ManifestEntry {
    name: String,
    role: String,
    n: usize,
    k: usize,
    #[serde(default)]
    prefill_rows: usize,
    /// Compiled input width (zero columns after `k`); `k` when absent.
    #[serde(default)]
    k_pad: Option<usize>,
}

impl ManifestEntry {
    fn k_compiled(&self) -> usize {
        self.k_pad.unwrap_or(self.k).max(self.k)
    }
}

#[derive(Debug, Clone, Deserialize)]
struct Manifest {
    model_name: String,
    projections: Vec<ManifestEntry>,
}

impl Manifest {
    fn read(reader: &MxqPackArchive) -> Result<Self> {
        let raw = reader.read_entry(LINEARS_MANIFEST)?;
        serde_json::from_slice(&raw)
            .map_err(|e| ExtRuntimeError::Validation(format!("{LINEARS_MANIFEST}: {e}")))
    }

    /// `(input, output)` bytes of the shared I/O arena that holds every projection's dispatches.
    fn arena_requirements(&self, reader: &MxqPackArchive) -> Result<(usize, usize)> {
        let a16 = if reader.has_required_feature(crate::archive::FEATURE_A16_S8S8_V1) {
            2
        } else {
            1
        };
        let max_k = self
            .projections
            .iter()
            .map(|e| e.k_compiled().max(e.n))
            .max()
            .unwrap_or(1);
        let base = checked_arena_bytes(max_k.max(16_384), a16, "linears arena")?;
        pack_batched_arena_requirements(reader, base, base)
    }
}

/// The arena size [`LinearsPack::load`] uses, for `pack-probe --m1-stages` on a
/// `compile-linears` bundle.
pub(crate) fn linears_arena_requirements(reader: &MxqPackArchive) -> Result<(usize, usize)> {
    Manifest::read(reader)?.arena_requirements(reader)
}

struct Linear {
    entry: ManifestEntry,
    proj: ShardedProj,
    bias: Option<Vec<f32>>,
}

/// One projection of a loaded [`LinearsPack`].
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct LinearInfo {
    pub name: String,
    pub role: String,
    /// Values per input row the host sends.
    pub k: usize,
    /// Input width of the compiled subgraph (the runtime appends zeros up to it).
    pub k_compiled: usize,
    pub n: usize,
    pub prefill_rows: usize,
    pub bias: bool,
}

/// A loaded `compile-linears` bundle.
pub struct LinearsPack {
    model_name: String,
    linears: Vec<Linear>,
    index: BTreeMap<String, usize>,
    opts: PackLlmOptions,
    dev: Option<Arc<dyn AriesDevice>>,
    io: Option<SharedIoArena>,
    npu_ns: u64,
    ddr_bytes: u64,
}

impl Drop for LinearsPack {
    fn drop(&mut self) {
        if let Some(dev) = &self.dev
            && self
                .io
                .as_mut()
                .is_none_or(|io| io.confirm_idle(dev.as_ref(), self.opts.timeout_ms))
        {
            let _ = dev.unlock_cores(CoreSelection::all());
        }
    }
}

impl LinearsPack {
    /// Load every projection the bundle's manifest lists.
    pub fn load(pack_path: &Path, opts: PackLlmOptions) -> Result<Self> {
        let reader = MxqPackArchive::open(pack_path)?;
        let manifest = Manifest::read(&reader)?;
        let dev: Option<Arc<dyn AriesDevice>> = match &opts.backend {
            PackBackend::Device(path) => {
                let rt = AriesRuntime::open_device(path)?;
                let d = rt.device().clone();
                d.lock_cores(CoreSelection::all(), LockCoreMode::All)?;
                Some(d)
            }
            PackBackend::Mock => {
                let d = open_mock_device(&opts);
                d.lock_cores(CoreSelection::all(), LockCoreMode::All)?;
                Some(d)
            }
            PackBackend::CpuSim => None,
        };
        let mut alloc = BankAllocator::new(opts.num_banks);
        let io = if let Some(ref d) = dev {
            let (max_in, max_out) = manifest.arena_requirements(&reader)?;
            Some(SharedIoArena::new(
                d,
                &mut alloc,
                max_in,
                max_out,
                opts.use_mmap_imem,
                opts.shared_io,
            )?)
        } else {
            None
        };
        let mut linears = Vec::with_capacity(manifest.projections.len());
        let mut index = BTreeMap::new();
        for entry in manifest.projections {
            let proj = load_sharded_proj(
                &reader,
                &entry.name,
                &opts.backend,
                dev.as_ref(),
                &mut alloc,
                io.as_ref(),
                opts.shared_io,
            )?;
            proj.validate_dims(entry.k_compiled(), entry.n, &entry.name)?;
            let bias = read_host_f32_opt(&reader, &format!("{}.bias", entry.name))?;
            if let Some(b) = &bias
                && b.len() != entry.n
            {
                return Err(ExtRuntimeError::Validation(format!(
                    "{}.bias has {} values, expected {}",
                    entry.name,
                    b.len(),
                    entry.n
                )));
            }
            if index.insert(entry.name.clone(), linears.len()).is_some() {
                return Err(ExtRuntimeError::Validation(format!(
                    "duplicate projection {}",
                    entry.name
                )));
            }
            linears.push(Linear { entry, proj, bias });
        }
        Ok(Self {
            model_name: manifest.model_name,
            linears,
            index,
            opts,
            dev,
            io,
            npu_ns: 0,
            ddr_bytes: alloc.total_allocated,
        })
    }

    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    /// The projections in manifest order.
    pub fn infos(&self) -> Vec<LinearInfo> {
        self.linears
            .iter()
            .map(|l| LinearInfo {
                name: l.entry.name.clone(),
                role: l.entry.role.clone(),
                k: l.entry.k,
                k_compiled: l.entry.k_compiled(),
                n: l.entry.n,
                prefill_rows: l.entry.prefill_rows,
                bias: l.bias.is_some(),
            })
            .collect()
    }

    /// The CPU simulator's tables of projection `name` and whether its shards share one A16 guard
    /// (only on the simulator backend).
    pub fn cpu_sim_tables(&self, name: &str) -> Result<(bool, Vec<CpuSimShardTables>)> {
        let &i = self
            .index
            .get(name)
            .ok_or_else(|| ExtRuntimeError::Validation(format!("no projection {name}")))?;
        let proj = &self.linears[i].proj;
        let tables = proj.cpu_sim_tables().ok_or_else(|| {
            ExtRuntimeError::Validation(format!("{name}: tables exist only on the CPU simulator"))
        })?;
        Ok((proj.shared_io(), tables))
    }

    /// Write every projection's simulator tables to `dir`: `<name>.json` plus raw little-endian
    /// arrays per shard `<name>.s<i>.{wq.i8,bias.i32,multp.u16,multn.u16,shlo.u8,shhi.u8,base.u8,os.f32}`
    /// and `<name>.bias.f32` when the projection has a host bias.
    pub fn dump_cpu_sim_tables(&self, dir: &Path) -> Result<usize> {
        let io = |e: std::io::Error| ExtRuntimeError::Validation(format!("{}: {e}", dir.display()));
        std::fs::create_dir_all(dir).map_err(io)?;
        for lin in &self.linears {
            let name = &lin.entry.name;
            let (shared_io, tables) = self.cpu_sim_tables(name)?;
            let mut shards = Vec::new();
            for (si, t) in tables.iter().enumerate() {
                let put = |ext: &str, bytes: &[u8]| {
                    std::fs::write(dir.join(format!("{name}.s{si}.{ext}")), bytes)
                };
                put("wq.i8", &t.w_q.iter().map(|&v| v as u8).collect::<Vec<_>>()).map_err(io)?;
                put(
                    "bias.i32",
                    &t.bias_i24
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<_>>(),
                )
                .map_err(io)?;
                put(
                    "multp.u16",
                    &t.mult_pos
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<_>>(),
                )
                .map_err(io)?;
                put(
                    "multn.u16",
                    &t.mult_neg
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<_>>(),
                )
                .map_err(io)?;
                put("shlo.u8", &t.shift_lo).map_err(io)?;
                put("shhi.u8", &t.shift_hi).map_err(io)?;
                put("base.u8", &t.base_shift_hw).map_err(io)?;
                put(
                    "os.f32",
                    &t.out_scales
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<_>>(),
                )
                .map_err(io)?;
                shards.push(serde_json::json!({
                    "name": t.name, "k": t.k, "n": t.n, "w6": t.w6, "in_is_16": t.in_is_16,
                    "out_is_16": t.out_is_16, "in_scale": t.in_scale, "max_w_l2": t.max_w_l2,
                }));
            }
            if let Some(b) = &lin.bias {
                std::fs::write(
                    dir.join(format!("{name}.bias.f32")),
                    b.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
                )
                .map_err(io)?;
            }
            let meta = serde_json::json!({
                "name": name, "k": lin.entry.k, "n": lin.entry.n, "shared_io": shared_io,
                "bias": lin.bias.is_some(), "shards": shards,
            });
            std::fs::write(dir.join(format!("{name}.json")), meta.to_string()).map_err(io)?;
        }
        Ok(self.linears.len())
    }

    /// Device DDR the load allocated (weights, parameters, instruction streams and the I/O
    /// arena; zero on the CPU simulator, which allocates none).
    pub fn ddr_allocated_bytes(&self) -> u64 {
        self.ddr_bytes
    }

    /// Nanoseconds spent waiting on NPU dispatches (zero on the CPU simulator).
    pub fn npu_ns(&self) -> u64 {
        self.npu_ns
    }

    /// Run `rows` rows of `x` (`rows * k` values) through projection `name` into `y`
    /// (`rows * n` values), adding the bias when the bundle has one.
    pub fn run(&mut self, name: &str, rows: usize, x: &[f32], y: &mut [f32]) -> Result<()> {
        let &i = self
            .index
            .get(name)
            .ok_or_else(|| ExtRuntimeError::Validation(format!("no projection {name}")))?;
        let (k, n) = (self.linears[i].entry.k, self.linears[i].entry.n);
        if x.len() != rows * k || y.len() != rows * n {
            return Err(ExtRuntimeError::Validation(format!(
                "{name}: {rows} rows need {} inputs and {} outputs, got {} and {}",
                rows * k,
                rows * n,
                x.len(),
                y.len()
            )));
        }
        if rows == 0 {
            return Ok(());
        }
        let kc = self.linears[i].entry.k_compiled();
        let padded;
        let x: &[f32] = if kc > k {
            padded = x
                .chunks_exact(k)
                .flat_map(|row| row.iter().copied().chain(std::iter::repeat_n(0.0, kc - k)))
                .collect::<Vec<f32>>();
            &padded
        } else {
            x
        };
        let k = kc;
        let lin = &self.linears[i];
        let backend = &self.opts.backend;
        let timeout = self.opts.timeout_ms;
        let npu_ns = &mut self.npu_ns;
        if matches!(backend, PackBackend::CpuSim) {
            // Rows are independent on the simulator; spread them over the worker threads, each in
            // the device's O8 multiply order (the setting is per thread).
            let threads = cpu_sim_row_threads().min(rows);
            let per = rows.div_ceil(threads);
            let proj = &lin.proj;
            let results: Vec<Result<()>> = std::thread::scope(|s| {
                let handles: Vec<_> = x
                    .chunks(per * k)
                    .zip(y.chunks_mut(per * n))
                    .map(|(xc, yc)| {
                        s.spawn(move || {
                            with_cpu_sim_serial_rows(|| {
                                with_cpu_sim_device_order(|| -> Result<()> {
                                    let mut ns = 0u64;
                                    for (xr, yr) in xc.chunks_exact(k).zip(yc.chunks_exact_mut(n)) {
                                        run_sharded_proj::<false>(
                                            proj,
                                            xr,
                                            &PackBackend::CpuSim,
                                            None,
                                            None,
                                            timeout,
                                            yr,
                                            &mut ns,
                                        )?;
                                    }
                                    Ok(())
                                })
                            })
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join().unwrap_or_else(|_| {
                            Err(ExtRuntimeError::Validation(
                                "simulator worker panicked".into(),
                            ))
                        })
                    })
                    .collect()
            });
            for r in results {
                r?;
            }
        } else if rows > 1 {
            run_sharded_proj_batched::<false>(
                &lin.proj,
                rows,
                x,
                backend,
                self.dev.as_ref(),
                self.io.as_mut(),
                timeout,
                y,
                npu_ns,
            )?;
        } else {
            run_sharded_proj::<false>(
                &lin.proj,
                x,
                backend,
                self.dev.as_ref(),
                self.io.as_mut(),
                timeout,
                y,
                npu_ns,
            )?;
        }
        if let Some(b) = &lin.bias {
            for row in y.chunks_exact_mut(n) {
                for (v, &bv) in row.iter_mut().zip(b) {
                    *v += bv;
                }
            }
        }
        Ok(())
    }
}

impl LinearsPack {
    /// Run `rows` rows of `x` in one dispatch and check them against `want`, the simulator's
    /// output without the bias. Returns the output without the bias.
    ///
    /// Before the dispatch the output region is overwritten with the bitwise complement of the
    /// bytes that give `want`, so a byte the dispatch does not store fails the check, on a warm
    /// repeat too. Staging, submit, wait and readback are those of [`LinearsPack::run`]. The
    /// device moves two extra transfers for a batched call (the fill and a second read of the raw
    /// output) and one for a one-row call (the fill). One-row calls accept the core modes
    /// `pack-probe --m1-stages` accepts, so a Single-core projection is refused at one row.
    pub fn run_checked(
        &mut self,
        name: &str,
        rows: usize,
        x: &[f32],
        want: &[f32],
    ) -> Result<Vec<f32>> {
        let fail = |m: String| Err(ExtRuntimeError::Validation(format!("{name}: {m}")));
        let Some(&i) = self.index.get(name) else {
            return fail("no such projection".into());
        };
        let lin = &self.linears[i];
        let (k, n, kc) = (lin.entry.k, lin.entry.n, lin.entry.k_compiled());
        if rows == 0 || x.len() != rows * k || want.len() != rows * n {
            return fail(format!(
                "{rows} rows need {} inputs and {} expected outputs, got {} and {}",
                rows * k,
                rows * n,
                x.len(),
                want.len()
            ));
        }
        let mut got = vec![0.0f32; rows * n];
        let (Some(dev), Some(io)) = (self.dev.as_ref(), self.io.as_mut()) else {
            self.run_unbiased(i, rows, x, &mut got)?;
            return match differing(want, &got) {
                0 => Ok(got),
                d => fail(format!("{d} of {} outputs differ", got.len())),
            };
        };
        let x = pad_rows(x, k, kc);
        let backend = &self.opts.backend;
        let timeout = self.opts.timeout_ms;
        let raw_differs = if rows == 1 {
            lin.proj.validate_m1_probe(false, true)?;
            let capture = io.trace_m1_probes();
            capture.lock().unwrap().reference = want.to_vec();
            let res = run_sharded_proj::<true>(
                &lin.proj,
                &x,
                backend,
                Some(dev),
                Some(&mut *io),
                timeout,
                &mut got,
                &mut self.npu_ns,
            );
            io.untrace_m1_probes();
            res?;
            let capture = capture.lock().unwrap();
            if capture.checked != n || capture.poison_bytes == 0 {
                return fail(format!("checked {} of {n} outputs", capture.checked));
            }
            capture.raw_mismatches
        } else {
            let (expect, offsets) = lin.proj.expected_output_region(rows, &x, want)?;
            let fill: Vec<u8> = expect.iter().map(|b| !b).collect();
            let keep = io.keep_switch();
            probe_output_dma(&keep, || lin.proj.write_output_region(dev, rows, &fill))?;
            run_sharded_proj_batched::<false>(
                &lin.proj,
                rows,
                &x,
                backend,
                Some(dev),
                Some(&mut *io),
                timeout,
                &mut got,
                &mut self.npu_ns,
            )?;
            let raw = probe_output_dma(&keep, || lin.proj.read_output_region(dev, rows))?;
            offsets.iter().filter(|&&o| raw[o] != expect[o]).count()
        };
        match (differing(want, &got), raw_differs) {
            (0, 0) => Ok(got),
            (d, b) => fail(format!(
                "{d} of {} outputs and {b} raw output bytes differ",
                got.len()
            )),
        }
    }

    /// The simulator's output without the bias: the reference [`LinearsPack::run_checked`] takes.
    pub fn reference(&mut self, name: &str, rows: usize, x: &[f32]) -> Result<Vec<f32>> {
        let fail = |m: &str| Err(ExtRuntimeError::Validation(format!("{name}: {m}")));
        let Some(&i) = self.index.get(name) else {
            return fail("no such projection");
        };
        if !matches!(self.opts.backend, PackBackend::CpuSim) {
            return fail("references come from the CPU simulator");
        }
        let (k, n) = (self.linears[i].entry.k, self.linears[i].entry.n);
        if x.len() != rows * k {
            return fail("wrong number of inputs");
        }
        let mut y = vec![0.0f32; rows * n];
        self.run_unbiased(i, rows, x, &mut y)?;
        Ok(y)
    }

    fn run_unbiased(&mut self, i: usize, rows: usize, x: &[f32], y: &mut [f32]) -> Result<()> {
        let bias = self.linears[i].bias.take();
        let name = self.linears[i].entry.name.clone();
        let res = self.run(&name, rows, x, y);
        self.linears[i].bias = bias;
        res
    }
}

#[cfg(test)]
impl LinearsPack {
    /// Output address and raw bytes that decode to `want`, for a mock compute hook.
    pub(crate) fn expected_raw_for_test(
        &self,
        name: &str,
        rows: usize,
        x: &[f32],
        want: &[f32],
    ) -> (u64, Vec<u8>) {
        let lin = &self.linears[self.index[name]];
        let x = pad_rows(x, lin.entry.k, lin.entry.k_compiled());
        if rows > 1 {
            let (raw, _) = lin.proj.expected_output_region(rows, &x, want).unwrap();
            (lin.proj.output_region(rows).unwrap().0, raw)
        } else {
            lin.proj.m1_expected_raw_for_test(&x, want)
        }
    }
}

/// Values whose bits differ.
fn differing(want: &[f32], got: &[f32]) -> usize {
    want.iter()
        .zip(got)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count()
}

/// `x` (`rows * k` values) with zeros appended to every row up to `kc` values.
fn pad_rows(x: &[f32], k: usize, kc: usize) -> Vec<f32> {
    x.chunks_exact(k)
        .flat_map(|row| row.iter().copied().chain(std::iter::repeat_n(0.0, kc - k)))
        .collect()
}

/// Options of [`serve_with`].
#[derive(Debug, Clone, Copy, Default)]
pub struct ServeOptions {
    /// Answer checked requests (`b"LNRV"`). Off: they are refused, and nothing else changes.
    pub verify_outputs: bool,
}

/// Row workers of the simulator path: `ARIES_LINEARS_THREADS`, else the available parallelism.
fn cpu_sim_row_threads() -> usize {
    std::env::var("ARIES_LINEARS_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&t| t > 0)
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
}

fn read_u32(r: &mut impl Read) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_f32s(r: &mut impl Read, n: usize) -> std::io::Result<Vec<f32>> {
    let mut raw = vec![0u8; n * 4];
    r.read_exact(&mut raw)?;
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}

fn write_frame(
    w: &mut impl Write,
    tag: &[u8; 4],
    words: &[u32],
    payload: &[u8],
) -> std::io::Result<()> {
    w.write_all(tag)?;
    for v in words {
        w.write_all(&v.to_le_bytes())?;
    }
    w.write_all(payload)?;
    w.flush()
}

/// Answer framed requests (see the module docs) until the input ends. Returns the number of
/// projection requests served.
pub fn serve(
    pack: &mut LinearsPack,
    input: &mut impl Read,
    output: &mut impl Write,
) -> Result<u64> {
    serve_with(pack, input, output, ServeOptions::default())
}

/// [`serve`] with options.
pub fn serve_with(
    pack: &mut LinearsPack,
    input: &mut impl Read,
    output: &mut impl Write,
    opts: ServeOptions,
) -> Result<u64> {
    let io_err = |e: std::io::Error| ExtRuntimeError::Validation(format!("linears stream: {e}"));
    let mut served = 0u64;
    loop {
        let mut tag = [0u8; 4];
        match input.read_exact(&mut tag) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(served),
            Err(e) => return Err(io_err(e)),
        }
        let checked = opts.verify_outputs && &tag == b"LNRV";
        if &tag != b"LNRQ" && !checked {
            return Err(ExtRuntimeError::Validation(format!(
                "linears stream: bad request tag {tag:?}"
            )));
        }
        let name_len = read_u32(input).map_err(io_err)? as usize;
        if name_len == 0 {
            let json = serde_json::to_vec(&pack.infos())
                .map_err(|e| ExtRuntimeError::Validation(e.to_string()))?;
            write_frame(output, b"LNLS", &[json.len() as u32], &json).map_err(io_err)?;
            continue;
        }
        if name_len > 4096 {
            return Err(ExtRuntimeError::Validation(
                "linears stream: name too long".into(),
            ));
        }
        let mut name = vec![0u8; name_len];
        input.read_exact(&mut name).map_err(io_err)?;
        let name = String::from_utf8_lossy(&name).into_owned();
        let rows = read_u32(input).map_err(io_err)? as usize;
        let k = read_u32(input).map_err(io_err)? as usize;
        let x = read_f32s(input, rows * k).map_err(io_err)?;
        let want = if checked {
            let want_n = read_u32(input).map_err(io_err)? as usize;
            Some(read_f32s(input, rows * want_n).map_err(io_err)?)
        } else {
            None
        };
        let n = pack
            .index
            .get(&name)
            .map(|&i| (pack.linears[i].entry.k, pack.linears[i].entry.n));
        let result = match n {
            Some((pk, _)) if pk != k => Err(ExtRuntimeError::Validation(format!(
                "{name}: K = {k}, expected {pk}"
            ))),
            Some((_, n)) if want.is_some() => match want.as_deref() {
                Some([]) => pack.reference(&name, rows, &x),
                want => pack.run_checked(&name, rows, &x, want.unwrap_or_default()),
            }
            .map(|y| (n, y)),
            Some((_, n)) => {
                let mut y = vec![0.0f32; rows * n];
                pack.run(&name, rows, &x, &mut y).map(|()| (n, y))
            }
            None => Err(ExtRuntimeError::Validation(format!("no projection {name}"))),
        };
        match result {
            Ok((n, y)) => {
                let mut bytes = Vec::with_capacity(y.len() * 4);
                for v in &y {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                write_frame(output, b"LNRS", &[rows as u32, n as u32], &bytes).map_err(io_err)?;
                served += 1;
            }
            Err(e) => {
                let msg = e.to_string().into_bytes();
                write_frame(output, b"LNER", &[msg.len() as u32], &msg).map_err(io_err)?;
            }
        }
    }
}
