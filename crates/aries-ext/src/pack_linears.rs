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
//! and floats are little-endian. An unknown name or a wrong K gets an error reply, and the next
//! request is served. A stream that ends inside a request, a bad tag or an impossible size is an
//! error, and serving stops.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Write};
use std::path::Path;
use std::sync::Arc;

use aries_ioctl::{AriesDevice, CoreSelection, LockCoreMode};
use aries_mxq::MxqArchive;
use aries_rt::AriesRuntime;
use serde::Deserialize;

use crate::archive::{
    FEATURE_A16_S8S8_V1, FEATURE_BATCHED_GEMM_V1, FEATURE_W6_PLANES_V1, crc32_hash,
    validate_subgraph_activations,
};
use crate::pack_llm::{
    BankAllocator, BankCap, CpuSimShardTables, PackBackend, PackLlmOptions, ShardedProj,
    SharedIoArena, bank_resident_cap, check_subgraph_bank_spans, checked_arena_bytes,
    load_sharded_proj, open_mock_device, pack_batched_arena_requirements, read_host_f32_opt,
    run_sharded_proj, run_sharded_proj_batched, with_cpu_sim_device_order,
    with_cpu_sim_serial_rows,
};
use crate::{ExtRuntimeError, MxqPackArchive, Result};

/// Name of the manifest entry `mxcc compile-linears` writes.
pub const LINEARS_MANIFEST: &str = "linears_manifest.json";
/// Longest projection name a [`serve`] request can carry.
const MAX_NAME_BYTES: usize = 4096;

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
    fn info(&self, bias: bool) -> LinearInfo {
        LinearInfo {
            name: self.name.clone(),
            role: self.role.clone(),
            k: self.k,
            k_compiled: self.k_compiled(),
            n: self.n,
            prefill_rows: self.prefill_rows,
            bias,
        }
    }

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
        let raw = read_verified(reader, LINEARS_MANIFEST)?;
        serde_json::from_slice(&raw)
            .map_err(|e| ExtRuntimeError::Validation(format!("{LINEARS_MANIFEST}: {e}")))
    }

    /// Check every projection against its subgraphs and bias, so that a bad entry is refused
    /// before the device opens instead of after the entries ahead of it are on the card.
    /// Returns the biases in manifest order.
    fn validate(
        &self,
        reader: &MxqPackArchive,
        backend: &PackBackend,
    ) -> Result<Vec<Option<Vec<f32>>>> {
        // The simulator allocates no device memory, so no bank limit applies.
        let bank_cap = (!matches!(backend, PackBackend::CpuSim)).then(|| bank_resident_cap(reader));
        let bad = |msg: String| ExtRuntimeError::Validation(format!("{LINEARS_MANIFEST}: {msg}"));
        if self.projections.is_empty() {
            return Err(bad("no projections".into()));
        }
        let mut names = BTreeSet::new();
        let mut biases = Vec::with_capacity(self.projections.len());
        for e in &self.projections {
            let name = &e.name;
            if name.is_empty() || name.len() > MAX_NAME_BYTES {
                return Err(bad(format!(
                    "projection name of {} bytes, expected 1 to {MAX_NAME_BYTES}",
                    name.len()
                )));
            }
            if !names.insert(name.as_str()) {
                return Err(bad(format!("duplicate projection {name}")));
            }
            if e.k == 0 || e.n == 0 || e.k_pad.is_some_and(|p| p < e.k) {
                return Err(bad(format!(
                    "{name}: K = {}, N = {}, k_pad = {:?}",
                    e.k, e.n, e.k_pad
                )));
            }
            e.validate_subgraphs(reader, bank_cap)?;
            let bias_name = format!("{name}.bias");
            if reader.manifest().find_entry(&bias_name).is_some() {
                read_verified(reader, &bias_name)?;
            }
            let bias = read_host_f32_opt(reader, &bias_name)?;
            if let Some(b) = &bias {
                if b.len() != e.n {
                    return Err(bad(format!(
                        "{name}.bias has {} values, expected {}",
                        b.len(),
                        e.n
                    )));
                }
                if let Some(i) = b.iter().position(|v| !v.is_finite()) {
                    return Err(bad(format!("{name}.bias value {i} is {}", b[i])));
                }
            }
            biases.push(bias);
        }
        Ok(biases)
    }
}

impl ManifestEntry {
    /// Parse `<name>.mxq`, or the shards `<name>_s0.mxq`, `<name>_s1.mxq`, ..., and compare their
    /// dimensions and batched row count with the manifest, and their resident memory with
    /// `bank_cap`. Every byte is read, so damaged data is found here too.
    fn validate_subgraphs(&self, reader: &MxqPackArchive, bank_cap: Option<BankCap>) -> Result<()> {
        let bad = |msg: String| {
            ExtRuntimeError::Validation(format!("{LINEARS_MANIFEST}: {}: {msg}", self.name))
        };
        let has = |f: &str| reader.manifest().find_entry(f).is_some();
        let single = format!("{}.mxq", self.name);
        let files: Vec<String> = if has(&single) {
            vec![single]
        } else {
            (0..64)
                .map(|i| format!("{}_s{i}.mxq", self.name))
                .take_while(|f| has(f))
                .collect()
        };
        if files.is_empty() {
            return Err(bad(format!("the pack has no {}.mxq", self.name)));
        }
        let mut outputs = 0usize;
        for file in &files {
            let bytes = read_verified(reader, file)?;
            let archive = MxqArchive::parse(&bytes)?;
            validate_subgraph_activations(
                file,
                &archive,
                reader.has_required_feature(FEATURE_A16_S8S8_V1),
                reader.has_required_feature(FEATURE_BATCHED_GEMM_V1),
                reader.has_required_feature(FEATURE_W6_PLANES_V1),
            )?;
            if let Some(cap) = bank_cap {
                check_subgraph_bank_spans(file, &archive, cap)?;
            }
            let bundle = archive.bundles.first();
            let width = |desc: Option<&aries_mxq::TensorDesc>| {
                desc.and_then(|d| d.checked_logical_elements())
                    .ok_or_else(|| bad(format!("{file} has no valid input or output")))
            };
            let input = width(bundle.and_then(|b| b.inputs.first()))?;
            let k = archive.graph.w6_planes.map_or(input, |meta| meta.k);
            if k != self.k_compiled() {
                return Err(bad(format!(
                    "{file} has input dimension {k}, expected {}",
                    self.k_compiled()
                )));
            }
            outputs = outputs
                .checked_add(width(bundle.and_then(|b| b.outputs.first()))?)
                .ok_or_else(|| bad("output dimension overflow".into()))?;
            let batched = archive.graph.gemm_variants.as_ref().map_or(0, |gv| {
                gv.variants.iter().map(|v| v.rows).max().unwrap_or(0)
            });
            if batched.max(1) != self.prefill_rows.max(1) {
                return Err(bad(format!(
                    "{file} batches {batched} rows, prefill_rows is {}",
                    self.prefill_rows
                )));
            }
        }
        if outputs != self.n {
            return Err(bad(format!(
                "output dimension {outputs}, expected {}",
                self.n
            )));
        }
        Ok(())
    }
}

/// [`MxqPackArchive::read_entry`], which checks the CRC-32 of chunked entries only, with the check
/// for the others.
fn read_verified(reader: &MxqPackArchive, name: &str) -> Result<Vec<u8>> {
    let data = reader.read_entry(name)?;
    let manifest = reader.manifest();
    if manifest.chunks_for_entry(name).is_empty()
        && let Some(meta) = manifest.find_entry(name)
    {
        let computed = crc32_hash(&data);
        if computed != meta.crc32 {
            return Err(ExtRuntimeError::Crc32Mismatch {
                context: format!("entry '{name}'"),
                expected: meta.crc32,
                computed,
            });
        }
    }
    Ok(data)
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
    /// Load every projection the bundle's manifest lists. The whole manifest is checked first: a
    /// projection that does not match its subgraphs or bias, is damaged or is over the bank limit
    /// is refused before the device opens.
    pub fn load(pack_path: &Path, opts: PackLlmOptions) -> Result<Self> {
        Self::load_archive(&MxqPackArchive::open(pack_path)?, opts)
    }

    /// [`Self::load`] for a pack that is already open.
    pub fn load_archive(reader: &MxqPackArchive, opts: PackLlmOptions) -> Result<Self> {
        crate::pack_llm::check_pack_relocs(reader, &opts.backend)?;
        let manifest = Manifest::read(reader)?;
        let biases = manifest.validate(reader, &opts.backend)?;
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
            let a16 = if reader.has_required_feature(FEATURE_A16_S8S8_V1) {
                2
            } else {
                1
            };
            let max_k = manifest
                .projections
                .iter()
                .map(|e| e.k_compiled().max(e.n))
                .max()
                .unwrap_or(1);
            let base = checked_arena_bytes(max_k.max(16_384), a16, "linears arena")?;
            let (max_in, max_out) = pack_batched_arena_requirements(reader, base, base)?;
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
        for (entry, bias) in manifest.projections.into_iter().zip(biases) {
            let proj = load_sharded_proj(
                reader,
                &entry.name,
                &opts.backend,
                dev.as_ref(),
                &mut alloc,
                io.as_ref(),
                opts.shared_io,
            )?;
            proj.validate_dims(entry.k_compiled(), entry.n, &entry.name)?;
            index.insert(entry.name.clone(), linears.len());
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

    /// The projections a pack's manifest lists, without loading them or opening a device.
    pub fn read_infos(reader: &MxqPackArchive) -> Result<Vec<LinearInfo>> {
        let manifest = Manifest::read(reader)?;
        let bias = |name: &str| {
            let file = format!("{name}.bias");
            reader.manifest().find_entry(&file).is_some()
        };
        let infos = manifest.projections.iter();
        Ok(infos.map(|e| e.info(bias(&e.name))).collect())
    }

    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    /// The projections in manifest order.
    pub fn infos(&self) -> Vec<LinearInfo> {
        self.linears
            .iter()
            .map(|l| l.entry.info(l.bias.is_some()))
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
        if rows.checked_mul(k) != Some(x.len()) || rows.checked_mul(n) != Some(y.len()) {
            return Err(ExtRuntimeError::Validation(format!(
                "{name}: {rows} rows need {k} inputs and {n} outputs each, got {} and {}",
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

/// Read a request's tag; `None` when the stream ends between requests. An end inside the tag is an
/// error like one anywhere else in a request.
fn read_tag(r: &mut impl Read) -> std::io::Result<Option<[u8; 4]>> {
    let mut tag = [0u8; 4];
    loop {
        match r.read(&mut tag[..1]) {
            Ok(0) => return Ok(None),
            Ok(_) => break,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    r.read_exact(&mut tag[1..])?;
    Ok(Some(tag))
}

/// Read `bytes` bytes of `f32`. The buffer grows with the data that arrives, so a request that
/// declares more than it sends cannot allocate the declared size.
fn read_f32s(r: &mut impl Read, bytes: u64) -> std::io::Result<Vec<f32>> {
    let mut raw = Vec::new();
    if r.take(bytes).read_to_end(&mut raw)? as u64 != bytes {
        return Err(std::io::ErrorKind::UnexpectedEof.into());
    }
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}

/// Skip the payload of a refused request, so that the next one can be read.
fn skip(r: &mut impl Read, bytes: u64) -> std::io::Result<()> {
    if std::io::copy(&mut r.take(bytes), &mut std::io::sink())? != bytes {
        return Err(std::io::ErrorKind::UnexpectedEof.into());
    }
    Ok(())
}

fn write_error(w: &mut impl Write, e: &ExtRuntimeError) -> std::io::Result<()> {
    let msg = e.to_string().into_bytes();
    write_frame(w, b"LNER", &[msg.len() as u32], &msg)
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
    let io_err = |e: std::io::Error| ExtRuntimeError::Validation(format!("linears stream: {e}"));
    let mut served = 0u64;
    loop {
        let Some(tag) = read_tag(input).map_err(io_err)? else {
            return Ok(served);
        };
        if &tag != b"LNRQ" {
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
        if name_len > MAX_NAME_BYTES {
            return Err(ExtRuntimeError::Validation(
                "linears stream: name too long".into(),
            ));
        }
        let mut name = vec![0u8; name_len];
        input.read_exact(&mut name).map_err(io_err)?;
        let name = String::from_utf8_lossy(&name).into_owned();
        let rows = read_u32(input).map_err(io_err)?;
        let k = read_u32(input).map_err(io_err)?;
        // Check the header before the payload is read.
        let known = match pack.index.get(&name) {
            Some(&i) if pack.linears[i].entry.k == k as usize => Ok(pack.linears[i].entry.n),
            Some(&i) => Err(ExtRuntimeError::Validation(format!(
                "{name}: K = {k}, expected {}",
                pack.linears[i].entry.k
            ))),
            None => Err(ExtRuntimeError::Validation(format!("no projection {name}"))),
        };
        let Some(bytes) = (u64::from(rows) * u64::from(k)).checked_mul(4) else {
            let e = ExtRuntimeError::Validation(format!(
                "linears stream: {rows} rows of K = {k} is not a possible size"
            ));
            write_error(output, &e).map_err(io_err)?;
            return Err(e);
        };
        let result = match known {
            Ok(n) => {
                let x = read_f32s(input, bytes).map_err(io_err)?;
                (rows as usize)
                    .checked_mul(n)
                    .ok_or_else(|| ExtRuntimeError::Validation(format!("{name}: {rows} rows")))
                    .and_then(|len| {
                        let mut y = vec![0.0f32; len];
                        pack.run(&name, rows as usize, &x, &mut y).map(|()| (n, y))
                    })
            }
            Err(e) => {
                skip(input, bytes).map_err(io_err)?;
                Err(e)
            }
        };
        match result {
            Ok((n, y)) => {
                let mut bytes = Vec::with_capacity(y.len() * 4);
                for v in &y {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                write_frame(output, b"LNRS", &[rows, n as u32], &bytes).map_err(io_err)?;
                served += 1;
            }
            Err(e) => write_error(output, &e).map_err(io_err)?,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::archive::{FLAG_HAS_A16_ACTIVATIONS, FLAG_HAS_BATCHED_PREFILL};
    use crate::pack_llm::TEST_MOCK_DEVICE;
    use crate::pack_qwen::tests::{
        SynthEntry, TempPack, build_synthetic_i8_mxq, write_synthetic_pack,
        write_synthetic_pack_full,
    };
    use crate::schema::ArchFamily;
    use aries_ioctl::MockDevice;
    use aries_mxq::CoreMode;
    use serde_json::{Value, json};

    /// A 64 x 64 subgraph with unit weights.
    fn mxq() -> Vec<u8> {
        build_synthetic_i8_mxq(64, 64, &[1; 64 * 64], &[0; 64 * 16], &[1.0 / 127.0])
    }

    fn proj(name: &str) -> Value {
        json!({"name": name, "role": "test", "n": 64, "k": 60, "k_pad": 64})
    }

    fn pack(projections: Value, extra: Vec<SynthEntry>) -> TempPack {
        let manifest = json!({"model_name": "test", "projections": projections});
        let mut entries = vec![
            SynthEntry::config_json(LINEARS_MANIFEST, &manifest),
            SynthEntry::mxq("a.mxq", mxq()),
        ];
        entries.extend(extra);
        write_synthetic_pack(ArchFamily::Vlm, json!({}), 0, &entries)
    }

    fn load(pack: &TempPack, backend: PackBackend) -> (Arc<MockDevice>, Result<LinearsPack>) {
        let mock = Arc::new(MockDevice::new());
        TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(mock.clone()));
        let opts = PackLlmOptions {
            backend,
            ..PackLlmOptions::default()
        };
        let loaded = LinearsPack::load(&pack.0, opts);
        TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = None);
        (mock, loaded)
    }

    #[test]
    fn a_bad_later_projection_is_refused_before_the_device_is_used() {
        let with = |key: &str, value: Value| {
            let mut p = proj("b");
            p[key] = value;
            p
        };
        let b = || vec![SynthEntry::mxq("b.mxq", mxq())];
        let bias = |values: &[f32]| {
            let mut e = b();
            e.push(SynthEntry::tensor(
                "b.bias",
                vec![values.len() as u64],
                values,
            ));
            e
        };
        let mut nan = [0.0; 64];
        nan[7] = f32::NAN;
        let cut = mxq()[..200].to_vec();
        let cases: Vec<(&str, Value, Vec<SynthEntry>, &str)> = vec![
            ("K = 0", with("k", json!(0)), b(), "K = 0"),
            ("N = 0", with("n", json!(0)), b(), "N = 0"),
            (
                "k_pad below K",
                with("k_pad", json!(32)),
                b(),
                "k_pad = Some(32)",
            ),
            ("wrong K", with("k_pad", json!(128)), b(), "expected 128"),
            (
                "huge K",
                with("k_pad", json!(1u64 << 40)),
                b(),
                "expected 1099511627776",
            ),
            ("wrong N", with("n", json!(128)), b(), "expected 128"),
            ("duplicate", proj("a"), b(), "duplicate projection a"),
            (
                "empty name",
                with("name", json!("")),
                b(),
                "name of 0 bytes",
            ),
            ("no subgraph", proj("b"), vec![], "has no b.mxq"),
            (
                "cut subgraph",
                proj("b"),
                vec![SynthEntry::mxq("b.mxq", cut)],
                "",
            ),
            (
                "rows not in the program",
                with("prefill_rows", json!(64)),
                b(),
                "prefill_rows is 64",
            ),
            ("short bias", proj("b"), bias(&[0.0; 63]), "has 63 values"),
            ("NaN bias", proj("b"), bias(&nan), "value 7 is NaN"),
        ];
        for (case, second, extra, message) in cases {
            let p = pack(json!([proj("a"), second]), extra);
            for backend in [PackBackend::Mock, PackBackend::CpuSim] {
                let (mock, loaded) = load(&p, backend);
                let err = loaded.err().unwrap_or_else(|| panic!("{case} loaded"));
                assert!(err.to_string().contains(message), "{case}: {err}");
                let stats = mock.stats();
                assert_eq!((stats.ddr_alloc_count, stats.dma_writes), (0, 0), "{case}");
            }
        }
        // Parameters 57 MiB after the weights: over the bank limit, which the simulator ignores.
        let over = {
            let mut raw = mxq();
            let at = |off: u64| (aries_ioctl::ARIES_DRAM_BASE_ADDR + off).to_le_bytes();
            let params = raw.windows(8).position(|w| w == at(0x3000)).unwrap();
            raw[params..params + 8].copy_from_slice(&at(0x3000 + (57 << 20)));
            pack(
                json!([proj("a"), proj("b")]),
                vec![SynthEntry::mxq("b.mxq", raw)],
            )
        };
        let (mock, loaded) = load(&over, PackBackend::Mock);
        let err = loaded.err().unwrap().to_string();
        assert!(err.contains("exceeds 56 MiB per-bank cap"), "{err}");
        assert_eq!(mock.stats().ddr_alloc_count, 0);
        load(&over, PackBackend::CpuSim).1.unwrap();

        // One flipped bit in the last subgraph, in the last bias or in the manifest.
        for damaged in ["b.mxq", "b.bias", LINEARS_MANIFEST] {
            let p = pack(json!([proj("a"), proj("b")]), bias(&[0.25; 64]));
            let mut raw = std::fs::read(&p.0).unwrap();
            let at = MxqPackArchive::open(&p.0).unwrap();
            let meta = at.manifest().find_entry(damaged).unwrap();
            let toc = &at.toc()[meta.toc_index as usize];
            raw[(toc.file_offset + toc.stored_len / 2) as usize] ^= 1;
            drop(at);
            std::fs::write(&p.0, raw).unwrap();
            for backend in [PackBackend::Mock, PackBackend::CpuSim] {
                let (mock, loaded) = load(&p, backend);
                let err = loaded
                    .err()
                    .unwrap_or_else(|| panic!("damaged {damaged} loaded"));
                assert!(
                    matches!(err, ExtRuntimeError::Crc32Mismatch { .. }),
                    "{damaged}: {err}"
                );
                assert_eq!(mock.stats().ddr_alloc_count, 0, "{damaged}");
            }
        }
        let (_, empty) = load(&pack(json!([]), vec![]), PackBackend::Mock);
        assert!(empty.err().unwrap().to_string().contains("no projections"));
    }

    #[test]
    fn a_valid_manifest_loads_and_adds_the_bias() {
        let bias = SynthEntry::tensor("b.bias", vec![64], &[2.5; 64]);
        let p = pack(
            json!([proj("a"), proj("b")]),
            vec![SynthEntry::mxq("b.mxq", mxq()), bias],
        );
        let (mock, loaded) = load(&p, PackBackend::Mock);
        assert_eq!(loaded.unwrap().infos().len(), 2);
        assert!(mock.stats().dma_writes > 0);

        let mut lp = load(&p, PackBackend::CpuSim).1.unwrap();
        let (mut a, mut b) = (vec![0.0; 128], vec![0.0; 128]);
        lp.run("a", 2, &[0.5; 120], &mut a).unwrap();
        lp.run("b", 2, &[0.5; 120], &mut b).unwrap();
        assert!(a.iter().zip(&b).all(|(a, b)| a + 2.5 == *b));
    }

    fn request(name: &str, rows: u32, k: u32, values: usize) -> Vec<u8> {
        let mut r = b"LNRQ".to_vec();
        r.extend((name.len() as u32).to_le_bytes());
        r.extend(name.as_bytes());
        r.extend(rows.to_le_bytes());
        r.extend(k.to_le_bytes());
        r.extend(std::iter::repeat_n(0.5f32.to_le_bytes(), values).flatten());
        r
    }

    /// Serve `input` on the simulator: the result and the tags of the replies.
    fn exchange(input: &[u8]) -> (Result<u64>, Vec<String>) {
        let p = pack(json!([proj("a")]), vec![]);
        let mut lp = load(&p, PackBackend::CpuSim).1.unwrap();
        let mut out = Vec::new();
        let result = serve(&mut lp, &mut &input[..], &mut out);
        let (mut tags, mut at) = (Vec::new(), 0);
        while at < out.len() {
            let word = |i: usize| {
                u32::from_le_bytes(out[at + 4 * i..at + 4 * i + 4].try_into().unwrap()) as usize
            };
            let tag = String::from_utf8(out[at..at + 4].to_vec()).unwrap();
            at += if tag == "LNRS" {
                12 + 4 * word(1) * word(2)
            } else {
                8 + word(1)
            };
            tags.push(tag);
        }
        assert_eq!(at, out.len());
        (result, tags)
    }

    #[test]
    fn serve_answers_a_refused_request_and_goes_on() {
        let good = request("a", 2, 60, 120);
        for refused in [request("x", 3, 7, 21), request("a", 2, 61, 122)] {
            let stream = [good.clone(), refused, good.clone()].concat();
            let (result, tags) = exchange(&stream);
            assert_eq!(result.unwrap(), 2);
            assert_eq!(tags, ["LNRS", "LNER", "LNRS"]);
        }
        let (result, tags) = exchange(&[request("a", 0, 60, 0), good].concat());
        assert_eq!((result.unwrap(), tags.len()), (2, 2));
    }

    #[test]
    fn serve_reports_a_stream_cut_anywhere_inside_a_request() {
        let good = request("a", 1, 60, 60);
        assert_eq!(exchange(&good).0.unwrap(), 1);
        for cut in 1..good.len() {
            let stream = [&good[..], &good[..cut]].concat();
            let (result, tags) = exchange(&stream);
            assert!(result.is_err(), "cut after {cut} bytes");
            assert_eq!(tags, ["LNRS"], "cut after {cut} bytes");
        }
    }

    #[test]
    fn serve_refuses_impossible_sizes_without_allocating_them() {
        let max = u32::MAX;
        // More than 2^64 bytes: an error reply, then the end.
        for name in ["a", "x"] {
            let (result, tags) = exchange(&request(name, max, max, 0));
            assert!(
                result
                    .unwrap_err()
                    .to_string()
                    .contains("not a possible size")
            );
            assert_eq!(tags, ["LNER"]);
        }
        // About 1 TB declared, four values sent: the stream is cut.
        for k in [60, 61] {
            assert!(exchange(&request("a", max, k, 4)).0.is_err());
        }
    }

    /// Two projections: `a` with one row per call, `b` with a bias and a batched variant.
    fn dma_pack() -> TempPack {
        dma_pack_with(|b| b)
    }

    /// [`dma_pack`] with the subgraph of `b` changed by `edit`.
    fn dma_pack_with(edit: impl FnOnce(Vec<u8>) -> Vec<u8>) -> TempPack {
        use crate::pack_llm::tests::{
            build_synthetic_gemm_variants_global8_mxq, synthetic_gemm_params,
        };
        let b = build_synthetic_gemm_variants_global8_mxq(
            64,
            512,
            &[1; 64 * 512],
            &synthetic_gemm_params(512, 30),
            &[0.002; 512],
            &[4, 8],
            (0, "decode_m1", CoreMode::Global8),
            "planar_tile_major",
            0x10_0000,
            true,
        );
        let projections = json!([
            proj("a"),
            {"name": "b", "role": "test", "n": 512, "k": 64, "k_pad": 64, "prefill_rows": 8, "bias": "b.bias"}
        ]);
        let manifest = json!({"model_name": "test", "projections": projections});
        write_synthetic_pack_full(
            ArchFamily::Vlm,
            json!({}),
            false,
            None,
            &[
                SynthEntry::config_json(LINEARS_MANIFEST, &manifest),
                SynthEntry::mxq("a.mxq", mxq()),
                SynthEntry::mxq("b.mxq", edit(b)),
                SynthEntry::tensor("b.bias", vec![512], &[0.5; 512]),
            ],
            &[FEATURE_A16_S8S8_V1, FEATURE_BATCHED_GEMM_V1],
            FLAG_HAS_A16_ACTIVATIONS | FLAG_HAS_BATCHED_PREFILL,
        )
    }

    fn load_on(pack: &TempPack, mock: &Arc<MockDevice>) -> Result<LinearsPack> {
        TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(mock.clone()));
        let opts = PackLlmOptions {
            backend: PackBackend::Mock,
            ..PackLlmOptions::default()
        };
        let loaded = LinearsPack::load(&pack.0, opts);
        TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = None);
        loaded
    }

    /// The fault is in the second projection: without the check of the whole pack, the first one
    /// would be on the card before the loader sees it.
    #[test]
    fn a_broken_address_patch_is_refused_before_the_device_opens() {
        use crate::pack_llm::tests::edit_patches::{Fault, broken};
        let no_device = || PackLlmOptions {
            backend: PackBackend::Device("/nonexistent/aries0".into()),
            ..PackLlmOptions::default()
        };
        let intact = dma_pack();
        let mock = Arc::new(MockDevice::new());
        load_on(&intact, &mock).unwrap();
        assert!(mock.stats().ddr_alloc_count > 0);
        let err = LinearsPack::load(&intact.0, no_device()).err().unwrap();
        assert!(!err.to_string().contains("relocation"), "{err}");
        for fault in [
            Fault::MissingAddress,
            Fault::MissingBank,
            Fault::Duplicate,
            Fault::PastEnd,
            Fault::WrongWord,
            Fault::NoTable,
        ] {
            let pack = dma_pack_with(|b| broken(&b, fault));
            let mock = Arc::new(MockDevice::new());
            let on_mock = load_on(&pack, &mock).err();
            let unopened = LinearsPack::load(&pack.0, no_device()).err();
            for err in [on_mock, unopened] {
                let err = err
                    .unwrap_or_else(|| panic!("{fault:?} loaded"))
                    .to_string();
                assert!(
                    err.contains("b.mxq") && err.contains("relocation"),
                    "{fault:?}: {err}"
                );
            }
            let stats = mock.stats();
            assert_eq!(
                (stats.ddr_alloc_count, stats.dma_writes),
                (0, 0),
                "{fault:?}"
            );
        }
    }

    fn transfers(mock: &MockDevice) -> usize {
        let stats = mock.stats();
        (stats.dma_writes + stats.dma_reads) as usize
    }

    /// One transfer may still run: nothing was freed, and nobody else gets the cores.
    fn assert_all_kept(mock: &MockDevice, what: &str) {
        let stats = mock.stats();
        assert_eq!(stats.dma_inflight, 1, "{what}");
        assert_eq!(
            (mock.ddr_free_attempts(), stats.ddr_free_count),
            (0, 0),
            "{what}"
        );
        assert_eq!(
            mock.active_ddr_allocations() as u64,
            stats.ddr_alloc_count,
            "{what}"
        );
        let lock = mock.lock_cores(CoreSelection::all(), LockCoreMode::All);
        assert!(
            matches!(lock, Err(aries_ioctl::IoctlError::CoreBusy)),
            "{what}"
        );
    }

    #[test]
    fn a_transfer_that_cannot_be_stopped_keeps_the_memory() {
        let pack = dma_pack();
        let calls: [(&str, usize, usize, usize); 4] = [
            ("a", 1, 60, 64),
            ("a", 3, 60, 64),
            ("b", 1, 64, 512),
            ("b", 11, 64, 512),
        ];
        let call = |p: &mut LinearsPack, (name, rows, k, n): (&str, usize, usize, usize)| {
            p.run(name, rows, &vec![0.5; rows * k], &mut vec![0.0; rows * n])
        };
        let clean = Arc::new(MockDevice::with_strict_dma());
        let mut loaded = load_on(&pack, &clean).unwrap();
        let load = transfers(&clean);
        let mut of_call = Vec::new();
        for c in calls {
            let before = transfers(&clean);
            call(&mut loaded, c).unwrap();
            of_call.push(transfers(&clean) - before);
        }
        drop(loaded);
        let stats = clean.stats();
        assert_eq!(stats.ddr_free_count, stats.ddr_alloc_count);
        assert!(
            load > 2 && of_call.iter().all(|&n| n >= 2),
            "{load} {of_call:?}"
        );

        let uncertain =
            |e: &ExtRuntimeError| matches!(e, ExtRuntimeError::Ioctl(e) if e.dma_uncertain());
        for done in 0..load {
            let mock = Arc::new(MockDevice::with_strict_dma());
            mock.fail_dma_stop_after(done);
            let err = load_on(&pack, &mock).err().expect("the load fails");
            assert!(uncertain(&err), "load transfer {done}: {err}");
            assert_eq!(transfers(&mock), done);
            assert_all_kept(&mock, &format!("load transfer {done}"));
        }
        for (c, n) in calls.into_iter().zip(of_call) {
            for done in 0..n {
                let what = format!("{c:?} transfer {done}");
                let mock = Arc::new(MockDevice::with_strict_dma());
                let mut loaded = load_on(&pack, &mock).unwrap();
                mock.fail_dma_stop_after(done);
                let err = call(&mut loaded, c).unwrap_err();
                assert!(err.to_string().contains("DMA"), "{what}: {err}");
                let at = transfers(&mock);
                assert!(call(&mut loaded, c).is_err(), "{what}: a second call");
                assert_eq!(
                    transfers(&mock),
                    at,
                    "{what}: nothing more reaches the card"
                );
                drop(loaded);
                assert_all_kept(&mock, &what);
            }
        }
    }

    #[test]
    fn serve_never_answers_with_old_data_after_a_failed_call() {
        let pack = dma_pack();
        let ask = |v: f32| {
            let mut r = request("b", 11, 64, 0);
            r.extend((0..11 * 64).flat_map(|_| v.to_le_bytes()));
            r
        };
        let serve_one = |p: &mut LinearsPack, r: &[u8]| {
            let mut out = Vec::new();
            serve(p, &mut &r[..], &mut out).unwrap();
            out
        };
        let clean = Arc::new(MockDevice::with_strict_dma());
        let mut loaded = load_on(&pack, &clean).unwrap();
        let before = transfers(&clean);
        assert_eq!(&serve_one(&mut loaded, &ask(0.5))[..4], b"LNRS");
        let n = transfers(&clean) - before;
        for stopped in [false, true] {
            for done in 0..n {
                let what = format!("transfer {done}, stop confirmed: {stopped}");
                let mock = Arc::new(MockDevice::with_strict_dma());
                let mut loaded = load_on(&pack, &mock).unwrap();
                assert_eq!(&serve_one(&mut loaded, &ask(0.25))[..4], b"LNRS");
                if stopped {
                    mock.timeout_dma_after(done);
                } else {
                    mock.fail_dma_stop_after(done);
                }
                assert_eq!(&serve_one(&mut loaded, &ask(0.5))[..4], b"LNER", "{what}");
                let at = transfers(&mock);
                for _ in 0..2 {
                    assert_eq!(&serve_one(&mut loaded, &ask(0.5))[..4], b"LNER", "{what}");
                }
                assert_eq!(
                    transfers(&mock),
                    at,
                    "{what}: nothing more reaches the card"
                );
                // The list needs no card.
                assert_eq!(
                    &serve_one(&mut loaded, &request("", 0, 0, 0)[..8])[..4],
                    b"LNLS"
                );
                drop(loaded);
                if !stopped {
                    assert_all_kept(&mock, &what);
                }
            }
        }
    }
}
